"""Export a trained classify student to an ONNX bundle and gate it on measured parity.

Decisions from docs/notes/onnx-export-spike.md: `torch.onnx.export(dynamo=True)` with dynamic
batch and sequence axes; fp32 must match PyTorch to 1e-4 with identical argmax on the probe
texts or nothing is written; int8 is opt-in, per-tensor dynamic quantization with the MLP
down-projection MatMuls kept in fp32, gated on argmax agreement with the fp32 graph on the
inputs the cascade answers and on the kappa drop over every probe (a logit tolerance does not
work for int8). Both graphs run the probes batched and the first SINGLE_PROBES one at a time:
dynamic quantization scales activations per batch, so an int8 logit depends on the input's
batch mates, and a served request is often a single input. The bundle layout is described in
`anvil.runtime`.

`export_encoder` is the opt-in second form: the graph ends at the pooled unit vector of a
frozen encoder and holds no head, so one file serves every linear head fitted on it. Its gates
are the same ones, read through each head it is given.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
import uuid
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnx
import torch

from anvil.calibrate import THRESHOLD_TOLERANCE, softmax
from anvil.errors import ExportError, StudentError
from anvil.evaluate.metrics import cohen_kappa
from anvil.log import get_logger
from anvil.runtime import (
    BUNDLE_FORMAT,
    BUNDLE_META,
    ENCODER_META,
    TOKENIZER_FILE,
    VARIANT_FILES,
    OnnxEncoder,
    OnnxStudent,
)
from anvil.students.encoder import META_FILE, EncoderClassifier
from anvil.students.frozen import FrozenEncoder, LinearHead
from anvil.students.tagger import META_FILE as TAGGER_META_FILE

FP32_MAX_ABS_DIFF = 1e-4  # spike measured 8e-06 on ModernBERT-base
INT8_MIN_AGREEMENT = 0.98  # argmax agreement with the fp32 ONNX model
INT8_MAX_KAPPA_DROP = (
    0.01  # kappa vs teacher on all probes, fp32 ONNX minus int8, when labels are given
)
# Probe texts also run one at a time (up to this many), so a graph that only works at the
# traced batch size, or only padded, fails the gate.
SINGLE_PROBES = 16
BATCH_SIZE = 32

LOG = get_logger(__name__)
FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Parity:
    """How one exported variant compares with its reference on the probe texts."""

    variant: str
    n: int  # probe texts
    reference: str  # "pytorch" for fp32, "onnx-fp32" for int8
    max_abs_diff: float
    mean_abs_diff: float
    agreement: float  # argmax agreement with the reference
    kappa: float | None  # this variant vs the teacher labels, when given
    reference_kappa: float | None  # the reference vs the teacher labels
    kappa_drop: float | None  # reference_kappa - kappa
    passed: bool
    gate: str
    size_mb: float
    seconds: float
    answered: int | None = None
    """int8: probe runs (every probe batched, plus the single-input runs) in which fp32 or int8
    reaches the bundle's threshold."""
    agreement_answered: float | None = None  # int8: argmax agreement over those runs


@dataclass(frozen=True)
class ExportReport:
    bundle: Path
    fp32: Parity
    int8: Parity | None
    excluded_nodes: int  # MatMuls kept fp32 in the int8 graph


@dataclass(frozen=True)
class HeadProbe:
    """One head to gate an encoder export through: its probe texts, the labels it was fitted to
    agree with, and the calibration that decides which inputs it answers."""

    name: str
    head: LinearHead
    max_length: int
    texts: Sequence[str]
    teacher_labels: Sequence[str]
    temperature: float = 1.0
    threshold: float | None = None


@dataclass(frozen=True)
class EncoderExport:
    bundle: Path
    fp32: dict[str, Parity]
    int8: dict[str, Parity]
    """By head name; empty without `int8=True`. The file is in the bundle only if all passed."""
    sha256: dict[str, str]
    """Of each graph file, by variant (an int8 graph that failed its gate included)."""


class _LogitsOnly(torch.nn.Module):
    """The HF model with two inputs and one output, so the graph has nothing else."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.model(
            input_ids=input_ids, attention_mask=attention_mask
        ).logits
        return logits


def strip_initializer_value_info(model: onnx.ModelProto) -> int:
    """Drop value_info entries that duplicate initializers; returns how many were removed.

    The dynamo exporter writes them. The quantizer's Gemm -> MatMul rewrite transposes the
    classifier weight but leaves its value_info at the old shape, so its next shape inference
    fails ("Inferred shape and existing shape differ").
    """
    inits = {i.name for i in model.graph.initializer}
    keep = [vi for vi in model.graph.value_info if vi.name not in inits]
    removed = len(model.graph.value_info) - len(keep)
    del model.graph.value_info[:]
    model.graph.value_info.extend(keep)
    return removed


def mlp_down_projection_nodes(
    model: onnx.ModelProto,
    config: Any,  # Any: a transformers PretrainedConfig (untyped)
) -> list[str]:
    """MatMuls whose weight initializer is [intermediate_size, hidden_size]: ModernBERT's
    `mlp.Wo`, which reads the GeGLU output and loses most accuracy under int8 (spike).

    `config` is the student's HF config. Matched by weight shape, not node name, so it does
    not depend on the exporter's naming scheme.
    """
    shape = [int(config.intermediate_size), int(config.hidden_size)]
    down = {i.name for i in model.graph.initializer if list(i.dims) == shape}
    return [n.name for n in model.graph.node if n.op_type == "MatMul" and down & set(n.input)]


def embedding_nodes(model: onnx.ModelProto) -> list[str]:
    """Gathers that read a weight initializer: the token embedding lookup. `quantize_dynamic`
    quantizes Gather by default, so excluding the linear layers alone does not keep a model
    fp32."""
    inits = {i.name for i in model.graph.initializer}
    return [n.name for n in model.graph.node if n.op_type == "Gather" and n.input[0] in inits]


def answered_by_either(
    fp32_logits: FloatArray, int8_logits: FloatArray, temperature: float, cut: float
) -> npt.NDArray[np.bool_]:
    """Inputs whose calibrated confidence reaches `cut` under the fp32 or the int8 graph."""
    fp32_conf = softmax(fp32_logits, temperature).max(axis=1)
    int8_conf = softmax(int8_logits, temperature).max(axis=1)
    answered: npt.NDArray[np.bool_] = (fp32_conf >= cut) | (int8_conf >= cut)
    return answered


def _fp32_gate(max_abs_diff: float, agreement: float) -> tuple[bool, str]:
    rule = f"max |logit diff| <= {FP32_MAX_ABS_DIFF:.0e} and agreement == 1.0"
    return max_abs_diff <= FP32_MAX_ABS_DIFF and agreement == 1.0, rule


def _int8_gate(
    agreement: float, kappa_drop: float | None, scope: str = "all probes"
) -> tuple[bool, str]:
    """`agreement` is measured on the probes the cascade answers under fp32 or int8 (all of
    them without a threshold): an int8 flip on an input that both graphs escalate to the
    teacher never reaches a caller. The kappa drop is over every probe, so a served int8 graph
    that answers everything (no teacher, or a lower threshold) is still bounded.
    On the Banking77 student every int8 flip was on an escalated input (RESULTS.md)."""
    rule = f"agreement with fp32 onnx on {scope} >= {INT8_MIN_AGREEMENT}"
    passed = agreement >= INT8_MIN_AGREEMENT
    if kappa_drop is not None:
        rule += f" and kappa drop vs teacher on all probes <= {INT8_MAX_KAPPA_DROP}"
        passed = passed and kappa_drop <= INT8_MAX_KAPPA_DROP
    return passed, rule


def _load_classifier(student_dir: Path) -> EncoderClassifier:
    meta_path = student_dir / META_FILE
    if (student_dir / TAGGER_META_FILE).exists() or (
        meta_path.exists() and "labels" not in json.loads(meta_path.read_text(encoding="utf-8"))
    ):
        raise ExportError(
            "export supports classify students; extraction serving is not in this release"
        )
    try:
        student = EncoderClassifier.load(student_dir)
    except StudentError as exc:
        raise ExportError(f"cannot export {student_dir}: {exc}") from exc
    if not (student_dir / TOKENIZER_FILE).is_file():
        raise ExportError(
            f"{student_dir} has no {TOKENIZER_FILE}; export needs a fast (Rust) tokenizer."
            " Retrain the student with `anvil train` using a model that ships one"
        )
    student.model.to("cpu").eval()
    return student


@torch.no_grad()
def _torch_logits(student: EncoderClassifier, texts: Sequence[str]) -> FloatArray:
    out = [
        student.model(**student.encode(texts[i : i + BATCH_SIZE])).logits.float().numpy()
        for i in range(0, len(texts), BATCH_SIZE)
    ]
    return np.concatenate(out).astype(np.float32)


def _probe_logits(texts: Sequence[str], run: Callable[[Sequence[str]], FloatArray]) -> FloatArray:
    """Batched logits for every probe, then each of the first SINGLE_PROBES alone."""
    singles = [run([t]) for t in texts[:SINGLE_PROBES]]
    return np.concatenate([run(texts), *singles]).astype(np.float32)


def _export_graph(
    module: torch.nn.Module,
    tokenizer: Any,  # Any: a transformers tokenizer
    path: Path,
    opset: int | None,
    output: str = "logits",
) -> None:
    # Trace with batch 2 and a length above 2 so neither axis is specialised to a constant.
    enc = tokenizer(
        ["anvil export trace", "x"], padding="max_length", max_length=8, return_tensors="pt"
    )
    example = (enc["input_ids"].to(torch.int64), enc["attention_mask"].to(torch.int64))
    batch = torch.export.Dim("batch", min=1, max=1024)
    seq = torch.export.Dim("sequence", min=2, max=8192)
    kwargs: dict[str, Any] = {}  # Any: torch.onnx.export keyword arguments are heterogeneous
    if opset is not None:
        kwargs["opset_version"] = opset
    # The exporter logs plain-text warnings (optional torchvision ops it skips) through the
    # `torch.onnx` logger; they say nothing about this model, so they are muted for the call.
    onnx_log = logging.getLogger("torch.onnx")
    level = onnx_log.level
    onnx_log.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                module.eval(),
                example,
                str(path),
                dynamo=True,
                input_names=["input_ids", "attention_mask"],
                output_names=[output],
                dynamic_shapes={
                    "input_ids": {0: batch, 1: seq},
                    "attention_mask": {0: batch, 1: seq},
                },
                verbose=False,
                **kwargs,
            )
    finally:
        onnx_log.setLevel(level)


def _calib_number(calib: dict[str, object], key: str) -> float | None:
    value = calib.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ExportError(f"calibration {key} is {value!r}, expected a number; recalibrate")
    return float(value)


def _size_mb(*paths: Path) -> float:
    return round(sum(p.stat().st_size for p in paths if p.exists()) / 1e6, 2)


def _kappas(
    labels: list[str], pred: FloatArray, ref: FloatArray, teacher: Sequence[str] | None
) -> tuple[float | None, float | None, float | None]:
    if teacher is None:
        return None, None, None
    n = len(teacher)
    kappa = cohen_kappa([labels[i] for i in pred[:n].argmax(axis=1)], teacher)
    ref_kappa = cohen_kappa([labels[i] for i in ref[:n].argmax(axis=1)], teacher)
    return round(kappa, 6), round(ref_kappa, 6), round(ref_kappa - kappa, 6)


def _compare(got: FloatArray, ref: FloatArray) -> tuple[float, float, float]:
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    agreement = float(np.mean(got.argmax(axis=1) == ref.argmax(axis=1)))
    return float(diff.max()), float(diff.mean()), agreement


def _log(p: Parity) -> None:
    LOG.info("export variant", extra={"parity": asdict(p)})


def _check_out(out: Path, meta_file: str) -> None:
    if out.exists() and (
        not out.is_dir() or (any(out.iterdir()) and not (out / meta_file).exists())
    ):
        raise ExportError(f"{out} exists and is not an Anvil bundle; choose another --out")


def _staging_dir(out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    for stale in out.parent.glob(f".{out.name}.export-*"):  # left by an interrupted export
        shutil.rmtree(stale, ignore_errors=True)
    # A plain mkdir, not tempfile.mkdtemp: mkdtemp makes the directory private (0700), and the
    # bundle is an artifact other users and containers read (`docker run -v bundle:/model`).
    tmp = out.parent / f".{out.name}.export-{uuid.uuid4().hex[:12]}"
    tmp.mkdir()
    return tmp


def _swap_in(tmp: Path, out: Path) -> None:
    # Swap by renames, so a crash never leaves `out` without a bundle in it for long and
    # never loses the old one: it is only deleted once the new one is in place.
    old = out.with_name(f".{out.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if out.exists():
        out.rename(old)
    try:
        tmp.rename(out)
    except OSError:
        if old.exists() and not out.exists():
            old.rename(out)  # put the previous bundle back
        raise
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)


def _fp32_parity(
    got: FloatArray,
    ref: FloatArray,
    labels: list[str],
    teacher_labels: Sequence[str] | None,
    n: int,
    size_mb: float,
    started: float,
) -> Parity:
    max_diff, mean_diff, agreement = _compare(got, ref)
    passed, gate = _fp32_gate(max_diff, agreement)
    kappa, ref_kappa, drop = _kappas(labels, got, ref, teacher_labels)
    parity = Parity(
        variant="fp32", n=n, reference="pytorch",
        max_abs_diff=max_diff, mean_abs_diff=mean_diff, agreement=agreement,
        kappa=kappa, reference_kappa=ref_kappa, kappa_drop=drop, passed=passed, gate=gate,
        size_mb=size_mb, seconds=round(time.perf_counter() - started, 2),
    )  # fmt: skip
    _log(parity)
    return parity


def _int8_parity(
    got: FloatArray,
    fp32_logits: FloatArray,
    labels: list[str],
    teacher_labels: Sequence[str] | None,
    temperature: float,
    threshold: float | None,
    n: int,
    size_mb: float,
    started: float,
) -> Parity:
    """`fp32_logits` and `got` hold every probe batched, then the first SINGLE_PROBES alone:
    dynamic int8 scales activations per batch, so the same text can get different int8 logits
    with different batch mates, and the gate must see it served alone too."""
    max_diff, mean_diff, agreement = _compare(got, fp32_logits)
    kappa, ref_kappa, drop = _kappas(labels, got, fp32_logits, teacher_labels)
    answered = np.ones(len(got), dtype=bool)
    scope = "all probes"
    if threshold is not None:
        cut = threshold - THRESHOLD_TOLERANCE
        # A flip reaches a caller when either graph would answer the input itself: the
        # threshold was calibrated on fp32, but int8's own confidence decides when it serves.
        answered = answered_by_either(fp32_logits, got, temperature, cut)
        scope = (
            f"the probes fp32 or int8 answers at threshold {threshold:.4f}, batched and one at"
            " a time"
        )
    same = got.argmax(axis=1) == fp32_logits.argmax(axis=1)
    # With no answered probe there is nothing a caller could see differ.
    on_answered = float(same[answered].mean()) if answered.any() else 1.0
    passed, gate = _int8_gate(on_answered, drop, scope)
    parity = Parity(
        variant="int8", n=n, reference="onnx-fp32",
        max_abs_diff=max_diff, mean_abs_diff=mean_diff, agreement=agreement,
        kappa=kappa, reference_kappa=ref_kappa, kappa_drop=drop, passed=passed, gate=gate,
        size_mb=size_mb, seconds=round(time.perf_counter() - started, 2),
        answered=int(answered.sum()), agreement_answered=on_answered,
    )  # fmt: skip
    _log(parity)
    return parity


def _quantize(
    fp32_path: Path, q_path: Path, exclude: Callable[[onnx.ModelProto], list[str]]
) -> int:
    """Per-tensor dynamic int8 of the graph at `fp32_path`, keeping the nodes `exclude` names in
    fp32; returns how many those are."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(fp32_path))
    strip_initializer_value_info(model)
    excluded = exclude(model)
    try:
        quantize_dynamic(
            model,
            q_path,
            weight_type=QuantType.QInt8,
            per_channel=False,
            nodes_to_exclude=excluded,
        )
    except Exception as exc:  # the quantizer raises ORT and onnx exception types
        raise ExportError(f"int8 quantization failed: {type(exc).__name__}: {exc}") from exc
    return len(excluded)


def export_student(
    student_dir: Path,
    out: Path,
    probe_texts: Sequence[str],
    *,
    int8: bool = False,
    teacher_labels: Sequence[str] | None = None,
    calibration: dict[str, object] | None = None,
    spec: dict[str, object] | None = None,
    opset: int | None = None,
) -> ExportReport:
    """Export the classifier saved in `student_dir` to the bundle directory `out`.

    fp32 parity is measured on `probe_texts` (PyTorch through the HF tokenizer vs ONNX through
    the runtime tokenizer, so tokenization differences count too). If it fails, ExportError is
    raised and `out` is left untouched. An int8 variant that fails its gate is recorded in the
    meta with `passed: false` and its file is removed; the caller decides what that means.
    """
    texts = list(probe_texts)
    if not texts:
        raise ExportError("export needs probe texts to measure parity; pass at least one input")
    if teacher_labels is not None and len(teacher_labels) != len(texts):
        raise ExportError(
            f"{len(teacher_labels)} teacher labels for {len(texts)} probe texts; pass one per text"
        )
    _check_out(out, BUNDLE_META)
    student = _load_classifier(student_dir)
    calib = calibration or {}
    temperature = _calib_number(calib, "temperature")
    threshold = _calib_number(calib, "threshold")
    if temperature is not None and temperature <= 0:
        raise ExportError(f"calibration temperature must be > 0, got {temperature}; recalibrate")

    tmp = _staging_dir(out)
    try:
        meta: dict[str, object] = {
            "format": BUNDLE_FORMAT,
            "labels": student.labels,
            "max_length": student.max_length,
            "pad_token_id": int(student.tokenizer.pad_token_id),
            "padding_side": str(student.tokenizer.padding_side),
            "truncation_side": str(student.tokenizer.truncation_side),
            "temperature": 1.0 if temperature is None else temperature,
            "threshold": threshold,
            "calibration": calibration,
            # train_labels is one label per training example: too big for serving metadata.
            "student": {k: v for k, v in student.meta.items() if k != "train_labels"},
            "run": student_dir.name,  # names the eval report (`<task>/reports/eval-<run>.json`)
            "spec": spec,
        }
        shutil.copy2(student_dir / TOKENIZER_FILE, tmp / TOKENIZER_FILE)

        t0 = time.perf_counter()
        fp32_path = tmp / VARIANT_FILES["fp32"]
        try:
            _export_graph(_LogitsOnly(student.model), student.tokenizer, fp32_path, opset)
        except Exception as exc:  # the exporter raises many unrelated exception types
            raise ExportError(
                f"torch.onnx.export failed for {student_dir}: {type(exc).__name__}: {exc}"
            ) from exc
        onnx_fp32 = OnnxStudent(tmp, fp32_path, meta, "fp32")
        ref = _probe_logits(texts, lambda b: _torch_logits(student, b))
        got = _probe_logits(texts, onnx_fp32.logits)
        fp32 = _fp32_parity(
            got,
            ref,
            student.labels,
            teacher_labels,
            len(texts),
            _size_mb(fp32_path, tmp / f"{fp32_path.name}.data"),
            t0,
        )
        if not fp32.passed:
            raise ExportError(
                f"fp32 ONNX export of {student_dir} failed parity: max |logit diff| "
                f"{fp32.max_abs_diff:.3g}, argmax agreement {fp32.agreement:.4f} (gate:"
                f" {fp32.gate}); nothing was written. Try `--opset` or report the model"
            )
        variants: dict[str, object] = {
            "fp32": {"file": fp32_path.name, "parity": asdict(fp32), "passed": True}
        }

        q8: Parity | None = None
        excluded = 0
        if int8:
            q8, excluded = _export_int8(student, tmp, texts, got, teacher_labels, meta)
            variants["int8"] = {
                "file": VARIANT_FILES["int8"],
                "parity": asdict(q8),
                "passed": q8.passed,
                "excluded_nodes": excluded,
            }
        meta["variants"] = variants
        meta["exported_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        (tmp / BUNDLE_META).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        _swap_in(tmp, out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return ExportReport(bundle=out, fp32=fp32, int8=q8, excluded_nodes=excluded)


def _export_int8(
    student: EncoderClassifier,
    tmp: Path,
    texts: list[str],
    fp32_logits: FloatArray,
    teacher_labels: Sequence[str] | None,
    meta: dict[str, object],
) -> tuple[Parity, int]:
    t0 = time.perf_counter()
    q_path = tmp / VARIANT_FILES["int8"]
    excluded = _quantize(
        tmp / VARIANT_FILES["fp32"],
        q_path,
        lambda model: mlp_down_projection_nodes(model, student.model.config),
    )
    got = _probe_logits(texts, OnnxStudent(tmp, q_path, meta, "int8").logits)
    threshold = meta.get("threshold")
    parity = _int8_parity(
        got,
        fp32_logits,
        student.labels,
        teacher_labels,
        float(str(meta.get("temperature", 1.0))),
        float(threshold) if isinstance(threshold, int | float) else None,
        len(texts),
        _size_mb(q_path, tmp / f"{q_path.name}.data"),
        t0,
    )
    if not parity.passed:
        q_path.unlink()  # an int8 graph that failed its gate is never shipped
    return parity, excluded


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_encoder(
    encoder: FrozenEncoder,
    out: Path,
    probes: Sequence[HeadProbe],
    *,
    int8: bool = False,
    opset: int | None = None,
) -> EncoderExport:
    """Export the pooled output of a frozen encoder to the bundle directory `out`.

    The graph returns one unit vector per text and no logits, so its parity is read through
    each head in `probes`, with the gates `export_student` uses: a vector may move as long as
    no head's answer does. fp32 must pass for every head or ExportError is raised and `out` is
    left untouched. int8 quantizes every layer (no exclusions); the graph is kept only when it
    passes for every head, and the parity is returned either way.
    """
    if not probes or any(not p.texts for p in probes):
        raise ExportError("an encoder export needs at least one head with probe texts")
    for p in probes:
        if len(p.teacher_labels) != len(p.texts):
            raise ExportError(f"head {p.name}: pass one teacher label per probe text")
    if len({p.name for p in probes}) != len(probes):
        raise ExportError("head names must be unique")
    _check_out(out, ENCODER_META)
    tmp = _staging_dir(out)
    try:
        encoder.tokenizer.save_pretrained(tmp / "tokenizer")
        if not (tmp / "tokenizer" / TOKENIZER_FILE).is_file():
            raise ExportError(f"{encoder.name} has no fast tokenizer; export needs one")
        shutil.move(tmp / "tokenizer" / TOKENIZER_FILE, tmp / TOKENIZER_FILE)
        shutil.rmtree(tmp / "tokenizer")
        meta: dict[str, object] = {
            "encoder": encoder.name,
            "revision": encoder.revision,
            "dim": encoder.dim,
            "pooling": "mean over real tokens, L2-normalised, in the graph",
            "pad_token_id": int(encoder.tokenizer.pad_token_id),
            "padding_side": str(encoder.tokenizer.padding_side),
            "truncation_side": str(encoder.tokenizer.truncation_side),
        }
        t0 = time.perf_counter()
        fp32_path = tmp / VARIANT_FILES["fp32"]
        try:
            _export_graph(encoder.module, encoder.tokenizer, fp32_path, opset, "unit_embedding")
        except Exception as exc:  # the exporter raises many unrelated exception types
            raise ExportError(
                f"torch.onnx.export failed for {encoder.name}: {type(exc).__name__}: {exc}"
            ) from exc
        # One self-contained file per variant: the exporter may put weights next to the graph.
        side = tmp / f"{fp32_path.name}.data"
        if side.exists():
            onnx.save(onnx.load(str(fp32_path)), str(fp32_path))
            side.unlink()

        def through(path: Path, p: HeadProbe) -> FloatArray:
            session = OnnxEncoder(tmp, path, meta, p.max_length)
            return _probe_logits(p.texts, lambda b: p.head.logits(session.embed(b, BATCH_SIZE)))

        def in_torch(p: HeadProbe) -> FloatArray:
            cut = encoder.truncated_at(p.max_length)
            return _probe_logits(p.texts, lambda b: p.head.logits(cut.embed(b, BATCH_SIZE)))

        fp32: dict[str, Parity] = {}
        fp32_logits: dict[str, FloatArray] = {}
        for p in probes:
            ref = in_torch(p)
            got = fp32_logits[p.name] = through(fp32_path, p)
            fp32[p.name] = parity = _fp32_parity(
                got,
                ref,
                list(p.head.labels),
                p.teacher_labels,
                len(p.texts),
                _size_mb(fp32_path),
                t0,
            )
            if not parity.passed:
                raise ExportError(
                    f"fp32 ONNX export of {encoder.name} failed parity through head {p.name}:"
                    f" max |logit diff| {parity.max_abs_diff:.3g}, argmax agreement"
                    f" {parity.agreement:.4f} (gate: {parity.gate}); nothing was written"
                )
        sha = {"fp32": _sha256(fp32_path)}
        q8: dict[str, Parity] = {}
        if int8:
            q_path = tmp / VARIANT_FILES["int8"]
            t0 = time.perf_counter()
            _quantize(fp32_path, q_path, lambda model: [])
            sha["int8"] = _sha256(q_path)
            for p in probes:
                q8[p.name] = _int8_parity(
                    through(q_path, p),
                    fp32_logits[p.name],
                    list(p.head.labels),
                    p.teacher_labels,
                    p.temperature,
                    p.threshold,
                    len(p.texts),
                    _size_mb(q_path),
                    t0,
                )
            if not all(x.passed for x in q8.values()):
                q_path.unlink()  # one head it would mislead is enough not to ship it
        meta["sha256"] = sha
        meta["parity"] = {
            "fp32": {k: asdict(v) for k, v in fp32.items()},
            "int8": {k: asdict(v) for k, v in q8.items()},
        }
        meta["exported_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        (tmp / ENCODER_META).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        _swap_in(tmp, out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return EncoderExport(out, fp32, q8, sha)
