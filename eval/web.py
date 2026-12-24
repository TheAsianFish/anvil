"""`make site-assets`: everything the browser demo in `site/` loads, built from committed results.

The page answers with an int8 `all-MiniLM-L6-v2` that is never trained and the linear heads
`make eval-probe` committed (`eval/results/probe-*/head.npz`). This module writes, under
`site/public/model/`:

    encoder.int8.onnx, tokenizer.json   the encoder, gated by `anvil.export.export_encoder`
    <dataset>.bin                       head weights (float32) and the pool embeddings (int8)
    <dataset>.json                      where each array sits in the .bin; labels; pool texts
    <dataset>.fixtures.json             what Python ONNX Runtime answers, for the browser test
    manifest.json                       SHA-256 and size of every file above

plus `site/src/generated/examples.json` (the clickable examples with their recorded answers) and
`eval/results/web-export/`, what the shipped file scores one input at a time, the way the page
sends them. No temperature, threshold or parity number is copied here: the site's build reads
those from `eval/results/`.

An ONNX export is not byte-reproducible, so the encoder is exported once and committed. Without
`--export` the committed file is kept and everything else is rebuilt around it.

The fixtures were fixed before any browser ran them: every held-out input of both datasets, the
`EDGE_TEXTS` below and the examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from tokenizers import Tokenizer

from anvil import log
from anvil.calibrate import THRESHOLD_TOLERANCE, softmax
from anvil.errors import AnvilError, ConfigError
from anvil.evaluate.metrics import accuracy, cohen_kappa
from anvil.export import HeadProbe, export_encoder
from anvil.runtime import ENCODER_META, TOKENIZER_FILE, VARIANT_FILES, OnnxEncoder
from anvil.settings import Settings
from anvil.students.frozen import FrozenEncoder, LinearHead
from eval.classify import RESULTS_DIR, git_provenance
from eval.noise import Pool, load_pool
from eval.probe import ENCODER, REVISION, _meta, test_set

FloatArray = npt.NDArray[np.float32]
Report = dict[str, object]

SITE = Path(__file__).resolve().parent.parent / "site"
MODEL_DIR = SITE / "public" / "model"
EXAMPLES_FILE = SITE / "src" / "generated" / "examples.json"
ENCODER_FILE = "encoder.int8.onnx"
MANIFEST = "manifest.json"
OUT = RESULTS_DIR / "web-export"

DATASETS = ("ag_news", "banking77")
HEADS = {"distilled": "qwen2.5-3b", "gold": "gold"}
"""Head name on the page -> the suffix of its `probe-<dataset>-*` directory."""
SERVED_TARGET = "0.9"
WARMUP = 20

EDGE_TEXTS: Mapping[str, str] = {
    "accents": "Où est ma carte ? Le café à Zürich l'a refusée, déjà deux fois.",
    "combining accents": "Cafe\u0301 ole\u0301: re\u0301sume\u0301 of the merger talks",
    "emoji": "my card 💳 was declined 😡😡 at the shop 🏪",
    "emoji joined by zero-width joiners": "the 👩‍👩‍👧‍👦 family plan 🏳️‍🌈 costs too much",
    "Chinese": "我的银行卡在哪里?",
    "Japanese and Korean": "カードはどこですか 카드가 어디에 있나요",
    "Arabic and Hebrew": "أين بطاقتي؟ איפה הכרטיס שלי?",
    "Cyrillic and Greek": "Где моя карта? Πού είναι η κάρτα μου;",
    "non-breaking and thin spaces": "top\u00a0up\u2009limit\u3000per\u202fday",
    "control and zero-width characters": "ex\u200bchange\u0007 rate\ufeff to\u00adday",
    "newlines and tabs": "\n\tShares fell\r\n  sharply\ton Friday  \n",
    "one character": "?",
    "only an emoji": "🤷",
    "typographic punctuation": "“Don’t” — said the coach… ½ time, №5 ™",  # noqa: RUF001 - on purpose
    "special tokens typed as text": "[CLS] where is [SEP] my [MASK] card [PAD] [UNK]",
    "HTML entities": "AT&amp;T #39;s profit &lt;b&gt;rose&lt;/b&gt; 12%",
    "a word past the tokenizer's 100-character limit": "a" * 101 + " transfer",
    "over the token limit": "The striker scored twice before the referee stopped the match. " * 40,
    "over the token limit, no spaces": "银行卡" * 200,
}


@dataclass(frozen=True)
class Example:
    kind: str
    """`agree`, `escalate`, `mistake` (the student repeats its teacher's) or `off-topic`."""
    title: str
    ref: str
    """A held-out input's id, or the text itself for `off-topic`."""


EXAMPLES: Mapping[str, tuple[Example, ...]] = {
    "ag_news": (
        Example("mistake", "Repeats its teacher's mistake", "ag_news-91329"),
        Example("agree", "Agrees with everyone", ""),
        Example("escalate", "Not sure, so it asks", ""),
        Example("off-topic", "Not news at all", "What should I cook for six people tonight?"),
    ),
    "banking77": (
        Example("mistake", "Repeats its teacher's mistake", "banking77-3086"),
        Example("agree", "Agrees with everyone", ""),
        Example("escalate", "Not sure, so it asks", ""),
        Example("off-topic", "Not banking at all", "Who won the match last night?"),
    ),
}
"""Chosen to show one behaviour each, which the page says. An empty `ref` takes the first
held-out input, shortest first, that shows it; `shows` says what each kind has to show."""


@dataclass(frozen=True)
class Head:
    name: str
    run: str
    head: LinearHead
    temperature: float
    threshold: float

    def confidences(self, x: FloatArray) -> npt.NDArray[np.float64]:
        got: npt.NDArray[np.float64] = softmax(self.head.logits(x), self.temperature).max(axis=1)
        return got

    def answers(self, x: FloatArray) -> npt.NDArray[np.bool_]:
        """Which inputs the cascade lets the student answer, as `anvil serve` decides it."""
        got: npt.NDArray[np.bool_] = self.confidences(x) >= self.threshold - THRESHOLD_TOLERANCE
        return got


def load_heads(dataset: str) -> dict[str, Head]:
    out = {}
    for name, suffix in HEADS.items():
        folder = RESULTS_DIR / f"probe-{dataset}-{suffix}"
        if not (folder / "head.npz").exists():
            raise ConfigError(f"{folder} has no head.npz; run `make eval-probe` first")
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        served = report["calibration"]["full"][SERVED_TARGET]
        if served["threshold"] is None:
            raise ConfigError(f"{folder}: no threshold keeps kappa {SERVED_TARGET}")
        out[name] = Head(
            name,
            folder.name,
            LinearHead.load(folder / "head.npz"),
            float(served["temperature"]),
            float(served["threshold"]),
        )
    return out


# --------------------------------------------------------------------------- the .bin layout


def quantize_rows(x: FloatArray) -> tuple[npt.NDArray[np.int8], FloatArray]:
    """Each row as int8 with its own scale: a quarter of the bytes. Rows are unit vectors, so
    the page still ranks neighbours by a plain dot product."""
    peak = np.abs(x).max(axis=1) / 127.0
    scale: FloatArray = np.where(peak > 0, peak, 1.0).astype(np.float32)
    return np.round(x / scale[:, None]).astype(np.int8), scale


def dequantize_rows(q: npt.NDArray[np.int8], scale: FloatArray) -> FloatArray:
    out: FloatArray = q.astype(np.float32) * scale[:, None]
    return out


def pack(arrays: Mapping[str, npt.NDArray[np.generic]]) -> tuple[bytes, dict[str, Report]]:
    """The arrays back to back, little-endian, each starting on a multiple of 4 bytes (a
    `Float32Array` view needs that), and where to find them."""
    blob = bytearray()
    layout: dict[str, Report] = {}
    for name, array in arrays.items():
        blob.extend(b"\0" * (-len(blob) % 4))
        little = array.astype(array.dtype.newbyteorder("<"))
        layout[name] = {
            "offset": len(blob),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
        blob.extend(little.tobytes())
    return bytes(blob), layout


# ------------------------------------------------------------------------------ measurements


def embed_one_by_one(encoder: OnnxEncoder, texts: Sequence[str]) -> tuple[FloatArray, list[float]]:
    """One vector per text and the milliseconds each took: dynamic int8 scales activations per
    batch, so only a batch of one gives what the page gets."""
    for text in texts[:WARMUP]:
        encoder.embed([text])
    vectors, millis = [], []
    for text in texts:
        started = time.perf_counter()
        vectors.append(encoder.embed([text]))
        millis.append(1000 * (time.perf_counter() - started))
    return np.concatenate(vectors), millis


def score(
    head: Head,
    x: FloatArray,
    fp32: FloatArray,
    gold: Sequence[str],
    teacher: Sequence[str] | None,
) -> Report:
    """The int8 answers against gold, the teacher (where it labelled these inputs) and the
    committed fp32 logits, over all inputs and over the ones the student answers itself."""
    predicted = head.head.predict(x)
    reference = [head.head.labels[i] for i in fp32.argmax(axis=1)]
    answers = head.answers(x)
    rows = np.flatnonzero(answers).tolist()
    was_right = np.array([a == b for a, b in zip(reference, gold, strict=True)])
    is_right = np.array([a == b for a, b in zip(predicted, gold, strict=True)])

    def on(labels: Sequence[str]) -> Report:
        return {
            "kappa": cohen_kappa(list(labels), predicted),
            "accuracy": accuracy(list(labels), predicted),
            "kappa_answered": cohen_kappa([labels[i] for i in rows], [predicted[i] for i in rows])
            if rows
            else None,
        }

    out: Report = {
        "n": len(gold),
        "coverage": float(answers.mean()),
        "vs_gold": on(gold),
        "right_only_in_fp32": int((was_right & ~is_right).sum()),
        "right_only_in_int8": int((is_right & ~was_right).sum()),
        "agrees_with_fp32": accuracy(reference, predicted),
        "agrees_with_fp32_answered": accuracy(
            [reference[i] for i in rows], [predicted[i] for i in rows]
        )
        if rows
        else None,
    }
    if teacher is not None:
        out["vs_teacher"] = on(teacher)
    return out


def nearest(x: FloatArray, pool: FloatArray) -> npt.NDArray[np.int64]:
    got: npt.NDArray[np.int64] = (x @ pool.T).argmax(axis=1)
    return got


# ------------------------------------------------------------------------------- the bundle


def export(settings: Settings, pools: Mapping[str, Pool]) -> None:
    """Export the encoder, refuse it unless int8 passes through all four heads, and put it and
    its tokenizer where the site serves them."""
    probes = []
    for name, pool in pools.items():
        texts = [it.text for it, _ in pool.heldout]
        gold = [pool.data.gold[it.id] for it, _ in pool.heldout]
        for head in load_heads(name).values():
            labels = gold if head.name == "gold" else [lab for _, lab in pool.heldout]
            probes.append(
                HeadProbe(
                    head.run,
                    head.head,
                    pool.spec.student.max_length,
                    texts,
                    labels,
                    head.temperature,
                    head.threshold,
                )
            )
    bundle = settings.home / "eval" / "web" / "export"
    exported = export_encoder(
        FrozenEncoder.load(ENCODER, 256, REVISION), bundle, probes, int8=True
    )
    failed = sorted(name for name, parity in exported.int8.items() if not parity.passed)
    if failed:
        raise ConfigError(f"the int8 encoder failed its gate through {', '.join(failed)}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bundle / VARIANT_FILES["int8"], MODEL_DIR / ENCODER_FILE)
    shutil.copyfile(bundle / TOKENIZER_FILE, MODEL_DIR / TOKENIZER_FILE)
    shutil.copyfile(bundle / ENCODER_META, MODEL_DIR / ENCODER_META)


def open_encoder(max_length: int) -> OnnxEncoder:
    """The committed encoder through the runtime `anvil serve` uses, one thread."""
    path = MODEL_DIR / ENCODER_META
    if not path.exists():
        raise ConfigError(f"{MODEL_DIR} has no encoder; run `python -m eval.web --export`")
    meta = json.loads(path.read_text(encoding="utf-8"))
    return OnnxEncoder(MODEL_DIR, MODEL_DIR / ENCODER_FILE, meta, max_length, threads=1)


def token_ids(texts: Sequence[str], max_length: int) -> list[list[int]]:
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / TOKENIZER_FILE))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length)
    return [list(tokenizer.encode(text).ids) for text in texts]


def embed_unfused(texts: Sequence[str], max_length: int) -> FloatArray:
    """The same file and CPU without ONNX Runtime's extended graph fusions (what the server and
    the fixtures use has them). Mathematically the same graph, so what changes is rounding."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(MODEL_DIR / ENCODER_FILE), options, providers=["CPUExecutionProvider"]
    )
    out = []
    for row in token_ids(texts, max_length):
        ids = np.array([row], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        out.append(np.asarray(session.run(None, feed)[0], dtype=np.float32))
    return np.concatenate(out)


def compare_answers(a: Sequence[Answered], b: Sequence[Answered]) -> Report:
    """How often two runs of the same inputs give another label, over both heads: the counts the
    browser test takes against the fixtures, so the two can be set side by side."""
    labels = decisions = answered = 0
    gap = 0.0
    for left, right in zip(a, b, strict=True):
        for name in HEADS:
            one, two = left.row[name], right.row[name]
            assert isinstance(one, dict)
            assert isinstance(two, dict)
            if one["label"] != two["label"]:
                labels += 1
                answered += bool(one["answers"] or two["answers"])
            decisions += one["answers"] != two["answers"]
            gap = max(gap, abs(one["confidence"] - two["confidence"]))
    return {
        "answers": len(HEADS) * len(a),
        "label_mismatches": labels,
        "label_mismatches_answered": answered,
        "decision_mismatches": decisions,
        "max_confidence_gap": gap,
    }


@dataclass(frozen=True)
class Answered:
    """What Python answers for one text: the fixture row the browser must reproduce."""

    id: str
    kind: str
    text: str
    row: Report


def fixture_rows(
    kind: str,
    ids: Sequence[str],
    texts: Sequence[str],
    x: FloatArray,
    heads: Mapping[str, Head],
    pool_x: FloatArray,
) -> list[Answered]:
    near = nearest(x, pool_x)
    answers = {name: head.answers(x) for name, head in heads.items()}
    confidences = {name: head.confidences(x) for name, head in heads.items()}
    codes = {name: head.head.logits(x).argmax(axis=1) for name, head in heads.items()}
    return [
        Answered(
            ids[i],
            kind,
            texts[i],
            {
                "neighbour": int(near[i]),
                **{
                    name: {
                        "label": int(codes[name][i]),
                        "confidence": round(float(confidences[name][i]), 6),
                        "answers": bool(answers[name][i]),
                    }
                    for name in heads
                },
            },
        )
        for i in range(len(texts))
    ]


def shows(kind: str, row: Report, teacher: int | None, gold: int | None) -> bool:
    """Whether a fixture shows what an example of `kind` promises."""
    student, reference = row["distilled"], row["gold"]
    assert isinstance(student, dict)
    assert isinstance(reference, dict)
    if kind == "off-topic":
        return not student["answers"]
    if kind == "escalate":  # and rightly so: the teacher has the answer the student misses
        return not student["answers"] and student["label"] != teacher == gold
    if kind == "agree":
        return bool(student["answers"]) and (
            student["label"] == reference["label"] == teacher == gold
        )
    return bool(student["answers"]) and (
        student["label"] == teacher != gold and reference["label"] == gold
    )


def pick_examples(
    dataset: str,
    heldout: Sequence[Answered],
    truth: Mapping[str, tuple[int, int]],
    off_topic: Mapping[str, Answered],
) -> list[Report]:
    """The dataset's examples with what Python answers for each; `truth` maps a held-out id to
    its (teacher, gold) label."""
    out: list[Report] = []
    by_id = {a.id: a for a in heldout}
    for example in EXAMPLES[dataset]:
        if example.kind == "off-topic":
            found, labels = off_topic[example.ref], None
        elif example.ref:
            if example.ref not in by_id:
                raise ConfigError(f"example {example.ref} is not a held-out input of {dataset}")
            found = by_id[example.ref]
            labels = truth[found.id]
        else:
            fits = (
                a
                for a in sorted(heldout, key=lambda a: (len(a.text), a.id))
                if shows(example.kind, a.row, *truth[a.id])
            )
            first = next(fits, None)
            if first is None:
                raise ConfigError(f"no held-out input of {dataset} shows {example.kind!r}")
            found, labels = first, truth[first.id]
        if not shows(example.kind, found.row, *(labels or (None, None))):
            raise ConfigError(f"example {found.id} of {dataset} does not show {example.kind!r}")
        out.append(
            {
                "kind": example.kind,
                "title": example.title,
                "id": found.id,
                "text": found.text,
                "teacher": labels[0] if labels else None,
                "goldLabel": labels[1] if labels else None,
                "recorded": found.row,
            }
        )
    return out


def build_dataset(name: str, pool: Pool) -> tuple[Report, list[Report]]:
    """Write the dataset's files; returns what the shipped encoder scores and the examples."""
    heads = load_heads(name)
    labels = list(pool.spec.label_names)
    code = {lab: i for i, lab in enumerate(labels)}
    for head in heads.values():
        if list(head.head.labels) != labels:
            raise ConfigError(f"{head.run}/head.npz lists its labels in another order")
    length = pool.spec.student.max_length
    encoder = open_encoder(length)

    pool_texts = [it.text for it, _ in pool.pool]
    x_pool, _ = embed_one_by_one(encoder, pool_texts)
    codes, scale = quantize_rows(x_pool)
    stored = dequantize_rows(codes, scale)
    arrays: dict[str, npt.NDArray[np.generic]] = {}
    for head in heads.values():
        arrays[f"{head.name}.weight"] = head.head.weight.astype(np.float32)
        arrays[f"{head.name}.bias"] = head.head.bias.astype(np.float32)
    arrays["pool.scale"] = scale
    arrays["pool.codes"] = codes
    blob, layout = pack(arrays)
    (MODEL_DIR / f"{name}.bin").write_bytes(blob)
    write_json(
        MODEL_DIR / f"{name}.json",
        {
            "dataset": name,
            "labels": labels,
            "maxLength": length,
            "layout": layout,
            "heads": {head.name: head.run for head in heads.values()},
            "teacher": pool.teacher_model,
            "pool": {
                "texts": pool_texts,
                "teacher": [code[lab] for _, lab in pool.pool],
                "gold": [code[lab] for lab in pool.pool_gold],
            },
        },
    )

    ids = [it.id for it, _ in pool.heldout]
    texts = [it.text for it, _ in pool.heldout]
    teacher = [lab for _, lab in pool.heldout]
    gold = [pool.data.gold[i] for i in ids]
    x, millis = embed_one_by_one(encoder, texts)
    heldout = fixture_rows("heldout", ids, texts, x, heads, stored)
    edge_texts = list(EDGE_TEXTS.values())
    edges = fixture_rows(
        "edge",
        list(EDGE_TEXTS),
        edge_texts,
        embed_one_by_one(encoder, edge_texts)[0],
        heads,
        stored,
    )
    other = [e.ref for e in EXAMPLES[name] if e.kind == "off-topic"]
    off_topic = fixture_rows(
        "example", other, other, embed_one_by_one(encoder, other)[0], heads, stored
    )
    recorded_rows = [*heldout, *edges, *off_topic]
    all_texts = [a.text for a in recorded_rows]
    unfused = fixture_rows(
        "again",
        [a.id for a in recorded_rows],
        all_texts,
        embed_unfused(all_texts, length),
        heads,
        stored,
    )
    write_json(
        MODEL_DIR / f"{name}.fixtures.json",
        [
            {"id": a.id, "kind": a.kind, "text": a.text, "tokens": ids_, **a.row}
            for a, ids_ in zip(recorded_rows, token_ids(all_texts, length), strict=True)
        ],
    )
    truth = {i: (code[t], code[g]) for i, t, g in zip(ids, teacher, gold, strict=True)}
    examples = pick_examples(name, heldout, truth, {a.text: a for a in off_topic})
    for example in examples:
        recorded = example["recorded"]
        assert isinstance(recorded, dict)
        j = int(recorded["neighbour"])
        example["neighbour"] = {
            "text": pool_texts[j],
            "teacher": code[pool.pool[j][1]],
            "gold": code[pool.pool_gold[j]],
        }

    test = test_set(name, pool)
    x_test, _ = embed_one_by_one(encoder, test.texts)
    near = nearest(x, x_pool)
    near_stored = nearest(x, stored)
    own = [pool.pool[j][1] == t for j, t in zip(near_stored.tolist(), teacher, strict=True)]
    report: Report = {
        "max_length": length,
        "heads": {},
        "neighbour": {
            "n": len(texts),
            "pool": len(pool_texts),
            "teacher_label_is_the_inputs_own": float(np.mean(own)),
            "same_as_float32_embeddings": float(np.mean(near == near_stored)),
        },
        "native": {
            "engine": "onnxruntime (CPython), int8, one input at a time, tokenizer and graph",
            "threads": 1,
            "n": len(millis),
            "p50_ms": float(np.percentile(millis, 50)),
            "p95_ms": float(np.percentile(millis, 95)),
        },
        "python_without_graph_fusions": compare_answers(recorded_rows, unfused),
        "fixtures": {"heldout": len(heldout), "edge": len(edges), "example": len(off_topic)},
    }
    scores = report["heads"]
    assert isinstance(scores, dict)
    for head in heads.values():
        with np.load(RESULTS_DIR / head.run / "logits.npz") as saved:
            if [str(i) for i in saved["input_ids"]] != ids:
                raise ConfigError(f"{head.run}/logits.npz scored other held-out inputs")
            if [str(i) for i in saved["test.ids"]] != test.ids:
                raise ConfigError(f"{head.run}/logits.npz scored other test inputs")
            scores[head.name] = {
                "run": head.run,
                "heldout": score(head, x, saved["logits"], gold, teacher),
                "test": score(head, x_test, saved["test.logits"], test.gold, None),
            }
    return report, examples


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    path.write_text(text + "\n", encoding="utf-8")


def write_manifest() -> Report:
    """SHA-256 and size of every file the page downloads."""
    files: Report = {}
    for path in sorted(MODEL_DIR.iterdir()):
        if path.name == MANIFEST:
            continue
        data = path.read_bytes()
        files[path.name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    manifest: Report = {"encoder": ENCODER, "revision": REVISION, "files": files}
    (MODEL_DIR / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.web", description=__doc__)
    parser.add_argument(
        "--export",
        action="store_true",
        help="export the encoder again (its bytes change every time) instead of keeping it",
    )
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    log.configure(settings.log_level)
    started = time.perf_counter()
    provenance = git_provenance()
    try:
        pools = {name: load_pool(name, settings) for name in DATASETS}
        if args.export:
            export(settings, pools)
        datasets: Report = {}
        examples: Report = {}
        for name, pool in pools.items():
            datasets[name], found = build_dataset(name, pool)
            examples[name] = {"labels": list(pool.spec.label_names), "examples": found}
        write_json(EXAMPLES_FILE, examples)
        report: Report = {"bundle": write_manifest(), "datasets": datasets}
        shown = " ".join(argv if argv is not None else sys.argv[1:])
        meta = _meta(
            f"python -m eval.web {shown}".rstrip(),
            provenance,
            "qwen2.5:3b",
            time.perf_counter() - started,
        )
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
        (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    except AnvilError as exc:
        print(f"error: {exc}", file=sys.stderr)  # noqa: T201 - the CLI's error line
        return exc.exit_code
    print(f"wrote {MODEL_DIR} and {OUT}")  # noqa: T201 - the final summary
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
