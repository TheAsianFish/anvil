"""The frozen encoder, its linear heads and the head-less ONNX export, on a tiny random model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from anvil.errors import ExportError, StudentError
from anvil.export import HeadProbe, export_encoder
from anvil.runtime import BUNDLE_META, ENCODER_META, VARIANT_FILES, OnnxEncoder
from anvil.students.encoder import build_tiny_model, build_tiny_tokenizer
from anvil.students.frozen import FrozenEncoder, LinearHead

TEXTS = [
    f"{verb} my {thing} {when}"
    for verb in ("cancel", "refund", "track")
    for thing in ("order", "card", "transfer")
    for when in ("today", "now please", "before the end of the week")
]
LABELS = ("cancel", "refund", "track")


@pytest.fixture(scope="module")
def encoder() -> FrozenEncoder:
    import torch

    torch.manual_seed(0)
    tokenizer = build_tiny_tokenizer(TEXTS)
    model = build_tiny_model(tokenizer, LABELS, 16).model
    return FrozenEncoder(model, tokenizer, 16, "tiny")


def _head(encoder: FrozenEncoder, seed: int = 0) -> LinearHead:
    """Least squares on the verb: a head that uses the embedding without needing sklearn."""
    x = encoder.embed(TEXTS)
    y = np.eye(3)[[LABELS.index(t.split()[0]) for t in TEXTS]]
    design = np.hstack([x, np.ones((len(x), 1))])
    w, *_ = np.linalg.lstsq(design, y, rcond=1e-3)
    return LinearHead(LABELS, w[:-1].T.astype(np.float32), w[-1].astype(np.float32))


def _probe(encoder: FrozenEncoder, name: str = "verb", **kw: float) -> HeadProbe:
    return HeadProbe(name, _head(encoder), 16, TEXTS, [t.split()[0] for t in TEXTS], **kw)


def test_embeddings_are_the_unit_mean_of_real_tokens(encoder: FrozenEncoder) -> None:
    import torch

    batched = encoder.embed(TEXTS)
    assert batched.shape == (len(TEXTS), encoder.dim)
    np.testing.assert_allclose(np.linalg.norm(batched, axis=1), 1.0, atol=1e-5)
    # The shortest text is padded in the batch; by hand and alone it has no padding at all.
    enc = encoder.tokenizer([TEXTS[0]], return_tensors="pt")
    with torch.no_grad():
        hidden = encoder.model(enc["input_ids"], enc["attention_mask"]).last_hidden_state[0]
    mean = hidden.mean(dim=0).numpy()
    np.testing.assert_allclose(batched[0], mean / np.linalg.norm(mean), atol=1e-5)


def test_truncation_length_is_the_callers(encoder: FrozenEncoder) -> None:
    short = encoder.truncated_at(4)  # [CLS] w w [SEP]
    a, b = short.embed(["cancel my order today", "cancel my card now please"])
    np.testing.assert_allclose(a, b, atol=1e-5)
    c, d = encoder.embed(["cancel my order today", "cancel my card now please"])
    assert np.abs(c - d).max() > 1e-3


def test_poolings_read_the_same_forward_pass(encoder: FrozenEncoder) -> None:
    import torch

    got = encoder.embed_poolings(TEXTS, batch_size=5)
    assert set(got) == {"mean", "cls"}  # the tiny ModernBERT has no pooler layer
    np.testing.assert_allclose(got["mean"], encoder.embed(TEXTS), atol=1e-5)
    enc = encoder.tokenizer([TEXTS[-1]], return_tensors="pt")
    with torch.no_grad():
        first = encoder.model(enc["input_ids"], enc["attention_mask"]).last_hidden_state[0, 0]
    first = first.numpy()
    np.testing.assert_allclose(got["cls"][-1], first / np.linalg.norm(first), atol=1e-5)


def test_embed_nothing(encoder: FrozenEncoder) -> None:
    assert encoder.embed([]).shape == (0, encoder.dim)


def test_head_round_trip_and_shape_check(encoder: FrozenEncoder, tmp_path: Path) -> None:
    head = _head(encoder)
    head.save(tmp_path / "head.npz")
    again = LinearHead.load(tmp_path / "head.npz")
    x = encoder.embed(TEXTS)
    np.testing.assert_array_equal(head.logits(x), again.logits(x))
    assert again.predict(x) == [LABELS[i] for i in head.logits(x).argmax(axis=1)]
    with pytest.raises(StudentError, match="needs weight"):
        LinearHead(LABELS, head.weight[:2], head.bias)
    with pytest.raises(StudentError, match="not a saved linear head"):
        LinearHead.load(tmp_path / "missing.npz")


def test_missing_encoder_is_a_student_error(tmp_path: Path) -> None:
    with pytest.raises(StudentError, match="could not load encoder"):
        FrozenEncoder.load(str(tmp_path / "nowhere"), 16)


def test_export_pools_in_the_graph_and_serves_every_head(
    encoder: FrozenEncoder, tmp_path: Path
) -> None:
    out = tmp_path / "bundle"
    probes = [_probe(encoder), _probe(encoder, "again", threshold=0.2)]
    exported = export_encoder(encoder, out, probes, int8=True)
    assert set(exported.fp32) == set(exported.int8) == {"verb", "again"}
    assert all(p.passed and p.max_abs_diff <= 1e-4 for p in exported.fp32.values())
    # One graph for both heads, vectors out, no classifier meta `anvil serve` would open.
    onnx_encoder = OnnxEncoder.load(out, max_length=16)
    np.testing.assert_allclose(onnx_encoder.embed(TEXTS), encoder.embed(TEXTS), atol=1e-4)
    assert onnx_encoder.embed([]).shape == (0, encoder.dim)
    assert not (out / BUNDLE_META).exists()
    meta = json.loads((out / ENCODER_META).read_text())
    assert meta["sha256"] == exported.sha256
    assert meta["parity"]["int8"]["again"]["answered"] is not None
    assert (out / VARIANT_FILES["int8"]).exists() == all(p.passed for p in exported.int8.values())
    # Truncation is applied by the runtime, so one file serves heads of different lengths.
    np.testing.assert_allclose(
        OnnxEncoder.load(out, max_length=4).embed(TEXTS),
        encoder.truncated_at(4).embed(TEXTS),
        atol=1e-4,
    )


def test_int8_is_dropped_when_one_head_fails(
    encoder: FrozenEncoder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import anvil.export as export

    real = export._int8_gate
    seen: list[int] = []

    def fail_second(*args: object, **kw: object) -> tuple[bool, str]:
        seen.append(1)
        passed, rule = real(*args, **kw)  # type: ignore[arg-type]
        return (passed or len(seen) == 1) and len(seen) == 1, rule

    monkeypatch.setattr(export, "_int8_gate", fail_second)
    out = tmp_path / "bundle"
    exported = export_encoder(
        encoder, out, [_probe(encoder), _probe(encoder, "second")], int8=True
    )
    assert exported.int8["verb"].passed
    assert not exported.int8["second"].passed
    assert not (out / VARIANT_FILES["int8"]).exists()
    with pytest.raises(ExportError, match="no int8 encoder"):
        OnnxEncoder.load(out, 16, "int8")


def test_fp32_failure_writes_nothing(
    encoder: FrozenEncoder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("anvil.export.FP32_MAX_ABS_DIFF", -1.0)
    with pytest.raises(ExportError, match="failed parity through head verb"):
        export_encoder(encoder, tmp_path / "bundle", [_probe(encoder)])
    assert list(tmp_path.iterdir()) == []


def test_export_rejects_bad_probes(encoder: FrozenEncoder, tmp_path: Path) -> None:
    good = _probe(encoder)
    with pytest.raises(ExportError, match="at least one head"):
        export_encoder(encoder, tmp_path / "b", [])
    bad = HeadProbe("verb", good.head, 16, TEXTS, ["cancel"])
    with pytest.raises(ExportError, match="one teacher label per"):
        export_encoder(encoder, tmp_path / "b", [bad])
    with pytest.raises(ExportError, match="unique"):
        export_encoder(encoder, tmp_path / "b", [good, good])
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "notes.txt").write_text("keep")
    with pytest.raises(ExportError, match="not an Anvil bundle"):
        export_encoder(encoder, tmp_path / "mine", [good])
    assert (tmp_path / "mine" / "notes.txt").read_text() == "keep"


def test_encoder_bundle_without_its_meta(tmp_path: Path) -> None:
    with pytest.raises(ExportError, match="export the encoder again"):
        OnnxEncoder.load(tmp_path, 16)
