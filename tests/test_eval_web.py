"""The browser demo's committed files against the results they were built from."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from anvil.calibrate import THRESHOLD_TOLERANCE
from anvil.errors import ConfigError
from anvil.students.frozen import LinearHead
from eval import web
from eval.classify import RESULTS_DIR
from eval.render import render_web

Fixture = dict[str, object]


def _json(path: Path) -> dict[str, object]:
    loaded: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _head(weight: list[list[float]], temperature: float, threshold: float) -> web.Head:
    w = np.array(weight, dtype=np.float32)
    labels = tuple(f"c{i}" for i in range(len(w)))
    return web.Head(
        "distilled", "run", LinearHead(labels, w, np.zeros(len(w), np.float32)), temperature,
        threshold,
    )  # fmt: skip


# ----------------------------------------------------------------------------- unit


def test_quantized_rows_keep_the_dot_product() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 384)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    back = web.dequantize_rows(*web.quantize_rows(x))
    assert np.abs(x @ x.T - x @ back.T).max() < 2e-3
    zero = web.dequantize_rows(*web.quantize_rows(np.zeros((1, 4), np.float32)))
    assert not zero.any()


def test_pack_aligns_every_array_and_reads_back() -> None:
    arrays: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.generic]]] = {
        "codes": np.arange(-3, 4, dtype=np.int8),
        "weight": np.arange(6, dtype=np.float32).reshape(2, 3),
    }
    blob, layout = web.pack(arrays)
    for name, array in arrays.items():
        offset = int(str(layout[name]["offset"]))
        assert offset % 4 == 0
        got = np.frombuffer(blob, array.dtype, count=array.size, offset=offset)
        assert np.array_equal(got.reshape(array.shape), array)


def test_answers_at_the_threshold_as_the_server_does() -> None:
    x = np.array([[2.0, 0.0], [0.5, 0.0]], np.float32)
    head = _head([[1, 0], [0, 1]], 1.0, 0.0)
    exact = float(head.confidences(x)[0])
    at = _head([[1, 0], [0, 1]], 1.0, exact + THRESHOLD_TOLERANCE / 2)
    assert at.answers(x).tolist() == [True, False]
    above = _head([[1, 0], [0, 1]], 1.0, exact + 3 * THRESHOLD_TOLERANCE)
    assert above.answers(x).tolist() == [False, False]


def test_score_separates_answered_inputs() -> None:
    head = _head([[4, 0], [0, 4]], 1.0, 0.9)
    x = np.array([[1, 0], [0, 1], [0.1, 0], [0, 0.1]], np.float32)
    fp32 = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], np.float32)
    got = web.score(head, x, fp32, ["c0", "c1", "c1", "c1"], None)
    assert got["coverage"] == 0.5
    assert got["agrees_with_fp32"] == 0.75
    assert (got["right_only_in_fp32"], got["right_only_in_int8"]) == (1, 0)
    assert got["agrees_with_fp32_answered"] == 1.0
    assert "vs_teacher" not in got


@pytest.mark.parametrize(
    ("kind", "answers", "label", "gold_head", "teacher", "gold", "expected"),
    [
        ("mistake", True, 1, 0, 1, 0, True),
        ("mistake", False, 1, 0, 1, 0, False),
        ("mistake", True, 1, 1, 1, 0, False),
        ("agree", True, 1, 1, 1, 1, True),
        ("agree", True, 1, 1, 1, 0, False),
        ("escalate", False, 0, 1, 1, 1, True),
        ("escalate", False, 1, 1, 1, 1, False),
        ("off-topic", False, 0, 1, None, None, True),
        ("off-topic", True, 0, 1, None, None, False),
    ],
)
def test_an_example_shows_what_it_promises(
    kind: str, answers: bool, label: int, gold_head: int, teacher: int | None,
    gold: int | None, expected: bool,
) -> None:  # fmt: skip
    row: web.Report = {"distilled": {"label": label, "answers": answers},
                       "gold": {"label": gold_head, "answers": True}}  # fmt: skip
    assert web.shows(kind, row, teacher, gold) is expected


def test_compare_answers_counts_the_flips_that_reach_a_caller() -> None:
    def row(label: int, confidence: float, answers: bool) -> web.Answered:
        head = {"label": label, "confidence": confidence, "answers": answers}
        return web.Answered("i", "heldout", "t", {"distilled": head, "gold": head})

    a = [row(0, 0.9, True), row(0, 0.4, False), row(0, 0.8, True)]
    b = [row(0, 0.9, True), row(1, 0.45, False), row(1, 0.6, False)]
    got = web.compare_answers(a, b)
    assert got["answers"] == 6
    assert got["label_mismatches"] == 4
    assert got["label_mismatches_answered"] == 2
    assert got["decision_mismatches"] == 2
    assert got["max_confidence_gap"] == pytest.approx(0.2)


def test_an_encoder_is_needed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(web, "MODEL_DIR", tmp_path)
    with pytest.raises(ConfigError, match=r"eval\.web --export"):
        web.open_encoder(16)


# ---------------------------------------------------------------------- committed files


def test_manifest_matches_the_committed_files() -> None:
    manifest = _json(web.MODEL_DIR / web.MANIFEST)
    files = manifest["files"]
    assert isinstance(files, dict)
    on_disk = {p.name for p in web.MODEL_DIR.iterdir()} - {web.MANIFEST}
    assert set(files) == on_disk
    for name, entry in files.items():
        data = (web.MODEL_DIR / name).read_bytes()
        assert entry == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}, name
    assert _json(web.OUT / "report.json")["bundle"] == manifest


@pytest.mark.parametrize("dataset", web.DATASETS)
def test_the_page_carries_the_committed_heads(dataset: str) -> None:
    file = _json(web.MODEL_DIR / f"{dataset}.json")
    layout = file["layout"]
    assert isinstance(layout, dict)
    blob = (web.MODEL_DIR / f"{dataset}.bin").read_bytes()
    for name, head in web.load_heads(dataset).items():
        assert file["labels"] == list(head.head.labels)
        for part, want in (("weight", head.head.weight), ("bias", head.head.bias)):
            at = layout[f"{name}.{part}"]
            got = np.frombuffer(blob, np.float32, count=want.size, offset=at["offset"])
            assert np.array_equal(got.reshape(want.shape), want)


@pytest.mark.parametrize("dataset", web.DATASETS)
def test_fixtures_cover_every_heldout_input_and_edge_case(dataset: str) -> None:
    fixtures: list[Fixture] = json.loads(
        (web.MODEL_DIR / f"{dataset}.fixtures.json").read_text(encoding="utf-8")
    )
    by_kind = {
        kind: [f for f in fixtures if f["kind"] == kind] for kind in ("heldout", "edge", "example")
    }
    with np.load(RESULTS_DIR / f"probe-{dataset}-gold" / "logits.npz") as saved:
        assert [f["id"] for f in by_kind["heldout"]] == [str(i) for i in saved["input_ids"]]
    assert {str(f["id"]): f["text"] for f in by_kind["edge"]} == dict(web.EDGE_TEXTS)
    assert by_kind["example"]


@pytest.mark.parametrize("dataset", web.DATASETS)
def test_python_still_gives_the_recorded_answers(dataset: str) -> None:
    """On the edge cases and the first held-out inputs, wherever the recorded confidence is not
    a near tie: int8 kernels differ between CPUs with and without VNNI."""
    fixtures: list[Fixture] = json.loads(
        (web.MODEL_DIR / f"{dataset}.fixtures.json").read_text(encoding="utf-8")
    )
    chosen = [f for f in fixtures if f["kind"] != "heldout"] + fixtures[:40]
    length = _json(web.MODEL_DIR / f"{dataset}.json")["maxLength"]
    assert isinstance(length, int)
    encoder = web.open_encoder(length)
    x = np.concatenate([encoder.embed([str(f["text"])]) for f in chosen])
    checked = 0
    for name, head in web.load_heads(dataset).items():
        codes = head.head.logits(x).argmax(axis=1).tolist()
        for f, code in zip(chosen, codes, strict=True):
            recorded = f[name]
            assert isinstance(recorded, dict)
            if recorded["answers"]:
                assert code == recorded["label"], f["id"]
                checked += 1
    assert checked >= 20


def test_examples_record_what_the_fixtures_say() -> None:
    examples = _json(web.EXAMPLES_FILE)
    for dataset in web.DATASETS:
        fixtures: list[Fixture] = json.loads(
            (web.MODEL_DIR / f"{dataset}.fixtures.json").read_text(encoding="utf-8")
        )
        rows = {f["id"]: f for f in fixtures}
        entry = examples[dataset]
        assert isinstance(entry, dict)
        assert [e["kind"] for e in entry["examples"]] == [e.kind for e in web.EXAMPLES[dataset]]
        for e in entry["examples"]:
            row = rows[e["id"]]
            assert e["text"] == row["text"]
            assert e["recorded"] == {k: row[k] for k in ("neighbour", "distilled", "gold")}
            assert web.shows(e["kind"], row, e["teacher"], e["goldLabel"])


def test_the_page_names_only_results_that_exist() -> None:
    html = (web.SITE / "index.html").read_text(encoding="utf-8")
    sources = re.findall(r'data-figure="([^"]+)"', html)
    assert len(sources) > 30
    for source in sources:
        file, _, path = source.partition("#")
        value: object = _json(RESULTS_DIR / file)
        for key in re.split(r"(?<!\\)\.", path):
            assert isinstance(value, dict), source
            value = value[key.replace("\\.", ".")]
        assert isinstance(value, int | float), source


def test_the_deploy_runs_when_the_pages_data_changes() -> None:
    """Every run the page reads is under a path filter of the workflow that publishes it."""
    workflow = (web.SITE.parent / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    html = (web.SITE / "index.html").read_text(encoding="utf-8")
    runs = {s.split("/")[0] for s in re.findall(r'data-figure="([^"]+)"', html)}
    filters = re.findall(r'- "eval/results/([^/"]+)/\*\*"', workflow)
    assert filters
    for run in runs:
        assert any(fnmatch.fnmatch(run, f) for f in filters), run


def test_render_web_reports_flips_and_latency() -> None:
    export = _json(web.OUT / "report.json")
    row = {
        "fixtures": 497, "tokenMismatches": [], "labelMismatches": [{}, {}],
        "labelMismatchesAnswered": 0, "decisionMismatches": [{}], "neighbourMismatches": 3,
        "maxConfidenceGap": 0.1, "timed": 477, "p50": 21.44, "p95": 35.2,
    }  # fmt: skip
    bench = {"browser": "Chromium 1", "site_bytes": 42_000_000, "start_ms": 900.0,
             "datasets": {"ag_news": row, "banking77": row}}  # fmt: skip
    text = render_web((export, {}), (bench, {"cpu_model": "CPU X"}))
    assert "992 of 994" in text
    assert "21.4 / 35.2 ms" in text
    assert "CPU X" in text
    assert "make bench-web" in render_web((export, {}), None)
    assert "make site-assets" in render_web(None, None)
