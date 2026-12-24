"""`make eval-probe` and `make eval-threads` on a tiny random encoder and synthetic rows."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from anvil.errors import ConfigError
from anvil.evaluate.metrics import cohen_kappa
from anvil.students.encoder import build_tiny_model, build_tiny_tokenizer
from anvil.students.frozen import FrozenEncoder, LinearHead
from anvil.teacher.base import Item
from eval import calibration, probe, threads
from eval.classify import CONFIG_DIR, RESULTS_DIR, load_config
from eval.data import Sample
from eval.noise import Pool
from eval.render import _outside_lines, load_runs, render_pooling, render_probe, render_threads

LABELS = ["world", "sports", "business", "sci_tech"]
WORDS = {
    "world": ["war", "border", "president", "treaty", "embassy", "minister"],
    "sports": ["goal", "match", "coach", "season", "trophy", "striker"],
    "business": ["profit", "shares", "market", "bank", "merger", "revenue"],
    "sci_tech": ["software", "chip", "satellite", "browser", "robot", "laser"],
}


def _rows(n: int, seed: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    y = [LABELS[i % 4] for i in range(n)]
    texts = [" ".join(rng.choice(WORDS[lab], 5)) + f" item {i}" for i, lab in enumerate(y)]
    return texts, y


def _blobs(n: int, k: int, seed: int = 0) -> tuple[probe.FloatArray, list[str]]:
    rng = np.random.default_rng(seed)
    codes = np.arange(n) % k
    x = 2.0 * np.eye(8)[codes] + rng.normal(0, 0.6, (n, 8))
    return x.astype(np.float32), [f"c{i}" for i in codes]


# ------------------------------------------------------------------------------------- head


def test_fit_head_is_the_cross_validated_logistic_regression() -> None:
    from sklearn.linear_model import LogisticRegression

    x, y = _blobs(200, 4)
    labels = ["c3", "c1", "c0", "c2"]  # the task's order, not scikit-learn's
    fit = probe.fit_head(x, y, labels, grid=(10.0, 0.01, 1.0))
    assert [row["c"] for row in fit.cv] == [0.01, 1.0, 10.0]
    assert fit.c == max(fit.cv, key=lambda r: r["agreement"])["c"]
    clf = LogisticRegression(C=fit.c, max_iter=probe.MAX_ITER).fit(x, y)
    assert fit.head.predict(x) == [str(p) for p in clf.predict(x)]
    assert fit.head.labels == tuple(labels)


def test_fit_head_breaks_ties_towards_more_regularisation() -> None:
    x = np.vstack([np.eye(2, dtype=np.float32)] * 20)
    fit = probe.fit_head(x, ["a", "b"] * 20, ["a", "b"], grid=(100.0, 1.0, 10.0))
    assert {row["agreement"] for row in fit.cv} == {1.0}
    assert fit.c == 1.0


def test_two_class_head_keeps_the_argmax() -> None:
    x, y = _blobs(60, 2)
    fit = probe.fit_head(x, y, ["c1", "c0"])
    assert cohen_kappa(fit.head.predict(x), y) > 0.9


def test_fit_head_refuses_a_class_without_labels() -> None:
    x, y = _blobs(60, 3)
    with pytest.raises(ConfigError, match="no training label for c9"):
        probe.fit_head(x, y, ["c0", "c1", "c2", "c9"])
    with pytest.raises(ConfigError, match="cannot fit a head"):
        probe.fit_head(x[:3], y[:3], ["c0", "c1", "c2"])


def test_balanced_draw() -> None:
    y = ["a"] * 30 + ["b"] * 12 + ["c"] * 11
    idx = probe.balanced_draw(y, 10, seed=1)
    assert Counter(y[i] for i in idx) == {"a": 10, "b": 10, "c": 10}
    assert idx != probe.balanced_draw(y, 10, seed=2)
    with pytest.raises(ConfigError, match="c has fewer than 12"):
        probe.balanced_draw(y, 12, seed=1)


def test_mteb_draws_follow_the_published_sampling_code() -> None:
    y = [f"c{i % 5}" for i in range(100)]
    np.random.seed(42)  # the task's constructor
    idxs = np.arange(len(y))
    expected = []
    for _ in range(3):
        np.random.shuffle(idxs)
        counter: dict[str, int] = defaultdict(int)
        fit = []
        for i in idxs:
            if counter[y[i]] < 8:
                fit.append(int(i))
                counter[y[i]] += 1
        expected.append(fit)
        np.random.seed(42)  # the constructor of the evaluator this fit is handed to
    assert probe.mteb_draws(y, 8, 3, 42) == expected


# ------------------------------------------------------------------------------ comparisons


def test_paired_says_when_nothing_is_detected() -> None:
    gold = ["a", "b", "c"] * 40
    same = probe.paired(gold, gold, gold)
    assert (same["estimate"], same["detected"], same["same_answer"]) == (0.0, False, 1.0)
    worse = ["a"] * 60 + gold[60:]
    assert probe.paired(gold, gold, worse)["detected"] is True


def test_on_test_drops_near_duplicates_from_the_second_reading() -> None:
    gold = ["a", "b"] * 20
    mine = ["b", "b", *gold[2:]]
    near = np.array([True, *[False] * 39])
    test = probe.TestSet([str(i) for i in range(40)], gold, gold, near, gold, "run")
    out = probe.on_test(test, mine)
    assert out["near_duplicates"] == 1
    assert probe._at(out, "all", "vs_gold", "kappa") < 1.0
    assert probe._at(out, "fresh", "vs_gold", "kappa") == 1.0
    assert probe._at(out, "all", "probe_minus_modernbert", "estimate") < 0
    unpaired = probe.on_test(probe.TestSet(test.ids, gold, gold, near, None, None), mine)
    assert "probe_minus_modernbert" not in unpaired["all"]  # type: ignore[operator]


def test_threshold_on_test_counts_only_answered_rows() -> None:
    head = LinearHead(("a", "b"), np.eye(2, dtype=np.float32) * 4, np.zeros(2, dtype=np.float32))
    x = np.array([[1, 0], [0, 1], [0.1, 0], [0, 0.1]] * 10, dtype=np.float32)
    gold = ["a", "b", "b", "a"] * 10  # wrong exactly where the head is unsure
    out = probe.threshold_on_test(head, x, gold, temperature=1.0, threshold=0.9)
    assert out is not None
    assert out["answered"] == 20
    assert probe._at(out, "coverage", "estimate") == 0.5
    assert 0.3 < probe._at(out, "coverage", "low") < 0.5 < probe._at(out, "coverage", "high")
    assert probe._at(out, "vs_gold", "estimate") == 1.0
    assert probe.threshold_on_test(head, x, gold, 1.0, None) is None
    nobody = probe.threshold_on_test(head, x, gold, 1.0, 0.9999)
    assert nobody is not None
    assert "vs_gold" not in nobody


def _report(estimate: float, low: float, **over: object) -> probe.Report:
    diff = {"estimate": estimate, "low": low, "high": estimate + 0.02}
    base: probe.Report = {
        "fine_tuned": [{"student": "ModernBERT-base", "probe_minus": diff}],
        "test": {
            "all": {"probe_minus_modernbert": diff},
            "fresh": {"probe_minus_modernbert": diff},
        },
        "calibration": {"full": {"0.9": {"coverage": 0.81}}},
        "threshold_on_test": {"vs_gold": {"estimate": 0.91}},
        "lookup": {"name": {"minus_teacher": diff}},
        "export": {"int8": {"kappa_drop": 0.02, "agreement_answered": 0.98}},
    }
    return {**base, **over}


def _marks(name: str, teacher: str, report: probe.Report) -> dict[str, bool]:
    return {str(v["id"]): bool(v["held"]) for v in probe.verdicts(name, teacher, report)}


def test_verdicts_follow_the_registered_bars() -> None:
    assert _marks("banking77", "gold", _report(0.02, 0.001)) == dict.fromkeys("abef", True)
    # An interval that touches zero fails (a) even when the estimate clears its bar.
    assert _marks("banking77", "gold", _report(0.03, 0.0))["a"] is False
    assert _marks("banking77", "gold", _report(0.019, 0.01))["a"] is False
    # On AG News (b) is a tie: too good fails it as well.
    assert _marks("ag_news", "gold", _report(0.031, 0.01)) == {"b": False, "e": True}
    assert _marks("ag_news", "gold", _report(-0.03, -0.05))["b"] is True
    # (c) is strict and per dataset; (d) points opposite ways.
    assert _marks("banking77", "qwen", _report(0.03, 0.0)) == {"c": False, "d": True, "e": True}
    assert _marks("ag_news", "qwen", _report(0.03, 0.0)) == {"c": True, "d": False, "e": True}
    low = _report(0.02, 0.01, calibration={"full": {"0.9": {"coverage": 0.79}}})
    assert _marks("banking77", "gold", low)["f"] is False
    flips = {"int8": {"kappa_drop": 0.0, "agreement_answered": 0.979}}
    assert _marks("banking77", "gold", _report(0.02, 0.01, export=flips))["e"] is False


# ---------------------------------------------------------------------------------- the run


@pytest.fixture
def tiny_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`eval.probe ag_news` with everything it reads replaced by small local stand-ins."""
    import torch

    config = load_config(CONFIG_DIR / "ag_news.yaml").with_local_teacher()
    texts, y = _rows(360, 0)
    items = [Item(f"ag_news-{i}", t) for i, t in enumerate(texts)]
    data = Sample(items, {it.id: lab for it, lab in zip(items, y, strict=True)}, len(items))
    noisy = [LABELS[(LABELS.index(lab) + (i % 5 == 0)) % 4] for i, lab in enumerate(y)]
    labelled = list(zip(items, noisy, strict=True))
    pool = Pool(config, config.spec, data, "qwen2.5:3b", labelled[:240], labelled[240:])
    held = pool.heldout

    torch.manual_seed(0)
    tokenizer = build_tiny_tokenizer(texts)
    model = build_tiny_model(tokenizer, LABELS, 96).model
    results = tmp_path / "results"
    gold = [data.gold[it.id] for it, _ in held]
    stats = {"kappa": 0.9}
    student = {"train": {"seconds": 60.0}}
    ids = [it.id for it, _ in held]
    for run, answers in (("gold", gold), ("gold-seed1", None), ("qwen2.5-3b", gold)):
        folder = results / f"classify-ag_news-{run}"
        folder.mkdir(parents=True)
        report: dict[str, object] = {"gold": {"student_vs_gold": stats}, "student": student}
        if answers is not None:
            report["predictions"] = {"input_id": ids, "student": answers}
        (folder / "report.json").write_text(json.dumps(report))
    noise = results / "noise-ag_news-qwen2.5-3b"
    noise.mkdir()
    runs = [
        {"condition": c, "seed": 0, "vs_gold": stats, "train_seconds": 9.0, "predicted": gold}
        for c in ("gold", "teacher", "pair")
    ]
    (noise / "report.json").write_text(json.dumps({"heldout": {"input_id": ids}, "runs": runs}))

    monkeypatch.setenv("ANVIL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(probe, "RESULTS_DIR", results)
    monkeypatch.setattr(probe, "load_pool", lambda name, settings: pool)
    monkeypatch.setattr(
        probe, "load_rows", lambda ref: _rows(80 if ref.split == "test" else 400, 7)
    )
    monkeypatch.setattr(
        FrozenEncoder, "load", lambda *a, **k: FrozenEncoder(model, tokenizer, 256, "tiny")
    )
    monkeypatch.setattr(probe, "C_GRID", (1.0, 10.0))
    monkeypatch.setattr(probe, "DRAW_SIZE", 100)
    monkeypatch.setattr(probe, "N_RESAMPLES", 50)
    monkeypatch.setattr(calibration, "DEFAULT_SPLITS", 2)
    return results


def test_probe_end_to_end(tiny_run: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert probe.main(["ag_news"]) == 0
    assert "ag_news-gold: kappa vs gold" in capsys.readouterr().out
    for run, ids in (("gold", ["b", "e"]), ("qwen2.5-3b", ["c", "d", "e"])):
        folder = tiny_run / f"probe-ag_news-{run}"
        report = json.loads((folder / "report.json").read_text())
        assert [h["id"] for h in report["hypotheses"]] == ids
        saved = np.load(folder / "logits.npz")
        labels = [str(x) for x in saved["labels"]]
        answers = [labels[i] for i in saved["logits"].argmax(axis=1)]
        gold = [labels[i] for i in saved["gold"]]
        assert report["heldout"]["vs_gold"]["kappa"] == pytest.approx(cohen_kappa(gold, answers))
        head = LinearHead.load(folder / "head.npz")
        assert list(head.labels) == labels
        assert report["export"]["fp32"]["passed"] is True
        assert report["export"]["excluded_nodes"] == 0
        assert report["test"]["all"]["vs_gold"]["n"] == 80
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["spent_usd"] == 0.0
        assert meta["cpu_model"]
    gold_rows = json.loads((tiny_run / "probe-ag_news-gold/report.json").read_text())
    seeds = [(r["student"], r["seed"], "probe_minus" in r) for r in gold_rows["fine_tuned"]]
    assert seeds == [
        ("ModernBERT-base", 0, True),
        ("ModernBERT-base", 1, False),  # that run kept no predictions
        ("all-MiniLM-L6-v2", 0, True),
    ]
    assert len(gold_rows["draws"]["runs"]) == probe.DRAWS
    teacher_rows = json.loads((tiny_run / "probe-ag_news-qwen2.5-3b/report.json").read_text())
    assert set(teacher_rows["lookup"]) == {"name", "name and description"}

    text = render_probe(load_runs(tiny_run, prefix="probe-"))
    for key in ("(b)", "(c)", "(d)"):
        assert text.count(f"| {key} |") == 1
    assert text.count("| (e) |") == 2
    assert "n/a (no predictions kept)" in text
    assert "0.900 / 0.900" in text  # ModernBERT's two seeds


def test_pooling_run_compares_each_reading_with_the_mean(tiny_run: Path) -> None:
    assert probe.main(["ag_news", "--pooling"]) == 0
    assert not (tiny_run / "probe-ag_news-gold").exists()
    report = json.loads((tiny_run / "pooling-ag_news-gold" / "report.json").read_text())
    gold, rows = report["heldout"]["gold"], report["poolings"]
    assert set(rows) == {"mean", "cls"}
    kappas = {k: cohen_kappa(gold, row["predicted"]) for k, row in rows.items()}
    for key, row in rows.items():
        assert row["vs_gold"]["kappa"] == pytest.approx(kappas[key])
        assert row["mean_minus"]["estimate"] == pytest.approx(kappas["mean"] - kappas[key])
        assert [x["student"] for x in row["fine_tuned"]] == ["all-MiniLM-L6-v2"]
    text = render_pooling(load_runs(tiny_run, prefix="pooling-"))
    assert text.count("| ag_news |") == 2


def test_render_probe_shows_the_outside_rows_beside_the_published_ones() -> None:
    spread = {"mean": 0.8, "min": 0.79, "max": 0.81}
    outside = {
        "mteb": {
            "test_rows": 3080,
            "fits": 10,
            "examples_per_label": 8,
            "mean": 0.8,
            "published_mean": 0.8004,
            "accuracy": [0.8] * 10,
            "published": list(probe.MTEB_PUBLISHED),
            "largest_fit_gap_rows": 3,
        },
        "casanueva": {
            "test_rows": 3080,
            "draws": 5,
            "probe": {k: {"accuracy": spread} for k in ("10", "30", "full")},
            "published": probe.CASANUEVA,
        },
    }
    text = "\n".join(_outside_lines(outside))
    assert "| 80.00 (79.00-81.00) | 80.00 (79.00-81.00) | 80.00 |" in text
    assert "| 83.42 | 90.03 | 93.66 |" in text
    assert "published 0.8004" in text


def test_mteb_published_fits_average_to_the_leaderboard_number() -> None:
    assert round(float(np.mean(probe.MTEB_PUBLISHED)), 4) == 0.8004


def test_probe_refuses_runs_scored_on_other_inputs(tiny_run: Path) -> None:
    path = tiny_run / "classify-ag_news-gold" / "report.json"
    report = json.loads(path.read_text())
    report["predictions"]["input_id"][0] = "ag_news-other"
    path.write_text(json.dumps(report))
    assert probe.main(["ag_news"]) == 2
    path.unlink()
    assert probe.main(["ag_news"]) == 2


@pytest.mark.parametrize("name", probe.DATASETS)
@pytest.mark.parametrize("teacher", ["gold", "qwen2.5-3b"])
def test_committed_report_follows_from_its_committed_logits(name: str, teacher: str) -> None:
    folder = RESULTS_DIR / f"probe-{name}-{teacher}"
    report = json.loads((folder / "report.json").read_text())
    saved = np.load(folder / "logits.npz")
    head = LinearHead.load(folder / "head.npz")
    assert list(head.labels) == [str(x) for x in saved["labels"]]
    for split, key in (("heldout", ""), ("test", "test.")):
        stats = report[split] if split == "heldout" else report[split]["all"]
        gold = [str(g) for g in saved[f"{key}gold"]]
        answers = [str(a) for a in saved[f"{key}logits"].argmax(axis=1)]
        assert stats["vs_gold"]["kappa"] == pytest.approx(cohen_kappa(gold, answers))
    # The paired differences behind (a) to (c), against ModernBERT's own committed answers.
    labels = [str(x) for x in saved["labels"]]
    gold = [labels[i] for i in saved["gold"]]
    mine = [labels[i] for i in saved["logits"].argmax(axis=1)]
    row = report["fine_tuned"][0]
    source = json.loads((RESULTS_DIR / row["run"] / "report.json").read_text())["predictions"]
    assert source["input_id"] == [str(i) for i in saved["input_ids"]]
    lead = cohen_kappa(gold, mine) - cohen_kappa(gold, source["student"])
    assert row["probe_minus"]["estimate"] == pytest.approx(lead)
    if name == "banking77":
        with np.load(RESULTS_DIR / "shift-banking77-gold" / "scores.npz") as shift:
            assert list(shift["banking77_test.ids"]) == list(saved["test.ids"])
            theirs = shift["banking77_test.logits"].argmax(axis=1).tolist()
        answers = saved["test.logits"].argmax(axis=1).tolist()
        truth = saved["test.gold"].tolist()
        lead = cohen_kappa(truth, answers) - cohen_kappa(truth, theirs)
        measured = report["test"]["all"]["probe_minus_modernbert"]["estimate"]
        assert measured == pytest.approx(lead)
    assert (
        probe.verdicts(name, "gold" if teacher == "gold" else "qwen", report)
        == report["hypotheses"]
    )


def test_embedder_reads_its_cache_back(tmp_path: Path) -> None:
    tokenizer = build_tiny_tokenizer(["a b c"])
    encoder = FrozenEncoder(build_tiny_model(tokenizer, LABELS, 16).model, tokenizer, 16, "tiny")
    embed = probe.Embedder(encoder, tmp_path)
    first, seconds = embed(["a b", "c"], 16)
    again, same_seconds = embed(["a b", "c"], 16)
    np.testing.assert_array_equal(first, again)
    assert seconds == same_seconds
    embed(["a b", "c"], 8)  # another length is another entry
    assert len(list(tmp_path.glob("*.npz"))) == 2


def test_calibration_will_not_overwrite_a_fine_tuned_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "probe-banking77-gold"
    folder.mkdir()
    np.savez(
        folder / "logits.npz",
        logits=np.zeros((2, 2)),
        teacher=np.zeros(2),
        teacher_model=np.array("gold"),
    )
    (folder / "report.json").write_text("{}")
    assert calibration.main(["banking77", "--logits", str(folder / "logits.npz")]) == 2
    assert "frozen-encoder probe" in capsys.readouterr().err


# ---------------------------------------------------------------------------------- threads


def test_thread_check_compares_weight_hashes(tmp_path: Path) -> None:
    from anvil.spec import StudentSpec

    texts, y = _rows(32, 0)
    student = StudentSpec(epochs=1, validation_fraction=0.0, max_length=16).model_dump()
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"student": student, "labels": LABELS, "texts": texts, "y": y}))
    import torch

    before = torch.get_num_threads()
    try:
        first, second = threads.train_once(inputs, 1), threads.train_once(inputs, 1)
        other = json.loads(inputs.read_text())
        other["student"]["seed"] = 1
        inputs.write_text(json.dumps(other))
        third = threads.train_once(inputs, 1)
    finally:
        torch.set_num_threads(before)
    assert first["steps"] == 2
    assert first["sha256"] == second["sha256"] != third["sha256"]
    rows: list[dict[str, object]] = [
        {"condition": "one", "runs": [first]},
        {"condition": "both", "runs": [first, second]},
        {"condition": "mixed", "runs": [first, third]},
    ]
    same = threads.summarise(rows)
    assert same == {"one": True, "both": True, "mixed": False}
    report = {
        "steps": 2,
        "dataset": "toy",
        "teacher": "rules",
        "student": student,
        "conditions": rows,
        "same_weights_as_first": same,
    }
    text = render_threads([("threads-toy", report, {})])
    assert text.count("| yes |") == 2
    assert text.count("| **no** |") == 1
