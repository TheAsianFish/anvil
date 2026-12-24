"""`make eval-audit`: the loss correction on a hand-computed case, the audit's bookkeeping, the
crossings and intervals, and the whole run on a tiny random encoder."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from anvil.errors import ConfigError
from anvil.evaluate.metrics import cohen_kappa
from anvil.students.encoder import build_tiny_model, build_tiny_tokenizer
from anvil.students.frozen import FrozenEncoder, LinearHead
from anvil.teacher.base import Item
from eval import audit, frontier, probe
from eval.classify import CONFIG_DIR, RESULTS_DIR, load_config
from eval.data import Sample
from eval.noise import Pool
from eval.render import load_runs, render_audit

LABELS = ["world", "sports", "business", "sci_tech"]
WORDS = {
    "world": ["war", "border", "president", "treaty", "embassy", "minister"],
    "sports": ["goal", "match", "coach", "season", "trophy", "striker"],
    "business": ["profit", "shares", "market", "bank", "merger", "revenue"],
    "sci_tech": ["software", "chip", "satellite", "browser", "robot", "laser"],
}


def _codes(*values: int) -> audit.IntArray:
    return np.array(values, dtype=np.int64)


# ------------------------------------------------------------------- the three-class case


def test_confusion_matrix_by_hand() -> None:
    # Class 0 audited three times (labelled 0, 0, 1), class 1 once (labelled 2), class 2 never.
    gold, given = _codes(0, 0, 0, 1), _codes(0, 0, 1, 2)
    expected = np.array([[3 / 4, 1 / 4, 0], [0, 1 / 2, 1 / 2], [0, 0, 1]])
    np.testing.assert_allclose(audit.confusion_matrix(gold, given, 3), expected)
    prior = [[0.5, 0.25, 0.25], [0.2, 0.2, 0.6], [0.1, 0.1, 0.8]]
    expected = np.array([[2.5 / 4, 1.25 / 4, 0.25 / 4], [0.1, 0.1, 0.8], [0.1, 0.1, 0.8]])
    np.testing.assert_allclose(audit.confusion_matrix(gold, given, 3, prior), expected)
    with pytest.raises(ValueError, match="prior"):
        audit.confusion_matrix(gold, given, 3, np.ones((3, 3)))


def test_loss_correction_by_hand() -> None:
    """One input the head gives p = (.5, .3, .2), labelled 0 by a teacher whose matrix has the
    first column (.8, .2, .5). The label's probability is .5*.8 + .3*.2 + .2*.5 = .56, so the
    loss is -log .56, the posterior of the true class is (.40, .06, .10) / .56 and the gradient
    in the logits is p minus that posterior."""
    matrix = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.5, 0.0, 0.5]])
    x = np.array([[1.0, -2.0]], dtype=np.float32)
    params = np.vstack([np.zeros((2, 3)), np.log([0.5, 0.3, 0.2])]).ravel()

    like = audit.likelihood(_codes(0), np.array([False]), matrix)
    np.testing.assert_allclose(like, [[0.8, 0.2, 0.5]])
    loss, grad = audit.objective(params, x, like.astype(np.float32), c=1.0)
    assert loss == pytest.approx(-math.log(0.56), abs=1e-6)
    residual = np.array([0.5 - 0.40 / 0.56, 0.3 - 0.06 / 0.56, 0.2 - 0.10 / 0.56])
    np.testing.assert_allclose(grad.reshape(3, 3)[2], residual, atol=1e-6)
    np.testing.assert_allclose(grad.reshape(3, 3)[:2], np.outer(x[0], residual), atol=1e-6)

    # The same label from someone trusted is ordinary cross-entropy.
    like = audit.likelihood(_codes(0), np.array([True]), matrix)
    np.testing.assert_allclose(like, [[1.0, 0.0, 0.0]])
    loss, grad = audit.objective(params, x, like.astype(np.float32), c=1.0)
    assert loss == pytest.approx(-math.log(0.5), abs=1e-6)
    np.testing.assert_allclose(grad.reshape(3, 3)[2], [-0.5, 0.3, 0.2], atol=1e-6)


def test_objective_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 3)).astype(np.float32)
    like = rng.dirichlet(np.ones(4), size=12).astype(np.float32)
    params = rng.normal(size=16)
    _, grad = audit.objective(params, x, like, c=0.5)
    step = 1e-2
    for i in range(16):
        e = np.zeros(16)
        e[i] = step
        up, down = (audit.objective(params + s * e, x, like, c=0.5)[0] for s in (1, -1))
        assert grad[i] == pytest.approx((up - down) / (2 * step), abs=2e-3)


def test_a_weight_counts_a_row_that_many_times() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, 3)).astype(np.float32)
    like = rng.dirichlet(np.ones(4), size=6).astype(np.float32)
    params = rng.normal(size=16)
    times = np.array([1, 3, 1, 2, 1, 1])
    loss, grad = audit.objective(params, x, like, 0.5, times.astype(np.float32))
    again = np.repeat(np.arange(6), times)
    expected_loss, expected_grad = audit.objective(params, x[again], like[again], 0.5)
    assert loss == pytest.approx(expected_loss, abs=1e-6)
    np.testing.assert_allclose(grad, expected_grad, atol=1e-6)


# ------------------------------------------------------------------------------------ head


def _blobs(
    n: int, k: int, seed: int = 0, spread: float = 0.6
) -> tuple[audit.FloatArray, audit.IntArray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    x = 2.0 * np.eye(8)[y] + rng.normal(0, spread, (n, 8))
    return x.astype(np.float32), y.astype(np.int64)


def test_with_trusted_labels_the_fit_is_logistic_regression() -> None:
    from sklearn.linear_model import LogisticRegression

    x, y = _blobs(300, 4, spread=1.2)
    x_new, _ = _blobs(500, 4, seed=1, spread=1.2)
    grid = (0.1, 1.0, 10.0)
    for c, head in zip(grid, audit.fit_path(x, np.eye(4)[y], grid), strict=True):
        theirs = LogisticRegression(C=c, max_iter=2000, tol=1e-6).fit(x, y)
        assert np.mean(audit.answer(x_new, head) == theirs.predict(x_new)) >= 0.994


def test_correction_undoes_a_known_systematic_confusion() -> None:
    x, y = _blobs(1500, 3)
    # The teacher calls 70% of class 0 "1": training on its labels loses class 0.
    given = np.where((y == 0) & (np.random.default_rng(3).random(len(y)) < 0.7), 1, y)
    matrix = np.array([[0.3, 0.7, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    nobody = np.zeros(len(y), dtype=bool)
    x_new, y_new = _blobs(500, 3, seed=9)
    plain = audit.fit_path(x, np.eye(3)[given], (0.1, 1.0))[-1]
    fixed = audit.fit_path(x, audit.likelihood(given, nobody, matrix), (0.1, 1.0))[-1]
    assert np.mean(audit.answer(x_new, plain) == y_new) < 0.75
    assert np.mean(audit.answer(x_new, fixed) == y_new) > 0.95


def test_a_class_without_evidence_is_never_answered() -> None:
    x, y = _blobs(60, 3)
    rows = y != 2
    weight, bias = audit.fit_path(x[rows], np.eye(3)[y[rows]], (1.0,))[0]
    assert bias[2] == -np.inf
    assert set(audit.answer(x, (weight, bias)).tolist()) == {0, 1}
    with pytest.raises(ValueError, match="some probability"):
        audit.fit_path(x, np.zeros((60, 3)), (1.0,))
    with pytest.raises(ValueError, match="ascend"):
        audit.fit_path(x, np.eye(3)[y], (1.0, 0.1))


# ------------------------------------------------------------------------------- one audit


def _inputs(n: int = 120) -> audit.Inputs:
    x, y = _blobs(n, 4)
    teacher = np.where(np.arange(n) % 3 == 0, (y + 1) % 4, y)
    p = np.full((n, 4), 0.1, dtype=np.float32)
    p[np.arange(n), teacher] = 0.7
    return audit.Inputs(x, y, teacher, x[:40], p, 4)


def test_training_sets_use_gold_only_where_it_was_audited() -> None:
    data = _inputs()
    audited, held = _codes(5, 3, 9, 6, 30), _codes(3, 30)
    rows, like = audit.training_set(data, audited, "gold", held)
    assert rows.tolist() == [5, 6, 9]
    np.testing.assert_array_equal(like.argmax(axis=1), data.gold[rows])

    rows, like = audit.training_set(data, audited, "override", held)
    assert len(rows) == 118  # the held-out fold is gone, not back to the teacher's label
    assert not set(held.tolist()) & set(rows.tolist())
    expected = np.where(np.isin(rows, [5, 6, 9]), data.gold[rows], data.teacher[rows])
    np.testing.assert_array_equal(like.argmax(axis=1), expected)

    # Gold labels nobody audited, or in the held-out fold, change nothing.
    other = np.where(np.isin(np.arange(120), [5, 6, 9]), data.gold, (data.gold + 2) % 4)
    blind = audit.Inputs(data.x, other, data.teacher, data.x_test, data.teacher_probabilities, 4)
    for use in ("gold", "override", "correct", "correct_head_prior"):
        a = audit.training_set(data, audited, use, held)
        b = audit.training_set(blind, audited, use, held)
        np.testing.assert_array_equal(a[1], b[1])
    with pytest.raises(ValueError, match="unknown use"):
        audit.training_set(data, audited, "guess")


def test_the_true_matrix_row_sees_all_of_gold() -> None:
    data = _inputs()
    rows, like = audit.training_set(data, _codes(0), "correct_true_matrix")
    i = 1
    share = [np.mean(data.teacher[data.gold == g] == data.teacher[rows[i]]) for g in range(4)]
    np.testing.assert_allclose(like[i], share)


def test_head_prior_averages_the_audited_predictions_of_a_class() -> None:
    p = [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.1, 0.1, 0.8]]
    out = audit.head_prior(_codes(0, 0, 2), p, 3)
    np.testing.assert_allclose(out, np.array([[0.4, 0.4, 0.2], [0, 1, 0], [0.1, 0.1, 0.8]]))


def test_ties_choose_the_stronger_regularisation() -> None:
    x = np.repeat(np.eye(8, dtype=np.float32)[:2] * 5, 20, axis=0)
    y = np.repeat(_codes(0, 1), 20)
    data = audit.Inputs(x, y, y, x, np.eye(2, dtype=np.float32)[y], 2)
    audited = np.random.default_rng(0).permutation(40)
    assert audit.choose_c(data, audited, "gold", (0.1, 1.0, 10.0)) == 0.1


# -------------------------------------------------------------------------------- analysis


def test_crossing_is_log_linear_and_knows_its_limits() -> None:
    ks = (50, 100, 200)
    gap = np.array([[-1.0, -1.0, 0.0, -3.0], [1.0, -0.5, 1.0, -2.0], [2.0, 0.5, 2.0, -1.0]])
    out = audit.crossing(ks, gap)
    np.testing.assert_allclose(out[:2], [math.sqrt(50 * 100), math.sqrt(100 * 200)])
    assert out[2] == 0.0
    assert math.isinf(out[3])
    located = audit._located(ks, 0.0, np.array([0.0] * 5 + [70.0] * 90 + [np.inf] * 5))
    assert located == {"estimate": "<50", "low": "<50", "high": ">200"}


Saved = dict[str, "np.ndarray[tuple[int, ...], np.dtype[np.generic]]"]


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Saved]:
    """Answers whose accuracy is set per (use, budget)."""
    monkeypatch.setattr(audit, "N_RESAMPLES", 200)

    def make(accuracy: Callable[[str, int], float], n: int = 400) -> Saved:
        rng = np.random.default_rng(0)
        gold = rng.integers(0, 4, n)
        ks = (*audit.CURVE_KS, *audit.KS)
        shape = (len(audit.VARIANTS), len(ks), 3, n)
        answers = np.full(shape, audit.NOT_RUN, dtype=np.uint8)

        def noisy(share: float) -> audit.IntArray:
            out: audit.IntArray = np.where(rng.random(n) < share, gold, (gold + 1) % 4)
            return out

        for i, use in enumerate(audit.VARIANTS):
            for j, k in enumerate(ks):
                if k in audit.KS or use.startswith("gold"):
                    for d in range(3):
                        answers[i, j, d] = noisy(accuracy(use, k))
        return {
            "answers": answers,
            "variants": np.array(audit.VARIANTS),
            "ks": np.array(ks),
            "gold": gold.astype(np.uint8),
            "near_duplicate": np.arange(n) < 100,
            "teacher_only": noisy(0.6).astype(np.uint8),
            "gold_2000": noisy(0.95).astype(np.uint8),
            "labels": np.array(LABELS),
        }

    return make


def _by_curve(use: str, k: int) -> float:
    """Gold alone climbs from 0.40 to 0.93; the correction is far ahead until 400 labels."""
    alone = {10: 0.35, 25: 0.4, 50: 0.45, 100: 0.52, 200: 0.65, 400: 0.85, 800: 0.93}[k]
    return max(alone, 0.8) if use.startswith("correct") and k < 400 else alone


def test_analysis_scores_pairs_and_judges(synthetic: Callable[..., Saved]) -> None:
    saved = synthetic(_by_curve)
    result = audit.analyse(saved)
    cells = {(c["use"], c["k"]): c for c in result["cells"]}  # type: ignore[attr-defined]
    assert ("correct", 25) not in cells
    i, j = audit.VARIANTS.index("override"), 2 + audit.KS.index(200)
    kappas = [
        cohen_kappa([str(g) for g in saved["gold"]], [str(a) for a in saved["answers"][i, j, d]])
        for d in range(3)
    ]
    cell = cells["override", 200]
    assert cell["draws"] == pytest.approx(kappas)
    assert cell["kappa"]["estimate"] == pytest.approx(np.mean(kappas))
    assert cell["sd_over_draws"] == pytest.approx(np.std(kappas, ddof=1))
    gap = cell["minus_gold_alone"]["estimate"]
    assert gap == pytest.approx(np.mean(kappas) - np.mean(cells["gold", 200]["draws"]))
    assert "minus_gold_alone" not in cells["gold", 200]
    assert "minus_correct" in cells["correct_true_matrix", 200]
    rate = result["exchange_rate"]["gold"]  # type: ignore[index]
    assert 100 < rate["low"] < rate["estimate"] < rate["high"] < 250
    stop = result["teacher_stops_helping"]["correct"]  # type: ignore[index]
    assert 200 < stop["estimate"] <= 800

    held = {v["id"]: v["held"] for v in audit.verdicts("banking77", result)}
    assert held == {"a": 150 <= rate["estimate"] <= 250, "b": True, "c": True}
    (d,) = audit.verdicts("ag_news", result)
    assert d["held"] is False  # the correction beats gold alone at 50

    fresh = audit.analyse(saved, fresh_only=True)
    assert (result["test_rows"], fresh["test_rows"]) == (400, 300)


def test_the_same_answers_differ_by_exactly_zero(synthetic: Callable[..., Saved]) -> None:
    saved = synthetic(_by_curve)
    answers = saved["answers"]
    answers[audit.VARIANTS.index("override")][2:] = answers[0][2:]
    cells = audit.analyse(saved)["cells"]
    assert isinstance(cells, list)
    for cell in cells:
        if cell["use"] == "override":
            assert cell["minus_gold_alone"] == {"estimate": 0.0, "low": 0.0, "high": 0.0}


def test_hypotheses_fail_when_the_curves_say_so(synthetic: Callable[..., Saved]) -> None:
    def generous(use: str, k: int) -> float:
        return 0.95 if use == "override" else 0.7

    held = {
        v["id"]: v["held"] for v in audit.verdicts("banking77", audit.analyse(synthetic(generous)))
    }
    assert held == {"a": False, "b": False, "c": False}


# ------------------------------------------------------------------------------- end to end


def _rows(n: int, seed: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    y = [LABELS[i % 4] for i in range(n)]
    texts = [" ".join(rng.choice(WORDS[lab], 5)) + f" item {i}" for i, lab in enumerate(y)]
    return texts, y


@pytest.fixture
def tiny_pool() -> Pool:
    """120 rows whose teacher is wrong on every fifth."""
    config = load_config(CONFIG_DIR / "ag_news.yaml").with_local_teacher()
    texts, y = _rows(120, 1)
    items = [Item(id=f"ag_news-{i}", text=t) for i, t in enumerate(texts)]
    data = Sample(items, {it.id: lab for it, lab in zip(items, y, strict=True)}, 120)
    noisy = [LABELS[(LABELS.index(lab) + (i % 5 == 0)) % 4] for i, lab in enumerate(y)]
    labelled = list(zip(items, noisy, strict=True))
    return Pool(config, config.spec, data, "qwen2.5:3b", labelled, [])


@pytest.fixture
def tiny_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_pool: Pool) -> Path:
    import torch

    texts = [it.text for it, _ in tiny_pool.pool]
    torch.manual_seed(0)
    tokenizer = build_tiny_tokenizer(texts)
    model = build_tiny_model(tokenizer, LABELS, 96).model
    encoder = FrozenEncoder(model, tokenizer, 256, "tiny")
    results = tmp_path / "results"
    x = encoder.truncated_at(tiny_pool.spec.student.max_length).embed(texts)
    both = (("gold", tiny_pool.pool_gold), ("qwen2.5-3b", tiny_pool.pool_teacher))
    for teacher, labels in both:
        folder = results / f"probe-ag_news-{teacher}"
        folder.mkdir(parents=True)
        codes = np.array([LABELS.index(lab) for lab in labels])
        weight, bias = audit.fit_path(x, np.eye(4)[codes], (1.0,))[0]
        LinearHead(tuple(LABELS), weight.T, bias).save(folder / "head.npz")
        (folder / "report.json").write_text(json.dumps({"head": {"c": 1.0}}))
    monkeypatch.setenv("ANVIL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(audit, "RESULTS_DIR", results)
    monkeypatch.setattr(audit, "load_pool", lambda name, settings: tiny_pool)
    monkeypatch.setattr(audit, "load_rows", lambda ref: _rows(80, 7))
    monkeypatch.setattr(FrozenEncoder, "load", lambda *a, **k: encoder)
    monkeypatch.setattr(audit, "AG_NEWS_ROWS", 60)
    monkeypatch.setattr(audit, "C_GRID", (1.0, 10.0))
    monkeypatch.setattr(audit, "KS", (10, 20, 40))
    monkeypatch.setattr(audit, "CURVE_KS", (6,))
    monkeypatch.setattr(audit, "DRAWS", 2)
    monkeypatch.setattr(audit, "DRAW_SEEDS", (201, 202))
    monkeypatch.setattr(audit, "N_RESAMPLES", 50)
    return results


def test_audit_end_to_end(tiny_run: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert audit.main(["ag_news", "--workers", "1"]) == 0
    assert "ag_news: 2,000 teacher labels =" in capsys.readouterr().out
    folder = tiny_run / "audit-ag_news-qwen2.5-3b"
    text = (folder / "report.json").read_text()
    report = json.loads(text)
    assert report["pool"] == {
        "n": 120,
        "teacher_wrong": 24,
        "solver_agreement_with_committed_head": 1.0,
    }
    assert len(report["analysis"]["cells"]) == len(audit.VARIANTS) * 3 + 2
    assert [h["id"] for h in report["hypotheses"]] == ["d"]
    with np.load(folder / "answers.npz") as saved:
        assert saved["answers"].shape == (len(audit.VARIANTS), 4, 2, 60)
        assert set(saved["ids"].tolist()) <= {f"ag_news_test-{i}" for i in range(80)}
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["spent_usd"] == 0.0

    table = render_audit(load_runs(tiny_run, prefix="audit-"))
    assert "| (d) |" in table
    assert sum(line.startswith(("| 10 |", "| 20 |", "| 40 |")) for line in table.split("\n")) == 6
    assert sum(line.startswith("| 6 |") for line in table.split("\n")) == 1  # gold alone only

    # The analysis alone gives the same report, and a second run reads the cells back.
    assert audit.main(["--answers", str(folder / "answers.npz")]) == 0
    assert (folder / "report.json").read_text() == text
    cells = sorted((tiny_run.parent / "home" / "eval" / "audit").glob("*/cell-*.npz"))
    assert len(cells) == 8
    before = [p.stat().st_mtime_ns for p in cells]
    assert audit.main(["ag_news", "--workers", "1"]) == 0
    assert [p.stat().st_mtime_ns for p in cells] == before


def test_control_deals_the_same_confusions_to_other_inputs(
    tiny_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audit, "CONTROL_KS", (20, 40))
    monkeypatch.setattr(audit, "C_KS", (40,))
    assert audit.main(["ag_news", "--control", "--workers", "1"]) == 2  # needs the main run
    assert audit.main(["ag_news", "--workers", "1"]) == 0
    assert audit.main(["ag_news", "--control", "--workers", "1"]) == 0
    main = json.loads((tiny_run / "audit-ag_news-qwen2.5-3b" / "report.json").read_text())
    folder = tiny_run / "audit-control-ag_news-qwen2.5-3b"
    report = json.loads((folder / "report.json").read_text())
    cells = {(c["use"], c["k"]): c for c in main["analysis"]["cells"]}
    assert [(r["use"], r["k"]) for r in report["rows"]] == [
        (use, k) for k in (20, 40) for use in audit.CONTROL
    ]
    for row in report["rows"]:
        # The real half is the main run's cell, on the same resamples.
        assert row["real_minus_gold_alone"] == cells[row["use"], row["k"]]["minus_gold_alone"]
        gap = row["control_minus_gold_alone"]["estimate"]
        assert gap - row["real_minus_gold_alone"]["estimate"] == pytest.approx(
            row["control_minus_real"]["estimate"]
        )
    table = render_audit(load_runs(tiny_run, prefix="audit-"))
    assert table.count("| ag_news | 40 |") == 2


def test_useless_teacher_labels_are_weighted_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Class 0 has two halves and the teacher is wrong on all of one of them, so its mistakes
    follow the input: counting its labels less must win on the audited rows."""
    monkeypatch.setattr(audit, "C_GRID", (1.0, 10.0))
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    half = (y == 0) & (rng.random(600) < 0.5)
    x = np.zeros((600, 4), dtype=np.float32)
    x[np.arange(600), np.where(half, 2, y)] = 2.0
    x += rng.normal(0, 0.3, x.shape).astype(np.float32)
    data = audit.Inputs(x, y, np.where(half, 1, y), x, np.eye(2, dtype=np.float32)[y], 2)
    cell = audit.run_weighted_cell(data, 60, 201)
    assert float(cell["weight"].item()) < 1
    assert np.mean(cell["correct_weighted"] == y) > 0.95
    rows = _codes(4, 7, 9)
    np.testing.assert_allclose(audit.row_weights(rows, _codes(7, 1), 0.1), [0.1, 1, 0.1])


def test_weighted_run_is_paired_with_the_main_one(tiny_run: Path) -> None:
    assert audit.main(["ag_news", "--weighted", "--workers", "1"]) == 2  # needs the main run
    assert audit.main(["ag_news", "--workers", "1"]) == 0
    assert audit.main(["ag_news", "--weighted", "--workers", "1"]) == 0
    main = json.loads((tiny_run / "audit-ag_news-qwen2.5-3b" / "report.json").read_text())
    folder = tiny_run / "audit-weighted-ag_news-qwen2.5-3b"
    report = json.loads((folder / "report.json").read_text())
    cells = {(c["use"], c["k"]): c for c in main["analysis"]["cells"]}
    assert [r["k"] for r in report["rows"]] == [10, 20, 40]
    for row in report["rows"]:
        assert row["gold_alone"] == cells["gold", row["k"]]["kappa"]
        gap = row["weighted_minus_gold_alone"]["estimate"]
        ours = row["weighted_minus_correct"]["estimate"]
        theirs = cells["correct", row["k"]]["minus_gold_alone"]["estimate"]
        assert gap - ours == pytest.approx(theirs)
        assert set(row["chosen_weights"]) <= set(audit.WEIGHTS)
    table = render_audit(load_runs(tiny_run, prefix="audit-"))
    assert "counting for less" in table


def test_audit_needs_the_committed_heads(tiny_run: Path) -> None:
    (tiny_run / "probe-ag_news-gold" / "head.npz").unlink()
    assert audit.main(["ag_news", "--workers", "1"]) == ConfigError("x").exit_code
    assert audit.main(["--answers", str(tiny_run / "missing.npz")]) == 2


def test_fine_tuned_arm_trains_every_use(tiny_run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = frontier.load_frontier_config()
    student = config.student.model_copy(
        update={"model": "tiny", "epochs": 1, "min_steps": 4, "max_length": 16}
    )
    monkeypatch.setattr(
        frontier, "load_frontier_config", lambda: config.model_copy(update={"student": student})
    )
    monkeypatch.setattr(audit, "FINE_TUNED_K", 30)
    import torch

    threads = torch.get_num_threads()
    try:
        assert audit.main(["ag_news", "--fine-tuned", "--workers", "1"]) == 0
    finally:
        torch.set_num_threads(threads)
    folder = tiny_run / "audit-minilm-ag_news-qwen2.5-3b"
    report = json.loads((folder / "report.json").read_text())
    rows = {r["use"]: r for r in report["runs"]}
    assert {u: r["train_rows"] for u, r in rows.items()} == {
        "teacher": 120,
        "gold": 30,
        "override": 120,
        "correct": 120,
    }
    assert rows["gold"]["steps"] >= 4
    kappa = cohen_kappa(report["gold"], rows["correct"]["answers"])
    assert rows["correct"]["vs_gold"]["kappa"] == pytest.approx(kappa)
    assert "minus_gold_alone" in rows["correct"]
    assert "minus_gold_alone" not in rows["gold"]
    assert audit.main(["ag_news", "--workers", "1"]) == 0
    table = render_audit(load_runs(tiny_run, prefix="audit-"))
    assert "| Loss correction | 120 |" in table


def test_ag_news_rows_are_a_seeded_draw(tiny_run: Path, tiny_pool: Pool) -> None:
    first, again = audit.test_rows("ag_news", tiny_pool), audit.test_rows("ag_news", tiny_pool)
    assert first.ids == again.ids
    assert len(set(first.ids)) == 60
    assert probe.AG_NEWS_TEST.size is None  # the shared config is untouched


# ------------------------------------------------------------------------ what is committed


@pytest.mark.parametrize("name", audit.DATASETS)
def test_committed_report_follows_from_its_committed_answers(name: str) -> None:
    folder = RESULTS_DIR / f"audit-{name}-qwen2.5-3b"
    report = json.loads((folder / "report.json").read_text())
    with np.load(folder / "answers.npz") as f:
        saved = dict(f)
    gold = [str(g) for g in saved["gold"]]
    variants, ks = saved["variants"].tolist(), saved["ks"].tolist()
    analysis = report["analysis"]
    for ref in ("teacher_only", "gold_2000"):
        kappa = cohen_kappa(gold, [str(a) for a in saved[ref]])
        assert analysis["references"][ref]["estimate"] == pytest.approx(kappa)
    means = {}
    for cell in analysis["cells"]:
        answers = saved["answers"][variants.index(cell["use"]), ks.index(cell["k"])]
        kappas = [cohen_kappa(gold, [str(a) for a in draw]) for draw in answers]
        assert cell["draws"] == pytest.approx(kappas)
        means[cell["use"], cell["k"]] = np.mean(kappas)
    teacher = analysis["references"]["teacher_only"]["estimate"]
    for cell in analysis["cells"]:
        mean = means[cell["use"], cell["k"]]
        assert cell["minus_teacher_only"]["estimate"] == pytest.approx(mean - teacher)
        if "minus_gold_alone" in cell and not cell["use"].endswith("_fixed_c"):
            gap = mean - means["gold", cell["k"]]
            assert cell["minus_gold_alone"]["estimate"] == pytest.approx(gap)
    assert audit.verdicts(name, analysis) == report["hypotheses"]

    # The two references are M14's heads on the same test rows.
    for ref, teacher_name in (("teacher_only", "qwen2.5-3b"), ("gold_2000", "gold")):
        with np.load(RESULTS_DIR / f"probe-{name}-{teacher_name}" / "logits.npz") as probe_run:
            theirs = dict(
                zip(
                    probe_run["test.ids"].tolist(),
                    probe_run["test.logits"].argmax(axis=1).tolist(),
                    strict=True,
                )
            )
            assert probe_run["labels"].tolist() == saved["labels"].tolist()
        same = [theirs[i] == a for i, a in zip(saved["ids"], saved[ref], strict=True)]
        assert np.mean(same) >= 0.999  # the embeddings were computed on another CPU


@pytest.mark.parametrize("name", audit.DATASETS)
def test_committed_weighted_report_follows_from_its_answers(name: str) -> None:
    folder = RESULTS_DIR / f"audit-weighted-{name}-qwen2.5-3b"
    report = json.loads((folder / "report.json").read_text())
    with np.load(RESULTS_DIR / report["source"]["run"] / "answers.npz") as f:
        gold = [str(g) for g in f["gold"]]
        ks = f["ks"].tolist()
        alone = f["answers"][f["variants"].tolist().index("gold")]
    with np.load(folder / "answers.npz") as f:
        weighted = f["weighted"]
    for row, answers in zip(report["rows"], weighted, strict=True):
        ours, theirs = (
            np.mean([cohen_kappa(gold, [str(a) for a in draw]) for draw in draws])
            for draws in (answers, alone[ks.index(row["k"])])
        )
        assert row["weighted"]["estimate"] == pytest.approx(ours)
        assert row["weighted_minus_gold_alone"]["estimate"] == pytest.approx(ours - theirs)
    late = [r["weighted_minus_gold_alone"]["high"] for r in report["rows"] if r["k"] >= 400]
    assert report["prediction_held"] == all(high >= 0 for high in late)
