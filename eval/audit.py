"""`make eval-audit`: what is a teacher label worth in gold labels?

The M8 datasets come with 2,000 pool labels from a local teacher that is wrong on 24% to 43% of
them. Someone who can pay for k correct labels on the same pool can throw the teacher's away,
write the correct ones over them, or use the correct ones to learn *how* the teacher errs. This
study scores all three with M14's student (a frozen `all-MiniLM-L6-v2` and a linear head)
against gold on the official test splits:

- `gold`: the k audited labels alone;
- `override`: all 2,000 inputs, the teacher's label replaced on the k audited ones;
- `correct`: the same 2,000, but an unaudited label is treated as evidence about the true class
  through the confusion matrix the audited labels estimate (the forward correction of Patrini et
  al. 2017; the matrix from trusted labels is Hendrycks et al. 2018).

All of them minimise one objective. With p(g | x) the head's probability of true class g and
L[i, g] the probability of seeing input i's label if its true class were g,

    loss_i = -log sum_g p(g | x_i) L[i, g].

A trusted label makes L[i] one-hot, which is ordinary cross-entropy; a corrected one makes it a
column of the confusion matrix. The gradient in the logits is p - r, with r the posterior of the
true class given the input and the label it got.

The hypotheses and the matrix's prior (one pseudo-count on the diagonal) were committed in
PLAN.md in evolution round 3; the rules below were committed with this file, before its first
run (PLAN.md, "Rules fixed before the M16 run"):

- a draw is one permutation of the pool, its first k inputs are audited, so budgets are nested;
- the head's `C` is chosen per condition by 5-fold agreement with gold on the audited labels, the
  only gold a user has; a held-out fold's rows leave the training set and the matrix;
- the correction is not convex, so its solution depends on the start: every fit starts from zero
  at the smallest `C` and continues along the grid;
- intervals resample draws and test rows together (1,000 times), with the same resamples for
  every condition, so differences are paired. The pool itself is fixed.

Raw output: `eval/results/audit-<dataset>-qwen2.5-3b/` (`report.json`, `meta.json` and
`answers.npz` with every student's answer on every test row; `--answers <file>` re-runs the
analysis from it without a model). `--control` was added after that run, to explain it: the same
audits and correction, with the teacher's confusions dealt to random inputs of each class (its
prediction is in PLAN.md, committed before it ran). `--weighted` was added in review: the main
run counts a teacher's label as much as an audited one, and this one lets the audited labels
choose how much less it counts. `--fine-tuned` repeats one
draw at k = 200 on Banking77 with the fine-tuned MiniLM of `make eval-noise`.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import multiprocessing
import os
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

from anvil import log
from anvil.errors import AnvilError, ConfigError
from anvil.evaluate.bootstrap import kappa_replicates, resample_indices
from anvil.settings import Settings
from anvil.students.frozen import FrozenEncoder, LinearHead
from eval import probe
from eval.classify import RESULTS_DIR, file_safe, git_provenance
from eval.data import load_rows
from eval.noise import Pool, corrupt_pairs, load_pool
from eval.shift import select_rows

FloatArray = npt.NDArray[np.float32]
FloatArray64 = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Report = dict[str, object]

DATASETS = probe.DATASETS
KS = (50, 100, 200, 400, 800)
CURVE_KS = (10, 25)
"""Extra budgets for gold alone, so a crossing below 50 labels can be located."""
DRAWS = 10
DRAW_SEEDS = tuple(range(201, 201 + DRAWS))
AG_NEWS_ROWS = 3000

C_GRID = probe.C_GRID
FIXED_C = 10.0
"""The pilot's untuned value; the sensitivity rows use it for every condition."""
FOLDS = 5
MAX_ITER = 2000
GTOL = 1e-4
N_RESAMPLES = 1000
SEED = 0

VARIANTS = (
    "gold",
    "override",
    "correct",
    "correct_head_prior",
    "correct_true_matrix",
    "gold_fixed_c",
    "override_fixed_c",
    "correct_fixed_c",
)
NOT_RUN = 255
"""Marks answers of a (variant, k) the design does not have."""

# The bars of the hypotheses, as PLAN.md states them.
A_RANGE = (150.0, 250.0)
B_K = 200
B_GAIN = 0.03
C_KS = (400, 800)
D_BELOW = 100.0

CONTROL_KS = (200, 400, 800)
CONTROL = {"correct": "control_correct", "correct_true_matrix": "control_true_matrix"}

WEIGHTS = (1.0, 0.3, 0.1, 0.03)
"""What an unaudited label may count for beside an audited one, in `--weighted`."""

FINE_TUNED_K = 200
FINE_TUNED = ("teacher", "gold", "override", "correct")

logger = log.get_logger("anvil.eval.audit")


# ----------------------------------------------------------------------- the noise model


def confusion_matrix(
    gold: IntArray, given: IntArray, n_labels: int, prior: npt.ArrayLike | None = None
) -> FloatArray64:
    """P(given label | gold class) from audited pairs, one row per gold class.

    `prior` holds one pseudo-count per row (rows sum to 1; the identity by default, so a class
    nobody audited is taken to be labelled correctly). A row is (counts + prior) / (n + 1).
    """
    pseudo = np.eye(n_labels) if prior is None else np.asarray(prior, dtype=np.float64)
    if pseudo.shape != (n_labels, n_labels) or not np.allclose(pseudo.sum(axis=1), 1.0):
        raise ValueError("the prior must be one distribution over labels per class")
    counts = np.zeros((n_labels, n_labels))
    np.add.at(counts, (gold, given), 1.0)
    out: FloatArray64 = (counts + pseudo) / (counts.sum(axis=1, keepdims=True) + 1)
    return out


def head_prior(gold: IntArray, probabilities: npt.ArrayLike, n_labels: int) -> FloatArray64:
    """The second prior: per gold class, the teacher-trained head's mean prediction over the
    audited inputs of that class (the estimator of Hendrycks et al.), the identity for a class
    without any."""
    p = np.asarray(probabilities, dtype=np.float64)
    out = np.eye(n_labels)
    for g in np.unique(gold).tolist():
        row = p[gold == g].mean(axis=0)
        out[g] = row / row.sum()
    return out


def likelihood(
    labels: IntArray, trusted: npt.NDArray[np.bool_], matrix: FloatArray64
) -> FloatArray64:
    """L[i, g], the probability of input i's label if its true class were g: one-hot where the
    label is trusted, the label's column of `matrix` where it is the teacher's."""
    out = matrix[:, labels].T.copy()
    out[trusted] = np.eye(matrix.shape[0])[labels[trusted]]
    return out


# ------------------------------------------------------------------------------------ head


def objective(
    params: FloatArray64,
    x: FloatArray,
    like: FloatArray,
    c: float,
    weight: FloatArray | None = None,
) -> tuple[float, FloatArray64]:
    """mean_i -log sum_g p(g | x_i) like[i, g] + |W|^2 / (2 c n) and its gradient, for
    `params` = [W; b] of shape (dim + 1, classes), flat. With one-hot `like` it is
    scikit-learn's multinomial logistic regression at the same `C`; `weight` (one per row) is
    its `sample_weight`, and n is then the weights' sum."""
    dim = x.shape[1]
    n = len(x) if weight is None else float(weight.sum())
    v = params.astype(np.float32).reshape(dim + 1, like.shape[1])
    w, b = v[:dim], v[dim]
    z = x @ w + b
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    joint = p * like
    seen = np.maximum(joint.sum(axis=1, keepdims=True), np.finfo(np.float32).tiny)
    residual = (p - joint / seen) / n
    each = -np.log(seen[:, 0], dtype=np.float64)
    if weight is None:
        fit = float(each.mean())
    else:
        residual *= weight[:, None]
        fit = float(each @ weight) / n
    grad = np.vstack([x.T @ residual + w / (c * n), residual.sum(axis=0)])
    loss = fit + float((w * w).sum()) / (2 * c * n)
    return float(loss), grad.ravel().astype(np.float64)


def fit_path(
    x: FloatArray, like: FloatArray64, grid: Sequence[float], row_weight: FloatArray | None = None
) -> list[tuple[FloatArray, FloatArray]]:
    """(weight, bias) at every `C` of the ascending `grid`, each started from the one before
    and the first from zero. A class no label is evidence for gets a bias of minus infinity,
    the limit an unpenalised intercept runs to."""
    from scipy.optimize import minimize  # type: ignore[import-untyped]
    from threadpoolctl import threadpool_limits

    if list(grid) != sorted(grid):
        raise ValueError("the C grid must ascend")
    if len(x) != len(like) or not (like.sum(axis=1) > 0).all():
        raise ValueError("every input needs a label with some probability under some class")
    possible = np.flatnonzero(like.sum(axis=0) > 0)
    evidence = like[:, possible].astype(np.float32)
    dim, n_labels = x.shape[1], like.shape[1]
    params = np.zeros((dim + 1) * len(possible))
    out = []
    # One BLAS thread per fit: the matrices are small and the cells run in parallel.
    with threadpool_limits(1):
        for c in grid:
            params = minimize(
                objective,
                params,
                args=(x, evidence, c, row_weight),
                jac=True,
                method="L-BFGS-B",
                options={"gtol": GTOL, "ftol": 1e-12, "maxiter": MAX_ITER},
            ).x
            v = params.astype(np.float32).reshape(dim + 1, len(possible))
            weight = np.zeros((dim, n_labels), dtype=np.float32)
            bias = np.full(n_labels, -np.inf, dtype=np.float32)
            weight[:, possible], bias[possible] = v[:dim], v[dim]
            out.append((weight, bias))
    return out


def answer(x: FloatArray, head: tuple[FloatArray, FloatArray]) -> IntArray:
    out: IntArray = (x @ head[0] + head[1]).argmax(axis=1)
    return out


# ------------------------------------------------------------------------------- one audit


@dataclass(frozen=True)
class Inputs:
    """What every audit of one dataset shares: embeddings, both label sets as codes and the
    out-of-fold probabilities of a head trained on the teacher's labels."""

    x: FloatArray
    gold: IntArray
    teacher: IntArray
    x_test: FloatArray
    teacher_probabilities: FloatArray
    n_labels: int

    @classmethod
    def load(cls, path: Path) -> Inputs:
        with np.load(path) as f:
            return cls(
                f["x"],
                f["gold"],
                f["teacher"],
                f["x_test"],
                f["teacher_probabilities"],
                int(f["n_labels"]),
            )

    def save(self, path: Path) -> None:
        np.savez(path, **{k: np.asarray(v) for k, v in vars(self).items()})  # type: ignore[arg-type]


def training_set(
    data: Inputs, audited: IntArray, use: str, held: IntArray | None = None
) -> tuple[IntArray, FloatArray64]:
    """(pool rows, their label likelihoods) for one use of the `audited` rows. `held` rows are
    in neither: they are the fold being scored."""
    k = data.n_labels
    kept = np.setdiff1d(audited, held) if held is not None else np.sort(audited)
    if use == "gold":
        return kept, np.eye(k)[data.gold[kept]]
    rows = np.arange(len(data.x))
    if held is not None:
        rows = np.setdiff1d(rows, held)
    trusted = np.isin(rows, kept)
    labels = np.where(trusted, data.gold[rows], data.teacher[rows])
    if use == "override":
        return rows, np.eye(k)[labels]
    g, t = data.gold[kept], data.teacher[kept]
    if use == "correct":
        matrix = confusion_matrix(g, t, k)
    elif use == "correct_head_prior":
        prior = head_prior(g, data.teacher_probabilities[kept], k)
        matrix = confusion_matrix(g, t, k, prior)
    elif use == "correct_true_matrix":
        counts = np.zeros((k, k))
        np.add.at(counts, (data.gold, data.teacher), 1.0)
        matrix = counts / counts.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown use {use!r}")
    return rows, likelihood(labels, trusted, matrix)


def choose_c(data: Inputs, audited: IntArray, use: str, grid: Sequence[float]) -> float:
    """The `C` whose 5-fold answers agree most often with gold on the audited rows; the
    smallest on ties. `audited` is in random order, so position modulo 5 is a random fold."""
    hits = np.zeros(len(grid), dtype=np.int64)
    for fold in range(FOLDS):
        held = audited[np.arange(len(audited)) % FOLDS == fold]
        rows, like = training_set(data, audited, use, held)
        for i, head in enumerate(fit_path(data.x[rows], like, grid)):
            hits[i] += int((answer(data.x[held], head) == data.gold[held]).sum())
    return float(grid[int(hits.argmax())])


def run_cell(data: Inputs, k: int, seed: int) -> dict[str, npt.NDArray[np.generic]]:
    """Every condition of one draw at one budget: its answers on the test rows and its `C`,
    and how far the estimated matrices are from the teacher's true one."""
    audited = np.random.default_rng(seed).permutation(len(data.x))[:k]
    out: dict[str, npt.NDArray[np.generic]] = {}
    chosen: dict[str, float] = {}

    def solve(use: str, c: float, also_fixed: bool) -> None:
        rows, like = training_set(data, audited, use)
        top = max(c, FIXED_C) if also_fixed else c
        grid = [g for g in C_GRID if g <= top]
        heads = fit_path(data.x[rows], like, grid)
        out[use] = answer(data.x_test, heads[grid.index(c)]).astype(np.uint8)
        chosen[use] = c
        if also_fixed:
            fixed = heads[grid.index(FIXED_C)]
            out[f"{use}_fixed_c"] = answer(data.x_test, fixed).astype(np.uint8)
            chosen[f"{use}_fixed_c"] = FIXED_C

    solve("gold", choose_c(data, audited, "gold", C_GRID), True)
    if k in KS:
        solve("override", choose_c(data, audited, "override", C_GRID), True)
        c = choose_c(data, audited, "correct", C_GRID)
        solve("correct", c, True)
        # The same `C`, so these rows change the matrix and nothing else.
        solve("correct_head_prior", c, False)
        solve("correct_true_matrix", c, False)
        g, t = data.gold[audited], data.teacher[audited]
        n = data.n_labels
        counts = np.zeros((n, n))
        np.add.at(counts, (data.gold, data.teacher), 1.0)
        true = counts / counts.sum(axis=1, keepdims=True)
        share = counts.sum(axis=1) / counts.sum()
        prior = head_prior(g, data.teacher_probabilities[audited], n)
        for name, matrix in (
            ("identity", confusion_matrix(g, t, n)),
            ("head", confusion_matrix(g, t, n, prior)),
        ):
            distance = 0.5 * np.abs(matrix - true).sum(axis=1) @ share
            out[f"distance_{name}"] = np.array(distance)
    out["c"] = np.array([chosen.get(v, np.nan) for v in VARIANTS])
    return out


def run_control_cell(data: Inputs, k: int, seed: int) -> dict[str, npt.NDArray[np.generic]]:
    """The correction on the same audit, with the teacher's mistakes dealt to random inputs of
    the same gold class (`eval.noise.corrupt_pairs`): the same confusion matrix, but noise that
    really depends on the class alone, which is what the correction assumes."""
    names = [str(c) for c in range(data.n_labels)]
    moved = corrupt_pairs(
        [names[g] for g in data.gold.tolist()], [names[t] for t in data.teacher.tolist()], seed
    )
    dealt = replace(data, teacher=np.array([int(t) for t in moved], dtype=np.int64))
    audited = np.random.default_rng(seed).permutation(len(data.x))[:k]
    c = choose_c(dealt, audited, "correct", C_GRID)
    grid = [g for g in C_GRID if g <= c]
    out: dict[str, npt.NDArray[np.generic]] = {}
    for use, name in CONTROL.items():
        rows, like = training_set(dealt, audited, use)
        head = fit_path(data.x[rows], like, grid)[-1]
        out[name] = answer(data.x_test, head).astype(np.uint8)
    return out


def row_weights(rows: IntArray, audited: IntArray, weight: float) -> FloatArray:
    """1 for an audited row, `weight` for one that keeps the teacher's label."""
    return np.where(np.isin(rows, audited), 1.0, weight).astype(np.float32)


def run_weighted_cell(data: Inputs, k: int, seed: int) -> dict[str, npt.NDArray[np.generic]]:
    """The correction on the same audit with a teacher's label counting for less than an audited
    one. The weight and `C` are chosen together by the main run's rule, 5-fold agreement with
    gold on the audited rows; ties go to the larger weight, then the smaller `C`."""
    audited = np.random.default_rng(seed).permutation(len(data.x))[:k]
    hits = np.zeros((len(WEIGHTS), len(C_GRID)), dtype=np.int64)
    for fold in range(FOLDS):
        held = audited[np.arange(k) % FOLDS == fold]
        rows, like = training_set(data, audited, "correct", held)
        for i, weight in enumerate(WEIGHTS):
            path = fit_path(data.x[rows], like, C_GRID, row_weights(rows, audited, weight))
            for j, head in enumerate(path):
                hits[i, j] += int((answer(data.x[held], head) == data.gold[held]).sum())
    i, j = divmod(int(hits.argmax()), len(C_GRID))
    rows, like = training_set(data, audited, "correct")
    weights = row_weights(rows, audited, WEIGHTS[i])
    head = fit_path(data.x[rows], like, C_GRID[: j + 1], weights)[-1]
    return {
        "correct_weighted": answer(data.x_test, head).astype(np.uint8),
        "weight": np.array(WEIGHTS[i]),
        "c": np.array(C_GRID[j]),
    }


def _work(job: tuple[str, str, int, int]) -> None:
    folder, kind, k, seed = Path(job[0]), job[1], job[2], job[3]
    path = folder / f"cell-{k}-{seed}.npz"
    if path.exists():
        return
    run = {"audit": run_cell, "control": run_control_cell, "weighted": run_weighted_cell}[kind]
    cell = run(Inputs.load(folder / "inputs.npz"), k, seed)
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **cell)  # type: ignore[arg-type]
    partial.replace(path)


def _workers(jobs: int) -> int:
    return max(1, min(jobs, os.cpu_count() or 1))


def run_cells(
    data: Inputs, cache: Path, workers: int, kind: str = "audit", ks: Sequence[int] = ()
) -> dict[tuple[int, int], Path]:
    """Every (budget, draw), in parallel processes, cached so an interrupted run resumes. The
    cache is keyed by the inputs, the settings and the code that computes a cell."""
    h = hashlib.sha256(repr((C_GRID, FIXED_C, FOLDS, MAX_ITER, GTOL, KS)).encode())
    code = (confusion_matrix, head_prior, likelihood, objective, fit_path, answer)
    cell = {
        "audit": (run_cell,),
        "control": (run_control_cell, corrupt_pairs),
        "weighted": (run_weighted_cell, row_weights),
    }[kind]
    for part in (*code, training_set, choose_c, *cell):
        h.update(inspect.getsource(part).encode())
    if kind == "weighted":
        h.update(repr(WEIGHTS).encode())
    for value in vars(data).values():
        h.update(np.ascontiguousarray(value).tobytes())
    folder = cache / h.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    data.save(folder / "inputs.npz")
    jobs = [(str(folder), kind, k, seed) for k in ks or (*CURVE_KS, *KS) for seed in DRAW_SEEDS]
    if workers == 1:
        for job in jobs:
            _work(job)
    else:
        # Spawned, not forked: the parent has PyTorch's thread pool running.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            for done, _ in enumerate(pool.map(_work, jobs), start=1):
                if done % DRAWS == 0:
                    logger.info("audited", extra={"cells": done, "of": len(jobs)})
    return {(k, seed): folder / f"cell-{k}-{seed}.npz" for _, _, k, seed in jobs}


# -------------------------------------------------------------------------------- analysis


def crossing(ks: Sequence[int], gap: npt.ArrayLike) -> FloatArray64:
    """Where a curve first reaches zero from below, per column of `gap` (one row per budget):
    log-linear between the two budgets around it, 0 if it starts at or above zero and infinity
    if it never gets there."""
    y = np.atleast_2d(np.asarray(gap, dtype=np.float64).T).T
    out = np.full(y.shape[1], np.inf)
    for j in range(y.shape[1]):
        reached = np.flatnonzero(y[:, j] >= 0)
        if not len(reached):
            continue
        i = int(reached[0])
        if i == 0:
            out[j] = 0.0
            continue
        share = -y[i - 1, j] / (y[i, j] - y[i - 1, j])
        out[j] = math.exp(math.log(ks[i - 1]) + share * math.log(ks[i] / ks[i - 1]))
    return out


def _interval(estimate: float, replicates: FloatArray64) -> dict[str, float]:
    low, high = np.percentile(replicates, [2.5, 97.5])
    return {"estimate": float(estimate), "low": float(low), "high": float(high)}


def _located(ks: Sequence[int], estimate: float, replicates: FloatArray64) -> Report:
    """A crossing with its interval as text-safe values: a budget, or `<k` / `>k` where it lies
    outside the budgets tried. Percentiles are order statistics, since some may be infinite."""

    def shown(value: float) -> float | str:
        if value == 0:
            return f"<{ks[0]}"
        return f">{ks[-1]}" if math.isinf(value) else float(value)

    low, high = np.percentile(replicates, [2.5, 97.5], method="inverted_cdf")
    return {"estimate": shown(estimate), "low": shown(float(low)), "high": shown(float(high))}


@dataclass(frozen=True)
class Scores:
    """Kappa with gold of every reference and every (use, budget) with its resampled values.
    One set of resampled test rows and one of draws serve them all, so differences pair."""

    test_rows: int
    ks: list[int]
    references: dict[str, tuple[float, FloatArray64]]
    draws: dict[tuple[str, int], list[float]]
    mean: dict[tuple[str, int], float]
    resampled: dict[tuple[str, int], FloatArray64]

    def minus(self, a: tuple[str, int], b: tuple[str, int]) -> dict[str, float]:
        return _interval(self.mean[a] - self.mean[b], self.resampled[a] - self.resampled[b])


def score(saved: Mapping[str, npt.NDArray[np.generic]], fresh_only: bool = False) -> Scores:
    """`saved["answers"]` has shape (use, budget, draw, test row)."""
    keep = np.ones(len(saved["gold"]), dtype=bool)
    if fresh_only:
        keep = ~saved["near_duplicate"].astype(bool)
    gold = saved["gold"].astype(np.int64)[keep]
    answers = saved["answers"][..., keep]
    ks = [int(k) for k in saved["ks"]]
    variants = [str(v) for v in saved["variants"]]
    n_labels = len(saved["labels"])
    n_draws = answers.shape[2]
    rows = np.vstack([np.arange(len(gold)), resample_indices(len(gold), N_RESAMPLES, SEED)])
    draws = np.random.default_rng(SEED + 1).integers(0, n_draws, (N_RESAMPLES, n_draws))

    def scored(codes: npt.NDArray[np.generic]) -> tuple[float, FloatArray64]:
        values = kappa_replicates(gold, codes.astype(np.int64), n_labels, rows)
        return float(values[0]), values[1:]  # row 0 is the full sample

    each: dict[tuple[str, int], list[float]] = {}
    resampled: dict[tuple[str, int], FloatArray64] = {}
    for i, variant in enumerate(variants):
        for j, k in enumerate(ks):
            if (answers[i, j] == NOT_RUN).all():
                continue
            got = [scored(answers[i, j, d]) for d in range(n_draws)]
            each[variant, k] = [e for e, _ in got]
            by_draw = np.stack([r for _, r in got])
            resampled[variant, k] = by_draw[draws.T, np.arange(N_RESAMPLES)].mean(axis=0)
    return Scores(
        len(gold),
        ks,
        {name: scored(saved[name][keep]) for name in ("teacher_only", "gold_2000")},
        each,
        {key: float(np.mean(v)) for key, v in each.items()},
        resampled,
    )


def analyse(saved: Mapping[str, npt.NDArray[np.generic]], fresh_only: bool = False) -> Report:
    """Every cell, difference and crossing from the committed answers."""
    s = score(saved, fresh_only)
    ks, each, mean, mean_r = s.ks, s.draws, s.mean, s.resampled
    teacher, teacher_r = s.references["teacher_only"]

    cells: list[Report] = []
    for variant, k in each:
        alone = "gold_fixed_c" if variant.endswith("_fixed_c") else "gold"
        key = (variant, k)
        cell: Report = {
            "use": variant,
            "k": k,
            "kappa": _interval(mean[key], mean_r[key]),
            "sd_over_draws": float(np.std(each[key], ddof=1)),
            "draws": each[key],
            "minus_teacher_only": _interval(mean[key] - teacher, mean_r[key] - teacher_r),
        }
        if variant != alone:
            cell["minus_gold_alone"] = s.minus(key, (alone, k))
        if variant.startswith("correct_") and variant != "correct_fixed_c":
            cell["minus_correct"] = s.minus(key, ("correct", k))
        cells.append(cell)

    exchange: Report = {}
    for alone in ("gold", "gold_fixed_c"):
        gap = np.array([mean[alone, k] - teacher for k in ks])
        gap_r = np.array([mean_r[alone, k] - teacher_r for k in ks])
        exchange[alone] = _located(ks, float(crossing(ks, gap)[0]), crossing(ks, gap_r))
    stops: Report = {}
    shared = [k for k in ks if ("correct", k) in each]
    for variant in ("override", "correct", "override_fixed_c", "correct_fixed_c"):
        alone = "gold_fixed_c" if variant.endswith("_fixed_c") else "gold"
        gap = np.array([mean[alone, k] - mean[variant, k] for k in shared])
        gap_r = np.array([mean_r[alone, k] - mean_r[variant, k] for k in shared])
        stops[variant] = _located(shared, float(crossing(shared, gap)[0]), crossing(shared, gap_r))
    return {
        "test_rows": s.test_rows,
        "references": {name: _interval(*value) for name, value in s.references.items()},
        "cells": cells,
        "exchange_rate": exchange,
        "teacher_stops_helping": stops,
    }


def _cell(analysis: Mapping[str, object], use: str, k: int) -> Mapping[str, Mapping[str, float]]:
    cells = analysis["cells"]
    assert isinstance(cells, list)
    found: Mapping[str, Mapping[str, float]] = next(
        c for c in cells if c["use"] == use and c["k"] == k
    )
    return found


def verdicts(name: str, analysis: Mapping[str, object]) -> list[Report]:
    """Each hypothesis this dataset decides. A difference "is there" when its interval lies
    above zero; an exchange rate outside the budgets tried counts as below or above them."""
    rate = analysis["exchange_rate"]["gold"]  # type: ignore[index]
    value = rate["estimate"]
    if isinstance(value, str):
        value = 0.0 if value.startswith("<") else math.inf
    if name == "banking77":
        cell = _cell(analysis, "correct", B_K)
        gains = {k: cell[k] for k in ("minus_teacher_only", "minus_gold_alone")}
        late = {
            f"{use}@{k}": _cell(analysis, use, k)["minus_gold_alone"]
            for use in ("override", "correct")
            for k in C_KS
        }
        return [
            {"id": "a", "held": A_RANGE[0] <= value <= A_RANGE[1], "measured": rate},
            {
                "id": "b",
                "held": all(g["estimate"] >= B_GAIN for g in gains.values()),
                "measured": gains,
            },
            {"id": "c", "held": all(d["low"] <= 0 for d in late.values()), "measured": late},
        ]
    diffs = {f"correct@{k}": _cell(analysis, "correct", k)["minus_gold_alone"] for k in KS}
    held = value < D_BELOW and all(d["low"] <= 0 for d in diffs.values())
    return [{"id": "d", "held": held, "measured": {"exchange_rate": rate, **diffs}}]


# ------------------------------------------------------------------------------------- run


@dataclass(frozen=True)
class Test:
    __test__ = False  # not a pytest class

    ids: list[str]
    texts: list[str]
    gold: list[str]
    near_duplicate: npt.NDArray[np.bool_]


def test_rows(name: str, pool: Pool) -> Test:
    """Banking77's 3,079 distinct test rows, or a seeded 3,000 of AG News's 7,600 (whose near
    duplicates of the pool are not looked for)."""
    if name == "banking77":
        full = probe.test_set(name, pool)
        return Test(full.ids, full.texts, full.gold, full.near_duplicate)
    cfg = probe.AG_NEWS_TEST.model_copy(update={"size": AG_NEWS_ROWS, "seed": SEED})
    ids, texts, gold = select_rows(cfg, *load_rows(cfg.ref()))
    return Test(ids, texts, gold, np.zeros(len(ids), dtype=bool))


test_rows.__test__ = False  # type: ignore[attr-defined]


def committed_head(name: str, teacher: str) -> tuple[LinearHead, float]:
    """M14's head on all 2,000 labels of `teacher`, and the `C` it was fitted at."""
    folder = RESULTS_DIR / f"probe-{name}-{file_safe(teacher)}"
    if not (folder / "head.npz").exists():
        raise ConfigError(f"{folder}/head.npz is missing; run `make eval-probe` first")
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    return LinearHead.load(folder / "head.npz"), float(report["head"]["c"])


def _codes(labels: Sequence[str], names: Sequence[str]) -> IntArray:
    index = {n: i for i, n in enumerate(names)}
    return np.array([index[lab] for lab in labels], dtype=np.int64)


def out_of_fold(
    x: FloatArray, labels: IntArray, n_labels: int, c: float
) -> tuple[FloatArray, IntArray]:
    """For each pool row, the class probabilities of a head trained on the other folds' labels;
    and the answers of a head on all of them, to check this solver against the committed one."""
    folds = np.random.default_rng(SEED).permutation(len(x)) % FOLDS
    grid = [g for g in C_GRID if g <= c]
    out = np.zeros((len(x), n_labels), dtype=np.float32)
    like = np.eye(n_labels)[labels]
    for fold in range(FOLDS):
        held = folds == fold
        weight, bias = fit_path(x[~held], like[~held], grid)[-1]
        z = x[held] @ weight + bias
        p = np.exp(z - z.max(axis=1, keepdims=True))
        out[held] = p / p.sum(axis=1, keepdims=True)
    return out, answer(x, fit_path(x, like, grid)[-1])


@dataclass(frozen=True)
class Prepared:
    pool: Pool
    test: Test
    data: Inputs
    teacher_head: LinearHead
    solver_agreement: float


def prepare(name: str, encoder: FrozenEncoder, settings: Settings) -> Prepared:
    pool = load_pool(name, settings)
    names = pool.spec.label_names
    if len(names) >= NOT_RUN:
        raise ConfigError(f"{name} has {len(names)} labels; answers are stored in one byte")
    embed = probe.Embedder(encoder, settings.home / "eval" / "probe")
    length = pool.spec.student.max_length
    x, _ = embed([it.text for it, _ in pool.pool], length)
    test = test_rows(name, pool)
    x_test, _ = embed(test.texts, length)
    gold, teacher = _codes(pool.pool_gold, names), _codes(pool.pool_teacher, names)
    teacher_head, c = committed_head(name, pool.teacher_model)
    probabilities, refit = out_of_fold(x, teacher, len(names), c)
    same = float(np.mean(refit == _codes(teacher_head.predict(x), names)))
    data = Inputs(x, gold, teacher, x_test, probabilities, len(names))
    return Prepared(pool, test, data, teacher_head, same)


def run_dataset(
    name: str, encoder: FrozenEncoder, settings: Settings, workers: int
) -> tuple[Report, dict[str, npt.NDArray[np.generic]]]:
    ready = prepare(name, encoder, settings)
    pool, test, data = ready.pool, ready.test, ready.data
    names = pool.spec.label_names
    gold_head, _ = committed_head(name, "gold")
    cells = run_cells(data, settings.home / "eval" / "audit", workers)

    ks = (*CURVE_KS, *KS)
    answers = np.full((len(VARIANTS), len(ks), DRAWS, len(test.ids)), NOT_RUN, dtype=np.uint8)
    chosen = np.full((len(VARIANTS), len(ks), DRAWS), np.nan)
    distance = np.full((2, len(ks), DRAWS), np.nan)
    for (k, seed), path in cells.items():
        j, d = ks.index(k), DRAW_SEEDS.index(seed)
        with np.load(path) as cell:
            chosen[:, j, d] = cell["c"]
            for i, variant in enumerate(VARIANTS):
                if variant in cell:
                    answers[i, j, d] = cell[variant]
            if k in KS:
                distance[:, j, d] = cell["distance_identity"], cell["distance_head"]
    saved: dict[str, npt.NDArray[np.generic]] = {
        "answers": answers,
        "variants": np.array(VARIANTS),
        "ks": np.array(ks),
        "draw_seeds": np.array(DRAW_SEEDS),
        "c": chosen,
        "matrix_distance": distance,
        "gold": _codes(test.gold, names).astype(np.uint8),
        "ids": np.array(test.ids),
        "near_duplicate": test.near_duplicate,
        "teacher_only": _codes(ready.teacher_head.predict(data.x_test), names).astype(np.uint8),
        "gold_2000": _codes(gold_head.predict(data.x_test), names).astype(np.uint8),
        "labels": np.array(names),
    }
    context: Report = {
        "source": {
            "dataset": name,
            "sample_sha256": pool.data.sha256,
            "teacher_model": pool.teacher_model,
            "student_model": f"{probe.ENCODER} (frozen, linear head)",
            "encoder_revision": probe.REVISION,
            "max_length": pool.spec.student.max_length,
        },
        "pool": {
            "n": len(data.x),
            "teacher_wrong": int((data.gold != data.teacher).sum()),
            "solver_agreement_with_committed_head": ready.solver_agreement,
        },
        "design": {
            "ks": list(KS),
            "gold_alone_also_at": list(CURVE_KS),
            "draw_seeds": list(DRAW_SEEDS),
            "c_grid": list(C_GRID),
            "fixed_c": FIXED_C,
            "folds": FOLDS,
            "n_resamples": N_RESAMPLES,
        },
    }
    return context, saved


def build_report(
    context: Mapping[str, object], saved: Mapping[str, npt.NDArray[np.generic]]
) -> Report:
    """The whole report from the committed answers and the run's context."""
    name = context["source"]["dataset"]  # type: ignore[index]
    everything = analyse(saved)
    report: Report = {**context, "analysis": everything}
    if saved["near_duplicate"].any():
        report["without_near_duplicates"] = analyse(saved, fresh_only=True)
    ks = [int(k) for k in saved["ks"]]
    variants = [str(v) for v in saved["variants"]]
    chosen = saved["c"].astype(np.float64)
    report["chosen_c"] = {
        use: {str(k): sorted(chosen[variants.index(use), ks.index(k)].tolist()) for k in KS}
        for use in ("gold", "override", "correct")
    }
    distance = saved["matrix_distance"].astype(np.float64)
    report["matrix_distance"] = {
        prior: {str(k): float(distance[i, ks.index(k)].mean()) for k in KS}
        for i, prior in enumerate(("identity", "head"))
    }
    report["hypotheses"] = verdicts(str(name), everything)
    return report


# ---------------------------------------------------------- the control: class-level noise


def _main_run(ready: Prepared, name: str) -> tuple[Path, dict[str, npt.NDArray[np.generic]]]:
    """The main run's folder and committed answers, checked to be on the same rows and audits."""
    folder = RESULTS_DIR / f"audit-{name}-{file_safe(ready.pool.teacher_model)}"
    if not (folder / "answers.npz").exists():
        raise ConfigError(f"{folder}/answers.npz is missing; run `python -m eval.audit` first")
    with np.load(folder / "answers.npz") as f:
        main = dict(f)
    if main["ids"].tolist() != ready.test.ids or main["draw_seeds"].tolist() != list(DRAW_SEEDS):
        raise ConfigError(f"{folder} was scored on other test rows or audits")
    return folder, main


def run_control(
    name: str, encoder: FrozenEncoder, settings: Settings, workers: int
) -> tuple[Report, dict[str, npt.NDArray[np.generic]]]:
    """`run_control_cell` on the main run's audits, stacked with its committed answers."""
    ready = prepare(name, encoder, settings)
    folder, main = _main_run(ready, name)
    cache = settings.home / "eval" / "audit"
    cells = run_cells(ready.data, cache, workers, "control", CONTROL_KS)
    shape = (len(CONTROL), len(CONTROL_KS), DRAWS, len(ready.test.ids))
    answers = np.zeros(shape, dtype=np.uint8)
    for (k, seed), path in cells.items():
        with np.load(path) as cell:
            for i, use in enumerate(CONTROL.values()):
                answers[i, CONTROL_KS.index(k), DRAW_SEEDS.index(seed)] = cell[use]
    report: Report = {
        "source": {"dataset": name, "teacher_model": ready.pool.teacher_model, "run": folder.name}
    }
    return report, {**main, "control": answers}


def control_report(saved: Mapping[str, npt.NDArray[np.generic]]) -> Report:
    """The correction on the teacher's own labels and on the same confusions dealt to random
    inputs, each against gold alone and against each other, on the same audits."""
    main_ks = saved["ks"].tolist()
    variants = saved["variants"].tolist()
    mine = ("gold", "correct", "correct_true_matrix")
    at = [main_ks.index(k) for k in CONTROL_KS]
    real = saved["answers"][[variants.index(v) for v in mine]][:, at]
    s = score(
        {
            **saved,
            "answers": np.concatenate([real, saved["control"]]),
            "variants": np.array([*mine, *CONTROL.values()]),
            "ks": np.array(CONTROL_KS),
        }
    )
    rows: list[Report] = []
    for k in CONTROL_KS:
        for use, name in CONTROL.items():
            rows.append(
                {
                    "k": k,
                    "use": use,
                    "gold_alone": _interval(s.mean["gold", k], s.resampled["gold", k]),
                    "real_minus_gold_alone": s.minus((use, k), ("gold", k)),
                    "control": _interval(s.mean[name, k], s.resampled[name, k]),
                    "control_minus_gold_alone": s.minus((name, k), ("gold", k)),
                    "control_minus_real": s.minus((name, k), (use, k)),
                }
            )
    late = [r for r in rows if r["k"] in C_KS and r["use"] == "correct"]
    held = all(
        r["control_minus_gold_alone"]["high"] >= 0 and r["control_minus_real"]["low"] > 0  # type: ignore[index]
        for r in late
    )
    return {"test_rows": s.test_rows, "rows": rows, "prediction_held": held}


# ---------------------------------------------------------- how much a teacher's label counts


def run_weighted(
    name: str, encoder: FrozenEncoder, settings: Settings, workers: int
) -> tuple[Report, dict[str, npt.NDArray[np.generic]]]:
    """`run_weighted_cell` on the main run's audits, stacked with its committed answers."""
    ready = prepare(name, encoder, settings)
    folder, main = _main_run(ready, name)
    cells = run_cells(ready.data, settings.home / "eval" / "audit", workers, "weighted", KS)
    answers = np.zeros((len(KS), DRAWS, len(ready.test.ids)), dtype=np.uint8)
    chosen = np.zeros((2, len(KS), DRAWS))
    for (k, seed), path in cells.items():
        j, d = KS.index(k), DRAW_SEEDS.index(seed)
        with np.load(path) as cell:
            answers[j, d] = cell["correct_weighted"]
            chosen[:, j, d] = cell["weight"], cell["c"]
    source = {"dataset": name, "teacher_model": ready.pool.teacher_model, "run": folder.name}
    return {"source": source, "weights": list(WEIGHTS)}, {
        **main,
        "weighted": answers,
        "weighted_choice": chosen,
    }


def weighted_report(saved: Mapping[str, npt.NDArray[np.generic]]) -> Report:
    """The weighted correction against gold alone and the unweighted one, on the same audits."""
    main_ks = saved["ks"].tolist()
    variants = saved["variants"].tolist()
    mine = ("gold", "correct")
    real = saved["answers"][[variants.index(v) for v in mine]][:, [main_ks.index(k) for k in KS]]
    s = score(
        {
            **saved,
            "answers": np.concatenate([real, saved["weighted"][None]]),
            "variants": np.array([*mine, "weighted"]),
            "ks": np.array(KS),
        }
    )
    rows: list[Report] = [
        {
            "k": k,
            "gold_alone": _interval(s.mean["gold", k], s.resampled["gold", k]),
            "weighted": _interval(s.mean["weighted", k], s.resampled["weighted", k]),
            "weighted_minus_gold_alone": s.minus(("weighted", k), ("gold", k)),
            "weighted_minus_correct": s.minus(("weighted", k), ("correct", k)),
            "chosen_weights": sorted(saved["weighted_choice"][0, j].tolist()),
            "chosen_c": sorted(saved["weighted_choice"][1, j].tolist()),
        }
        for j, k in enumerate(KS)
    ]
    late = [r["weighted_minus_gold_alone"] for r in rows if r["k"] in C_KS]
    held = all(d["high"] >= 0 for d in late)  # type: ignore[index]
    return {"test_rows": s.test_rows, "rows": rows, "prediction_held": held}


# ----------------------------------------------------------------- the fine-tuned student


def _train_fine_tuned(job: tuple[str, str]) -> Report:
    """One fine-tuned MiniLM in its own process, on one thread."""
    import torch

    from anvil.spec import StudentSpec
    from anvil.students.encoder import EncoderClassifier
    from anvil.train.loop import TrainConfig, fit

    folder, use = Path(job[0]), job[1]
    torch.set_num_threads(1)
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    with np.load(folder / f"{use}.npz") as f:
        rows, like = f["rows"], torch.from_numpy(f["like"].astype(np.float32))
    spec = StudentSpec.model_validate(task["student"])
    texts = [task["texts"][i] for i in rows.tolist()]
    student = EncoderClassifier.build(spec, task["labels"], texts)

    def loss_fn(model: torch.nn.Module, idx: list[int]) -> torch.Tensor:
        log_p = torch.log_softmax(model(**student.encode([texts[i] for i in idx])).logits, dim=1)
        seen = torch.logsumexp(log_p + torch.log(like[idx]), dim=1)
        return -seen.mean()

    started = time.perf_counter()
    config = TrainConfig.from_student(spec)
    per_epoch = math.ceil(len(texts) / spec.batch_size)
    epochs = max(spec.epochs, math.ceil((spec.min_steps or 0) / per_epoch))
    result = fit(
        student.model,
        len(texts),
        loss_fn,
        TrainConfig(**{**vars(config), "epochs": epochs, "patience": None}),
    )
    seconds = time.perf_counter() - started
    return {
        "use": use,
        "train_rows": len(texts),
        "steps": result.steps,
        "train_seconds": round(seconds, 1),
        "answers": student.predict(task["test_texts"]),
    }


def run_fine_tuned(name: str, settings: Settings, workers: int) -> Report:
    """Does the ordering depend on the encoder being frozen? One draw at k = 200 with the
    fine-tuned MiniLM of `eval-noise` (seed 0). One draw, so the interval is over test rows
    only and says nothing about the spread over audits."""
    from eval.classify import _pair_stats
    from eval.frontier import load_frontier_config

    pool = load_pool(name, settings)
    names = pool.spec.label_names
    test = test_rows(name, pool)
    gold, teacher = _codes(pool.pool_gold, names), _codes(pool.pool_teacher, names)
    blank = np.zeros((len(gold), 1), dtype=np.float32)
    data = Inputs(blank, gold, teacher, blank, blank, len(names))
    audited = np.random.default_rng(DRAW_SEEDS[0]).permutation(len(gold))[:FINE_TUNED_K]
    folder = settings.home / "eval" / "audit" / f"fine-tuned-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    student = load_frontier_config().student
    task = {
        "student": student.model_dump(),
        "labels": names,
        "texts": [it.text for it, _ in pool.pool],
        "test_texts": test.texts,
    }
    (folder / "task.json").write_text(json.dumps(task), encoding="utf-8")
    for use in FINE_TUNED:
        if use == "teacher":
            rows, like = np.arange(len(gold)), np.eye(len(names))[teacher]
        else:
            rows, like = training_set(data, audited, use)
        np.savez(folder / f"{use}.npz", rows=rows, like=like)
    jobs = [(str(folder), use) for use in FINE_TUNED]
    if workers == 1:
        runs = [_train_fine_tuned(job) for job in jobs]
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context) as executor:
            runs = list(executor.map(_train_fine_tuned, jobs))
    by_use = {str(r["use"]): [str(a) for a in r["answers"]] for r in runs}  # type: ignore[attr-defined]
    for run in runs:
        use = str(run["use"])
        run["vs_gold"] = _pair_stats(test.gold, by_use[use], N_RESAMPLES, SEED)
        if use != "teacher":
            run["minus_teacher_only"] = probe.paired(test.gold, by_use[use], by_use["teacher"])
        if use in ("override", "correct"):
            run["minus_gold_alone"] = probe.paired(test.gold, by_use[use], by_use["gold"])
    return {
        "source": {
            "dataset": name,
            "sample_sha256": pool.data.sha256,
            "teacher_model": pool.teacher_model,
            "student_model": student.model,
        },
        "k": FINE_TUNED_K,
        "draw_seed": DRAW_SEEDS[0],
        "student": student.model_dump(),
        "threads_per_training": 1,
        "test_ids": test.ids,
        "gold": test.gold,
        "runs": runs,
    }


def _write(out: Path, report: Report, meta: Report) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")


def _summary(name: str, report: Report) -> str:
    rate = report["analysis"]["exchange_rate"]["gold"]  # type: ignore[index]
    marks = report["hypotheses"]
    assert isinstance(marks, list)
    said = ", ".join(f"({m['id']}) {'held' if m['held'] else 'failed'}" for m in marks)
    shown = [v if isinstance(v, str) else f"{v:.0f}" for v in rate.values()]
    return f"{name}: 2,000 teacher labels = {shown[0]} gold [{shown[1]}, {shown[2]}]; {said}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.audit", description=__doc__)
    parser.add_argument("datasets", nargs="*", default=list(DATASETS))
    parser.add_argument(
        "--answers", type=Path, help="re-run the analysis from a committed answers.npz"
    )
    parser.add_argument(
        "--fine-tuned", action="store_true", help="one draw with the fine-tuned MiniLM instead"
    )
    parser.add_argument(
        "--control",
        action="store_true",
        help="the correction on the teacher's confusions dealt to random inputs instead",
    )
    parser.add_argument(
        "--weighted",
        action="store_true",
        help="the correction with the teacher's labels counting for less instead",
    )
    parser.add_argument("--workers", type=int, default=_workers(4))
    args = parser.parse_args(argv)
    unknown = sorted(set(args.datasets) - set(DATASETS))
    if unknown:
        parser.error(f"unknown dataset {unknown[0]!r}; use {' or '.join(DATASETS)}")
    settings = Settings.from_env()
    log.configure(settings.log_level)
    shown = " ".join(argv if argv is not None else sys.argv[1:])
    command = f"python -m eval.audit {shown}".rstrip()
    provenance = git_provenance()
    try:
        if args.answers is not None:
            old = args.answers.parent / "report.json"
            if not args.answers.is_file() or not old.is_file():
                raise ConfigError(f"{args.answers} needs the report.json of its run beside it")
            before = json.loads(old.read_text(encoding="utf-8"))
            context = {k: before[k] for k in ("source", "pool", "design")}
            with np.load(args.answers) as f:
                report = build_report(context, dict(f))
            old.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
            print(_summary(before["source"]["dataset"], report))  # noqa: T201 - final summary
            return 0
        if args.fine_tuned:
            for name in args.datasets:
                started = time.perf_counter()
                report = run_fine_tuned(name, settings, args.workers)
                model = str(report["source"]["teacher_model"])  # type: ignore[index]
                out = RESULTS_DIR / f"audit-minilm-{name}-{file_safe(model)}"
                wall = time.perf_counter() - started
                _write(out, report, probe._meta(command, provenance, model, wall))
                print(f"{name}: {out}")  # noqa: T201 - the final summary
            return 0
        encoder = FrozenEncoder.load(probe.ENCODER, 256, probe.REVISION)
        for name in args.datasets if args.control else ():
            started = time.perf_counter()
            context, saved = run_control(name, encoder, settings, args.workers)
            report = {**context, **control_report(saved)}
            model = str(context["source"]["teacher_model"])  # type: ignore[index]
            out = RESULTS_DIR / f"audit-control-{name}-{file_safe(model)}"
            wall = time.perf_counter() - started
            _write(out, report, probe._meta(command, provenance, model, wall))
            np.savez_compressed(out / "answers.npz", control=saved["control"])
            held = "held" if report["prediction_held"] else "failed"
            print(f"{name}: the control's prediction {held}; {out}")  # noqa: T201 - summary
        for name in args.datasets if args.weighted else ():
            started = time.perf_counter()
            context, saved = run_weighted(name, encoder, settings, args.workers)
            report = {**context, **weighted_report(saved)}
            model = str(context["source"]["teacher_model"])  # type: ignore[index]
            out = RESULTS_DIR / f"audit-weighted-{name}-{file_safe(model)}"
            wall = time.perf_counter() - started
            _write(out, report, probe._meta(command, provenance, model, wall))
            np.savez_compressed(
                out / "answers.npz",
                weighted=saved["weighted"],
                weighted_choice=saved["weighted_choice"],
            )
            held = "held" if report["prediction_held"] else "failed"
            print(f"{name}: the weighted prediction {held}; {out}")  # noqa: T201 - summary
        for name in () if args.control or args.weighted else args.datasets:
            started = time.perf_counter()
            context, saved = run_dataset(name, encoder, settings, args.workers)
            report = build_report(context, saved)
            model = str(context["source"]["teacher_model"])  # type: ignore[index]
            out = RESULTS_DIR / f"audit-{name}-{file_safe(model)}"
            meta = probe._meta(command, provenance, model, time.perf_counter() - started)
            meta["workers"] = args.workers
            _write(out, report, meta)
            np.savez_compressed(out / "answers.npz", **saved)  # type: ignore[arg-type]
            print(_summary(name, report))  # noqa: T201 - the final summary
    except AnvilError as exc:
        print(f"error: {exc}", file=sys.stderr)  # noqa: T201 - the CLI's error line
        return exc.exit_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
