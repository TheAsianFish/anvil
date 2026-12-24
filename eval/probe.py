"""`make eval-probe`: does fine-tuning earn its cost at 2,000 labels?

A third student for the M8 datasets: `all-MiniLM-L6-v2` frozen at a pinned revision, with a
linear head fitted on the same 2,000 pool labels the fine-tuned students were trained on, once
under gold and once under the committed `qwen2.5:3b` labels (`eval/labels/`, no Ollama needed).
The hypotheses were committed in PLAN.md (evolution round 3, M14) before this file existed;
`verdicts` marks each one from the numbers and the bars below are theirs.

What is a confirmation and what is a replication: a pilot saw the held-out ids, so the results
there are replications. The probe had never been scored on an official test split, so those are
the confirmation. On Banking77's the comparison is paired, against the logits of the served
ModernBERT that `make eval-shift` committed (`scores.npz`, the same 3,079 distinct rows).

Rules fixed before the run:

- the head is multinomial logistic regression; its regularisation is the `C_GRID` value with the
  best 5-fold agreement on the training labels (ties go to the stronger regularisation), so
  neither the held-out nor the test rows choose anything;
- every fit is convex, so a head seed would change nothing; the spread reported is over five
  fresh 2,000-row gold draws of the official train split;
- a paired interval that includes zero is "no difference detected".

Outside rows (Banking77's test split, accuracy): MTEB's protocol for this encoder and revision
with the sampling code and seed of the version that published it, compared fit by fit; and 10, 30
and all examples per intent beside Casanueva et al. (2020), Table 3.

Raw output: `eval/results/probe-<dataset>-<teacher>/` (`report.json`, `meta.json`, `logits.npz`
with the held-out and test logits, `head.npz` with the head). Embeddings are cached under
`$ANVIL_HOME/eval/probe/`, so a second run takes no encoder time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from anvil import __version__, log
from anvil.calibrate import THRESHOLD_TOLERANCE, softmax
from anvil.errors import AnvilError, ConfigError
from anvil.evaluate.bootstrap import bootstrap_ci, bootstrap_difference_ci
from anvil.evaluate.generation import mean_ci
from anvil.evaluate.metrics import accuracy, cohen_kappa
from anvil.export import EncoderExport, HeadProbe, export_encoder
from anvil.runtime import VARIANT_FILES, OnnxEncoder, Variant
from anvil.settings import Settings
from anvil.students.frozen import FrozenEncoder, LinearHead
from eval import calibration
from eval.classify import RESULTS_DIR, _pair_stats, file_safe, git_provenance
from eval.data import DatasetRef, load_rows, near_duplicate_mask, sample
from eval.noise import Pool, load_pool
from eval.shift import SetCfg, select_rows

FloatArray = npt.NDArray[np.float32]
Report = dict[str, object]

DATASETS = ("banking77", "ag_news")
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "8b3219a92973c328a8e22fadcfa821b5dc75636a"
"""The revision MTEB's published row was measured at."""

C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
FOLDS = 5
MAX_ITER = 2000
SEED = 0
N_RESAMPLES = 1000

DRAWS = 5
DRAW_SIZE = 2000
DRAW_SEEDS = tuple(range(101, 101 + DRAWS))
"""Away from 0, the seed of the M2 sample the other students were trained on."""

# The bars of hypotheses (a) to (f), as PLAN.md states them.
A_GAIN = 0.02
B_GAIN = 0.02
B_TIE = 0.03
C_TIE = {"banking77": 0.03, "ag_news": 0.05}
E_KAPPA_COST = 0.02
E_AGREEMENT = 0.98
F_COVERAGE = 0.80
F_KAPPA = 0.9

SHOTS = (10, 30)
CASANUEVA: Mapping[str, Mapping[str, float]] = {
    "BERT-large, fine-tuned": {"10": 83.42, "30": 90.03, "full": 93.66},
    "USE + ConveRT, frozen": {"10": 85.19, "30": 90.57, "full": 93.36},
}
"""arXiv 2003.04807, Table 3, Banking77 columns, accuracy in percent."""

MTEB_REPO = "mteb/banking77"
MTEB_REVISION = "0fd18e25b25c072e09e0d92ab615fda904d66300"
MTEB_SEED = 42
MTEB_SHOTS = 8
MTEB_FITS = 10
MTEB_MAX_LENGTH = 256
MTEB_PUBLISHED = (
    0.798051948051948,
    0.8016233766233766,
    0.812987012987013,
    0.8055194805194805,
    0.7918831168831169,
    0.8048701298701298,
    0.7909090909090909,
    0.788961038961039,
    0.8090909090909091,
    0.8003246753246753,
)
"""Accuracy per fit from embeddings-benchmark/results@155f097, this encoder and revision,
mteb 1.12.75; their mean is the published 0.8004."""

AG_NEWS_TEST = SetCfg(
    name="ag_news_test",
    role="in_distribution",
    repo="fancyzhx/ag_news",
    revision="eb185aade064a813bc0b7f42de02595523103ca4",
    split="test",
    license="AG's corpus, used under its academic terms",
)

logger = log.get_logger("anvil.eval.probe")


# ------------------------------------------------------------------------------------- head


@dataclass(frozen=True)
class Fit:
    head: LinearHead
    c: float
    cv: list[dict[str, float]]
    seconds: float

    def as_dict(self) -> Report:
        return {"c": self.c, "cv": self.cv, "folds": FOLDS, "seconds": round(self.seconds, 2)}


def _logistic(x: FloatArray, y: Sequence[str], c: float, max_iter: int = MAX_ITER) -> object:
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    # The matrices are small: four BLAS threads spend their time waiting for each other and
    # take 5 to 10 times as long as one.
    with threadpool_limits(1):
        return LogisticRegression(C=c, max_iter=max_iter).fit(x, list(y))


def _to_head(clf: object, labels: Sequence[str]) -> LinearHead:
    """A fitted scikit-learn classifier as a head over `labels`, in the task's label order."""
    classes = [str(c) for c in clf.classes_]  # type: ignore[attr-defined]
    missing = sorted(set(labels) - set(classes))
    if missing:
        raise ConfigError(
            f"no training label for {', '.join(missing[:5])}: a linear head cannot score a class"
            " it never saw; use more training labels"
        )
    weight = np.asarray(clf.coef_, dtype=np.float32)  # type: ignore[attr-defined]
    bias = np.asarray(clf.intercept_, dtype=np.float32)  # type: ignore[attr-defined]
    if len(classes) == 2:  # scikit-learn stores the second class's logit only
        weight = np.vstack([np.zeros_like(weight), weight])
        bias = np.concatenate([np.zeros_like(bias), bias])
    order = [classes.index(lab) for lab in labels]
    return LinearHead(tuple(labels), weight[order], bias[order])


def fit_head(
    x: FloatArray, y: Sequence[str], labels: Sequence[str], grid: Sequence[float] = C_GRID
) -> Fit:
    """The head on (x, y) with `C` chosen by cross-validated agreement with `y`."""
    if len(x) != len(y) or len(x) < FOLDS:
        raise ConfigError(f"cannot fit a head on {len(x)} embeddings and {len(y)} labels")
    started = time.perf_counter()
    y_arr = np.array(list(y))
    folds = np.random.default_rng(SEED).permutation(len(x)) % FOLDS
    cv: list[dict[str, float]] = []
    for c in sorted(grid):
        hits = 0
        for fold in range(FOLDS):
            held = folds == fold
            clf = _logistic(x[~held], y_arr[~held].tolist(), c)
            hits += int((clf.predict(x[held]) == y_arr[held]).sum())  # type: ignore[attr-defined]
        cv.append({"c": c, "agreement": hits / len(x)})
    best = max(cv, key=lambda row: row["agreement"])["c"]  # the first, so the smallest, on ties
    head = _to_head(_logistic(x, y_arr.tolist(), best), labels)
    return Fit(head, best, cv, time.perf_counter() - started)


def balanced_draw(y: Sequence[str], per_label: int, seed: int) -> list[int]:
    """`per_label` row indices for every label, at random; an error if a label has fewer."""
    rows: dict[str, list[int]] = defaultdict(list)
    for i in np.random.default_rng(seed).permutation(len(y)).tolist():
        if len(rows[y[i]]) < per_label:
            rows[y[i]].append(i)
    short = [lab for lab, idx in rows.items() if len(idx) < per_label]
    if short:
        raise ConfigError(f"{short[0]} has fewer than {per_label} rows")
    return sorted(i for idx in rows.values() for i in idx)


def mteb_draws(y: Sequence[str], per_label: int, fits: int, seed: int) -> list[list[int]]:
    """The training rows of each MTEB fit: `AbsTaskClassification._undersample_data` of mteb
    1.12.75, which reshuffles one index array in place with NumPy's legacy generator. Every fit
    builds an `Evaluator`, whose constructor seeds that generator again, so each shuffle applies
    the same permutation to the order the last one left."""
    order = np.arange(len(y))
    out: list[list[int]] = []
    for _ in range(fits):
        np.random.RandomState(seed).shuffle(order)
        taken: dict[str, int] = defaultdict(int)
        chosen = []
        for i in order.tolist():
            if taken[y[i]] < per_label:
                chosen.append(i)
                taken[y[i]] += 1
        out.append(chosen)
    return out


# ------------------------------------------------------------------------------- embeddings


@dataclass(frozen=True)
class Embedder:
    """The frozen encoder behind a disk cache keyed by the model, the length and the texts."""

    encoder: FrozenEncoder
    cache: Path

    def __call__(self, texts: Sequence[str], max_length: int) -> tuple[FloatArray, float]:
        """The embeddings and the seconds they took when they were computed."""
        key = json.dumps(
            [self.encoder.name, self.encoder.revision, max_length, list(texts)],
            ensure_ascii=False,
        )
        path = self.cache / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}.npz"
        if path.exists():
            with np.load(path) as saved:
                return saved["embeddings"], float(saved["seconds"])
        started = time.perf_counter()
        x = self.encoder.truncated_at(max_length).embed(texts)
        seconds = time.perf_counter() - started
        self.cache.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.npz")
        np.savez(partial, embeddings=x, seconds=np.array(seconds))
        partial.replace(path)  # an interrupted run never leaves half a cache entry
        logger.info("embedded", extra={"texts": len(texts), "seconds": round(seconds, 1)})
        return x, seconds


# ------------------------------------------------------------------------------ comparisons


def paired(gold: Sequence[str], a: Sequence[str], b: Sequence[str]) -> Report:
    """kappa(gold, a) - kappa(gold, b) with its paired interval, and how often a and b match."""
    diff = bootstrap_difference_ci(gold, a, b, "kappa", n_resamples=N_RESAMPLES, seed=SEED)
    return {
        **asdict(diff),
        "detected": diff.low > 0 or diff.high < 0,
        "same_answer": accuracy(a, b),
    }


def _load(path: Path) -> Report:
    if not path.exists():
        raise ConfigError(f"{path} is missing; the probe is compared with that committed run")
    loaded: Report = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def fine_tuned_rows(
    name: str, teacher: str, ids: Sequence[str], gold: list[str], predicted: list[str]
) -> list[Report]:
    """The committed fine-tuned students on the same pool labels and held-out ids: ModernBERT
    (`eval-classify`, two seeds under gold) and, as the same-encoder control, MiniLM
    (`eval-noise`, three seeds). A run that kept no predictions is reported unpaired."""
    rows: list[Report] = []
    for suffix, seed in (("", 0), ("-seed1", 1)):
        run = f"classify-{name}-{file_safe(teacher)}{suffix}"
        if suffix and not (RESULTS_DIR / run).exists():
            continue
        report = _load(RESULTS_DIR / run / "report.json")
        saved = report.get("predictions")
        stats = report["gold"]["student_vs_gold"]  # type: ignore[index]
        train = report["student"]["train"]  # type: ignore[index]
        row: Report = {
            "student": "ModernBERT-base",
            "run": run,
            "seed": seed,
            "kappa_vs_gold": stats["kappa"],
            "train_seconds": train["seconds"],
        }
        if isinstance(saved, dict):
            if list(saved["input_id"]) != list(ids):
                raise ConfigError(f"{run} was scored on other held-out inputs")
            row["probe_minus"] = paired(gold, predicted, list(saved["student"]))
        rows.append(row)
    noise = f"noise-{name}-qwen2.5-3b"
    report = _load(RESULTS_DIR / noise / "report.json")
    if list(report["heldout"]["input_id"]) != list(ids):  # type: ignore[index]
        raise ConfigError(f"{noise} was scored on other held-out inputs")
    for run_ in report["runs"]:  # type: ignore[attr-defined]
        if run_["condition"] == ("gold" if teacher == "gold" else "teacher"):
            rows.append(
                {
                    "student": "all-MiniLM-L6-v2",
                    "run": noise,
                    "seed": run_["seed"],
                    "kappa_vs_gold": run_["vs_gold"]["kappa"],
                    "train_seconds": run_["train_seconds"],
                    "probe_minus": paired(gold, predicted, run_["predicted"]),
                }
            )
    return rows


def lookup(
    embed: Embedder, pool: Pool, x: FloatArray, gold: list[str], teacher: list[str]
) -> Report:
    """No labels at all: each input gets the label whose name (or name and description, where
    the task spec has one) is nearest to it by cosine."""
    labels = pool.spec.labels
    names = [lab.name for lab in labels]
    texts = {"name": [n.replace("_", " ") for n in names]}
    if all(lab.description for lab in labels):
        texts["name and description"] = [
            f"{n.replace('_', ' ')}: {lab.description}"
            for n, lab in zip(names, labels, strict=True)
        ]
    out: Report = {}
    for key, label_texts in texts.items():
        vectors, _ = embed(label_texts, pool.spec.student.max_length)
        predicted = [names[i] for i in (x @ vectors.T).argmax(axis=1)]
        out[key] = {
            "vs_gold": _pair_stats(gold, predicted, N_RESAMPLES, SEED),
            "minus_teacher": paired(gold, predicted, teacher),
        }
    return out


@dataclass(frozen=True)
class TestSet:
    """Distinct rows of the official test split, with ModernBERT's answers where committed."""

    __test__ = False  # not a pytest class

    ids: list[str]
    texts: list[str]
    gold: list[str]
    near_duplicate: npt.NDArray[np.bool_]
    modernbert: list[str] | None
    modernbert_run: str | None


def test_set(name: str, pool: Pool) -> TestSet:
    if name == "banking77":
        folder = RESULTS_DIR / "shift-banking77-gold"
        with np.load(folder / "scores.npz") as saved:
            context = json.loads(str(saved["context"]))
            labels = context["bundle"]["labels"]
            key = "banking77_test"
            return TestSet(
                [str(i) for i in saved[f"{key}.ids"]],
                [str(t) for t in saved[f"{key}.texts"]],
                [labels[i] for i in saved[f"{key}.gold"]],
                saved[f"{key}.near_duplicate"].astype(bool),
                [labels[i] for i in saved[f"{key}.logits"].argmax(axis=1)],
                f"{folder.name} (student {context['source']['student_run']})",
            )
    ids, texts, gold = select_rows(AG_NEWS_TEST, *load_rows(AG_NEWS_TEST.ref()))
    near = near_duplicate_mask(texts, [it.text for it in pool.data.items])
    return TestSet(ids, texts, gold, np.array(near, dtype=bool), None, None)


test_set.__test__ = False  # type: ignore[attr-defined]


def on_test(test: TestSet, predicted: list[str]) -> Report:
    """Kappa with gold on the test split, on all rows and without the near duplicates of the
    M2 sample, paired against ModernBERT when `test` has its answers."""

    def cell(keep: npt.NDArray[np.bool_]) -> Report:
        rows = np.flatnonzero(keep).tolist()
        gold = [test.gold[i] for i in rows]
        mine = [predicted[i] for i in rows]
        out: Report = {"vs_gold": _pair_stats(gold, mine, N_RESAMPLES, SEED)}
        if test.modernbert is not None:
            theirs = [test.modernbert[i] for i in rows]
            out["modernbert_vs_gold"] = _pair_stats(gold, theirs, N_RESAMPLES, SEED)
            out["probe_minus_modernbert"] = paired(gold, mine, theirs)
        return out

    everything = np.ones(len(test.ids), dtype=bool)
    return {
        "n": len(test.ids),
        "near_duplicates": int(test.near_duplicate.sum()),
        "modernbert_run": test.modernbert_run,
        "all": cell(everything),
        "fresh": cell(~test.near_duplicate),
    }


def threshold_on_test(
    head: LinearHead, x: FloatArray, gold: list[str], temperature: float, threshold: float | None
) -> Report | None:
    """The held-out threshold applied to the test split: coverage and kappa with gold on the
    inputs it answers."""
    if threshold is None:
        return None
    z = head.logits(x)
    answered = softmax(z, temperature).max(axis=1) >= threshold - THRESHOLD_TOLERANCE
    rows = np.flatnonzero(answered).tolist()
    predicted = head.predict(x)
    out: Report = {
        "threshold": threshold,
        "coverage": asdict(mean_ci(answered.tolist(), n_resamples=N_RESAMPLES, seed=SEED)),
        "answered": len(rows),
    }
    if rows:
        out["vs_gold"] = asdict(
            bootstrap_ci(
                [gold[i] for i in rows],
                [predicted[i] for i in rows],
                "kappa",
                n_resamples=N_RESAMPLES,
                seed=SEED,
            )
        )
    return out


def _spread(values: Sequence[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "min": min(values), "max": max(values)}


def fresh_draws(
    name: str,
    embed: Embedder,
    pool: Pool,
    train: tuple[list[str], list[str]],
    x_test: FloatArray,
    test: TestSet,
) -> Report:
    """The head refitted on five new 2,000-row gold samples, scored on the test split: how much
    the choice of training rows moves the number."""
    runs = []
    for seed in DRAW_SEEDS:
        drawn = sample(name, *train, n=DRAW_SIZE, seed=seed)
        x, _ = embed([it.text for it in drawn.items], pool.spec.student.max_length)
        fit = fit_head(x, [drawn.gold[it.id] for it in drawn.items], pool.spec.label_names)
        runs.append(
            {"seed": seed, "c": fit.c, "kappa": cohen_kappa(test.gold, fit.head.predict(x_test))}
        )
    return {
        "size": DRAW_SIZE,
        "runs": runs,
        "kappa_vs_gold": _spread([float(r["kappa"]) for r in runs]),
    }


# ------------------------------------------------------------------------------ outside rows


def mteb_rows(embed: Embedder) -> Report:
    """MTEB's Banking77Classification for this encoder, fit by fit beside the published ones."""
    from huggingface_hub import hf_hub_download

    def rows(split: str) -> tuple[list[str], list[str]]:
        path = hf_hub_download(
            MTEB_REPO, f"{split}.jsonl", repo_type="dataset", revision=MTEB_REVISION
        )
        parsed = [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x]
        return [str(r["text"]) for r in parsed], [str(r["label"]) for r in parsed]

    (texts, y), (test_texts, y_test) = rows("train"), rows("test")
    x, _ = embed(texts, MTEB_MAX_LENGTH)
    x_test, _ = embed(test_texts, MTEB_MAX_LENGTH)
    mine = []
    for draw in mteb_draws(y, MTEB_SHOTS, MTEB_FITS, MTEB_SEED):
        clf = _logistic(x[draw], [y[i] for i in draw], 1.0, max_iter=100)
        predicted = [str(p) for p in clf.predict(x_test)]  # type: ignore[attr-defined]
        mine.append(accuracy(y_test, predicted))
    gaps = [abs(a - b) for a, b in zip(mine, MTEB_PUBLISHED, strict=True)]
    return {
        "dataset": f"{MTEB_REPO}@{MTEB_REVISION}",
        "test_rows": len(y_test),
        "examples_per_label": MTEB_SHOTS,
        "fits": MTEB_FITS,
        "sampling_seed": MTEB_SEED,
        "accuracy": mine,
        "mean": float(np.mean(mine)),
        "published": list(MTEB_PUBLISHED),
        "published_mean": float(np.mean(MTEB_PUBLISHED)),
        "largest_fit_gap": max(gaps),
        "largest_fit_gap_rows": round(max(gaps) * len(y_test)),
    }


def casanueva_rows(
    embed: Embedder,
    pool: Pool,
    train: tuple[list[str], list[str]],
    test: tuple[list[str], list[str]],
) -> Report:
    """The head at 10, 30 and all examples per intent, accuracy on all 3,080 test rows. The
    few-shot rows average five random balanced draws of mine, not the paper's subsets."""
    length = pool.spec.student.max_length
    x, _ = embed(train[0], length)
    x_test, _ = embed(test[0], length)
    labels = pool.spec.label_names
    rows: Report = {}
    for shots in SHOTS:
        scores, chosen = [], []
        for seed in DRAW_SEEDS:
            idx = balanced_draw(train[1], shots, seed)
            fit = fit_head(x[idx], [train[1][i] for i in idx], labels)
            scores.append(accuracy(test[1], fit.head.predict(x_test)))
            chosen.append(fit.c)
        rows[str(shots)] = {
            "train_rows": shots * len(labels),
            "c": chosen,
            "accuracy": _spread(scores),
        }
    fit = fit_head(x, train[1], labels)
    rows["full"] = {
        "train_rows": len(x),
        "c": [fit.c],
        "accuracy": _spread([accuracy(test[1], fit.head.predict(x_test))]),
    }
    return {"test_rows": len(x_test), "draws": DRAWS, "probe": rows, "published": CASANUEVA}


# -------------------------------------------------------------------------------- hypotheses


def _at(report: Mapping[str, object], *keys: str) -> float:
    value: object = report
    for key in keys:
        assert isinstance(value, Mapping), key
        value = value[key]
    assert isinstance(value, int | float), keys
    return float(value)


def verdicts(name: str, teacher: str, report: Report) -> list[Report]:
    """Each hypothesis this run can decide: the measured numbers, the bar and whether it held.
    (a), (b) and (f) are about the gold-trained head, (c) and (d) about the teacher's labels
    and (e) about every head."""
    out: list[Report] = []

    def mark(key: str, held: bool, measured: Report) -> None:
        out.append({"id": key, "held": bool(held), "measured": measured})

    fine_tuned = report["fine_tuned"]
    assert isinstance(fine_tuned, list)
    modernbert = next(r for r in fine_tuned if r["student"] == "ModernBERT-base")["probe_minus"]
    if teacher == "gold":
        if name == "banking77":
            diff = report["test"]["all"]["probe_minus_modernbert"]  # type: ignore[index]
            fresh = report["test"]["fresh"]["probe_minus_modernbert"]  # type: ignore[index]
            mark(
                "a",
                diff["estimate"] >= A_GAIN and diff["low"] > 0,
                {"difference": diff, "without_near_duplicates": fresh},
            )
            mark("b", modernbert["estimate"] >= B_GAIN, {"difference": modernbert})
        else:
            mark("b", abs(modernbert["estimate"]) <= B_TIE, {"difference": modernbert})
        if name == "banking77":
            coverage = _at(report, "calibration", "full", "0.9", "coverage")
            served = report["threshold_on_test"]
            kappa = served["vs_gold"]["estimate"] if isinstance(served, dict) else None
            mark(
                "f",
                coverage >= F_COVERAGE and kappa is not None and kappa >= F_KAPPA,
                {"heldout_coverage": coverage, "test_kappa_answered": kappa},
            )
    else:
        mark("c", abs(modernbert["estimate"]) < C_TIE[name], {"difference": modernbert})
        diff = report["lookup"]["name"]["minus_teacher"]  # type: ignore[index]
        estimate = diff["estimate"]
        held = estimate >= 0 if name == "banking77" else estimate < 0
        mark("d", held, {"difference": diff})
    cost = _at(report, "export", "int8", "kappa_drop")
    agreement = _at(report, "export", "int8", "agreement_answered")
    mark(
        "e",
        cost <= E_KAPPA_COST and agreement >= E_AGREEMENT,
        {"kappa_cost": cost, "agreement_answered": agreement},
    )
    return sorted(out, key=lambda v: str(v["id"]))


# --------------------------------------------------------------------------------------- run


@dataclass(frozen=True)
class Scored:
    """One head with everything measured before the encoder is exported."""

    name: str
    teacher: str
    report: Report
    probe: HeadProbe
    logits: dict[str, npt.NDArray[np.generic]]

    @property
    def key(self) -> str:
        return f"{self.name}-{file_safe(self.teacher)}"


def score_dataset(name: str, embed: Embedder, settings: Settings) -> list[Scored]:
    pool = load_pool(name, settings)
    labels = pool.spec.label_names
    length = pool.spec.student.max_length
    x_pool, embed_seconds = embed([it.text for it, _ in pool.pool], length)
    held_texts = [it.text for it, _ in pool.heldout]
    held_ids = [it.id for it, _ in pool.heldout]
    x_held, _ = embed(held_texts, length)
    gold = [pool.data.gold[i] for i in held_ids]
    qwen = [lab for _, lab in pool.heldout]
    test = test_set(name, pool)
    x_test, _ = embed(test.texts, length)
    code = {lab: i for i, lab in enumerate(labels)}

    scored: list[Scored] = []
    for teacher, y_pool, y_held in (
        ("gold", pool.pool_gold, gold),
        (pool.teacher_model, pool.pool_teacher, qwen),
    ):
        fit = fit_head(x_pool, y_pool, labels)
        z = fit.head.logits(x_held)
        predicted = fit.head.predict(x_held)
        y = np.array([code[lab] for lab in y_held], dtype=np.int64)
        g = np.array([code[lab] for lab in gold], dtype=np.int64)
        analysis = calibration.analyse(
            z.astype(np.float64),
            y,
            calibration.DEFAULT_SPLITS,
            N_RESAMPLES,
            SEED,
            gold=None if teacher == "gold" else g,
        )
        served = analysis["full"][str(calibration.SERVED_TARGET)]  # type: ignore[index]
        temperature, threshold = float(served["temperature"]), served["threshold"]
        report: Report = {
            "source": {
                "dataset": name,
                "sample_sha256": pool.data.sha256,
                "teacher_kind": "gold" if teacher == "gold" else "replay",
                "teacher_model": teacher,
                "student_model": f"{ENCODER} (frozen, linear head)",
                "encoder_revision": REVISION,
                "max_length": length,
                "pool": len(y_pool),
            },
            "head": {**fit.as_dict(), "pool_embedding_seconds": round(embed_seconds, 2)},
            "heldout": {
                "n": len(gold),
                "vs_gold": _pair_stats(gold, predicted, N_RESAMPLES, SEED),
                "vs_teacher": _pair_stats(y_held, predicted, N_RESAMPLES, SEED),
                "teacher_vs_gold": _pair_stats(gold, y_held, N_RESAMPLES, SEED),
            },
            "fine_tuned": fine_tuned_rows(name, teacher, held_ids, gold, predicted),
            "test": on_test(test, fit.head.predict(x_test)),
            "calibration": analysis,
            "threshold_on_test": threshold_on_test(
                fit.head, x_test, test.gold, temperature, threshold
            ),
        }
        if teacher != "gold":
            report["lookup"] = lookup(embed, pool, x_held, gold, qwen)
        else:
            train = load_rows(pool.config.dataset.ref())
            report["draws"] = fresh_draws(name, embed, pool, train, x_test, test)
            if name == "banking77":
                cfg = pool.config.dataset
                official = load_rows(DatasetRef(cfg.repo, cfg.revision, "test"))
                report["outside"] = {
                    "mteb": mteb_rows(embed),
                    "casanueva": casanueva_rows(embed, pool, train, official),
                }
        scored.append(
            Scored(
                name,
                teacher,
                report,
                HeadProbe(
                    f"{name}-{file_safe(teacher)}",
                    fit.head,
                    length,
                    held_texts,
                    y_held,
                    temperature,
                    threshold,
                ),
                {
                    "logits": z,
                    "teacher": y,
                    "gold": g,
                    "input_ids": np.array(held_ids),
                    "labels": np.array(labels),
                    "teacher_model": np.array(teacher),
                    "test.logits": fit.head.logits(x_test),
                    "test.gold": np.array([code[lab] for lab in test.gold], dtype=np.int64),
                    "test.ids": np.array(test.ids),
                },
            )
        )
        logger.info("scored a probe", extra={"dataset": name, "teacher": teacher, "c": fit.c})
    return scored


def one_at_a_time(bundle: Path, probe: HeadProbe, fp32_batched: FloatArray) -> Report:
    """Every held-out text through each exported variant alone, as a server or a browser sends
    it: agreement with the batched fp32 answers and the milliseconds per text (tokenizer, graph
    and head, one thread)."""
    out: Report = {}
    reference = fp32_batched.argmax(axis=1)
    variants: tuple[Variant, ...] = ("fp32", "int8")
    for variant in variants:
        if not (bundle / VARIANT_FILES[variant]).is_file():
            continue
        encoder = OnnxEncoder.load(bundle, probe.max_length, variant, threads=1)
        for text in probe.texts[:20]:  # warm up
            encoder.embed([text])
        millis, answers = [], []
        for text in probe.texts:
            started = time.perf_counter()
            answers.append(int(probe.head.logits(encoder.embed([text]))[0].argmax()))
            millis.append(1000 * (time.perf_counter() - started))
        names = [probe.head.labels[i] for i in answers]
        out[variant] = {
            "agreement": float(np.mean(np.array(answers) == reference)),
            "kappa_vs_teacher": cohen_kappa(names, list(probe.teacher_labels)),
            "p50_ms": float(np.percentile(millis, 50)),
            "p95_ms": float(np.percentile(millis, 95)),
            "threads": 1,
        }
    return out


def export_report(exported: EncoderExport, scored: Scored) -> Report:
    return {
        "fp32": asdict(exported.fp32[scored.probe.name]),
        "int8": asdict(exported.int8[scored.probe.name]),
        "excluded_nodes": 0,
        "int8_kept": (exported.bundle / VARIANT_FILES["int8"]).is_file(),
        "sha256": exported.sha256,
        "one_at_a_time": one_at_a_time(
            exported.bundle, scored.probe, scored.logits["logits"].astype(np.float32)
        ),
    }


def cpu_model() -> str:
    """The CPU's name: two 4-CPU cloud runners can be different chips, and PyTorch picks its
    kernels by instruction set."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    packages = ("torch", "transformers", "tokenizers", "numpy", "scikit-learn", "onnxruntime")
    return {p: version(p) for p in packages}


def _meta(command: str, provenance: Mapping[str, object], teacher: str, wall: float) -> Report:
    return {
        "command": command,
        **provenance,
        "anvil": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "cpu_model": cpu_model(),
        "versions": _versions(),
        "teacher_model": teacher,
        "n_resamples": N_RESAMPLES,
        "wall_seconds": round(wall, 1),
        "spent_usd": 0.0,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def pooling_report(name: str, encoder: FrozenEncoder, settings: Settings) -> Report:
    """The gold head on three readings of the same frozen encoder, on the held-out ids.

    The fine-tuned MiniLM is not the probe with its weights unfrozen: transformers' BERT
    classifier reads the [CLS] vector through the checkpoint's pooler layer, while the probe
    averages the tokens, which is what the encoder was trained for. A frozen head on the
    pooler's output changes only the freezing, and the mean against the pooler only the
    pooling. Added after the first results, so it is not one of the registered hypotheses."""
    pool = load_pool(name, settings)
    cut = encoder.truncated_at(pool.spec.student.max_length)
    ids = [it.id for it, _ in pool.heldout]
    gold = [pool.data.gold[i] for i in ids]
    x_pool = cut.embed_poolings([it.text for it, _ in pool.pool])
    x_held = cut.embed_poolings([it.text for it, _ in pool.heldout])
    fits = {key: fit_head(x, pool.pool_gold, pool.spec.label_names) for key, x in x_pool.items()}
    answers = {key: fit.head.predict(x_held[key]) for key, fit in fits.items()}
    return {
        "source": {
            "dataset": name,
            "teacher_kind": "gold",
            "teacher_model": "gold",
            "student_model": f"{ENCODER} (frozen, linear head)",
            "encoder_revision": REVISION,
        },
        "heldout": {"input_id": ids, "gold": gold},
        "poolings": {
            key: {
                "c": fits[key].c,
                "vs_gold": _pair_stats(gold, predicted, N_RESAMPLES, SEED),
                "mean_minus": paired(gold, answers["mean"], predicted),
                "fine_tuned": [
                    row
                    for row in fine_tuned_rows(name, "gold", ids, gold, predicted)
                    if row["student"] == "all-MiniLM-L6-v2"
                ],
                "predicted": predicted,
            }
            for key, predicted in answers.items()
        },
    }


def run_poolings(
    names: Sequence[str], settings: Settings, command: str, provenance: Mapping[str, object]
) -> None:
    encoder = FrozenEncoder.load(ENCODER, 256, REVISION)
    for name in names:
        started = time.perf_counter()
        report = pooling_report(name, encoder, settings)
        out = RESULTS_DIR / f"pooling-{name}-gold"
        out.mkdir(parents=True, exist_ok=True)
        meta = _meta(command, provenance, "gold", time.perf_counter() - started)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
        print(f"{name}: {out}")  # noqa: T201 - the final summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.probe", description=__doc__)
    parser.add_argument("datasets", nargs="*", default=list(DATASETS))
    parser.add_argument(
        "--pooling",
        action="store_true",
        help="only compare the frozen encoder's poolings on the held-out ids (about a minute)",
    )
    args = parser.parse_args(argv)
    unknown = sorted(set(args.datasets) - set(DATASETS))
    if unknown:
        parser.error(f"unknown dataset {unknown[0]!r}; use {' or '.join(DATASETS)}")
    settings = Settings.from_env()
    log.configure(settings.log_level)
    shown = " ".join(argv if argv is not None else sys.argv[1:])
    command = f"python -m eval.probe {shown}".rstrip()
    provenance = git_provenance()
    try:
        if args.pooling:
            run_poolings(args.datasets, settings, command, provenance)
            return 0
        encoder = FrozenEncoder.load(ENCODER, 256, REVISION)
        embed = Embedder(encoder, settings.home / "eval" / "probe")
        scored: list[Scored] = []
        seconds: dict[str, float] = {}
        for name in args.datasets:
            started = time.perf_counter()
            scored += score_dataset(name, embed, settings)
            seconds[name] = time.perf_counter() - started
        started = time.perf_counter()
        exported = export_encoder(
            encoder,
            settings.home / "eval" / "probe" / "export",
            [s.probe for s in scored],
            int8=True,
        )
        for s in scored:
            s.report["export"] = export_report(exported, s)
            s.report["hypotheses"] = verdicts(s.name, s.teacher, s.report)
        export_seconds = time.perf_counter() - started
        for s in scored:
            out = RESULTS_DIR / f"probe-{s.key}"
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "logits.npz", **s.logits)  # type: ignore[arg-type]
            s.probe.head.save(out / "head.npz")
            # One invocation scores a dataset's two heads and exports one encoder for all of
            # them, so each head is charged its share and the ledger's total stays the run's.
            heads = sum(x.name == s.name for x in scored)
            wall = seconds[s.name] / heads + export_seconds / len(scored)
            meta = _meta(command, provenance, s.teacher, wall)
            (out / "report.json").write_text(json.dumps(s.report, indent=2) + "\n", "utf-8")
            (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
            held = _at(s.report, "heldout", "vs_gold", "kappa")
            tested = _at(s.report, "test", "all", "vs_gold", "kappa")
            marks = s.report["hypotheses"]
            assert isinstance(marks, list)
            said = ", ".join(f"({m['id']}) {'held' if m['held'] else 'failed'}" for m in marks)
            print(  # noqa: T201 - the final summary
                f"{s.key}: kappa vs gold {held:.3f} held-out, {tested:.3f} test; {said}; {out}"
            )
    except AnvilError as exc:
        print(f"error: {exc}", file=sys.stderr)  # noqa: T201 - the CLI's error line
        return exc.exit_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
