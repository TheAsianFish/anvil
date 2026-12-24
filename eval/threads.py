"""`make eval-threads`: what makes two same-seed trainings on one machine differ?

M13 retrained a committed student with the same seed and labels and got other answers, and
RESULTS.md blamed thread scheduling without testing it. This trains the same MiniLM student
(the frontier's settings, the AG News pool under the local teacher's labels) for 40 steps in a
fresh process per condition and compares the SHA-256 of the final weights:

- 4 threads, twice: is a training reproducible at all?
- 4 threads while a second identical training shares the CPU: does contention matter?
- 2 threads: does the number of threads matter?
- 4 threads restricted to AVX2 kernels: does the instruction set matter? Two 4-CPU cloud
  machines can be different chips, one with AVX-512 and one without.

Raw output: `eval/results/threads-ag_news-qwen2.5-3b/` (`report.json`, `meta.json`). About
four minutes of CPU; the labels are replayed from `eval/labels/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from anvil import __version__, log
from anvil.errors import AnvilError, ConfigError
from anvil.settings import Settings
from eval.classify import RESULTS_DIR, ROOT, _versions, file_safe, git_provenance
from eval.probe import cpu_model

DATASET = "ag_news"
STEPS = 40
AVX2_ONLY = {
    "ATEN_CPU_CAPABILITY": "avx2",
    "ONEDNN_MAX_CPU_ISA": "AVX2",
    "MKL_ENABLE_INSTRUCTIONS": "AVX2",
}
CONDITIONS: tuple[tuple[str, int, int, dict[str, str]], ...] = (
    ("4 threads", 4, 1, {}),
    ("4 threads, again", 4, 1, {}),
    ("4 threads, sharing the CPU with an identical training", 4, 2, {}),
    ("2 threads", 2, 1, {}),
    ("4 threads, AVX2 kernels only", 4, 1, AVX2_ONLY),
)
"""(name, threads, processes at once, extra environment)"""


def weight_hash(model: object) -> str:
    """SHA-256 over every parameter and buffer, by name."""
    digest = hashlib.sha256()
    state = model.state_dict()  # type: ignore[attr-defined]
    for name in sorted(state):
        digest.update(name.encode("utf-8"))
        digest.update(state[name].contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_once(inputs: Path, threads: int) -> dict[str, object]:
    """Train on the prepared rows in this process and report the hash of the weights."""
    import torch

    from anvil.spec import StudentSpec
    from anvil.students.encoder import EncoderClassifier

    torch.set_num_threads(threads)
    data = json.loads(inputs.read_text(encoding="utf-8"))
    spec = StudentSpec.model_validate(data["student"])
    labels: list[str] = data["labels"]
    student = EncoderClassifier.build(spec, labels, data["texts"])
    started = time.perf_counter()
    result = student.fit(data["texts"], [labels.index(y) for y in data["y"]], spec)
    return {
        "sha256": weight_hash(student.model),
        "steps": result.steps,
        "last_loss": result.epoch_losses[-1],
        "seconds": round(time.perf_counter() - started, 1),
        "threads": torch.get_num_threads(),
        "kernels": torch.backends.cpu.get_cpu_capability(),
    }


def run_condition(
    inputs: Path, threads: int, processes: int, extra: dict[str, str]
) -> list[dict[str, object]]:
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), **extra}
    command = [sys.executable, "-m", "eval.threads", "--worker", str(inputs)]
    running = [
        subprocess.Popen(
            [*command, "--threads", str(threads)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(processes)
    ]
    outputs = [p.communicate()[0] for p in running]
    if any(p.returncode for p in running):
        raise ConfigError("a training process failed; its error is on stderr above")
    return [json.loads(out.strip().splitlines()[-1]) for out in outputs]


def summarise(rows: list[dict[str, object]]) -> dict[str, bool]:
    """Whether each condition ended at the first condition's weights."""

    def hashes(i: int) -> list[str]:
        runs = rows[i]["runs"]
        assert isinstance(runs, list)
        return [str(r["sha256"]) for r in runs]

    reference = hashes(0)[0]
    return {str(row["condition"]): set(hashes(i)) == {reference} for i, row in enumerate(rows)}


def run(settings: Settings) -> dict[str, object]:
    from eval.frontier import load_frontier_config
    from eval.noise import load_pool

    pool = load_pool(DATASET, settings)
    base = load_frontier_config().student
    n = STEPS * base.batch_size
    student = base.model_copy(update={"epochs": 1, "min_steps": 0})
    inputs = settings.home / "eval" / "threads" / "inputs.json"
    inputs.parent.mkdir(parents=True, exist_ok=True)
    inputs.write_text(
        json.dumps(
            {
                "student": student.model_dump(),
                "labels": pool.spec.label_names,
                "texts": [it.text for it, _ in pool.pool[:n]],
                "y": pool.pool_teacher[:n],
            }
        ),
        encoding="utf-8",
    )
    rows: list[dict[str, object]] = []
    for name, threads, processes, extra in CONDITIONS:
        runs = run_condition(inputs, threads, processes, extra)
        rows.append({"condition": name, "threads": threads, "environment": extra, "runs": runs})
    return {
        "dataset": DATASET,
        "teacher": pool.teacher_model,
        "student": student.model_dump(),
        "steps": STEPS,
        "conditions": rows,
        "same_weights_as_first": summarise(rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.threads", description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, default=4, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None:
        print(json.dumps(train_once(args.worker, args.threads)))  # noqa: T201 - read by the parent
        return 0
    settings = Settings.from_env()
    log.configure(settings.log_level)
    provenance = git_provenance()
    started = time.perf_counter()
    try:
        report = run(settings)
    except AnvilError as exc:
        print(f"error: {exc}", file=sys.stderr)  # noqa: T201 - the CLI's error line
        return exc.exit_code
    out = RESULTS_DIR / f"threads-{DATASET}-{file_safe(str(report['teacher']))}"
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "command": "python -m eval.threads",
        **provenance,
        "anvil": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "cpu_model": cpu_model(),
        "versions": _versions(),
        "teacher_model": report["teacher"],
        "wall_seconds": round(time.perf_counter() - started, 1),
        "spent_usd": 0.0,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    print(f"{report['same_weights_as_first']}; {out}")  # noqa: T201 - the final summary
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
