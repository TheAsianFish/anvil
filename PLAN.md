# Anvil: plan

Distil a prompted LLM call into a small, fast task model, and measure how close
the student gets to the teacher for how many labels. This file is the single
source of truth for scope and progress: a milestone is ticked only when its
definition of done is met and the quality gate is green.

## Goal

**Problem.** Teams prototype with a prompt against a frontier model and then
keep paying frontier prices and latency for a narrow, repetitive task
(ticket triage, intent routing, PII/entity extraction, short structured
rewrites). Replacing the prompt with a fine-tuned small model is the standard
fix, but each step is hand-rolled every time: label with the LLM, align the
labels to a model head, train, decide whether it is "good enough", find out
which inputs it gets wrong, export, serve. Nobody measures the one question
that decides the project: **how many teacher labels does it take to reach a
target agreement with the teacher, and what does the student still get
wrong?**

**Users.** Applied-AI and backend engineers who already have a prompt and a
stream of unlabeled inputs, and want a cheaper, faster, private drop-in with
a number attached. Anvil runs locally (CPU is enough for the encoder
students), and is driven by a CLI and a Python API.

**What Anvil does.** Given a task spec (prompt, label set or entity types or
output schema) and a JSONL of inputs, it:

1. labels a batch with the teacher (Claude, via structured outputs, cached
   and cost-accounted; Ollama as an offline fallback);
2. fine-tunes a student in PyTorch: ModernBERT for classification and span
   extraction, Qwen2.5-0.5B-Instruct with LoRA for constrained generation;
3. measures agreement with the teacher on a held-out teacher-labelled set
   (Cohen's kappa with a bootstrap CI, against a majority baseline and the
   teacher's own self-agreement ceiling), and breaks the errors down by
   class, by confidence bucket and by input length;
4. picks the next batch to label from the unlabeled pool by student
   uncertainty and diversity, and repeats until a kappa target or a dollar
   budget is hit, recording the labels-vs-kappa-vs-cost frontier;
5. calibrates the student, exports ONNX (fp32 and int8) with a parity check,
   and serves it behind a FastAPI endpoint that escalates low-confidence
   inputs back to the teacher, so a target parity is kept at a measured
   coverage;
6. publishes the student to the Hugging Face Hub with a model card that holds
   the measured parity table.

**What makes it impressive.** The hard core is the cost-versus-quality
frontier: a re-runnable study of how few teacher labels reach a target kappa,
how active selection moves that curve against random sampling, where the
student fails, and what coverage a calibrated cascade keeps at a fixed
parity. Every number in the README comes from `make eval` / `make bench` with
the dataset, method, model, seed and dollar cost recorded in RESULTS.md.

**Differentiation.** Refuel is a hosted, proprietary labelling-and-distillation
service; OpenPipe (acquired by CoreWeave in September 2025) captures
prompt/completion pairs to fine-tune LLMs, not small encoders; Argilla's
distilabel builds synthetic datasets but does not train, evaluate or serve;
Roboflow's autodistill is computer vision only. The closest research
("LLM on a Budget", arXiv 2511.11574, uncertainty sampling with randomised
accept/reject to cut teacher labels by up to 80%) is a method without a
tool. Anvil is the open-source end-to-end CLI with the measurement built in.

## Architecture

### Components

| Component | Module | Responsibility |
|---|---|---|
| Task spec | `anvil/spec.py` | Pydantic model of a task: `kind` (`classify`, `extract`, `generate`), instructions, labels / entity types / output JSON schema, teacher and student settings. Loaded from `anvil.yaml`. |
| Teacher | `anvil/teacher/` | `Teacher` protocol with `label(items) -> LabelBatch` (labels plus failures, each with its tokens and cost). `ClaudeTeacher` uses the `anthropic` SDK with structured outputs (`output_config.format`), low effort, optional Message Batches for large pools (deferred, see M3 plan changes), a content-addressed on-disk cache keyed by the hash of the full request, token and dollar accounting. `OllamaTeacher` is the offline fallback. `FakeTeacher` (deterministic rules) is for tests. |
| Data store | `anvil/store.py` | SQLite under `.anvil/`: inputs, labels and failed calls (append-only, with teacher model and prompt hash), splits (held-out / pool are fixed by a seeded hash of the input text so re-runs are stable), round records (M3). |
| Students | `anvil/students/` | `Student` protocol (M2; M1 has `Classifier` with `predict_proba` and `save`): `fit`, `predict_proba` / `predict_spans` / `generate`, `save`, `load`. `EncoderClassifier` and `EncoderTagger` wrap any Hugging Face encoder (default `answerdotai/ModernBERT-base`); `LoraGenerator` wraps Qwen2.5-0.5B-Instruct with PEFT LoRA. CI and unit tests use tiny random-init models built from a config, no download. |
| Trainer | `anvil/train/loop.py` | One PyTorch training loop for all students: seeded, AMP when a GPU is present, gradient accumulation, linear warmup + decay, early stopping on a validation slice of the training labels, checkpointing, structured JSONL metrics per step. |
| Alignment | `anvil/align.py` | Turns teacher outputs into training targets: label ids; character-offset spans to BIO tags over the student tokenizer's offsets (with a report of spans that could not be aligned); chat-template formatting for generation. |
| Evaluation | `anvil/evaluate/` | Agreement metrics vs the teacher: Cohen's kappa with bootstrap CI, accuracy, macro F1, confusion matrix, majority baseline, teacher self-agreement ceiling; entity-level F1 for extraction; exact match / field match for generation plus an optional judge sample. Error slices by class, confidence bucket and length. |
| Selection | `anvil/select.py` | Acquisition strategies over the unlabeled pool: `random`, `uncertainty` (entropy), `margin`, `diverse` (uncertainty with cluster coverage). One function: `select_batch(pool, k, strategy, seed)`. |
| Loop | `anvil/loop.py` | `label -> train -> eval -> select` rounds under a label or dollar budget; writes `frontier.jsonl` (round, labels, cost, kappa and CI, selection strategy, seed). |
| Calibration | `anvil/calibrate.py` | Temperature scaling on held-out logits, expected calibration error, and the confidence threshold that keeps a target kappa at the largest coverage; emits the coverage-vs-parity curve. |
| Export | `anvil/export.py` | ONNX export through `torch.onnx.export(dynamo=True)` (TorchScript exporter as the fallback), opt-in int8 dynamic quantization (per-tensor, MLP down-projections kept fp32), a logit parity check against PyTorch on held-out inputs, LoRA merge for the generator. |
| Server | `anvil/serve.py` | FastAPI app over ONNX Runtime: `/predict` returns label, confidence and `source: student | teacher`; inputs under the threshold escalate to the teacher when a key is present. Structured logs, `/healthz`, `/metrics`. |
| Hub | `anvil/hub.py` | Pushes the student with a model card rendered from the measured results (parity table, dataset, teacher, cost). |
| CLI | `anvil/cli.py` | Typer: `init`, `label`, `train`, `eval`, `select`, `loop`, `calibrate`, `export`, `serve`, `bench`, `push`. |

### Data flow

```mermaid
flowchart LR
    I[inputs.jsonl] --> ST[(store<br/>.anvil/)]
    SPEC[anvil.yaml<br/>task spec] --> T
    ST -->|batch| T[Teacher<br/>Claude structured outputs<br/>cache + cost]
    T -->|labels| ST
    ST -->|train split| AL[align.py<br/>labels -> targets]
    AL --> TR[train/loop.py<br/>PyTorch]
    TR --> S[Student<br/>ModernBERT / Qwen LoRA]
    ST -->|held-out, teacher-labelled| EV[evaluate/<br/>kappa + CI, slices]
    S --> EV
    EV --> FR[frontier.jsonl<br/>labels vs kappa vs $]
    S -->|probabilities on pool| SEL[select.py<br/>next batch]
    SEL -->|ids| T
    S --> CAL[calibrate.py<br/>temperature, threshold]
    CAL --> EX[export.py<br/>ONNX fp32 / int8]
    EX --> SV[serve.py<br/>FastAPI + ORT]
    SV -->|low confidence| T
    EX --> HUB[hub.py<br/>model card with results]
```

### Key design decisions

1. **Agreement with the teacher is the target metric, reported as Cohen's
   kappa with a bootstrap CI.** Accuracy against the teacher is inflated by
   class imbalance; kappa corrects for chance and is comparable across
   tasks. Every report also shows the majority-class baseline and the
   teacher's self-agreement (the same inputs labelled twice, or by a second
   model), because a student cannot be expected to agree with the teacher
   more than the teacher agrees with itself. *Rejected:* accuracy on gold
   labels as the headline (most real tasks have no gold; where a dataset
   has gold we report student-vs-gold and teacher-vs-gold as a secondary
   table).
2. **A single custom PyTorch training loop instead of the Hugging Face
   Trainer.** The loop is about 150 lines and makes AMP, accumulation,
   scheduling, early stopping and seeding explicit and testable; the same
   loop trains the classifier, the tagger and the LoRA generator. *Rejected:*
   `transformers.Trainer` (hides the mechanics the project exists to show,
   and its callback surface makes the frontier loop awkward); PyTorch
   Lightning (another dependency for the same lines of code).
3. **Fixed, hash-based splits and an append-only label store.** Held-out
   and pool membership is decided by a seeded hash of the input text, so
   adding inputs or re-running a round never moves an item across splits
   and two copies of the same text never sit on both sides (near-duplicates
   that differ by a word can; the eval reports how many). Labels are never overwritten; each carries the teacher model and
   prompt hash so a prompt change creates new labels rather than silently
   mixing. *Rejected:* random splits per run (irreproducible curves).
4. **Active learning retrains from scratch each round.** Warm-starting
   across rounds confounds the curve (a model that has seen more epochs is
   not comparable at the same label count). Each round trains a fresh
   student on all labels so far, with the same seed and budget. CPU cost is
   the price; the frontier eval keeps sequence length and epochs small and
   the GPU path (Colab) runs the full-size study. *Rejected:* warm start
   (faster, not comparable).
5. **Selection is uncertainty plus diversity, compared against random and
   against uncertainty alone.** Pure uncertainty sampling picks near
   duplicates and outliers; a cluster-coverage term fixes that at small
   batch sizes. The study reports all three so the gain is attributable.
   *Rejected:* BALD with Monte Carlo dropout (several forward passes per
   pool item; too slow on CPU for the gain reported in the literature);
   LLM-selected examples (the teacher cannot see the student's uncertainty).
6. **Calibrated cascade instead of a hard cut-over.** A temperature-scaled
   student with a threshold chosen on held-out data keeps the target kappa
   on the inputs it answers and escalates the rest to the teacher. The
   product number is "coverage at target parity", which is what a team
   needs to estimate the cost saving. *Rejected:* a learned deferral model
   (more to maintain; token-level deferral as in Gupta et al. 2024 only
   matters for the generation student, which is the last milestone).
7. **ONNX Runtime for serving, with a parity check.** The exported graph is
   compared with the PyTorch model on held-out inputs (max abs logit
   difference, agreement rate) before it can be served, for fp32 and int8.
   *Rejected:* TorchScript (deprecated path), serving PyTorch directly
   (slower on CPU, a heavier image).
8. **Structured outputs for every teacher call.** The teacher returns a
   JSON object constrained by the task's schema (`output_config.format`
   with an enum over the label names) and re-validated on the client,
   never free text parsed by regex. For extraction the
   schema carries character offsets, which `align.py` verifies against the
   input before accepting a span. *Rejected:* prompting for BIO tags
   directly (LLMs tokenise differently from the student).
9. **Offline by default, live by flag.** Unit tests use `FakeTeacher` and
   tiny random-init students; integration tests replay committed Claude
   recordings (made by `make record`; none until a key is available); live tests and evals run only with `ANTHROPIC_API_KEY` and
   are marked. Teacher calls are cached on disk so a re-run of an eval
   costs nothing.
10. **Students are pluggable.** `--student` accepts any Hugging Face
    encoder; ModernBERT-base is the default for quality, and a small
    encoder (MiniLM-L6) is the documented fast option for CPU-only runs.
    The generator defaults to Qwen2.5-0.5B-Instruct; Qwen3-0.6B is a flag.

### Stack and versions (checked 2026-10-16)

Python 3.12, uv; torch 2.14, transformers 5.20, peft 0.21, onnx 1.23 +
onnxscript 0.7, onnxruntime 1.31, anthropic 1.15, datasets 5.1,
huggingface-hub 2.2, scikit-learn 1.9, pydantic 2.14, typer 0.27,
fastapi 0.143; ruff 0.17, mypy 2.4 (strict), pytest 9.1. optimum-onnx 0.1
requires `transformers<4.58` and cannot be installed next to transformers 5,
so export goes through `torch.onnx` directly; the M1 spike
(`docs/notes/onnx-export-spike.md`) measured fp32 parity of 8e-06 for
ModernBERT-base with both exporters. The `reference_compile` hazard is gone
in transformers 5.20 (the argument now raises `TypeError`), so Anvil does not
pass it.

## Evaluation

All evals run through `make eval-*` and write their raw output under
`eval/results/`; RESULTS.md summarises them with the command, dataset slice,
models, seed, wall time and cost. Numbers that need a key or a GPU are
listed under "To measure" with the exact command until they are run.

### Datasets

| Task | Dataset | Slice | Why |
|---|---|---|---|
| classify (easy) | AG News (4 classes) | pool 2,000, held-out 500 | sanity check; near-ceiling parity expected quickly |
| classify (hard) | Banking77 (77 intents, CC-BY-4.0) | pool 2,000, held-out 500 | many classes, short inputs, where selection should matter |
| extract | MIT Restaurant (8 entity types) | pool 1,500, held-out 500 | realistic slot extraction; WNUT-17 is the alternative |
| generate | WikiSQL-style text-to-SQL (BSD) | pool 1,000, held-out 300 | constrained generation with an objective parity metric (execution match) |

Gold labels exist for all four, so each report shows student-vs-teacher
(headline), teacher-vs-gold and student-vs-gold (secondary).

### Metrics and how each number is measured

| Claim | Metric | Method |
|---|---|---|
| Parity | Cohen's kappa student-vs-teacher, 95% bootstrap CI (1,000 resamples), on the held-out teacher-labelled split | `make eval-classify`, `make eval-extract`, `make eval-generate` |
| Ceiling | Teacher self-agreement kappa on a 200-item double-labelled subset (same model, two prompt paraphrases) | part of `make eval-classify` |
| Frontier | Kappa and cost at 100, 200, 400, 800, 1,600 labels for `random`, `uncertainty`, `diverse`; 3 seeds; reported as mean and range | `make eval-frontier` |
| Labels to target | Smallest label count whose CI lower bound reaches kappa 0.8 (and 0.9), per strategy | derived from the frontier run |
| Where it fails | Per-class kappa, confusion vs teacher, agreement by confidence decile and by input length | part of every eval |
| Calibration | ECE before and after temperature scaling; coverage at target kappa 0.9 and 0.95 | `make eval-calibration` |
| Export parity | Max abs logit diff and label agreement PyTorch vs ONNX fp32 vs int8 on held-out | `make eval-export` |
| Speed and cost | p50/p95 latency and throughput of the ONNX server (batch 1 and 32, CPU, 4 threads) vs the teacher's measured latency; $ per 1,000 inputs for student (amortised label cost + compute) vs teacher | `make bench` |
| Selection unit study | Synthetic blobs with a logistic student: labels to 95% accuracy per strategy | `make eval-select` (offline, seconds) |

### Baselines

- Random sampling at every label budget (the frontier's reference curve).
- Majority class and a TF-IDF + logistic regression student trained on the
  same teacher labels (shows what the encoder adds).
- Zero-shot ModernBERT is not a thing; the honest "no training" baseline is
  the teacher itself at its cost and latency.

### Models and cost policy

The product default teacher is `claude-opus-5-5` (effort `low`, structured
outputs, cached). Evals use the cheapest model that answers the question:
`claude-haiku-5-5` for the frontier curves (about 10,000 labels across
rounds and seeds, under $2 at 2026-10 prices) and one `claude-opus-5-5` pass
on Banking77 (about $5) to show the parity table for the default teacher.
Every eval records input/output tokens and dollars from `usage`. Message
Batches halve the cost of large pools and are used when a batch exceeds
500 items.

## Release

- **Package.** `pip install anvil-distil` from PyPI (`uv build`, trusted
  publishing workflow guarded by `if: github.event_name == 'release'` and the
  presence of the publishing environment). Importable as `anvil`, CLI `anvil`.
- **Models.** Trained students publish to the Hugging Face Hub under the
  maintainer's namespace with `anvil push`, which writes a model card rendered
  from the student's own eval report, calibration, export gates and label
  cost. It runs on the machine that trained the student and reads `HF_TOKEN`
  from the environment (changed in M7: a dispatch workflow would have to
  retrain the student, since trained students are not in the repository).
- **Image.** A CPU Dockerfile for `anvil serve` (ONNX Runtime, no torch in
  the runtime stage) published to GHCR on release.
- **Demo.** A Colab notebook (`notebooks/anvil_gpu.ipynb`) that reproduces
  the GPU frontier run; a README GIF of `anvil loop` on Banking77.
- **Secrets the maintainer adds.** `ANTHROPIC_API_KEY` (evals and live tests
  in CI; optional), `HF_TOKEN` (in the shell that runs `anvil push`, not a
  repository secret; optional), PyPI trusted publisher bound to the `pypi`
  environment (release). GHCR uses the workflow's `GITHUB_TOKEN`. Nothing
  else. The exact steps are in RELEASE.md.

## Risks

| Risk | Mitigation |
|---|---|
| CPU training is slow: ModernBERT-base on 2,000 × 64 tokens × 3 epochs is roughly 40 minutes on 4 cores, and the frontier needs several retrains | Frontier on CPU uses the MiniLM fast student and 64-token inputs; the ModernBERT frontier runs on Colab (T4) from a committed notebook; results say which student produced each row |
| ModernBERT ONNX export breaks | M1 spike: both `torch.onnx` exporters export ModernBERT-base with max logit diff 8e-06; parity check gates serving. int8 is the weak part (per-tensor 0.906 argmax agreement on an untrained head, per-channel broken, dynamo graphs need stale `value_info` stripped before quantizing), so int8 is opt-in and gated on the trained model |
| Teacher labels are noisy, so the kappa ceiling is below 1 | Measure and report the teacher self-agreement ceiling; the error analysis separates "student disagrees with a consistent teacher" from "teacher is inconsistent" |
| Span alignment loses entities (teacher offsets off by one, overlapping spans) | Verify each span's text against the input, snap to token boundaries, report the unaligned rate; refuse to train when it exceeds 5% |
| Active learning gain is small on easy tasks | Report it honestly on AG News; the hard dataset (Banking77) is where the claim is made; the synthetic study isolates the mechanism |
| No key in the build environment | Harness and fixtures first; every key-requiring number listed under "To measure" with its command and cost estimate; replay recordings keep integration tests meaningful |
| Dataset licences | Banking77 CC-BY-4.0, WikiSQL BSD, MIT Restaurant public; AG News is used under its common academic terms; the loader records the licence in the run metadata and the model card |
| Dependency weight (torch + transformers + onnxruntime) | `uv` lockfile, CPU-only torch index in CI, a runtime extra (`anvil-distil[serve]`) that excludes torch |

## Plan changes

- **M1 (2026-10-16).** Export moves from optimum-onnx to `torch.onnx`
  (optimum-onnx 0.1 pins `transformers<4.58`; verified with uv's resolver).
  The `reference_compile` workaround is dropped (removed upstream in
  transformers 5.20; measured in the spike). int8 becomes opt-in with a gate
  on the trained student instead of a logit tolerance (spike: per-tensor int8
  logit diffs around 1 even in the best variant). The `tiny` test student uses
  a hand-built word-level vocabulary because the `tokenizers` trainers are not
  deterministic across processes. The RESULTS.md renderer moves to M2, where
  the first eval produces numbers to render; until then RESULTS.md cites its
  raw files table by table. Recorded fixtures: the recording and replay
  transports and the replay test are in place, but no real Claude recording
  is committed yet because the build environment has no key; `make record`
  creates them (under $0.01). Held-out membership hashes the input text
  rather than its id, so duplicate texts cannot leak across the split.
- **M2 (2026-10-17).** Early stopping uses a validation slice carved out of the
  *training* labels by a seeded text hash (10% by default), not the held-out
  split: choosing the epoch on the set the headline kappa is reported on would
  bias it upward. Evals replay committed label files (`eval/labels/`, one JSONL
  row per label with its tokens and cost) rather than per-request recordings,
  so a 2,500-label run stays one reviewable file; `make record` keeps the
  per-request recordings for the unit-level replay test. Banking77 loads from
  the `legacy-datasets/banking77` parquet mirror at a pinned revision (the
  `PolyAI/banking77` loader is a script, which `datasets` 5 no longer runs);
  `datasets` lives in a separate `eval` dependency group so CI does not install
  pyarrow. With no key in the build environment, `make eval-classify
  TEACHER=gold` runs the whole harness with each dataset's gold labels as the
  teacher (model id `gold`, never mistaken for Claude): it measures the student
  and the statistics on real data, not parity with Claude, which stays under
  "To measure" with its command and cost. The training loop resumes from
  per-epoch checkpoints (`anvil train --resume RUN`) and fingerprints the
  config and the training data, so a resume on other data is refused. The
  student and the TF-IDF baseline are scored on the same held-out items, so
  the eval compares them with a paired bootstrap of the kappa difference
  rather than by whether two separate intervals overlap. A second training
  seed moved AG News kappa by 0.053 (about 70% of one run's interval width)
  and left Banking77's unchanged while flipping 15% of its predictions, which
  confirms M3's three seeds per frontier point. Known gap: a recorded Claude
  run with a refused input cannot be replayed (the replay teacher treats any
  missing label as an incomplete recording); M3 records refusals alongside
  labels before the first paid frontier run.
- **M3 (2026-10-17).** The known gap above is closed: label files record
  teacher failures (refusals, truncated or invalid answers) as rows with a
  `reason`, a replay returns them with their original reason and cost at $0
  spent, and only inputs with no row at all count as an incomplete
  recording. `select.py` ships the `select_batch(pool, k, strategy, seed)`
  interface, the `random` baseline and a contract test suite (property tests
  with hypothesis plus oracle cases) for all four strategies; `uncertainty`,
  `margin` and `diverse` are declared and their tests are expected failures
  until they are written, so `make eval-frontier` and `make eval-select`
  report them as "not implemented yet" and the measured curves are the
  random reference. Round 0 of every loop is a random draw that depends only
  on the seed, so all strategies of a seed share their first student. The
  CPU frontier student is MiniLM-L6 (the risk table's fast option), trained
  for a fixed length (at least 600 optimizer steps, five epochs once the set
  is large) without early stopping: at 100 labels a 10% validation slice is
  ten inputs for up to 77 classes, and in a pilot (output not kept) it
  stopped training at epoch 4 and kept an untrained epoch 1.
  `StudentSpec.min_steps` provides the fixed length; the learning rate (5e-4)
  was picked in the same pilot, scored on pool inputs outside the training
  slice, never on the held-out split. "Labels to
  kappa t" is reported two ways: the smallest budget whose mean kappa over
  three seeds reaches t, and the smallest at which every seed's 95% interval
  lies above t. The loop's dollar budget counts label cost (what the labels
  cost to make), not spend, so a replay stops where the live run did; it
  covers the held-out labels too, which are bought first. No key exists in
  the build environment, so the frontier is measured with gold labels as the
  teacher (`TEACHER=gold`); the Claude frontier is under "To measure".
  Message Batches are deferred: a frontier buys at most about 2,500 labels
  per dataset, shared by every strategy and seed, which the per-input cached
  requests handle; batching returns when a pool is large enough to need it.
- **M4 (2026-10-18).** The teacher returns each mention's `text`, `type` and
  claimed `start` (no `end`: the end is the start plus the text's length, so
  the two cannot disagree); the schema has no `minimum` on `start` because
  structured outputs do not support numeric bounds. The text is trusted and
  the offset is only a hint: `align.py` matches each mention by the strictest
  of six rules that finds it (exact, shifted to the nearest occurrence, case,
  whitespace, NFC, trimmed punctuation) and never lets a match split a letter
  from its combining accent. Answers are stored raw (the mentions' canonical
  JSON in the label column), so alignment runs at train and eval time and can
  change without paying for labels again; the store, cache, label files and
  replay needed no change. Among several occurrences of a mention's text the
  one on word boundaries wins, then the nearest to the claimed offset ("in" is
  not found inside "dining" while a whole word "in" exists); an identical
  mention listed twice takes a second occurrence when the text has one and is
  a duplicate otherwise. Overlapping spans keep the longer (BIO cannot nest).
  A span the `max_length` cut runs through is dropped as `truncated` rather
  than trained as a stump.
  The 5% unaligned gate counts drops at both stages, text and tokens, and runs
  before the first training step. Token kappa is computed over whitespace
  words, not the student's subword tokens, so it is comparable across
  students; both extraction intervals resample sentences, not words. MIT
  Restaurant is read from the T-NER copy's raw JSON files at a pinned revision
  with `huggingface_hub` (its loader script does not run under `datasets` 5),
  sampled at 2,000 sentences with a 25% held-out fraction (about 500 held-out,
  1,500 pool). The baseline is a gazetteer of the teacher's training spans
  rather than TF-IDF, which does not tag spans. An alignment stress study
  (gold offsets corrupted the ways a model gets them wrong) runs on every
  invocation and measures the repair rules on real sentences. `anvil loop`
  refuses extract tasks: selection over spans is not in this milestone. No key
  exists in the build environment, so the extraction table uses the gold
  annotation as the teacher; Claude parity is under "To measure".
- **M5 (2026-10-19).** Calibration, export and the server measure the M2 students (the
  same ModernBERT-base runs as the parity table: retraining them reproduced the committed
  training log step for step), so their numbers are comparable with it; `eval/student.py`
  finds the student in the eval workspace by its recorded settings or trains it the same way.
  Temperature scaling fits T on the held-out teacher labels; when the fit runs to a bound
  (the student agrees with every one of them, or its few errors have nearly flat logits) the
  NLL has no minimum and T stays 1 (a toy run sent it to the lower bound, where every input,
  nonsense included, scored 1.0 and nothing could escalate). The
  threshold is the largest coverage whose kappa on the answered inputs reaches the target,
  by default on a one-sided 95% bootstrap lower bound rather than the point estimate; the
  in-sample choice is checked out of sample by refitting T and the threshold on random halves
  of the held-out split and scoring the other half. A calibration that finds no threshold
  makes the server escalate every input, so such a bundle is refused without a teacher unless
  a threshold is given explicitly. Export writes a bundle (fp32 graph, optional int8
  graph, `tokenizer.json`, metadata with the calibration, the parity results and the task
  spec, so the server can rebuild the teacher) and only moves it into place when fp32 matches
  PyTorch; tokenization in the parity check goes through the serving tokenizer, so a
  tokenizer mismatch fails the gate too. The int8 gate changed after the first measurement:
  the spike's rule (argmax agreement with fp32 of at least 0.98 on every held-out input)
  rejected the Banking77 int8 graph at 0.964, yet its kappa with the teacher moved by 0.002
  and every one of its flips was on an input the cascade escalates. Agreement is now
  measured on the inputs the student answers at the bundle's threshold under fp32 or int8
  (int8's own confidence decides when it is served; all inputs when there is no threshold),
  still with the 0.01 kappa-drop limit on every input, and the overall agreement is reported
  next to it. The int8 graph runs the probes as the fp32 check does, batched and the first
  16 one at a time: dynamic quantization scales activations per batch, so an input's int8
  logits depend on its batch mates, and a served request is often one input. The committed
  export table predates the single-input runs (RESULTS.md, To measure). The probe also found
  what the spike guessed: quantizing only the MLP down-projections takes agreement to 3%, so
  they stay fp32.
  `anvil serve` imports neither torch nor transformers (a test enforces it), and the serving
  image installs the lock file's serving dependencies without them. Export and serving cover
  classify students; serving the extraction tagger is not in this milestone. `make bench` is
  an eval module rather than an `anvil bench` command; its student cost is measured CPU time
  priced at a stated vCPU-hour rate (an input, not a measurement). With no key, the teacher
  is the gold labels throughout, so teacher latency and cost per 1,000 inputs are under "To
  measure".
- **M6 (2026-10-20).** A `generate` task lists its answer fields under `outputs` (strings);
  the teacher returns them through structured outputs and the store keeps them as one
  canonical JSON object, so classify and extract prompt hashes are unchanged. A one-field
  answer is trained as its bare value, not JSON: wrapping SQL would make the student escape
  every double-quoted column name. The student is trained on its own chat template around
  a system message (the task's instructions, not the teacher's JSON-format prompt) and the
  input; prompt tokens are masked, and `anvil/chat.py` checks rather than assumes that the
  generation prompt is a token prefix of the training sequence, that the answer ends with the
  end-of-turn token (what the template adds after it is not trained), and that the answer's
  tokens decode back to the teacher's text. An example longer than `max_length` is dropped,
  never cut, under the same 5% gate as span alignment. The training loop gained
  `trainable_only` checkpoints (the adapter, not 2 GB of frozen base per copy). Early
  stopping uses greedy exact match on the validation slice with the validation loss as a
  bounded tie-break: exact match stays 0 for several epochs at first, and a stop on that tie
  kept the first epoch. Decoding is greedy with every setting written out, because Qwen's
  shipped generation config samples and sets a repetition penalty of 1.1, which penalises
  exactly the column names SQL has to repeat. "Merged export" is the adapter folded into the
  base weights as a plain transformers checkpoint, gated on identical completions and logits
  within 1e-3 against the adapter model; ONNX for a decoder needs a KV-cache graph and a
  decoding loop, which is left out. WikiSQL is read from the Hub's parquet conversion at a
  pinned commit (its loader is a script), each gold query rendered as SQLite over a table
  named `t`; execution match runs both queries in an in-memory, authorizer-restricted,
  step-limited SQLite copy of the question's table with case-insensitive text columns (as
  WikiSQL's own evaluator). Because a small table lets different queries return the same rows,
  the report also gives strict normalised-SQL match, execution match on questions whose
  reference returns a row, and the judge sample, which compares a Claude judge's verdicts
  with execution match item by item (it needs a key: "To measure"). The baseline is the base
  model zero-shot on the same prompt. With no key the teacher is WikiSQL's own queries
  (`TEACHER=gold`). `anvil loop` and `anvil calibrate` stay classify-only, and serving the
  generator is not in this milestone. Scoring found that 22 of 300 WikiSQL references aggregate over
  no matching rows and return one `NULL` row, which any other aggregate over nothing matches,
  and 8 more are a `COUNT` over no matching rows, which returns 0 and matches any `COUNT` with
  a wrong filter. A reference now counts as empty when it returns the same result on a copy of
  its table with no rows, a definition that needs no list of aggregates. Since training and
  greedy decoding are deterministic, `eval.generate --rescore` scores a run's stored queries
  again instead of retraining for two hours; the report keeps the raw completions and the
  zero-shot per-item results so a later scorer change can be replayed from the committed file.
  A recorded judge verdict is keyed by the question and a hash of the exact pair judged, since
  the candidate is the student's query and changes with every retrain; the rubric states that
  text compares case-insensitively, as the sandbox does. The review of this milestone also
  bounded the sandbox's result size (the row and length caps were independent, so ten
  thousand rows of large blobs could exhaust memory, and the quadratic built-ins run inside
  one VM instruction where the step limit cannot interrupt them: the length cap is 10 KB and
  results have a byte budget), made an answer longer than `max_new_tokens` a counted drop
  (it trained fine and could never be generated in full), stripped bare targets (a leading
  newline merges with the template's own into one Qwen token, so the prompt was no longer a
  prefix), and added the base model's own end tokens to the stop set (Qwen2.5-Instruct's
  tokenizer names only `<|im_end|>` while its generation config also stops on
  `<|endoftext|>`; the stored WikiSQL completions show neither leaked, so no number changed).

- **M7 (2026-10-21).** `anvil push` takes an export (an ONNX bundle or a merged generator),
  writes a model card into it as `README.md` and uploads the directory to a Hub model repo,
  private unless `--public`. Every number in the card is read from files next to the student:
  the `anvil eval` report, found two directories above the export (`<workspace>/exports/<run>`,
  which also covers the eval harness's workspaces) or under `ANVIL_HOME/<task>`, and only if it
  measured the same teacher and prompt; the calibration and parity gates in the export metadata;
  the label cost from the store. The store does not record which labels a student trained on,
  so the cost is every label for that teacher and prompt, and the card says so. Bundles now
  record their student run (`run`) so the report can be found. The Hub push is a local command
  rather than a dispatch workflow (Release section). The release workflow runs on a published
  GitHub release (a manual run builds and checks only): a tag-version check, `uv build`, the
  clean-venv wheel check, then PyPI by trusted publishing and both images to GHCR, each guarded
  by `if: github.event_name == 'release'` and the repository name. The wheel check resolves
  dependencies from PyPI with CPU torch, not from `uv.lock`, so it tests the published ranges;
  `huggingface-hub` became a declared dependency (it was only transitive through
  `transformers`). Training packages stay core dependencies: `anvil-distil` without torch could
  only serve, and the serving image already installs that subset from the lock file. RESULTS.md
  gained a generated spend ledger (every committed run, its command, commit, wall time and
  dollars). No new measurement needed a key; Claude parity stays under "To measure".

## Evolution round 1 (2026-10-21)

v1 is merged (M1-M7). Before calling the project finished I re-ran what the repository can
measure without a key and asked what the results leave unanswered.

**Evidence.**

- `make check`: 926 passed, 1 skipped, 24 xfailed (the owner's selection strategies), 2 min 11 s.
  `make demo`: 98 s, output identical to the README. `make eval-select` reproduces the committed
  report byte for byte apart from wall time (16 s against 25 s).
- Every number in RESULTS.md has the dataset's gold labels as the teacher. The "teacher
  ceiling" column is `n/a` in all four parity tables, teacher-vs-gold is never shown, and the
  question the project is named for (how close does the student get to a *fallible* teacher,
  and does it copy the teacher's mistakes) has not been observed once. `OllamaTeacher` is in
  the component table but not in the code (`anvil/teacher/` has `claude`, `fake`, `labelfile`).
- A pilot with a local open model as the teacher (Ollama 0.40.7, `qwen2.5:3b`, the repo's own
  system prompt and JSON schema as the `format`, temperature 0, `num_ctx` 2048, the first 60
  inputs of the `make eval-classify` sample (`eval.data.sample` with the config's size and seed,
  pool and held-out mixed), one `POST /api/chat` per input from a throwaway client script; the
  rows are not committed, M8's labels of the same sample supersede them, and a re-run of the
  first 15 Banking77 inputs returned the same 15 labels):
  Banking77 33/60 agree with gold (kappa 0.54), 0 invalid outputs, median 1.7 s per label with
  the system prompt prefix-cached (about 505 prompt tokens per request); the same 60 under the paraphrased ceiling prompt
  agree with the first pass 47/60; AG News 46/60 (median 2.5 s). `qwen2.5:7b` scores 36/60 on
  Banking77 at 3.8 s per label and agrees with the 3B model on 40/60. So a laptop can label
  the whole 2,700-input sample in about 1.5 h, with a teacher noisy enough to make the
  measurement interesting (the student trained on gold reaches 0.842).
- The cascade's product number (82.3% coverage at kappa 0.9 on Banking77) was chosen and
  checked only on halves of the same held-out split. `anvil/calibrate.py` escalates on
  confidence alone, and a toy run in M5 already showed every input, nonsense included,
  scoring 1.0 when the temperature fit ran to its bound. Nothing measures what the served
  bundle does with inputs from another distribution.
- The one-sided 95% percentile bound behind the threshold rule kept the target in 90.5% and
  87.0% of unseen halves. That is not a coverage measurement (the unseen half's own estimate
  is noisy, and the rule takes the best of many thresholds), so whether the bound itself covers
  95% has never been measured; `anvil/evaluate/bootstrap.py` names BCa as the upgrade and
  its coverage test covers one regime (kappa 0.7, 200 items, 5 labels), while the rule is
  applied at kappa 0.9-0.97 on about 400 accepted inputs with 4 or 77 labels.

**New milestones.**

- **M8, the first fallible teacher.** Question: when the teacher is a small open model, is
  student-vs-teacher kappa bounded by the teacher's paraphrase self-agreement, and does the
  student agree with gold more than its teacher does? Hypotheses (3B teacher, from the pilot):
  teacher-vs-gold kappa 0.50-0.60 on Banking77 and 0.65-0.75 on AG News; ceiling kappa about
  0.75 on Banking77; student-vs-teacher below the ceiling; student-vs-gold above teacher-vs-gold
  by at least 0.05 on AG News, where the teacher's errors look unsystematic, and within 0.05 of
  it on Banking77, where the pilot's repeated confusions (`reverted_card_payment` labelled
  `cancel_transfer`, `automatic_top_up` labelled `top_up_by_card_charge`) should reappear in
  the student's confusion matrix; and the lower-bound rule finds no threshold at kappa 0.9 on
  Banking77, because no student can reach 0.9 with a teacher whose self-agreement is below it,
  so the target must be read against the ceiling (the ceiling is measured on all inputs and the
  rule on the confident ones, where the teacher may be more consistent: a threshold found
  there refutes this part, and the run reports the ceiling on the accepted inputs too). A matched synthetic control (gold labels
  corrupted at the teacher's measured error rate, once uniformly and once through fixed
  confusion pairs) says which of the two kinds of noise the real teacher is.
  Command: `make eval-classify TEACHER=ollama` on both datasets (labels land in `eval/labels/`
  and every later run replays them at $0, with no Ollama server), then
  `make eval-calibration TEACHER=ollama` and `make eval-noise`. About 5 h of laptop CPU in
  all: 1.3 h of labelling and about 1 h of ModernBERT training per dataset (the gold
  Banking77 run took 57 min), plus the MiniLM control.

  **Outcome (built).** Labelling took 1.8 h (AG News) and 1.3 h (Banking77) of server time.
  The two students trained in 41 and 68 min, the control in 2.5 h of shared CPU, all at $0.
  Of the hypotheses:
  - Teacher vs gold held: 0.719 on AG News, 0.544 on Banking77.
  - Ceiling about 0.75 on Banking77: refuted. Self-agreement was 0.831.
  - Student vs teacher below the ceiling held: 0.861 vs 0.937 and 0.667 vs 0.831 on the same
    inputs.
  - Student beats teacher on AG News by at least 0.05: refuted. Student minus teacher vs gold
    was -0.023 [-0.059, 0.013] (Banking77 -0.004 [-0.037, 0.030]). The student repeats 73% and
    50% of the teacher's held-out errors.
  - No kappa-0.9 threshold on Banking77: refuted, as the plan allowed. One exists at 31.9%
    coverage, where the teacher's self-agreement on the accepted ceiling inputs is 0.936.
  - The control answers the "which noise" question: not random noise. Uniform noise at the
    same error count costs MiniLM 0.05 (AG News) and 0.28 (Banking77) of kappa against gold;
    the teacher's labels cost 0.19 and 0.34, close to its confusion matrix dealt to random
    inputs (0.20 and 0.37). But the teacher-trained student repeats more of the teacher's
    held-out mistakes than the pair-trained one (77% vs 52%, 55% vs 39%), so part of the
    noise is tied to the inputs, not only to the class pairs.

  The consequence for the product: a parity number against a fallible teacher can look good
  (0.847) while the student sits at the teacher's accuracy. The cascade then serves the
  teacher's systematic errors at full confidence.

  Review fixes: the pinned digest is now part of the label key (re-pinning used to replay the
  old weights' labels), and transient Ollama errors are retried before they are recorded.
- **M9, the cascade off-distribution.** Question: what does the served Banking77 bundle do with
  inputs it was never meant to see? Hypotheses: on Banking77's own test split coverage stays
  within 3 points of 82.3% and kappa on the answered inputs stays at or above 0.9; on CLINC150's
  out-of-scope utterances the student answers at least 40% above the served threshold with a
  label that is wrong by construction; a free score from the same forward pass (max logit or
  energy, or distance to the training embeddings) separates in- from out-of-distribution
  inputs with an AUROC at least 0.05 above max-softmax at under 3 points of in-distribution
  coverage. Command: `make eval-shift TEACHER=gold`.

  Built (`eval/shift.py`, datasets pinned in `eval/shift.yaml`). The bundle measured is a
  retrain: the M5 student did not reproduce on a different CPU generation (losses differ at
  the sixth digit from step 1, early stopping picked epoch 5 instead of 8), so the
  hypotheses are read against its own held-out numbers (78.6% coverage, threshold 0.691).
  H1 held: the test split gives 78.4% coverage at kappa 0.946 with gold. H2 was refuted:
  2.6% of CLINC150's out-of-scope requests and 0.7% of AG News items clear the threshold,
  because a 77-way softmax spreads mass on inputs that fit no intent. H3 was refuted: energy
  is the best free score at +0.016 AUROC over max softmax (interval excludes zero), and the
  embedding distances do no better (level on CLINC, worse on AG News). The served rule stays max softmax. Added on the way: a
  reading without the 182 test inputs that are near-copies of training rows (kappa
  unchanged at 0.945), and an `IN_DISTRIBUTION_NOTE` on every model card that has a
  threshold.
- **M10, does the interval cover?** Question: at the kappa, sample size and label count where
  `choose_threshold` applies it, does the one-sided 95% percentile bound cover 95%? Hypotheses:
  at kappa 0.95 with 250 items it covers 88-92%, BCa (bias and acceleration from the jackknife,
  computed from marginals like the replicates) 93-96%, and at 77 labels with 100 items both
  show an estimator bias no interval fixes; switching the rule to BCa costs at most 3 points of
  coverage on the committed Banking77 logits; and the threshold search itself (the largest
  coverage whose bound clears the target, over every candidate threshold) holds the target less
  often than a single bound at a fixed threshold. Command: `make eval-coverage` (a simulation,
  minutes, offline) and `make eval-calibration` from `logits.npz`.
  Outcome (M10 built). The percentile bound covers 93.1% pooled and BCa 93.0%. The first
  hypothesis held for 4 labels (89.6%) but not for 77 (94.6%). BCa's 93-96% was refuted: its
  worst 4-label cell covers 90.6%, and it does worst at 77 labels with 100 items (88.6%), where it reads
  ties on the discrete disagreement count as bias. The estimator bias was refuted (under 0.002
  everywhere). The coverage cost held on the full held-out split (at most 1.7 points), but on the
  unseen halves BCa held the target less often on Banking77 (gold) and cost AG News up to 13
  points of median coverage. The search hypothesis held and is
  small: 90.8% against 93% for one bound at a fixed size, with the point rule at 49.7%. The
  default stays `lower` (percentile). Changes: the search grid drops target 0.85, where the
  oracle threshold already answers 98%. To fit the one-minute CI budget, the cells run 500 and
  30 replications, not the thousands a paper would use, so the search is read pooled.

**Rejected.**

- A committee of three seeds as the escalation signal: about 5 h of ModernBERT retrains per
  dataset, the argmax changes with the ensemble so the coverage gain is confounded, and it
  triples the serving cost the bench exists to minimise.
- MiniLM against ModernBERT under one recipe with three seeds: about 10 h of CPU for a
  comparison the frontier (0.820 at 1,600) and the parity table (0.842 at 2,000) already
  bound, and "halves the seed range" cannot be falsified with three draws.
- Variance decomposition on the frontier (five seeds): worthwhile, but it is the error bar for
  the owner's strategy study and belongs with it.
- Selective prediction for the generator: the "query runs" signal is dead for the trained
  student (4 errors in 300), so it reduces to a token-probability threshold; a later round.
- Length-bucketed batching in the server: a half-day with a predictable answer, and the
  cascade serves batch 1.
- The strategies in `anvil/select.py`: reserved, as before.

**Review.** I re-ran `make check` (926 passed, 1 skipped, 24 xfailed, 2 min 14 s) and
`make eval-select` (byte-identical apart from wall time and commit), recomputed every pilot
figure from its rows, and re-labelled 15 Banking77 inputs with `qwen2.5:3b` (15/15 the same).
Kept all three milestones. Sharpened: M8 gets a time budget, replays its labels as
`TEACHER=ollama`, and reports the ceiling on the accepted inputs, since that is where the
threshold rule applies; M10 also simulates the threshold search, because the rule picks the
best of many thresholds and a fixed-threshold coverage study would miss that selection
effect. The pilot's note and raw rows moved out of this change (a plan change touches only
PLAN.md and the roadmap); the method is above.

## Evolution round 2 (2026-10-23)

Round 1 is merged (M8-M10). Before calling the project finished I re-ran everything the
repository can measure without a key, read the three new result sections against the questions
they set out to answer, and spent an afternoon of throwaway scripts on the questions they left
open (nothing from those scripts is committed; the method of each is below, and each milestone
re-measures it properly).

**Evidence.**

- `make check`: 1070 passed, 1 skipped, 24 xfailed (the owner's selection strategies), 1 min 57 s.
  `make demo`: 68 s, output identical to the README. `python -m eval.coverage --check`: 0 of 144
  counts differ, 16 s on 4 cores. `make eval-select`, the four `eval.calibration --logits`
  analyses and `eval.shift --scores` reproduce their committed reports (a handful of floats
  differ in the sixteenth digit on this CPU; the shift report is byte-identical).
- Still no key, so no Claude number exists: 23 committed runs, $0. The parity question the project
  is named for has one answer so far, the M8 teacher, and that answer is the problem. The student
  agrees with `qwen2.5:3b` at 0.847 and 0.687 but with gold at 0.696 and 0.540, so the cascade's
  "coverage at kappa 0.9" is coverage at agreement with a teacher that is wrong on 21% and 45% of
  held-out inputs. Joining the committed `logits.npz` of the two M8 students to the gold labels (a
  few minutes, no model) says what that means at the served threshold. On Banking77 the student
  agrees with the teacher at 0.934 on the 32% of inputs it answers and with gold at 0.754, and the
  teacher itself scores 0.721 with gold on those inputs; the cascade (student where it answers,
  teacher elsewhere) scores 0.554 against gold, the teacher alone 0.544 (the report's temperature
  and 0.9 threshold). At coverages of 90%, 70%, 50% and 30%, student-vs-gold and teacher-vs-gold
  on the same inputs are within 0.035 of each other on both datasets. The student's max softmax separates "the teacher is wrong here" from
  "right" with an AUROC of 0.668 (Banking77) and 0.799 (AG News); the student's probability of the
  teacher's own label does a little better (0.736 and 0.812). RESULTS.md's conclusion ("telling
  consistency from correctness needs gold labels or a better teacher") was stated, not measured,
  and the noise control left one thread: the teacher's labels cost what its confusion matrix
  costs, yet the student copies 77% of its held-out mistakes against 52% for the same confusions
  dealt at random, so the errors follow the inputs. Nothing has asked whether a student trained on
  those labels can see them coming.
- M10 closed with a named next step: both bootstrap bounds cover 93% rather than 95%, the
  estimator is unbiased, and "a bound built on the disagreement count itself, such as an exact
  binomial bound on 1 - agreement, is the next thing to try". A throwaway simulation of that bound
  (one-sided Clopper-Pearson on the agreement count, kappa through the sample's chance term; the
  population of `eval/coverage.py`, 300 replications per cell, 16 s) covered at least 94.0% in
  every one of the 18 cells and 95.3-98.7% in sixteen of them, against 90.0-96.3% for the
  percentile bound on the same samples; a Wilson score bound did the same except at 4 labels and
  100 items, where it covered 94.7-96.0% to Clopper-Pearson's 98.0%. The bounds sit 0.002 (500
  items) to 0.020 (4 labels, 100 items) of kappa below the percentile one. Applied to the four
  committed `logits.npz` with the rule's shape (largest coverage with at least 30 accepted inputs
  whose bound clears the target), that costs 1.5 points of served coverage on Banking77 (gold) at
  0.9 (82.3% to 80.8%) and 0.8 at 0.95, but 8.8 points on AG News (gold) at 0.9 (75.7% to 66.9%;
  Wilson 72.7%), and on AG News at 0.95 neither exact bound finds any threshold where the
  percentile rule serves 41.9%, the same setting where the M5 split study saw the percentile
  rule hold its target on only 82.0% of unseen halves. So the honest bound is cheap at 77 labels
  and expensive at 4, and whether the percentile rule's 4-label coverage was ever real is open.
- The cascade exists for one of three students; the README lists "the extraction and generation
  students in the cascade" as open. The extraction report already stores one confidence per
  held-out sentence (the tagger's minimum token probability, `EncoderTagger.predict_with_confidence`)
  next to the teacher's, the student's and the gold spans. Read today from `report.json`: that
  confidence separates the 220 sentences with an error from the 280 clean ones with an AUROC of
  0.841; the half the tagger is surest of has entity F1 0.896 against 0.727 overall and the top
  40% 0.927; and boundary errors, the dominant failure (127 of 237 misses), are the more
  detectable kind (AUROC 0.778 on 115 sentences) against type errors (0.682 on 38). The generator
  stores completions only, no token probabilities, and its one free signal ("the query runs") is
  dead at 4 errors in 300.
- Unchanged from round 1: the 4-label shift study is under "To measure" with its command; the
  export table predates the single-input int8 probes; students do not reproduce bit for bit
  across CPU generations; `select.py` waits for the owner.

**New milestones.**

- **M11, a bound on the count itself.** Question: does a bound built on the agreement count
  cover 95% where the bootstrap bounds cover 93%, and what does honesty cost in served coverage?
  Two rules join `choose_threshold`: `exact` (one-sided Clopper-Pearson on the number of
  agreements, mapped to kappa through the sample's chance term, which is treated as known) and
  `wilson` (the score bound, the same mapping); neither resamples, so the simulation gets cheaper,
  not slower. Hypotheses, from the pilot: pooled over the 18 fixed-sample cells both cover at
  least 95% with no cell under 93%, and over-cover (above 96.5%) in the 4-label cells with 100
  items, where the percentile bound covers under 92%; the threshold search's chosen threshold
  truly keeps its target in at least 93% of searches with either (90.8% for percentile); on
  Banking77 (gold) the served coverage at 0.9 drops at most 2 points and on AG News (gold) at
  least 5, and no exact threshold exists at 0.95 on AG News; on the unseen AG News halves at
  0.95, where the percentile rule held the target in 82.0% of splits, a rule that finds a
  threshold holds it in at least 90% of the splits where it finds one (the share of splits with
  no threshold is reported beside it, since "never answers" is the trivial way to hold a target),
  so the percentile rule's 41.9% was coverage it could not keep. The chance term's own sampling error, which the plug-in ignores, shows up (if anywhere)
  as under-coverage at 4 labels and 100 items; the pilot saw none. Default: whichever rule the
  table justifies, by label count if the answer differs between 4 and 77, with the reason written
  down; the model card names the rule. Command: `make eval-coverage` (still under the 60 s CI
  check), then `python -m eval.calibration <dataset> --logits ...` on the four committed files.
  Minutes of CPU, no retraining.
  Outcome (M11 built). Pooled coverage held: exact 96.5%, Wilson 96.2% (percentile 93.1% on the
  same samples), worst cell 94.4% for both. Over-coverage at 4 labels and 100 items held for
  exact (96.8-98.6%) but for Wilson in one cell of three; the percentile bound was under 92% in
  two of the three. The search held: 96.7% (exact) and 95.9% (Wilson) against 90.8%. The served
  coverage hypotheses held (Banking77 gold 1.4 points at 0.9, AG News gold 8.8, no exact threshold
  at 0.95 on AG News), but the label count is not the cause: the `qwen2.5:3b` Banking77 student
  loses 18.1 points. My hypothesis is the curve's flatness near the target, confounded there by a
  smaller accepted set.
  The AG News 0.95 halves refuted the conditional prediction. Exact found a threshold in 16% of
  splits and held it in 75% of those (24 of 32; Wilson 25% and 80%, 40 of 50), likely because a
  fitting half that clears is a lucky one (not tested separately). Unconditionally, exact served a missing cascade in 4% of splits against the
  percentile rule's 18%. The chance term's plug-in showed no under-coverage the simulation can see
  (balanced marginals only). Added: a pointwise
  table (exact binomial sums over agreement rates), which shows Wilson covering p_o as little as
  92.5%. Default: `exact`, for both label counts, with the reason in RESULTS.md; the committed
  bundle keeps the percentile threshold until the export is re-run ("To measure").
- **M12, the tagger in the cascade.** Question: does the threshold rule port from kappa over
  labels to entity F1 over sentences, and does the tagger's confidence see the errors it makes?
  `choose_threshold` is generalised to a per-input statistic with sentence-resampled replicates
  (`anvil/evaluate/extraction.py` already computes them); `eval.extract --predictions
  <report.json>` re-runs the analysis from the committed predictions with no model: the
  coverage-vs-F1 curve, the threshold at F1 0.9 and 0.95 under the point and lower-bound rules,
  an M5-style split study on unseen halves, and F1 by error kind above and below the threshold,
  with the kinds taken from M4's own span matcher (`wrong_boundary`, `wrong_type`, `wrong_both`,
  `missed`, `spurious`) so the counts match the committed report. Hypotheses, from the pilot: the lower-bound rule gives 35-45% sentence
  coverage at F1 0.9 (point estimate about 50%) and holds it on at least 85% of unseen halves;
  the AUROC of the minimum token probability for "this sentence has a boundary error" exceeds
  that for a type error by at least 0.05 (each kind against the same clean sentences, a
  sentence-resampled interval on the difference), because the wavering edge token is exactly what
  the minimum picks up; with only 38 type-error sentences the interval may well include zero, and
  the result says so either way. `anvil calibrate` and `anvil serve` stay classify-only:
  a threshold nothing serves is a checkbox, and the tagger's export is a later milestone if this
  one says the confidence is worth serving. Minutes of CPU from the committed report; a 15-minute
  retrain only if per-token probabilities turn out to be needed.
  Outcome (M12 built). Coverage held: the lower-bound rule answers 41.8% of sentences at F1
  0.9 (point 46.0%) and 23.2% at 0.95. The hold rate was not confirmed: 84.0% of unseen halves
  (168 of 200, exact interval 78.2-88.8%, which holds the predicted 85%; BCa 86.5%, point 44.0%), below the 90.5% the
  percentile rule reached on Banking77, and F1 has no binomial count for M11's exact rule.
  The AUROC hypothesis was not confirmed: against the same 280 clean sentences, boundary 0.863
  and type 0.822, a difference of +0.041 [-0.021, +0.108]. The pilot's 0.096 compared each kind
  with every other sentence, whose negatives include the other kind's low-confidence sentences
  (106 boundary-only among the type negatives, 29 type-only among the boundary ones). The confidence sees missed entities worst (0.785), and they are the largest
  kind left above the 0.95 cut. The 20 s re-run needed no retraining and no per-token
  probabilities. `anvil calibrate` and `anvil serve` stay classify-only.
- **M13, can the student flag its teacher's mistakes?** Question: M8 ended "telling consistency
  from correctness needs gold labels or a better teacher"; is the student itself a third option?
  `make eval-flag` trains the frontier's MiniLM student out of fold (3 folds) on the 2,000 pool
  labels of each M8 dataset, three ways: the teacher's real labels, gold with uniform noise at
  the teacher's error count, and gold with the teacher's confusions dealt at random (the
  `eval/noise.py` controls, with the same seed-0 corruptions), and flags a training label when
  the out-of-fold student gives it a low probability (the self-confidence score of confident
  learning, Northcutt et al. 2021, which is the prior art this tests on a teacher whose errors
  follow the inputs). Each condition reports precision and recall of the flags against the labels
  that are really wrong, the AUROC, and what dropping the flagged 20% and retraining on the rest
  does to student-vs-gold (one seed, paired bootstrap against the committed seed-0 `eval-noise`
  student trained on the same labels unfiltered). The committed-logits table from the
  evidence above (kappa with gold at the served threshold, the cascade against gold, the
  teacher-error AUROCs) is added to the calibration section as a table, not a hypothesis.
  Hypotheses: on uniform noise the flags reach recall 0.6 at precision 0.7 on both datasets; on
  the real teacher recall at precision 0.7 is at most 0.35 on Banking77 and at least 0.15 below
  the confusion-pair control, because input-tied errors are learned, not resisted (the held-out
  AUROCs are 0.736 and 0.812, so AG News may do better); dropping the flagged 20% and retraining
  moves student-vs-gold by less than +0.03, since what gets flagged is the boundary cases a
  gold-trained student also disputes (22% of the teacher's AG News errors). Command:
  `make eval-flag` (24 MiniLM trainings: 18 out of fold on two thirds of the pool, 6 retrains on
  the kept 80%; the M8 control's trainings took about 510 s each, so about 2.5 h of CPU),
  replaying `eval/labels/`; no Ollama, no key.
  Outcome (M13 built). The cascade table: at the served `exact` threshold the student agrees
  with the teacher at 0.969 (Banking77, 13.7% coverage) and 0.931 (AG News, 82.4%), but with
  gold at 0.725 and 0.772, where the teacher scores 0.710 and 0.776 on the same inputs. The
  cascade against gold is the teacher alone to within 0.003 (paired). Flagging: uniform noise
  flags at AUROC 0.938 and 0.898, the teacher's labels at 0.682 and 0.711. Recall at
  precision 0.7 under uniform noise is 0.977 on Banking77 (held) but 0.471 on AG News (not
  held). The input-tied hypothesis was refuted: the teacher's labels flag about as well as the
  confusion-pair control (recall at precision 0.7 is 0.475 against 0.499 on Banking77, above
  the predicted 0.35 ceiling; 0.015 against 0.000 on AG News). Class-level confusions, not
  input-tied errors, are what the out-of-fold student cannot see. Retraining on the unflagged
  80% gains +0.033 [0.002, 0.065] over the unfiltered student on Banking77 (+0.053 over a
  random drop), borderline on the +0.03 hypothesis, and -0.025 [-0.060, 0.009] on AG News.
  I added two controls beyond the plan's 24 trainings: a random-drop student and an
  unfiltered student retrained alongside. The second showed that the committed reference
  doesn't reproduce: on AG News the same seed and labels score 0.697 against 0.655. So the
  readable comparisons are the same-invocation ones, and single-seed differences of a few
  hundredths are training noise.

**Rejected.**

- Selective prediction for the generator (token log-probabilities as the confidence): needs a
  91-minute retrain that M9 showed may not reproduce across CPUs, and "mean log-probability helps
  somewhat" is the predictable half; once M12 has generalised the rule to any per-input statistic
  it is a two-hour follow-on, so it waits for that.
- The 4-label shift study: worth running, but it is already a "To measure" row with its exact
  command and one YAML of work; it gets run in whichever PR has the idle hour, not a milestone.
- Wiring `anvil calibrate` and `anvil serve` to the tagger now: cut from M12 until its numbers
  say the confidence is worth serving.
- The strategies in `anvil/select.py`: reserved, as before.
- At review: M12's word-boundary snap of the stored spans. It is an extraction fix, not a
  cascade question, and it would have shared a PR with a threshold rule it has nothing to do
  with; it can ride along with the next extraction change.

## Evolution round 3 (2026-12-23)

Rounds 1 and 2 are merged (M8-M13) and the release pass is done. Two things brought the plan
back out: the project has no page a visitor can use, and making one forced a question the plan
never asked. The served student is 211 MB after int8, so it cannot run in a browser tab; looking
for one that can, I ran a baseline that should have been in M2 and it beat the student.

**Evidence** (2026-12-23, 4 CPUs of an EPYC 7763; the pilots are throwaway scripts, nothing from
them is committed, and each milestone re-measures what it relies on).

- `make check`: 1249 passed, 1 skipped, 24 xfailed (the owner's selection strategies), 3 min.
  `make demo`: 87 s. `python -m eval.coverage --check`: 0 of 228 counts differ, 31 s.
  `eval.shift --scores`, `eval.flag --oof`, `eval.extract --predictions` and `make eval-select`
  reproduce their committed reports (only the commit and wall-time lines move). Still no key:
  26 committed runs, $0.
- The served bundle cannot be shown. `eval/results/export-banking77-gold/report.json`: ModernBERT
  is 601 MB in fp32 and 211 MB in int8 (the 22 MLP down-projections stay fp32). No ONNX file is
  committed (`*.onnx` is ignored) and nothing smaller has ever been exported, calibrated or timed.
- Pilot, the frontier's fine-tuned MiniLM through `train` and `export_student` on the committed
  `qwen2.5:3b` Banking77 labels (2,000 pool, the 496 held-out ids, 258 s): kappa 0.652 with the
  teacher and 0.509 with gold (ModernBERT 0.687 and 0.540). 91.9 MB fp32; int8 is 34.2 MB and
  passes the gate at 0.988 agreement only with 6 nodes excluded (23.6 MB and 0.956 with nothing
  excluded). The `exact` rule at 0.9 answers 17.7% of inputs, 48.4% at 0.8. Two same-seed
  trainings gave byte-identical weights and int8 graphs. A 40-step check on one machine gave
  the same weight hash at 4 threads alone and with two processes sharing the CPU, and a
  different hash at 2 threads: contention, RESULTS.md's untested guess for M13's 0.697 against
  0.655, does not change the weights there, and the number of threads does.
- Pilot, the baseline nobody ran: `all-MiniLM-L6-v2` frozen, mean-pooled, with a linear head fit
  in seconds on the same pool and scored on the same 496 ids (one seed, untuned, no interval).
  Kappa with gold:

  | | Banking77 | AG News |
  |---|---|---|
  | `qwen2.5:3b` teacher (committed) | 0.544 | 0.719 |
  | Nearest label-name embedding, no labels at all | 0.591 | 0.529 |
  | Frozen encoder + linear head, 2,000 gold labels | 0.885 | 0.857 |
  | Fine-tuned ModernBERT at 2,000 / fine-tuned MiniLM at 1,600 (committed) | 0.842 / 0.820 | 0.844 / 0.859 |
  | Frozen encoder + linear head, 2,000 teacher labels | 0.562 | 0.674 |

  So on Banking77 the frozen encoder is 0.04 above the fine-tuned student that M2-M11 are built
  on and 0.065 above its own fine-tuned self, a label-free lookup beats the local teacher, and
  on the teacher's labels the encoder makes no difference (0.562 against 0.540 with gold, 0.689
  against 0.687 with the teacher): label noise, not the student, is the ceiling there. The
  encoder alone exports at 90.4 MB fp32 and 22.9 MB int8 with plain dynamic quantization and no
  exclusions (int8 probe 0.877 against 0.891 fp32 on Banking77; 5.5 ms p50 native, batch 1).
  That frozen sentence encoders beat fine-tuned BERT at a few labels per class is Casanueva et
  al.'s result (2020, arXiv 2003.04807), so the finding is that my parity tables never had the row.
  The encoder's model card lists 32 training sets; neither dataset is among them, which is
  "not listed", not "unseen" (Stack Exchange, Quora and Reddit are).
- Pilot, an audited handful of gold labels on top of the 2,000 teacher labels (Banking77, frozen
  embeddings, 3 draws): gold alone scores 0.436 / 0.567 / 0.725 at 100 / 200 / 400 labels,
  teacher labels alone 0.562, and a forward loss correction through a confusion matrix estimated
  from the audited labels (Hendrycks et al. 2018, arXiv 1802.05300) 0.606 / 0.640 / 0.718. On AG
  News 100 gold labels alone (0.770) beat every condition that uses the teacher's. M13 ended on
  "class-level confusions are what the out-of-fold student cannot see"; a confusion matrix is the
  tool aimed at exactly that, and it has not been tried.
- Pilot, the browser pieces: `@huggingface/tokenizers` 0.2.0 (pure JS) on the bundle's
  `tokenizer.json` gave 0 id mismatches on 506 texts including accents, emoji, CJK and
  non-breaking spaces, but it does not truncate. `onnxruntime-web` 1.31.1 (wasm, run in Node, not
  yet a browser) on the int8 fine-tuned MiniLM: 0 argmax flips of 506 against Python ONNX
  Runtime, largest logit difference 0.115, p50 10.0 ms on one thread (Pages cannot send the
  headers threads need). A second graph output with the pooled vector exports; int8 neighbours
  match fp32 ones only 86% of the time, so stored embeddings must come from the graph the page
  runs. The nearest pool example carries the input's own teacher label 66.9% of the time.
  The teacher's paraphrase disagreement as an error signal: AUROC 0.594 and 0.516, dead.

- Second pass over the pilot, with a fresh script (untuned logistic head, C = 10): 0.883 on
  Banking77 (paired against ModernBERT +0.012 to +0.072) and 0.840 on AG News at 64 tokens
  (-0.048 to +0.038) with gold labels; 0.564 and 0.666 on the teacher's. The int8 encoder
  (23.1 MB) keeps the probe's kappa but agrees with fp32 on 97.0% of all held-out inputs, so
  0.98 can only be asked of the answered ones, as the existing gate does. The `exact` rule at
  0.9 answers 92% / 77% of Banking77 / AG News with the gold-trained head and 44% / 75% with
  the teacher-trained one. In Node, 0 tokenizer mismatches of 500 and 0 argmax flips of 496.
- Four things the first draft of this round had wrong, corrected below. Banking77's test split
  is not untouched: M9 scored the served ModernBERT on it (kappa 0.851 on 3,079 rows, logits
  committed), so a bar of 0.86 would have shown almost nothing, while a paired test on six
  times the held-out rows is free. MTEB's protocol is not a full-train fit: it averages ten
  fits on 8 examples per label. A logistic head is a convex fit, so head seeds have no spread
  to report; the training draw does. And a fine-tuned MiniLM (34.2 MB, beside 14.8 MB of wasm)
  breaks the page's 45 MB cap, so it was never a usable fallback.

**New milestones.**

- **M14, does fine-tuning earn its cost at 2,000 labels?** `make eval-probe` (`eval/probe.py`):
  a frozen sentence encoder with a linear head as a third student, on both M8 datasets under
  gold and under the committed `qwen2.5:3b` labels, replaying `eval/labels/`. The probe has not
  been scored on any official test row, so those are the confirmation set; the 496 and 477
  held-out ids were seen in the pilot, so results there are replications and are labelled so.
  Hypotheses: (a) the confirmation: trained on the gold pool labels and scored on Banking77's
  test split, the probe beats the committed ModernBERT logits (M9's `scores.npz`, 0.851) by at
  least +0.02 kappa with a paired interval that excludes zero, also reported without the 182
  near duplicates of the sample; otherwise "the probe beats ModernBERT" is withdrawn; (b) on
  the held-out ids the paired difference is at least +0.02 on Banking77 and within 0.03 either
  way on AG News (no ModernBERT predictions exist for AG News's test split, so the probe's
  score there is reported unpaired); (c) on the teacher's labels the probe and ModernBERT
  differ by less than 0.03 against gold on Banking77 and by less than 0.05 on AG News;
  (d) the label-name lookup is at or above the teacher on Banking77 (the pilot's interval
  touches zero) and below it on AG News; (e) the int8 encoder with nothing excluded costs at
  most 0.02 kappa and keeps 0.98 agreement with fp32 on the answered inputs; (f) under the
  `exact` rule at 0.9 the gold-trained probe answers at least 80% of Banking77 (ModernBERT
  80.8%), and the threshold chosen on held-out keeps kappa 0.9 on the test split. Rules fixed
  before the run: the head's regularisation is chosen by cross-validation on the pool only;
  the spread is over five fresh 2,000-row gold draws from the official train split, beside
  ModernBERT's two committed seeds; the claim is worded "at 2,000 labels with the defaults
  ModernBERT was trained with", since its learning rate and epochs were never tuned; the
  committed fine-tuned MiniLM rows are the same-encoder control, so "frozen against
  fine-tuned" is not confused with "MiniLM against ModernBERT"; an interval that includes zero
  is reported as "no difference detected".
  Outside rows, both on Banking77's test split in accuracy: (1) MTEB's protocol reproduced
  (ten fits on 8 examples per label, logistic regression with `max_iter=100`, dataset
  `mteb/banking77@0fd18e2`) beside its published 0.8004 for this encoder at revision `8b3219a`
  (`embeddings-benchmark/results@155f097`), which checks the harness against someone else's
  number; (2) the probe at 10 and 30 examples per intent and on the full train split beside
  Casanueva et al. 2020 (arXiv 2003.04807, Table 3): fine-tuned BERT 83.42 / 90.03 / 93.66,
  frozen USE+ConveRT 85.19 / 90.57 / 93.36. Their few-shot subsets are not mine and their head
  is an MLP, and the report says so. Their table has fine-tuning overtaking the frozen encoder
  only on the full split, which is the reading (a) should be put beside.
  Also in this PR: an opt-in pooled output for the encoder's ONNX export (no head in the
  graph, so one encoder file serves every head), and RESULTS.md's thread-scheduling sentence
  replaced by a committed hash check of short same-seed trainings (4 threads twice, 4 threads
  with the CPU shared, 2 threads). Minutes of CPU; CI gets unit tests on the tiny encoder.
  Outcome (M14 built). All six hypotheses held. (a) On Banking77's test split the probe scores
  0.889 against ModernBERT's 0.851, +0.038 [+0.026, +0.049] paired, +0.040 without near
  duplicates. (b) +0.041 on Banking77's held-out ids and +0.008 on AG News, but against
  ModernBERT's seed 1 (0.896, no predictions kept) the AG News half would have failed. (c)
  +0.024 and -0.035 on the teacher's labels, no difference detected. (d) The name lookup is
  +0.047 on the teacher on Banking77 and -0.195 on AG News; with the spec's descriptions it is
  -0.032 there. (e) int8 costs at most 0.002 kappa and agrees on at least 99.0% of answered
  inputs, at 23.3 MB with nothing excluded. (f) It answers 92.3% of held-out inputs, and the
  threshold keeps 0.922 on the test split. MTEB's ten published fits reproduce to the row.
  Changes from the plan: the same-encoder control is `eval-noise`'s fine-tuned MiniLM at 2,000
  labels, three seeds with predictions, not the frontier's at 1,600, so it pairs; the hash check
  is its own target (`make eval-threads`) because it needs an idle machine, and has a fifth row
  that restricts PyTorch to AVX2 kernels, since two cloud machines can differ in instruction set
  (contention changes nothing, the thread count and the instruction set do); the lookup has a
  second row with the spec's descriptions. The same-encoder control also differs in pooling ([CLS] pooler against the
  token mean), found after the run: `python -m eval.probe --pooling` puts a frozen head on the
  pooler at 0.853 on Banking77, no difference detected from the fine-tuned MiniLM, so "frozen
  against fine-tuned" is not isolated by that row. For M15: `head.npz` in each `probe-*` directory holds
  the weights the page applies, and `export_encoder` writes the encoder it loads.
- **M15, the student in a browser tab.** Question: does the student give the same answer on a
  visitor's machine as in Python, and how long does it take there? Hypothesis: every committed
  fixture gets the Python label, and single-thread wasm p50 is under 30 ms in CI's Chromium
  (8 to 10 ms in Node). Rules fixed before building: the page ships M14's int8 frozen encoder
  once (23 MB) and the linear heads as small weight files applied in TypeScript; this does not
  depend on (a), because the page reports whatever the parity table says, and if (e) fails the
  existing node exclusions are applied until the gate passes, or the page waits. The headline
  answer is the distilled student's, the head trained on the teacher's labels, since that is
  what Anvil makes; the gold-trained head answers the same sentence beside it, so a visitor
  can watch the student repeat its teacher's mistake. AG News is the default because four
  labels are legible, Banking77 a switch. The threshold is the committed `exact` one at 0.9
  for each head, with its measured coverage. The teacher panel reads "nearest labelled
  example" with `qwen2.5:3b`'s committed label, the gold label, the teacher's measured error
  rate and the measured rate at which a neighbour's label is the input's own (66% on
  Banking77 in the pilot), so it is not mistaken for the teacher answering the visitor. The
  model is committed under `site/` (a narrow ignore exception, SHA-256 in a manifest), not
  fetched from a release or the Hub; the built site is at most 45 MB (the wasm runtime is
  14.8 MB of it).
  Outcome (M15 built). The parity hypothesis failed: 5 of 2,026 labels differ from Python's, all
  near ties under the threshold, with identical token ids. The cause is dynamic int8 rounding,
  which Python shows against itself (3 of 2,026) when only its graph fusions change. Latency
  held on the build machine (p50 21.4 ms AG News, 6.5 ms Banking77); CI's runner is still to be
  seen. Changes from the plan: the browser test cannot ask for Python's label on every fixture,
  so it asks for identical token ids everywhere, the same label wherever either side would
  answer, and under 1% differences overall, bars set after the failure; truncation comes from
  `@huggingface/tokenizers` 0.3.0, which gained it, and is checked against Python's ids instead
  of being written again; the workflow also tests pull requests that touch the site, without
  deploying; the page has a button that runs the whole comparison in the visitor's browser.
- **M16, what is a teacher label worth in gold labels?** `make eval-audit` (`eval/audit.py`) on
  M14's cached embeddings, replaying `eval/labels/`: k audited gold labels in {50, 100, 200,
  400, 800} under three uses (gold alone, gold overriding the teacher's label, loss correction
  through the confusion matrix the audited labels estimate), 10 draws each, scored on the
  official test splits (3,079 Banking77 rows, a seeded 3,000 of AG News), because the pilot
  already looked at the held-out ids and 496 rows are too few for differences this small.
  Hypotheses: on Banking77 the 2,000 teacher labels are worth between 150 and 250 gold labels;
  correction with 200 audited labels gains at least +0.03 over the teacher's labels alone and
  over the 200 alone; from 400 audited labels on, the teacher's labels add nothing (the paired
  interval against gold alone includes zero); on AG News the exchange rate is under 100 and
  correction never beats gold alone. The prior is where this can fool me: a 77 by 77 matrix
  from 100 labels is mostly prior, and the pilot's +0.04 at 100 labels shrank to +0.015 when I
  repeated it with an identity prior (0.579, then 0.623 and 0.700 at 200 and 400, against 0.558
  and 0.707 for gold alone). So the primary rule is fixed here, one pseudo-count on the
  diagonal, and a second prior (the teacher-trained head's mean prediction per class, as in
  Hendrycks et al.) is a sensitivity row, never the headline. One
  confirmation on the fine-tuned MiniLM at k = 200 only if it fits in 30 minutes.
  Rules fixed before the M16 run (committed with `eval/audit.py`, before any audited head was
  scored on a test row). A draw is one permutation of the pool and its first k inputs are
  audited, so budgets are nested. The head's `C` is chosen for every use by the same rule: 5-fold
  agreement with gold on the audited labels, the only gold a user has, the stronger
  regularisation on ties. The correction is not convex, so every fit starts from zero at the
  smallest `C` and continues along the grid. Intervals resample draws and test rows together and
  share the resamples, so differences are paired; the 2,000-input pool is fixed, so they say
  nothing about another pool. The exchange rate is where gold alone's mean curve first reaches
  the teacher-only head (M14's, committed), log-linear between budgets; gold alone also runs at
  10 and 25 labels, only to locate a crossing under 50. "The teacher's labels stop helping" is
  the same crossing of gold alone with each use of the teacher's labels. How the bars are read:
  (a) the Banking77 exchange rate's estimate is in 150 to 250; (b) both of the correction's
  gains at k = 200 have estimates of at least +0.03 (the intervals are reported, not part of the
  bar); (c) at 400 and 800, for override and correction, the interval against gold alone does
  not lie above zero; (d) on AG News the exchange rate is under 100 and the correction's interval
  against gold alone lies above zero at no k. Rows that are not hypotheses: the second prior, the
  teacher's true confusion matrix (from all 2,000 gold labels; no user has it) to separate a bad
  estimate of the matrix from a wrong noise model, and every use at the pilot's fixed `C` of 10.
  The fine-tuned confirmation is one draw at k = 200 on Banking77 with four trainings
  (teacher, gold, override, correction) in parallel, one thread each.
  Control added after the main run, with its prediction committed before it ran. The run showed
  the correction falling below gold alone from 400 labels on, on both datasets, and the teacher's
  true matrix did not cure it at 800. More data under a true noise model should not hurt, so the
  model must be wrong: the correction assumes a mistake depends on the class alone, and M8 found
  the teacher's follow the input. `python -m eval.audit --control` repeats the correction at 200,
  400 and 800 on the same audits with M8's `pair` corruption, the teacher's exact confusion
  matrix dealt to random inputs of each class. Prediction, for both datasets at 400 and 800: the
  control's correction is not below gold alone (its interval is not entirely under zero) and is
  above the real labels' (interval above zero). If it fails, the input-dependence explanation is
  withdrawn.
  Second follow-up, added in review, with its prediction committed before it ran. Everything
  above lets a teacher's label count as much as an audited one, so "the teacher's labels hurt"
  could be a statement about that weight. An exploratory look (3 audits, 400 and 800 labels,
  scored on the test rows, not committed) had the correction ahead of gold alone on Banking77
  once unaudited labels counted 0.1. `python -m eval.audit --weighted` measures it properly: all
  ten audits and five budgets, the weight (1, 0.3, 0.1 or 0.03) and `C` chosen together on the
  audited labels alone. Prediction, for both datasets at 400 and 800: the weighted correction is
  not below gold alone (its interval is not entirely under zero). It is not a blind prediction,
  because three of the ten audits had been seen.
  Outcome (M16 built). (a), (b) and (c) held, (d) failed. (a) 2,000 teacher labels are worth 215
  [195, 237] gold labels on Banking77 (254 with `C` fixed). (b) Correction with 200 audited
  labels gains +0.045 over the teacher's labels and +0.059 over the 200 alone. (c) From 400 on the
  teacher's labels, at equal weight, add less than nothing: the correction is 0.016 and 0.035 below gold alone at
  400 and 800. (d) On AG News the rate is 70 [59, 81], but correction beats gold alone at 50
  audited labels (+0.102). The control's prediction held on both datasets: with the same
  confusions on random inputs the correction is not below gold alone, so the class-only noise
  model is what fails. The fine-tuned confirmation fitted its 30 minutes: correction gains +0.025
  and +0.027 on one audit, the same sign, below (b)'s bar, and level with an override. The weighted follow-up's prediction
  held too: with the weight chosen on the audited labels the correction is below gold alone at no
  budget, +0.050 and +0.009 at 400 and 800 on Banking77 and level on AG News. The harm belongs to
  the equal weight, and the advice is to weigh the teacher's labels down, not to discard them.

**Rejected.**

- Fine-tuned MiniLM as its own "small student" milestone: its curve is already committed by the
  frontier, noise and flag studies, the pilot has it losing to both other students, and its
  int8 gate needs hand-excluded nodes. It survives as the control rows of M14.
- Seeds for M13's filtering gain (+0.033 [0.002, 0.065]): 65 minutes of CPU for an interval on
  an effect that is null on AG News. The untested sentence it would have fixed is fixed in M14.
- The teacher's paraphrase disagreement as the escalation signal: AUROC 0.594 and 0.516 in the
  pilot against the student's own 0.68.
- Showcase and probe in one PR: Playwright, the deploy workflow, truncation in JS and the model
  file are a full PR on their own, and the page shows M14's committed numbers.
- Hosting the model on the Hub or as a release asset: the first needs a token, the second sends
  no CORS headers and publishing a release starts the PyPI workflow.
- Tuning ModernBERT until it wins: an hour per configuration on this CPU; M14 words its claim to
  the defaults and leaves the sweep to the Colab notebook.
- The strategies in `anvil/select.py`: reserved, as before.

## Milestones

- [x] M1: Scaffold, CI and a thin vertical slice — package layout, `uv` lockfile, ruff + mypy strict + pytest + GitHub Actions (lint, type, test on 3.12), Dockerfile, Makefile, MIT licence; `anvil.yaml` spec; `Teacher` protocol with `ClaudeTeacher` (structured outputs, disk cache, cost accounting, recorded fixtures, live test skipped without a key) and `FakeTeacher`; store with hash splits; `anvil label | train | eval` end to end on a toy classify task with a tiny random-init encoder; ModernBERT ONNX export spike recorded in `docs/notes/`. Done when `make check` is green in CI and `make demo` runs the slice offline in under two minutes.
- [x] M2: Training and evaluation core — `train/loop.py` (seeded, AMP, accumulation, warmup/decay, early stopping, checkpoints, JSONL metrics) with tests that assert loss decreases and resumes are exact; `EncoderClassifier` on ModernBERT-base; `evaluate/` with kappa + bootstrap CI, majority baseline, teacher self-agreement ceiling, confusion matrix and error slices; `make eval-classify` on AG News and Banking77 writing RESULTS.md (measured with Haiku if a key is present, otherwise harness + "To measure"). Done when the eval runs offline on recorded labels and the stats are verified against scikit-learn in tests.
- [x] M3: Active learning and the frontier — `select.py` interface with the `random` baseline, property tests and the synthetic selection study; `anvil loop` with label and dollar budgets, from-scratch retrains and `frontier.jsonl`; `make eval-frontier` (3 seeds, 5 budgets, every strategy present) and `make eval-select`; RESULTS.md frontier table with "labels to kappa 0.8 / 0.9". Done when the loop runs end to end offline with the fake teacher and the frontier table is produced from real labels where a key exists.
- [x] M4: Extraction — teacher schema with character-offset spans, `align.py` (verification, token snapping, unaligned-rate report), `EncoderTagger`, entity-level F1 and token kappa vs teacher, `make eval-extract` on MIT Restaurant. Done when alignment has tests for off-by-one, overlapping and unicode cases and the extraction eval writes its table.
- [x] M5: Calibration, export and serving — temperature scaling and ECE, threshold search for coverage at target kappa, coverage-vs-parity curve; ONNX fp32 + int8 export with the parity gate; `anvil serve` (FastAPI + ONNX Runtime, escalation to the teacher, structured logs); `make bench` (latency, throughput, $ per 1k vs teacher); runtime Dockerfile. Done when `make eval-calibration`, `make eval-export` and `make bench` write their tables and the server's tests cover escalation with the fake teacher.
- [x] M6: Generation student — `LoraGenerator` on Qwen2.5-0.5B-Instruct with PEFT through the same loop, chat-template alignment, execution-match parity on the text-to-SQL task plus a 100-item judge sample, merged export; Colab notebook for the GPU run. Done when the generation path trains on a tiny random-init Qwen config in CI and RESULTS.md holds either the measured parity or the exact "To measure" command and cost.
- [x] M7: Release readiness — `anvil push` with the rendered model card, PyPI and GHCR workflows with `if:` guards, RELEASE.md with the secrets to add, README (architecture, results table, demo, roadmap), final RESULTS.md with every measured number and its cost, CONTRIBUTING.md refreshed. Done when a clean-venv wheel install runs `anvil --help` and the demo, and every README number traces to a RESULTS.md entry.
- [x] M8: The first fallible teacher — `OllamaTeacher` (`provider: ollama`, the same system prompt, JSON schema, parsing, disk cache and label files as the Claude teacher; tokens from Ollama's counts, dollars $0 with CPU seconds recorded, the model pinned by its digest in `meta.json`), `--teacher ollama` in the classification harness so the labels are committed under `eval/labels/` and replay for free, `make eval-classify TEACHER=ollama` on AG News and Banking77 with `qwen2.5:3b` (teacher-vs-gold, the paraphrase ceiling, student-vs-teacher and student-vs-gold with paired intervals, the teacher's confusions against the student's), `make eval-calibration TEACHER=ollama` on those labels (replayed from `eval/labels/`; the ceiling also reported on the accepted inputs), and `make eval-noise` (gold corrupted at the measured teacher error rate, uniform and confusion-pair, 3 seeds, the frontier's MiniLM student) as the control. Done when the first non-gold parity table is in RESULTS.md with its ceiling and teacher-vs-gold rows, the student-vs-gold against teacher-vs-gold comparison is stated with its paired interval, and the unit tests cover the Ollama teacher with a scripted transport.
- [x] M9: The cascade off-distribution — `eval/shift.py` (`make eval-shift`) scores an exported bundle through `anvil/runtime.py` on Banking77's test split (coverage, kappa on the answered inputs, ECE), CLINC150's out-of-scope utterances and AG News sentences (acceptance rate above the served threshold, confidence histograms), and compares max-softmax with max-logit or energy and with distance to the training embeddings by AUROC and in-distribution coverage cost; the model card states that coverage was measured in-distribution. Done when RESULTS.md holds the shift table with the hypotheses answered, and the loaders are pinned by revision with licences recorded.
- [x] M10: Does the interval cover? — BCa intervals in `anvil/evaluate/bootstrap.py` (jackknife from marginals, one-sided variant), `make eval-coverage` (a simulation over kappa {0.85, 0.9, 0.95}, items {100, 250, 500}, labels {4, 77}: coverage of the percentile and BCa bounds, point-estimate bias, and how often the threshold search's chosen threshold truly meets the target), `choose_threshold` on the BCa bound with the coverage cost measured from the committed `logits.npz`. Done when the simulation runs in CI in under a minute, RESULTS.md holds the coverage table and the re-run calibration tables, and the default rule is whichever the table justifies, with the reason written down.
- [x] M11: A bound on the count itself — `rule: exact` (one-sided Clopper-Pearson on the agreement count, kappa through the plug-in chance term) and `rule: wilson` in `choose_threshold`, the fixed-sample and threshold-search simulations of `make eval-coverage` (still under the 60 s CI check) and the split study of `make eval-calibration`, re-run from the four committed `logits.npz`; the default rule re-decided from the table with the reason written down and named on the model card. Done when the coverage table has the new columns, the calibration tables the new rows, RESULTS.md answers each hypothesis (pooled coverage, worst cell, search, the 77- against 4-label coverage cost, the AG News 0.95 halves with the share of splits where no threshold was found), and the new rules have unit tests against a brute-force binomial.
- [x] M12: The tagger in the cascade — `choose_threshold` generalised to a per-input statistic with sentence-resampled replicates (entity F1), `eval.extract --predictions <report.json>` re-running from the committed predictions without a model: coverage-vs-F1 curve, thresholds at F1 0.9 and 0.95 under the point and lower-bound rules, the unseen-halves split study, F1 by error kind (M4's `wrong_boundary`, `wrong_type`, `wrong_both`, `missed`, `spurious`) above and below the threshold, and the boundary-against-type AUROC comparison with its sentence-resampled interval. `anvil calibrate` and `anvil serve` stay classify-only. Done when RESULTS.md holds the extraction coverage table with the hypotheses answered and the generalised rule has tests on the classify path (unchanged results) and on F1.
- [x] M13: Can the student flag its teacher's mistakes? — `make eval-flag` (`eval/flag.py`): out-of-fold MiniLM (3 folds) on each M8 dataset's 2,000 pool labels under three conditions (the teacher's labels, uniform noise, confusion pairs at the teacher's error count, from `eval/noise.py`), flags by low out-of-fold probability of the given label, precision/recall and AUROC against the truly wrong labels, and student-vs-gold after dropping the flagged 20% (paired bootstrap against the committed seed-0 noise-control student); plus the committed-logits table of the fallible-teacher cascade against gold (kappa with gold at the served threshold, cascade vs teacher alone, teacher-error AUROCs) in the calibration section. Done when RESULTS.md holds both tables with the hypotheses answered, the run replays `eval/labels/` with no Ollama server, and the flagging code has unit tests on a scripted student.
- [x] M14: Does fine-tuning earn its cost at 2,000 labels? — hypotheses (a)-(f) of evolution round 3 committed first; `make eval-probe` (`eval/probe.py`): a frozen `all-MiniLM-L6-v2` with a linear head (regularisation by cross-validation on the pool) on AG News and Banking77 under gold and the committed `qwen2.5:3b` labels: kappa with intervals against gold and the teacher; the paired test against ModernBERT's committed logits on Banking77's test split (the confirmation) and on the held-out ids (the replication); five fresh gold training draws for the spread; the committed fine-tuned MiniLM rows as the same-encoder control; the label-name lookup row; MTEB's 8-per-label protocol beside its published 0.8004; 10, 30 and full examples per intent beside Casanueva et al. 2020; `logits.npz` through `eval.calibration` for the `exact` thresholds; and the encoder exported through `anvil/export.py` (opt-in pooled output, int8 with nothing excluded, the existing gate on the answered inputs). Done when `eval/results/probe-<dataset>-<teacher>/` and a generated RESULTS.md section hold every row with each hypothesis marked held or failed and each protocol difference from the outside rows stated, the encoder's training-set list is quoted with what it does and does not rule out, RESULTS.md's thread-scheduling sentence is replaced by the committed hash check (4 threads twice, 4 with the CPU shared, 2 threads), and tiny-encoder tests cover the head, the pooled output and the gate in CI.
- [x] M15: The student in a browser tab — `site/` (Vite, strict TypeScript, no backend, no CDN): the visitor types a sentence and the distilled student (M14's int8 encoder with the head trained on the teacher's labels) answers on their machine through `onnxruntime-web` (wasm, one thread), with the tokenizer read from `tokenizer.json` and truncation implemented in the page; it shows the label, the calibrated confidence, "answers" or "would escalate to the teacher" at the committed `exact` threshold, the latency measured in that browser (warm-up excluded), the gold-trained head's answer to the same sentence beside it, the nearest labelled pool example (embeddings computed by the same int8 graph) with `qwen2.5:3b`'s committed label, its gold label and the teacher's measured error rate, a dataset switch, example sentences to click (one where the student repeats its teacher's mistake), and the parity table with the outside rows, every number read from `eval/results/` at build time. `make site` builds it and `make bench-web` writes `eval/results/bench-web/` (fixture parity and wasm latency from the Playwright run). Done when a Playwright test in real Chromium loads the built site, gets the Python ONNX Runtime label recorded in a committed fixture file for every fixture and both heads (unicode and an over-length input included), types an input and sees label, latency and neighbour render; a test fails when a number on the page differs from `eval/results/`, the site exceeds 45 MB or the model's SHA-256 differs from the manifest; `.github/workflows/pages.yml` runs that test and deploys on pushes to `main` that touch `site/` or its data (path filters, `timeout-minutes`, `GITHUB_TOKEN` with `pages: write` and `id-token: write`, skipped with a notice if the repository is private); RESULTS.md holds the browser row; and the README's first line links the page with a screenshot. (The "every fixture" clause failed as registered; the bars that replaced it are in the outcome of evolution round 3.)
- [x] M16: What is a teacher label worth in gold labels? — hypotheses and the confusion matrix's prior as fixed in evolution round 3; `make eval-audit` (`eval/audit.py`) on cached frozen embeddings, replaying `eval/labels/`: k in {50, 100, 200, 400, 800} audited gold labels x {gold alone, override, loss correction} x 10 draws on both M8 datasets, kappa against gold on the official test splits with intervals over draws and test rows, paired against teacher-only and gold-only, with the second prior as a sensitivity row. Done when `eval/results/audit-<dataset>-qwen2.5-3b/` and a generated RESULTS.md table hold every cell, the exchange rate (the gold-label count whose curve crosses the teacher's 2,000) and the k from which the teacher's labels stop helping with their intervals, each hypothesis is marked, the loss correction is unit-tested against a hand-computed three-class case, and the README says what the result means for spending a labelling budget.
