# sweepkit

A small, honest hyper-parameter sweep runner. You describe a search space in a
YAML file, it runs the trials, and it keeps one append-only JSONL file that a
human can read with `less`. Kill it at any point and the next invocation carries
on from the last finished trial; ask for a configuration it has already run and it
refuses instead of spending the compute again.

It exists because the alternative, a notebook cell per experiment, throws the
work away the first time the kernel dies.

```bash
pip install -r requirements.txt && pip install -e .
sweepkit sweep --strategy random --trials 40 --time-budget 90   # run, or resume
sweepkit status                                                # what has run so far
sweepkit report                                                # runs/report.md
sweepkit finalize                                              # score the winner on test
sweepkit verify --top 10 --n-reruns 2                          # reproducibility check
```

The included workload is ArSAS Arabic sentiment classification, so every number
below comes from a real sweep on a real dataset, on one CPU core.

---

## 1. What it does

| Requirement | How it works |
| --- | --- |
| Define a search space | `specs/*.yaml`: `choice`, `int`, `float` (linear or log) and `fixed` parameters, optional per-parameter `grid` for enumeration |
| Run the sweep | three strategies: `grid`, `random` (seeded, without replacement) and `halving` (successive halving over data budgets) |
| Track every run with its config and metrics | one JSONL line per run in `runs/registry.jsonl`: run id, fingerprint, config, metrics, status, timings, seed, budget, host |
| Survive interruption | the registry *is* the state; a new invocation drops the configurations already recorded and continues |
| Refuse to run the same config twice | every run has a fingerprint over `(config, budget, seed)`; a matching fingerprint is skipped, never re-executed |
| Produce a comparison you can read | `runs/report.md`: best config, ranked table, per-parameter effects, failures, reproducibility and split sensitivity |
| A registry a human can open | plain JSONL, append-only, `grep`-able, with a torn last line tolerated rather than crashing the reader |

## 2. The real sweep

**Workload.** [ArSAS](https://huggingface.co/datasets/arbml/ArSAS) (Elmadany et
al., LREC 2018), 19,897 Levantine Arabic tweets labelled Negative (7,384),
Neutral (6,894), Positive (4,400) and Mixed (1,219). Split once, stratified,
70/15/15: 13,927 train, 2,985 validation, 2,985 test. Every trial sees the same
rows, and the test split is only touched by `sweepkit finalize`.

**Search space** (`specs/arsas-sentiment.yaml`): 3 feature kinds (word, char,
union) x n-gram depth 1-3 x `min_df` in {1,2,3,5} x sublinear on/off x 2
classifiers x C in [0.03, 30] log-uniform x class weight {balanced, none}. The
continuous C makes the space effectively unbounded; the grid strategy sees 864
combinations of the discrete part with C at three fixed values.

**Run.** 40 random trials, seed 0, one core. It took three invocations because I
stopped it with `--time-budget` each time: 22 trials, then 16, then the last 2.
That is the resume path doing its job on a real sweep, not a demo.

| | |
| --- | --- |
| trials | 40 (all completed, 0 failed) |
| summed trial time | **191.5 s** |
| wall clock, first start to last end | **198.0 s** |
| median trial | **3.26 s** |
| harness overhead | ~6.5 s over 40 runs (about 3% of compute) |

**Winner** (validation, macro F1 **0.6146**):

```yaml
features__kind: union        # word 1-grams + char_wb 2-3 grams
features__min_df: 1
features__sublinear: false
clf__kind: logistic
clf__C: 7.5265322122
clf__class_weight: balanced
```

Refit on train+validation (16,912 rows) and scored once on the held-out test
split: **macro F1 0.6208, accuracy 0.7400** on 2,985 tweets. Test came out 0.6
points above validation, which is inside the split noise measured in section 4.

Top of the ranking (full table in `runs/report.md`):

| rank | features | n-gram max | min_df | classifier | C | macro F1 | accuracy | fit s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | union | 1 | 1 | logistic | 7.53 | **0.6146** | 0.7380 | 8.5 |
| 2 | union | 2 | 2 | logistic | 5.28 | 0.6127 | 0.7397 | 6.5 |
| 3 | char | 1 | 3 | linearsvc | 0.205 | 0.6099 | 0.7414 | 1.7 |
| 4 | char | 3 | 5 | logistic | 12.36 | 0.6062 | 0.7461 | 8.4 |
| 5 | char | 3 | 1 | logistic | 0.267 | 0.6059 | 0.6965 | 8.5 |

### What each parameter did

Averaged over the 40 full-budget runs:

| parameter | best value | mean macro F1 | worst value | mean macro F1 |
| --- | --- | --- | --- | --- |
| `features__kind` | char | 0.5934 | word | 0.5650 |
| `clf__kind` | logistic | 0.5857 | linearsvc | 0.5713 |
| `features__ngram_max` | 1 | 0.5859 | 3 | 0.5721 |
| `clf__class_weight` | balanced | 0.5855 | none | 0.5653 |
| `features__min_df` | 2 | 0.5824 | 1 | 0.5742 |

Two of these are worth a sentence. Character n-grams beat whole words by 2.8
points on average, which is the usual result for dialectal Arabic: the signal is
in clitics and suffixes (`ال`, `ب`, `-ش`, `-ين`), not in a clean word list.
`class_weight: balanced` is worth 2 points of *macro* F1 while costing accuracy,
because the Mixed class is 6% of the data and the balanced model stops ignoring
it. And the winner uses `ngram_max: 1` even though deeper n-grams average worse
here: with 13,927 training rows, deeper n-grams mostly add features to overfit on.

## 3. Successive halving, for comparison

Same space, 9 candidates, seed 3, budget 25% then 50% then 100% of the training
data (`benchmarks/runs_halving`):

| round | candidates | budget | best so far |
| --- | ---: | ---: | ---: |
| 0 | 9 | 25% | 0.5753 |
| 1 | 3 | 50% | 0.5859 |
| 2 | 1 | 100% | **0.6089** |

13 fits and **24.9 s** to reach 0.6089, against 40 fits and 191.5 s for the random
sweep's 0.6146. That is the trade the strategy makes: 92% less compute for 0.6
points, on a search space this small. On a space where one trial costs minutes
rather than seconds, that trade is the whole reason to use it.

## 4. Reproducibility, and where the ranking stops meaning anything

`sweepkit verify --top 10 --n-reruns 2` re-runs the ten best configurations with
two new seeds each, 20 rerun evaluations in total:

| check | result |
| --- | --- |
| reruns within 0.1 macro F1 of the original | **10/10 configurations** (all 20 reruns landed exactly on the original score, delta 0.0000) |

That is a weaker result than it sounds, and the honest reading matters. The
pipeline is deterministic given the split: TF-IDF is deterministic, and both
solvers converge to the same answer from the same data. So this check proves the
harness adds no hidden nondeterminism (thread scheduling, set iteration order,
unstable hashing, silent row reordering) rather than proving anything about model
variance.

The variance that matters is the split, so I measured it too
(`benchmarks/split_sensitivity.py`): the winning configuration refit on five
different stratified splits.

| split seed | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| macro F1 | 0.6146 | 0.6088 | 0.6066 | 0.6008 | 0.5905 |

Mean **0.6043**, standard deviation **0.0092**, range **0.0242**.

Now look at the ranking table again: ranks 1 to 5 span 0.6146 to 0.6059, which is
1.3 standard deviations of split noise. **The ordering inside the top ten is not
meaningful.** What is meaningful is the direction: union or char features,
balanced class weights, shallow n-grams. Reporting "the best configuration" as if
rank 1 were reliably better than rank 4 would be the mistake this measurement
exists to prevent, and it is why the report shows the whole top slice instead of a
single winner.

## 5. Interruption, measured

`benchmarks/interrupt_demo.py` runs the same 8 configurations twice, kills both
after 20 seconds, and counts what survived:

| | results after the kill | to finish afterwards |
| --- | ---: | --- |
| plain `for` loop (`benchmarks/manual_loop.py`) | **0 of 8** | all 8 trials repeated |
| `sweepkit sweep` | **3 of 8** | 5 trials, 27.6 s |

The plain loop writes its CSV once at the end, so a kill loses everything it had
computed. sweepkit appends a record as each trial finishes, so the resume repeated
only the 5 trials that had not finished. And re-running a completed sweep costs
nothing: with all 40 fingerprints already recorded, `sweepkit sweep --trials 40`
reports `0 new run(s), 40 already in the registry` in 0.1 s.

## 6. How the registry works

One JSONL line per finished run, appended, never rewritten:

```json
{"run_id": "run-b43844eff8aa", "fingerprint": "8f0c2d1b7a6e4c93", "sweep_id": "sweep-20261224-112606-7a2e",
 "config": {"clf__C": 7.5265322122, "clf__class_weight": "balanced", "clf__kind": "logistic",
            "features__kind": "union", "features__min_df": 1, "features__ngram_max": 1,
            "features__sublinear": false},
 "status": "ok", "metrics": {"macro_f1": 0.6146, "accuracy": 0.73802, "fit_seconds": 8.526, "n_train": 13927},
 "started_at": "2026-12-24T09:26:07+00:00", "ended_at": "2026-12-24T09:26:16+00:00",
 "duration_s": 8.535, "seed": 0, "budget": 1.0, "host": "...", "error": null, "extras": {}}
```

Design decisions worth knowing:

* **The fingerprint covers config, data budget and seed.** Two runs that differ
  only in budget are genuinely different runs (successive halving relies on it),
  and a different seed is a different experiment. Everything else about identity
  is the configuration.
* **Floats are canonicalised to 12 significant digits** before hashing, so
  `1e-3`, `0.001` and a value that round-tripped through JSON as
  `0.0010000000000000002` all produce the same fingerprint. Without this, dedupe
  would be a lottery.
* **A failed trial is a record, not an exception.** The traceback is stored in
  the record's `extras` and the sweep continues. `--retry-failed` re-runs failures
  on purpose; by default they are considered done.
* **A torn trailing line is skipped with a warning.** The reader counts
  unreadable lines and carries on, which is what a process killed mid-`write`
  leaves behind.
* **`--time-budget` stops before starting a new trial**, never in the middle of
  one, so a paused sweep always has clean records and a trivial resume.

## 7. Tests

```bash
pytest -q      # 16 tests, ~1 s
```

They cover what is easy to get wrong and expensive to discover late: fingerprint
stability under float noise and key order, deterministic sampling, grid
enumeration, invalid specs, append-and-read, a torn registry line, refusing a
repeated configuration, resuming a half-finished sweep, a failing trial being
recorded without stopping the sweep, the time budget pausing and the next run
continuing, `--retry-failed` being opt-in, and the report naming the best run.
The tests use a fake workload, so they need no dataset and no network.

## 8. Repository layout

```
sweepkit/space.py         search spaces, canonical configs, fingerprints
sweepkit/registry.py      the append-only JSONL run registry
sweepkit/sweep.py         candidate generation, dedupe, resume, execution, halving
sweepkit/report.py        report.md / report.json generation
sweepkit/cli.py           sweep, status, report, finalize, verify
sweepkit/workloads/arsas.py  ArSAS sentiment workload (the example task)
specs/arsas-sentiment.yaml   the search space used above
benchmarks/manual_loop.py    the naive baseline
benchmarks/interrupt_demo.py kill both, count what survives
benchmarks/split_sensitivity.py  how much the split moves the score
runs/registry.jsonl          the real 40-run sweep
runs/report.md               its generated report
runs/final.json              the winner's test score
```

## 9. What this does not do, and what I would add next

* **No pruning inside a trial.** Successive halving drops candidates between
  rounds, but a single long trial cannot be stopped early on a partial-learning
  signal. Median stopping would help on workloads where one fit takes minutes.
* **Single process, single machine.** The registry is safe for one writer, not for
  several: two processes appending concurrently would both read the same "already
  done" set and could duplicate a trial. A file lock plus a claimed-run record is
  the fix, and it is not here.
* **No database, on purpose.** At 40 runs JSONL is better than SQLite: you can
  read it, diff it, and mail it. Past a few thousand runs, the linear scan in
  `load()` becomes the bottleneck and an index would earn its place.
* **No resource metrics.** It records wall time per trial, not peak memory or CPU
  seconds. On a shared machine that is the number you actually want next.
* **The dedupe is per configuration, not per hypothesis.** Changing the workload
  code without changing the config does not invalidate old records. A code hash in
  the fingerprint would fix that, at the cost of re-running everything after every
  edit.

## 10. Data and licence

ArSAS: Elmadany, Abdou and Gomaa, *ArSAS: An Arabic Speech-Act and Sentiment
Corpus of Tweets*, LREC 2018, distributed at
[huggingface.co/datasets/arbml/ArSAS](https://huggingface.co/datasets/arbml/ArSAS).
Code: MIT, see `LICENSE`.
