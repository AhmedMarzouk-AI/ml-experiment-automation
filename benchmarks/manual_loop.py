"""The naive baseline: a plain for-loop over the same configurations.

This is what the harness is measured against. It samples the same configurations
from the same space and seed, trains them one after another, and writes its
results to a CSV *at the end*. Nothing is recorded while it runs, so a process
that is interrupted loses every result it had already computed.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sweepkit.space import SearchSpace  # noqa: E402
from sweepkit.workloads import arsas  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "specs" / "arsas-sentiment.yaml"))
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "manual_results.csv"))
    args = ap.parse_args()

    space = SearchSpace.from_file(args.spec)
    configs = space.sample(args.trials, seed=args.seed)
    rows = []
    t0 = time.time()
    for i, config in enumerate(configs, start=1):
        result = arsas.run_config(config, budget=1.0, seed=args.seed)
        rows.append({"n": i, **config, **result})
        print(f"[manual] {i}/{len(configs)} macro_f1 {result['macro_f1']:.4f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[manual] {len(rows)} runs in {time.time()-t0:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
