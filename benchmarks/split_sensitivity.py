"""How much does the reported score depend on the train/validation split?

A sweep ranks configurations on one fixed split. If the spread across splits is
larger than the gaps between the top configurations, the ranking is noise. This
script refits the winning configuration on five different stratified splits and
reports the spread.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sweepkit.registry import Registry  # noqa: E402
from sweepkit.workloads import arsas  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def main() -> int:
    registry = Registry(ROOT / "runs" / "registry.jsonl")
    ok = [r for r in registry.all() if r.status == "ok" and r.metrics and r.budget >= 1.0]
    best = max(ok, key=lambda r: r.metrics["macro_f1"])
    df = arsas.load_frame()
    scores = []
    for seed in SEEDS:
        splits = arsas.split_frame(df, seed=seed)
        result = arsas.run_config(best.config, budget=1.0, seed=0, splits=splits)
        scores.append(result["macro_f1"])
        print(f"[split {seed}] macro_f1 {result['macro_f1']:.4f}", flush=True)
    payload = {
        "config": best.config,
        "run_id": best.run_id,
        "split_seeds": SEEDS,
        "scores": scores,
        "mean": round(statistics.mean(scores), 5),
        "sd": round(statistics.stdev(scores), 5),
        "min": min(scores),
        "max": max(scores),
        "range": round(max(scores) - min(scores), 5),
    }
    (ROOT / "runs" / "split_sensitivity.json").write_text(json.dumps(payload, indent=2))
    print(f"[split] mean {payload['mean']:.4f} sd {payload['sd']:.4f} range {payload['range']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
