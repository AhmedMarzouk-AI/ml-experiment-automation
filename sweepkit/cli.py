"""Command line interface.

    sweepkit sweep  --spec specs/arsas-sentiment.yaml --strategy random --trials 40
    sweepkit status
    sweepkit report --top 15
    sweepkit finalize                 # score the winner on the held-out test split
    sweepkit verify --top 20          # reproducibility check on the best configs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .registry import Registry
from .report import write_report
from .space import SearchSpace, fingerprint
from .sweep import execute, run_sweep
from .workloads import arsas

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "specs" / "arsas-sentiment.yaml"
DEFAULT_OUT = ROOT / "runs"


def _registry(out: Path) -> Registry:
    return Registry(out / "registry.jsonl")


def cmd_sweep(args) -> int:
    out = Path(args.out)
    space = SearchSpace.from_file(args.spec)
    workload = arsas.get_workload(args.workload)
    registry = _registry(out)
    before = len(registry.load())
    result = run_sweep(
        space,
        workload,
        registry,
        out,
        spec_path=str(args.spec),
        strategy=args.strategy,
        trials=args.trials,
        seed=args.seed,
        time_budget=args.time_budget,
        retry_failed=args.retry_failed,
        halving_rounds=args.halving_rounds,
    )
    after = len(registry.load(refresh=True))
    print(
        f"\n[sweep] {result['status']}: {result['executed']} new run(s), "
        f"{result['skipped_existing']} already in the registry, "
        f"{result['elapsed_s']:.1f}s this invocation, {after} records total (was {before})"
    )
    if result["status"] == "paused":
        print("[sweep] re-run the same command to resume; finished runs are never repeated")
    return 0


def cmd_status(args) -> int:
    out = Path(args.out)
    registry = _registry(out)
    records = registry.all()
    counts = registry.count_by_status()
    state_path = out / "sweep_state.json"
    print(f"registry: {registry.path}  ({len(records)} records)")
    for status, count in sorted(counts.items()):
        print(f"  {status:<8} {count}")
    if state_path.exists():
        state = json.loads(state_path.read_text())
        print(
            f"last sweep: {state['sweep_id']} strategy={state['strategy']} "
            f"status={state['status']} completed={state['completed']}"
        )
        if state.get("note"):
            print(f"  note: {state['note']}")
    ok = [r for r in records if r.status == "ok" and r.metrics]
    if ok:
        best = max(ok, key=lambda r: r.metrics.get("macro_f1", 0))
        print(f"best so far: macro_f1 {best.metrics['macro_f1']:.4f}  {best.config}")
    return 0


def cmd_report(args) -> int:
    out = Path(args.out)
    registry = _registry(out)
    sections: list[str] = []
    split_path = out / "split_sensitivity.json"
    if split_path.exists():
        split = json.loads(split_path.read_text())
        sections.append("## Split sensitivity\n")
        sections.append(
            f"The winning configuration refit on {len(split['split_seeds'])} different stratified "
            f"splits scores {split['mean']:.4f} macro F1 on average (sd {split['sd']:.4f}, "
            f"range {split['range']:.4f} across seeds {split['split_seeds']})."
        )
        sections.append("")
        sections.append("| split seed | macro F1 |")
        sections.append("| --- | --- |")
        for seed, score in zip(split["split_seeds"], split["scores"]):
            sections.append(f"| {seed} | {score:.4f} |")
        sections.append("")

    verify_path = out / "verify.json"
    if verify_path.exists():
        verify = json.loads(verify_path.read_text())
        sections.append("## Reproducibility\n")
        sections.append(
            f"Re-ran the top {verify['n_configs']} configurations with "
            f"{verify['n_reruns']} extra seed(s) each: "
            f"**{verify['within_tolerance']}/{verify['n_configs']}** landed within "
            f"{verify['tolerance']} macro F1 of the original run."
        )
        sections.append("")
        sections.append("| config | original | rerun mean | rerun sd | delta |")
        sections.append("| --- | --- | --- | --- | --- |")
        for row in verify["rows"]:
            sections.append(
                f"| `{row['run_id']}` | {row['original']:.4f} | {row['rerun_mean']:.4f} | "
                f"{row['rerun_sd']:.4f} | {row['delta']:+.4f} |"
            )
        sections.append("")
    summary = write_report(
        registry,
        Path(args.out) / "report.md",
        metric=args.metric,
        top=args.top,
        extra_sections=sections,
    )
    print(f"report written to {Path(args.out) / 'report.md'}")
    if summary["best"]:
        print(f"best: {summary['best']['metrics']['macro_f1']:.4f}  {summary['best']['config']}")
    return 0


def cmd_finalize(args) -> int:
    out = Path(args.out)
    registry = _registry(out)
    ok = [r for r in registry.all() if r.status == "ok" and r.metrics]
    if not ok:
        raise SystemExit("no successful runs in the registry")
    best = max(ok, key=lambda r: r.metrics.get("macro_f1", 0))
    result = arsas.finalize(best.config, seed=best.seed)
    payload = {
        "run_id": best.run_id,
        "config": best.config,
        "validation": best.metrics,
        "test": result,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "final.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"validation macro_f1 {best.metrics['macro_f1']:.4f} -> test macro_f1 {result['macro_f1']:.4f}")
    print(f"test accuracy {result['accuracy']:.4f} on {result['n_test']} held-out tweets")
    return 0


def cmd_verify(args) -> int:
    """Re-run the best configurations with fresh seeds and measure the spread.

    Incremental like the sweep itself: results are appended to ``verify.json`` as
    they arrive, so a slow check can be run in several invocations and configs
    already verified are skipped.
    """
    out = Path(args.out)
    registry = _registry(out)
    ok = [r for r in registry.all() if r.status == "ok" and r.metrics and r.budget >= 1.0]
    if not ok:
        raise SystemExit("no full-budget successful runs to verify")
    ok.sort(key=lambda r: -r.metrics.get("macro_f1", 0))
    targets = ok[: args.top]

    verify_path = out / "verify.json"
    state = (
        json.loads(verify_path.read_text())
        if verify_path.exists()
        else {"n_reruns": args.n_reruns, "tolerance": args.tolerance, "rows": []}
    )
    done = {row["run_id"] for row in state["rows"]}
    t0 = time.time()
    for record in targets:
        if record.run_id in done:
            continue
        if args.time_budget is not None and time.time() - t0 >= args.time_budget:
            print("[verify] time budget reached; re-run to continue")
            break
        rerun_scores = []
        for offset in range(1, args.n_reruns + 1):
            seed = record.seed + offset * 1000
            res = arsas.run_config(record.config, budget=1.0, seed=seed)
            rerun_scores.append(res["macro_f1"])
        mean = sum(rerun_scores) / len(rerun_scores)
        sd = (sum((s - mean) ** 2 for s in rerun_scores) / len(rerun_scores)) ** 0.5
        state["rows"].append(
            {
                "run_id": record.run_id,
                "config": record.config,
                "original": record.metrics["macro_f1"],
                "rerun_mean": round(mean, 5),
                "rerun_sd": round(sd, 5),
                "delta": round(mean - record.metrics["macro_f1"], 5),
            }
        )
        verify_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[verify] {record.run_id} original {record.metrics['macro_f1']:.4f} rerun {mean:.4f} (sd {sd:.4f})")

    rows = state["rows"]
    within = sum(1 for r in rows if abs(r["delta"]) <= args.tolerance)
    payload = {
        "n_configs": len(rows),
        "n_reruns": args.n_reruns,
        "tolerance": args.tolerance,
        "within_tolerance": within,
        "elapsed_s": round(time.time() - t0, 1),
        "rows": rows,
    }
    verify_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[verify] {within}/{len(rows)} within {args.tolerance} (this invocation {payload['elapsed_s']:.0f}s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sweepkit", description="Run and track hyper-parameter sweeps.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sweep", help="run (or resume) a sweep")
    p.add_argument("--spec", default=str(DEFAULT_SPEC))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--strategy", choices=["grid", "random", "halving"], default="random")
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-budget", type=float, default=None, help="stop starting new trials after N seconds")
    p.add_argument("--workload", default="arsas")
    p.add_argument("--halving-rounds", type=int, default=3)
    p.add_argument("--retry-failed", action="store_true", help="re-run configurations that failed before")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("status", help="summarise the registry")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("report", help="write report.md and report.json")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--metric", default="macro_f1")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("finalize", help="score the best configuration on the test split")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.set_defaults(func=cmd_finalize)

    p = sub.add_parser("verify", help="reproducibility check on the best configurations")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--n-reruns", type=int, default=1)
    p.add_argument("--tolerance", type=float, default=0.1)
    p.add_argument("--time-budget", type=float, default=None)
    p.set_defaults(func=cmd_verify)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
