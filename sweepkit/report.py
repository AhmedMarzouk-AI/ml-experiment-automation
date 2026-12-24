"""Report generation: a comparison table a human can read, plus the JSON a
machine can consume."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from .registry import Registry

DEFAULT_TOP = 15


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 1 else f"{value:g}"
    return str(value)


def _ok_runs(registry: Registry) -> list:
    return [r for r in registry.all() if r.status == "ok" and r.metrics]


def summarise(registry: Registry, metric: str = "macro_f1", top: int = DEFAULT_TOP) -> dict[str, Any]:
    runs = registry.all()
    ok = _ok_runs(registry)
    ranked = sorted(ok, key=lambda r: -r.metrics.get(metric, float("-inf")))
    durations = [r.duration_s for r in ok]
    wall = 0.0
    if runs:
        starts = [r.started_at for r in runs if r.started_at]
        ends = [r.ended_at for r in runs if r.ended_at]
        if starts and ends:
            from datetime import datetime

            wall = (
                datetime.fromisoformat(max(ends)) - datetime.fromisoformat(min(starts))
            ).total_seconds()
    return {
        "metric": metric,
        "runs_total": len(runs),
        "runs_ok": len(ok),
        "runs_failed": len([r for r in runs if r.status == "failed"]),
        "duplicates_refused": len([r for r in runs if r.status == "duplicate"]),
        "wall_clock_s": round(wall, 1),
        "compute_s": round(sum(durations), 1),
        "median_trial_s": round(statistics.median(durations), 2) if durations else 0.0,
        "best": None
        if not ranked
        else {
            "run_id": ranked[0].run_id,
            "config": ranked[0].config,
            "metrics": ranked[0].metrics,
            "budget": ranked[0].budget,
            "seed": ranked[0].seed,
        },
        "top": [
            {
                "run_id": r.run_id,
                "config": r.config,
                "metrics": r.metrics,
                "budget": r.budget,
                "duration_s": r.duration_s,
            }
            for r in ranked[:top]
        ],
        "failures": [
            {"run_id": r.run_id, "config": r.config, "error": r.error} for r in runs if r.status == "failed"
        ][:10],
    }


def marginal_effects(registry: Registry, metric: str = "macro_f1") -> dict[str, dict[str, dict[str, float]]]:
    """Mean metric per value of each parameter, over full-budget runs only."""
    ok = [r for r in _ok_runs(registry) if r.budget >= 1.0]
    out: dict[str, dict[str, dict[str, float]]] = {}
    if not ok:
        return out
    keys = sorted({k for r in ok for k in r.config})
    for key in keys:
        buckets: dict[str, list[float]] = {}
        for r in ok:
            if key not in r.config:
                continue
            buckets.setdefault(_fmt(r.config[key]), []).append(r.metrics.get(metric, 0.0))
        if len(buckets) < 2 or len(buckets) > 8:
            continue
        out[key] = {
            value: {"mean": round(statistics.mean(scores), 4), "n": len(scores)}
            for value, scores in sorted(buckets.items())
        }
    return out


def write_report(
    registry: Registry,
    out_path: Path,
    metric: str = "macro_f1",
    top: int = DEFAULT_TOP,
    extra_sections: list[str] | None = None,
) -> dict[str, Any]:
    summary = summarise(registry, metric=metric, top=top)
    effects = marginal_effects(registry, metric=metric)

    lines: list[str] = ["# Sweep report", ""]
    lines.append(f"- runs recorded: **{summary['runs_total']}** ({summary['runs_ok']} ok, {summary['runs_failed']} failed)")
    lines.append(f"- wall clock: **{summary['wall_clock_s']:.0f}s**")
    lines.append(f"- summed trial time: **{summary['compute_s']:.0f}s**")
    lines.append(f"- median trial: **{summary['median_trial_s']:.1f}s**")
    lines.append(f"- metric: `{metric}` on the validation split")
    lines.append("")

    if summary["best"]:
        best = summary["best"]
        lines.append("## Best configuration")
        lines.append("")
        lines.append("| parameter | value |")
        lines.append("| --- | --- |")
        for key, value in sorted(best["config"].items()):
            lines.append(f"| `{key}` | `{_fmt(value)}` |")
        lines.append("")
        lines.append(
            f"Validation {metric} **{best['metrics'].get(metric):.4f}**, "
            f"accuracy {best['metrics'].get('accuracy', float('nan')):.4f}, "
            f"fit {best['metrics'].get('fit_seconds', 0):.1f}s "
            f"(run `{best['run_id']}`, budget {best['budget']})."
        )
        lines.append("")

    if summary["top"]:
        param_keys = sorted({k for r in summary["top"] for k in r["config"]})
        header = ["rank", "run", *[f"`{k}`" for k in param_keys], metric, "accuracy", "fit s", "budget"]
        lines.append(f"## Top {len(summary['top'])} runs")
        lines.append("")
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for i, run in enumerate(summary["top"], start=1):
            cells = [str(i), f"`{run['run_id']}`"]
            cells += [_fmt(run["config"].get(k, "")) for k in param_keys]
            cells += [
                f"{run['metrics'].get(metric, 0):.4f}",
                f"{run['metrics'].get('accuracy', 0):.4f}",
                f"{run['metrics'].get('fit_seconds', 0):.1f}",
                _fmt(run["budget"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    if effects:
        lines.append("## What each parameter did (full-budget runs)")
        lines.append("")
        for key, buckets in effects.items():
            lines.append(f"**`{key}`**")
            lines.append("")
            lines.append("| value | mean " + metric + " | runs |")
            lines.append("| --- | --- | --- |")
            for value, stats in sorted(buckets.items(), key=lambda kv: -kv[1]["mean"]):
                lines.append(f"| `{value}` | {stats['mean']:.4f} | {stats['n']} |")
            lines.append("")

    if summary["failures"]:
        lines.append("## Failed runs")
        lines.append("")
        for failure in summary["failures"]:
            lines.append(f"- `{failure['run_id']}` {failure['error']}  \n  config: `{failure['config']}`")
        lines.append("")

    for section in extra_sections or []:
        lines.append(section)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_path.parent / "report.json").write_text(
        json.dumps({"summary": summary, "marginal_effects": effects}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary
