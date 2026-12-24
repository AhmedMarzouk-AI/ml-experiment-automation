"""The sweep engine: candidate generation, de-duplication, resumption, execution.

The registry is the only source of truth about what has run. A sweep is therefore
resumable by construction: on start it lists the candidates it would like to run,
drops the ones whose fingerprint is already in the registry, and executes the
rest. Killing the process loses at most the trial that was in flight.
"""

from __future__ import annotations

import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .registry import Registry, RunRecord, hostname, utcnow
from .space import SearchSpace, canonical_value, fingerprint

STATUSES = ("ok", "failed")


def identity(config: dict[str, Any], budget: float, seed: int) -> dict[str, Any]:
    """What makes two runs the same run: configuration, data budget and seed."""
    return {"config": config, "budget": canonical_value(budget), "seed": int(seed)}


def run_fingerprint(config: dict[str, Any], budget: float, seed: int) -> str:
    return fingerprint(identity(config, budget, seed))


@dataclass
class SweepState:
    sweep_id: str
    spec_path: str
    strategy: str
    trials: int
    seed: int
    created_at: str = field(default_factory=utcnow)
    updated_at: str = field(default_factory=utcnow)
    status: str = "running"
    planned: int = 0
    completed: int = 0
    note: str = ""

    def save(self, path: Path) -> None:
        self.updated_at = utcnow()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")
        tmp.replace(path)


def candidates(space: SearchSpace, strategy: str, trials: int, seed: int) -> list[tuple[dict[str, Any], float]]:
    """Configurations to run, with the data budget each is run at."""
    if strategy == "grid":
        return [(cfg, 1.0) for cfg in space.grid(limit=trials)]
    if strategy == "random":
        return [(cfg, 1.0) for cfg in space.sample(trials, seed=seed)]
    if strategy == "halving":
        # successive halving: a wide cheap round, then narrower and more expensive
        return [(cfg, 0.25) for cfg in space.sample(trials, seed=seed)]
    raise ValueError(f"unknown strategy {strategy!r}")


def execute(
    workload: dict,
    config: dict[str, Any],
    budget: float,
    seed: int,
    sweep_id: str,
    registry: Registry,
    extras: dict[str, Any] | None = None,
) -> RunRecord:
    """Run one trial, always writing a record, even when the trial raises."""
    fp = run_fingerprint(config, budget, seed)
    record = RunRecord(
        run_id=f"run-{uuid.uuid4().hex[:12]}",
        fingerprint=fp,
        sweep_id=sweep_id,
        config=config,
        status="ok",
        seed=int(seed),
        budget=float(budget),
        started_at=utcnow(),
        host=hostname(),
        extras=extras or {},
    )
    t0 = time.time()
    try:
        record.metrics = workload["run_config"](config, budget=budget, seed=seed)
    except Exception as exc:  # a bad configuration must not kill the sweep
        record.status = "failed"
        record.error = f"{type(exc).__name__}: {exc}"
        record.extras["traceback"] = traceback.format_exc(limit=3)
    record.duration_s = round(time.time() - t0, 3)
    record.ended_at = utcnow()
    registry.append(record)
    return record


def run_sweep(
    space: SearchSpace,
    workload: dict,
    registry: Registry,
    out_dir: Path,
    spec_path: str,
    strategy: str = "random",
    trials: int = 40,
    seed: int = 0,
    time_budget: float | None = None,
    retry_failed: bool = False,
    halving_rounds: int = 3,
    quiet: bool = False,
) -> dict[str, Any]:
    """Execute a sweep, resuming whatever is already in the registry."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "sweep_state.json"
    state = SweepState(
        sweep_id=f"sweep-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}",
        spec_path=str(spec_path),
        strategy=strategy,
        trials=trials,
        seed=seed,
    )

    done = registry.done_fingerprints()
    if retry_failed:
        done = registry.done_fingerprints(statuses=("ok",))
    started = time.time()
    executed = 0
    skipped = 0
    metric_name = workload.get("metric", "macro_f1")

    def should_stop() -> bool:
        return time_budget is not None and (time.time() - started) >= time_budget

    if strategy == "halving":
        executed, skipped = _run_halving(
            space, workload, registry, state, state_path, done, trials, seed,
            halving_rounds, should_stop, quiet, metric_name,
        )
    else:
        planned = candidates(space, strategy, trials, seed)
        state.planned = len(planned)
        state.save(state_path)
        for cfg, budget in planned:
            fp = run_fingerprint(cfg, budget, seed)
            if fp in done:
                skipped += 1
                continue
            if should_stop():
                state.status = "paused"
                state.note = f"stopped after {executed} new run(s); resume to continue"
                break
            record = execute(workload, cfg, budget, seed, state.sweep_id, registry)
            executed += 1
            done.add(record.fingerprint)
            if not quiet:
                score = record.metrics.get(metric_name) if record.metrics else None
                shown = f"{score:.4f}" if isinstance(score, float) else record.status
                print(f"[sweep] {record.run_id} {shown} {record.duration_s:5.1f}s  {_short(cfg)}", flush=True)
            state.completed = len(registry.done_fingerprints())
            state.save(state_path)

    state.status = state.status if state.status == "paused" else "finished"
    state.completed = len(registry.done_fingerprints())
    state.save(state_path)
    return {
        "sweep_id": state.sweep_id,
        "executed": executed,
        "skipped_existing": skipped,
        "elapsed_s": round(time.time() - started, 2),
        "status": state.status,
        "registry_records": len(registry.load(refresh=True)),
    }


def _run_halving(
    space, workload, registry, state, state_path, done, trials, seed, rounds,
    should_stop, quiet, metric_name,
):
    pool = space.sample(trials, seed=seed)
    executed = skipped = 0
    state.planned = len(pool)
    state.save(state_path)
    budget = 0.25
    for round_idx in range(rounds):
        survivors: list[tuple[float, dict]] = []
        for cfg in pool:
            fp = run_fingerprint(cfg, budget, seed)
            if fp in done:
                rec = registry.by_fingerprint(fp)
                skipped += 1
            else:
                if should_stop():
                    state.status = "paused"
                    state.note = f"stopped in round {round_idx}; resume to continue"
                    return executed, skipped
                rec = execute(
                    workload, cfg, budget, seed, state.sweep_id, registry,
                    extras={"round": round_idx},
                )
                executed += 1
                done.add(rec.fingerprint)
                if not quiet:
                    score = rec.metrics.get(metric_name) if rec.metrics else None
                    shown = f"{score:.4f}" if isinstance(score, float) else rec.status
                    print(f"[halving r{round_idx}] {shown} {rec.duration_s:5.1f}s  {_short(cfg)}", flush=True)
            if rec is not None and rec.status == "ok" and metric_name in rec.metrics:
                survivors.append((rec.metrics[metric_name], cfg))
        if not survivors:
            break
        survivors.sort(key=lambda t: -t[0])
        keep = max(1, len(survivors) // 3)
        pool = [cfg for _, cfg in survivors[:keep]]
        budget = min(1.0, budget * 2)
        state.completed = len(registry.done_fingerprints())
        state.save(state_path)
    return executed, skipped


def _short(config: dict[str, Any], width: int = 88) -> str:
    parts = [f"{k.replace('features__', '').replace('clf__', '')}={v}" for k, v in config.items()]
    text = " ".join(parts)
    return text if len(text) <= width else text[: width - 3] + "..."
