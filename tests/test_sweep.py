"""Tests for the registry and the sweep engine, using a fake workload so they run
in milliseconds and need no dataset."""

import json
from pathlib import Path

import pytest

from sweepkit.registry import Registry, RunRecord
from sweepkit.report import write_report
from sweepkit.space import SearchSpace
from sweepkit.sweep import run_fingerprint, run_sweep


def make_space():
    return SearchSpace.from_dict(
        {
            "parameters": {
                "a": {"type": "choice", "values": [1, 2, 3, 4]},
                "b": {"type": "choice", "values": ["x", "y"]},
            }
        }
    )


def fake_workload(explode_on=None):
    def run_config(config, budget=1.0, seed=0):
        if explode_on and config.get("a") == explode_on:
            raise RuntimeError("boom")
        return {"macro_f1": round(0.5 + 0.1 * config["a"] + (0.01 if config["b"] == "y" else 0), 4)}

    return {"run_config": run_config, "metric": "macro_f1"}


def test_registry_appends_and_reads(tmp_path: Path):
    reg = Registry(tmp_path / "registry.jsonl")
    rec = RunRecord(run_id="r1", fingerprint="fp1", sweep_id="s", config={"a": 1}, status="ok",
                    metrics={"macro_f1": 0.5}, started_at="t0", ended_at="t1", duration_s=0.1)
    reg.append(rec)
    assert len(reg.load()) == 1
    assert reg.count_by_status() == {"ok": 1}


def test_registry_survives_a_torn_last_line(tmp_path: Path):
    path = tmp_path / "registry.jsonl"
    reg = Registry(path)
    reg.append(RunRecord(run_id="r1", fingerprint="fp1", sweep_id="s", config={"a": 1}, status="ok",
                         metrics={"macro_f1": 0.5}, started_at="t0", ended_at="t1", duration_s=0.1))
    # simulate a process killed mid-write
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"run_id": "r2", "fingerprint": "fp2", "swe')
    fresh = Registry(path, warn=False)
    records = fresh.load()
    assert len(records) == 1 and "fp1" in records


def test_sweep_refuses_to_repeat_a_configuration(tmp_path: Path):
    space = make_space()
    reg = Registry(tmp_path / "registry.jsonl")
    first = run_sweep(space, fake_workload(), reg, tmp_path, "spec", strategy="grid", trials=8, quiet=True)
    assert first["executed"] == 8
    second = run_sweep(space, fake_workload(), reg, tmp_path, "spec", strategy="grid", trials=8, quiet=True)
    assert second["executed"] == 0
    assert second["skipped_existing"] == 8
    assert len(reg.load()) == 8


def test_sweep_resumes_where_it_stopped(tmp_path: Path):
    space = make_space()
    reg = Registry(tmp_path / "registry.jsonl")
    run_sweep(space, fake_workload(), reg, tmp_path, "spec", strategy="grid", trials=3, quiet=True)
    assert len(reg.load()) == 3
    resumed = run_sweep(space, fake_workload(), reg, tmp_path, "spec", strategy="grid", trials=8, quiet=True)
    assert resumed["executed"] == 5
    assert resumed["skipped_existing"] == 3
    assert len(reg.load()) == 8


def test_a_failing_trial_is_recorded_and_does_not_stop_the_sweep(tmp_path: Path):
    space = make_space()
    reg = Registry(tmp_path / "registry.jsonl")
    result = run_sweep(space, fake_workload(explode_on=2), reg, tmp_path, "spec",
                       strategy="grid", trials=8, quiet=True)
    assert result["executed"] == 8
    counts = reg.count_by_status()
    assert counts["failed"] == 2  # a=2 with b in {x, y}
    assert counts["ok"] == 6


def test_time_budget_pauses_and_the_next_run_continues(tmp_path: Path):
    space = make_space()
    reg = Registry(tmp_path / "registry.jsonl")

    def slow_workload():
        import time

        def run_config(config, budget=1.0, seed=0):
            time.sleep(0.05)
            return {"macro_f1": 0.5}

        return {"run_config": run_config, "metric": "macro_f1"}

    paused = run_sweep(space, slow_workload(), reg, tmp_path, "spec", strategy="grid",
                       trials=8, time_budget=0.02, quiet=True)
    assert paused["status"] == "paused"
    assert paused["executed"] < 8
    finished = run_sweep(space, slow_workload(), reg, tmp_path, "spec", strategy="grid",
                         trials=8, quiet=True)
    assert len(reg.load()) == 8
    assert finished["executed"] + paused["executed"] == 8


def test_retry_failed_is_opt_in(tmp_path: Path):
    space = make_space()
    reg = Registry(tmp_path / "registry.jsonl")
    run_sweep(space, fake_workload(explode_on=3), reg, tmp_path, "spec", strategy="grid", trials=6, quiet=True)
    before = reg.count_by_status()
    assert before.get("failed", 0) >= 1
    again = run_sweep(space, fake_workload(), reg, tmp_path, "spec", strategy="grid", trials=6,
                      quiet=True, retry_failed=True)
    assert again["executed"] == before["failed"]


def test_report_names_the_best_run(tmp_path: Path):
    space = make_space()
    reg = Registry(tmp_path / "registry.jsonl")
    run_sweep(space, fake_workload(), reg, tmp_path, "spec", strategy="grid", trials=8, quiet=True)
    summary = write_report(reg, tmp_path / "report.md", top=5)
    assert summary["best"]["config"]["a"] == 4
    text = (tmp_path / "report.md").read_text()
    assert "Best configuration" in text
    assert "Top 5 runs" in text
    assert json.loads((tmp_path / "report.json").read_text())["summary"]["runs_ok"] == 8


def test_identity_includes_budget_and_seed():
    config = {"a": 1}
    assert run_fingerprint(config, 1.0, 0) != run_fingerprint(config, 0.5, 0)
    assert run_fingerprint(config, 1.0, 0) != run_fingerprint(config, 1.0, 1)
