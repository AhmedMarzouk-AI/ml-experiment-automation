"""Interrupt both approaches in the middle of the same eight configurations and
count what survives.

    python benchmarks/interrupt_demo.py

The naive loop keeps its results in memory and writes once at the end, so a kill
leaves nothing behind. sweepkit appends a record as each trial finishes, so a kill
leaves every finished trial on disk and the next invocation carries on from there.
The numbers printed here are the ones quoted in the README.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_RUNS = ROOT / "benchmarks" / "runs"
MANUAL_CSV = ROOT / "benchmarks" / "manual_results.csv"
TRIALS = 8
KILL_AFTER = 20.0


def run_and_kill(cmd: list[str], kill_after: float) -> tuple[int, float]:
    started = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    try:
        proc.wait(timeout=kill_after)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait()
    return proc.returncode, round(time.time() - started, 1)


def count_manual_rows() -> int:
    if not MANUAL_CSV.exists():
        return 0
    with open(MANUAL_CSV, encoding="utf-8") as fh:
        return max(0, sum(1 for _ in fh) - 1)


def count_registry_rows() -> int:
    path = DEMO_RUNS / "registry.jsonl"
    if not path.exists():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            json.loads(line)
            count += 1
        except json.JSONDecodeError:
            continue
    return count


def main() -> int:
    if MANUAL_CSV.exists():
        MANUAL_CSV.unlink()
    if DEMO_RUNS.exists():
        for f in DEMO_RUNS.glob("registry.jsonl"):
            f.unlink()

    print(f"interrupting after {KILL_AFTER:.0f}s, {TRIALS} configurations each\n")

    # --- naive loop -------------------------------------------------------
    _, manual_elapsed = run_and_kill(
        [sys.executable, "benchmarks/manual_loop.py", "--trials", str(TRIALS)], KILL_AFTER
    )
    manual_survived = count_manual_rows()
    print(f"manual loop: killed after {manual_elapsed}s, results on disk: {manual_survived}")

    # --- sweepkit ---------------------------------------------------------
    sweep_cmd = [
        sys.executable, "-m", "sweepkit.cli", "sweep",
        "--strategy", "random", "--trials", str(TRIALS), "--seed", "0",
        "--out", str(DEMO_RUNS),
    ]
    _, sweep_elapsed = run_and_kill(sweep_cmd, KILL_AFTER)
    sweep_survived = count_registry_rows()
    print(f"sweepkit:   killed after {sweep_elapsed}s, records on disk: {sweep_survived}")

    # --- resume -----------------------------------------------------------
    t0 = time.time()
    subprocess.run(sweep_cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    resume_elapsed = round(time.time() - t0, 1)
    total = count_registry_rows()
    print(f"sweepkit:   resumed in {resume_elapsed}s, records on disk: {total}")

    payload = {
        "trials": TRIALS,
        "kill_after_s": KILL_AFTER,
        "manual": {"elapsed_s": manual_elapsed, "results_after_kill": manual_survived},
        "sweepkit": {
            "elapsed_s": sweep_elapsed,
            "records_after_kill": sweep_survived,
            "resume_elapsed_s": resume_elapsed,
            "records_total": total,
        },
        "work_repeated_by_manual": TRIALS,
        "work_repeated_by_sweepkit": TRIALS - sweep_survived,
    }
    (ROOT / "benchmarks" / "interrupt_demo.json").write_text(json.dumps(payload, indent=2))
    print("\n" + json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
