#!/usr/bin/env python3
"""Score and times of finished OSWorld runs, as the benchmark's paper counts them: the average of the tasks' scores, with partial credit; every task counts, also one that ran out of time.
  score.py RUN.log ...      (the logs that run.sh writes)"""
import json
import math
import statistics as st
import sys
from pathlib import Path


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n; c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return 100 * (c - h) / d, 100 * (c + h) / d


def tasks(log):
    """-> {task: (passed, score, seconds, steps)}"""
    last = [json.loads(x) for x in log.read_text().splitlines() if x.startswith('{"type": "status"')][-1]; run = log.parent / "cs-home" / last["run_dir"]; out = {}
    if last["progress"]["finished"] < last["progress"]["total"]: sys.exit(f"{log}: not finished")
    for t in last["tasks"]:
        events = [json.loads(x) for x in (run / "tasks" / t["task_key"] / "runlog.jsonl").read_text().splitlines()]
        out[t["task_key"].split("/")[0].removeprefix("osworld_")] = (bool(t["passed"]), next((e["score"] for e in events if e["event"] == "verdict"), 0) or 0, t["task_time_sec"], t["num_steps"])
    return out


def main():
    runs = {Path(a).stem: tasks(Path(a)) for a in sys.argv[1:]} or sys.exit(__doc__)
    for name, r in runs.items():
        n, k, s = len(r), sum(x[0] for x in r.values()), [x[2] for x in r.values() if x[2] is not None]; lo, hi = wilson(k, n)
        print(f"{name}: average score {st.mean(x[1] for x in r.values()):.1f}%, {k} of {n} passed (95%: {lo:.0f}-{hi:.0f}%); time: median {st.median(s):.1f} s, mean {st.mean(s):.1f} s; steps: median {st.median(x[3] or 0 for x in r.values()):.0f}")
    for t in next(iter(runs.values())):
        v = [r[t] for r in runs.values() if t in r]
        if len(runs) == 1 or not all(x[0] for x in v): print(f"  {t[:52]:52}", " | ".join(f"{'pass' if x[0] else 'FAIL'} {x[2] or 0:5.0f} s" for x in v))


if __name__ == "__main__": main()
