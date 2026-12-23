"""Where the time of a turn goes in the local profile, stage by stage. Prints the medians of ordinary turns late in a session. Half a minute.

  python tools/ninfer_stages.py --log SERVER_LOG [--size 1920x1088] [--turns 48] [--url http://127.0.0.1:8000] [--model qwen4-35b-a3b] [--client FILE]

SERVER_LOG is the output of the ninfer server on this machine (its log level must be info). Two sessions of check_ninfer.py run one after the other: the first is
timed, the second reads ninfer's GPU counters between the turns, which would disturb the times. If another user's request comes in meanwhile, the run is discarded.
--client takes another module in place of live/ninfer.py, to compare two versions. Screen capture, transport and the click itself are not in here: see docs/latency.md.
"""
import argparse
import asyncio
import contextlib
import importlib.util
import io
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "live"), str(ROOT / "ril"), str(ROOT / "tools")]
now = lambda: time.perf_counter() * 1e3
UNIT = {"us": 1e-3, "ms": 1, "s": 1e3}


def logged(path, start):
    """What the server's log shows after byte `start` -> how many requests came in, and for each one with images how long ninfer prepared it and its time to the first token, in ms"""
    found = {}
    with open(path, "rb") as f: f.seek(start); lines = f.read().decode(errors="replace").splitlines()
    for line in lines:
        if not (m := re.search(r"req#(\d+) (started|done) \|.*?(?:prepared|TTFT) ([\d.]+) (us|ms|s)\b", line)): continue
        found.setdefault(int(m[1]), {})[m[2]] = float(m[3]) * UNIT[m[4]]
    return sum(" started | " in x for x in lines), [(x["started"], x["done"]) for _, x in sorted(found.items()) if len(x) == 2]


async def play(a, client, patches):
    """One session of check_ninfer.py -> what it printed, and the session's log of turns"""
    import check_ninfer
    import session
    from unittest.mock import patch
    logs, run = [], session.Session.run
    async def kept(self): logs.append(self); await run(self)
    out = io.StringIO()
    with patch.object(session.Session, "run", kept), contextlib.ExitStack() as stack:
        for owner, name, value in patches: stack.enter_context(patch.object(owner, name, value))
        async with client.Engine(a.url, a.model, os.environ.get("NINFER_API_KEY", "")) as engine:
            with contextlib.redirect_stdout(out), contextlib.suppress(AssertionError): await check_ninfer.play(engine, a.turns, {})
    return out.getvalue(), [x for x in logs[-1].log if "first" in x]


async def main(a):
    import check_ninfer
    spec = importlib.util.spec_from_file_location("ninfer", a.client); client = importlib.util.module_from_spec(spec); sys.modules["ninfer"] = client; spec.loader.exec_module(client)
    check_ninfer.W, check_ninfer.H = map(int, a.size.split("x")); post, events, turn = client.Engine._post, client.Engine._events, client.Session.turn; sent, spans = [], []

    async def _post(self, body): sent.append(dict(sent=now(), size=len(body))); return await post(self, body)
    async def _events(r):
        x = sent[-1]
        async for m in events(r):
            d = (m.get("choices") or [{}])[0].get("delta") or {}
            if d.get("reasoning_content") or d.get("content"): x.setdefault("text", now()); x["last"] = now()
            if m.get("timings"): x["made"] = m["timings"]["predicted_n"]
            yield m
    start = os.path.getsize(a.log); said, log = await play(a, client, [(client.Engine, "_post", _post), (client.Engine, "_events", staticmethod(_events))]); await asyncio.sleep(.3); server = logged(a.log, start)[1]
    if not len(log) == len(sent) == len(server): sys.exit(f"{len(log)} turns, {len(sent)} requests and {len(server)} log entries do not match. Run it again.")

    def counters():
        with urllib.request.urlopen(a.url + "/monitor/snapshot") as r: g = json.load(r)["engine"]["ranks"][0]["gpu_intervals"]
        return [g[k + "_stream"]["total_ns"] / 1e6 for k in ("vision", "prefill")]
    async def counted(self, f): await turn(self, f); await asyncio.sleep(.03); spans.append(counters())
    await play(a, client, [(client.Session, "turn", counted), (client.Engine, "_post", _post)]); await asyncio.sleep(.3)
    if logged(a.log, start)[0] != len(sent): sys.exit("Another user's request came in between. Run it again.")

    late = [i for i in range(a.turns // 2, a.turns) if i % 8]; med = lambda f, turns=late: statistics.median(map(f, turns))                    # (a turn that makes screenshots small reads more)
    vision, prefill = (med(lambda i: spans[i][k] - spans[i - 1][k], [i for i in late if i < len(spans)]) for k in (0, 1))
    row = dict(prepare_request=med(lambda i: sent[i]["sent"] - log[i]["got"]), send_and_return=med(lambda i: sent[i]["text"] - sent[i]["sent"] - server[i][1]), prepare_in_ninfer=med(lambda i: server[i][0]),
               schedule=med(lambda i: server[i][1] - server[i][0]) - vision - prefill, vision=vision, prefill=prefill, first_token=med(lambda i: sent[i]["text"] - log[i]["got"]),
               answer=med(lambda i: sent[i]["last"] - sent[i]["text"]), answer_tokens=med(lambda i: sent[i]["made"]), complete=med(lambda i: log[i]["end"] - log[i]["got"]), body_kB=med(lambda i: sent[i]["size"]) / 1e3)
    print(f"{a.size} {Path(a.client).name}: {re.search(r'turns: (.*?);', said)[1]}"); print("  " + "  ".join(f"{k} {v:.1f}" for k, v in row.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--log", required=True); p.add_argument("--size", default="1280x736"); p.add_argument("--turns", type=int, default=48); p.add_argument("--client", default=str(ROOT / "live/ninfer.py"))
    p.add_argument("--url", default=os.environ.get("NINFER_URL", "http://127.0.0.1:8000")); p.add_argument("--model", default=os.environ.get("NINFER_MODEL", "qwen4-35b-a3b")); asyncio.run(main(p.parse_args()))
