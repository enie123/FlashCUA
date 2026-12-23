"""Check the local profile against a running ninfer server, with the real model. About a minute.

  python tools/check_ninfer.py [--turns 60] [--size 1280x736] [--desktop] [--options '{"full_keep":4}'] [--url http://127.0.0.1:8000] [--model qwen4-35b-a3b]

1. Typed text under the action grammar must not decode much slower than without it.
2. A session on synthetic screens: a green button that jumps with every click. The history is made small on the way. Reports hits, what ninfer
   had to read anew, and the time from a frame's arrival to its complete action. Nothing here waits for a real screen. With --turns 230 the
   oldest screenshots are collapsed, too: what a turn costs then grows with the session, and a shorter one does not show it.
3. --desktop: the real client, link and a private Xvfb. The model has to click the green one of three stripes.

The requests go to the server you name and compete with its other users, whose cached prompts they can push out.
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "live"), str(ROOT / "ril"), str(ROOT / "tools")]

W, H = 1280, 736
now = lambda: time.perf_counter() * 1e3


def screen(rng, button):
    """A page of text with a green button. -> its pixels"""
    import numpy as np
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), (240, 241, 244)); d = ImageDraw.Draw(im)
    for y in range(20, H - 20, 24): d.text((30, y), " ".join("".join(chr(97 + int(c)) for c in rng.integers(0, 26, int(n))) for n in rng.integers(3, 9, 24)), fill=(90, 94, 104))
    x, y = button; d.rectangle((x - 60, y - 24, x + 60, y + 24), fill=(28, 150, 70)); d.text((x - 16, y - 6), "Next", fill="white"); return np.asarray(im)


class Client:
    """The client's side of a session, without a desktop: takes the actions as they come."""
    def __init__(self): self.acts, self.done = {}, asyncio.Event()
    def rtt(self): return 0.0
    def recv(self, ms): time.sleep(ms / 1e3)
    def send(self, kind, data):
        import wire
        if kind == wire.TOKENS:
            for n, _, final, text in wire.parse_tokens(data):
                if final and n not in self.acts: self.acts[n] = text; self.done.set()


async def typing(engine):
    """Tokens per second in one long type! event, with the grammar and without."""
    import ninfer
    c = ninfer.Context(ninfer.Frames(engine)); c.start((ROOT / "live/prompt.txt").read_text(), effort="low")
    ids, at, _ = c.prompt(0, 0, say="A text editor is open and focused. Type a story of about 300 words about a lighthouse, in one type! event."); prompt = c.parts(ids, at)
    speed = {}
    for name, rules in (("free", None), ("grammar", ninfer.grammar()), ("free", None), ("grammar", ninfer.grammar())):
        first = last = None; out = None; gen = engine.generate(prompt, [], 300, {"temperature": 1.0, "top_p": .95, "top_k": 20}, True, rules)
        async with asyncio.timeout(15):
            async for out in gen: last = now(); first = first or last
        if out.made > 60: speed.setdefault(name, []).append(1e3 * out.made / (last - first))
    if len(speed) < 2: print("typed text: the answers were too short to compare"); return
    free, held = max(speed["free"]), max(speed["grammar"]); print(f"typed text   {held:.0f} tokens/s with the grammar, {free:.0f} without")
    assert held > free / 3, "the grammar slows typed text down: see grammar() in live/ninfer.py"


async def play(engine, turns, options):
    """-> the session, and how often the model did what"""
    import re
    import ninfer
    import numpy as np
    import wire
    from frame_codec import delta_frame
    rng = np.random.default_rng(int(time.time())); place = lambda: (int(rng.integers(80, W - 80)), int(rng.integers(40, H - 40)))
    client = Client(); s = ninfer.Session(engine, client, ninfer.Frames(engine), {"dump": False, "machine": "an Ubuntu Linux computer", "sizes": [[W, H]], **options}); running = asyncio.create_task(s.run())
    at = place(); page = screen(rng, at); hits = misses = waits = stops = n = 0; before = None; acted = 0; stopped = False
    s._say(now(), 0, "Click the green Next button. It moves to a new place after each click: keep clicking it, one click for each screenshot, and never finish by yourself.")
    for turn in range(1, turns + 1):
        client.done.clear(); payload, base = (wire.whole(page.tobytes()), wire.NONE) if before is None else (delta_frame(page, before, "", "")[1], n - 1)
        s._pixels(now(), wire.frame(n, now(), base, W, H, acted, payload, 500, 500)); before, n = page, n + 1
        if stopped: s._say(now(), 0, "Please go on clicking.")
        wait = asyncio.create_task(client.done.wait())
        await asyncio.wait({wait, running}, timeout=20, return_when=asyncio.FIRST_COMPLETED)
        if running.done(): running.result()
        assert wait.done(), "no answer within 20 s"
        act = client.acts[turn]; m = re.fullmatch(r"«click!(\d+),(\d+)(?:,\(.*\))?»", act)
        stopped = act.startswith(("«done!", "«fail!"))                                       # (the game has no end, and sometimes the model has had enough of it)
        if stopped: stops += 1
        elif act == "«noop!»": waits += 1
        elif m and abs(int(m[1]) * (W - 1) / 1279 - at[0]) <= 60 and abs(int(m[2]) * (H - 1) / 735 - at[1]) <= 24: hits += 1; at = place(); page = screen(rng, at)
        else: misses += 1; print("  not on the button:", act, at)
        while len([x for x in s.log if "first" in x]) < turn: await asyncio.sleep(.001)
        acted = turn; s.resting = False; s._ctrl(now(), json.dumps({"did": turn, "done": now()}))
    s.closed = True; s.wake.set(); await running; return s, dict(hits=hits, waits=waits, stops=stops, others=misses)


def report(s, did):
    log = [x for x in s.log if "first" in x]; fresh = [x["prompt"] - (x["cached"] or 0) for x in log]; turns = len(log)
    # a turn goes on from the prompt before it, unless that was the moment to make screenshots small, or to collapse the oldest
    cut = [i for i in range(1, turns) if log[i]["cut"] != log[i - 1]["cut"]]; small = [i for i in range(1, turns) if i % s.full_keep == 0 and i not in cut]; plain = [i for i in range(1, turns) if i not in small + cut]
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    print(f"session      {turns} turns: {', '.join(f'{n} {what}' for what, n in did.items())}; the prompt grew to {max(x['prompt'] for x in log)} tokens")
    for name, which in (("ordinary", plain), ("made small", small), ("collapsed", cut)):
        if not which: continue
        f = [fresh[i] for i in which]; first = [log[i]["first"] - log[i]["got"] for i in which]; whole = [log[i]["end"] - log[i]["got"] for i in which]
        print(f"  {name:10} {len(which):3} turns   read anew: median {statistics.median(f):.0f}, most {max(f)} tokens   frame to first token: median {statistics.median(first):.0f}, p95 {q(first, .95):.0f}, longest {max(first):.0f} ms   frame to complete action: median {statistics.median(whole):.0f}, p95 {q(whole, .95):.0f} ms")
    assert statistics.median(fresh[i] for i in plain) < W * H / 1024 + 280, "ninfer did not go on from the prompt before"
    assert did["hits"] >= max(.8 * (turns - did["waits"] - did["stops"]), turns / 2), "the clicks miss the button"


async def main(a):
    global W, H
    import ninfer
    W, H = map(int, a.size.split("x"))
    async with ninfer.Engine(a.url, a.model, os.environ.get("NINFER_API_KEY", "")) as engine:
        await engine.check(); await typing(engine); report(*await play(engine, a.turns, a.options))


async def desktop(out, url, model):
    """(on the Xvfb of check_desktop.on_xvfb)"""
    import check_desktop
    import ninfer
    async with ninfer.Engine(url, model, os.environ.get("NINFER_API_KEY", "")) as engine: await check_desktop.exercise("ninfer", (W, H), (W - 1, 735), Path(out), engine)


if __name__ == "__main__":
    if not __debug__: sys.exit("Enable Python assertions for these checks")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--turns", type=int, default=60); p.add_argument("--size", default="1280x736", help="of the synthetic screens"); p.add_argument("--desktop", action="store_true"); p.add_argument("--options", type=json.loads, default={}, help="JSON: session options")
    p.add_argument("--url", default=os.environ.get("NINFER_URL", "http://127.0.0.1:8000")); p.add_argument("--model", default=os.environ.get("NINFER_MODEL", "qwen4-35b-a3b")); a = p.parse_args()
    asyncio.run(main(a))
    if a.desktop:
        import tempfile
        import check_desktop
        with tempfile.TemporaryDirectory() as tmp:
            check_desktop.on_xvfb("import runpy,sys,asyncio; asyncio.run(runpy.run_path(sys.argv[2])['desktop'](*sys.argv[3:]))", str(Path(__file__).resolve()), tmp, a.url, a.model)
