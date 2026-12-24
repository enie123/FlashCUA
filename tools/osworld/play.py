#!/usr/bin/env python3
"""FlashCUA on a CUA-Speedrun desktop (OSWorld-50): the Linux client of live/cli.py, with the benchmark's screenshots and actions in place of an X display.
  play.py <env_url> <task>        started by agent/agent.py for every task; needs a live server (live/local.sh) and the benchmark's package on PYTHONPATH
  play.py --check                 is the live server there?

FLASHCUA_SIZE=1920x1088  FLASHCUA_TIMEOUT=300 (s)  FLASHCUA_ACTIONS=500  FLASHCUA_RELAY=127.0.0.1:9000  FLASHCUA_OUT=DIR (a folder for each run: see live/cli.py)
FLASHCUA_OPTIONS='{"full_keep":8}' (session options)"""
import argparse
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / "live"), str(ROOT / "ril")]
import wire                                                    # noqa: E402
from cli import Run, setup_key, slug                            # noqa: E402
from desk import Hands                                          # noqa: E402
from ril import MODIFIERS, character                            # noqa: E402

HINT = "\n(If something asks for a password, it is \"password\". If the task cannot be done on this computer, end with fail!.)"      # (the benchmark's own agents are told both)
NAMES = {"return": "enter", "page_up": "pageup", "page_down": "pagedown", "forwarddelete": "delete", "escape": "esc"}


class Screen:
    """The benchmark's desktop, as desk.Desk."""
    name = "osworld"

    def __init__(self, computer, size):
        self.computer, self.size, self.hands, self.spent = computer, tuple(size), None, []; self.W, self.H = self.grab().size

    def grab(self):
        t = time.perf_counter(); im = Image.open(io.BytesIO(self.computer.observe()["png"])).convert("RGB"); self.spent.append(time.perf_counter() - t); return im

    def look(self):
        t = time.perf_counter(); im = self.grab()
        return np.asarray(im if im.size == self.size else im.resize(self.size, Image.BILINEAR)), t

    def pointer(self): return self.hands.at if self.hands else None


class Remote(Hands):
    """desk.Hands, with each RIL step sent as one request of the benchmark's actions. Command is the Super key here."""
    def __init__(self, computer, desk):
        import queue
        self.computer, self.desk, self.units, self.at, self.typed, self.spent = computer, desk, (999.0, 999.0), None, "", []
        self.q, self.epoch, self.lock, self.held, self.mouse_held = queue.Queue(), 0, threading.Lock(), [], False
        threading.Thread(target=self._loop, daemon=True, name="hands").start()

    def send(self, *actions):
        t = time.perf_counter(); r = self.computer.step(list(actions)); self.spent.append(time.perf_counter() - t)
        if not r.get("ok"): print(f"hands: {actions}: {r.get('error')}", file=sys.stderr, flush=True)

    @staticmethod
    def key(k):
        k = k.lower() if len(k) > 1 else k
        if k in MODIFIERS: return {"cmd": "super"}.get(MODIFIERS[k], MODIFIERS[k])
        return NAMES.get(k) or character(k) or k

    def perform(self, step):
        if step[0] == "text": self.typed += step[1]; return                                 # (typed text arrives in pieces; a request for each would cost more than waiting for its end)
        if self.typed: text, self.typed = self.typed, ""; self.send({"keyboard": {"text": text}})
        if step[0] == "event": self._act(*step[1:])

    def _act(self, n, a, held):
        p = self.point(a, 1 if n == "scroll" else 0); xy = None if p is None else [round(p[0]), round(p[1])]; do = []
        CLICKS = {"click": "left_click", "right": "right_click", "middle": "middle_click", "double": "double_click", "triple": "triple_click"}
        if n in CLICKS: do = [{"mouse": {CLICKS[n]: xy}} if xy else {"mouse": {"buttons": {f"{CLICKS[n].split('_')[0]}_{way}": True for way in ("down", "up")}}}]
        elif n == "move" and xy: do = [{"mouse": {"move": xy}}]
        elif n == "mousedown": do = [{"mouse": {"move": xy}}] * bool(xy) + [{"mouse": {"buttons": {"left_down": True}}}]
        elif n == "mouseup": do = [{"mouse": {"move": xy}}] * bool(xy) + [{"mouse": {"buttons": {"left_up": True}}}]
        elif n == "drag":
            q = self.point(a, 2); to = [round(q[0]), round(q[1])]; do = [{"mouse": {"left_click_drag": [xy, to]}}]; xy = to
        elif n == "scroll": do = [{"mouse": {**({"move": xy} if xy else {}), "scroll": -int(round(float(a[0])))}}]      # (there, down is positive)
        elif n == "key":
            keys = [self.key(k) for k in a + held]; mods = [k for k in keys if k in MODIFIERS]; plain = [k for k in keys if k not in MODIFIERS]; held = []
            do = [{"keyboard": {"keys": mods + [k]}} for k in plain] or [{"keyboard": {"keys": mods}}]
        elif n == "keydown": new = [k for k in map(self.key, a) if k not in self.held]; self.held += new; do = [{"keyboard": {"key_down": k}} for k in new]
        elif n in ("keyup", "done", "fail"):
            up = [k for k in self.held if not a or n != "keyup" or k in map(self.key, a)]; self.held = [k for k in self.held if k not in up]; do = [{"keyboard": {"key_up": k}} for k in reversed(up)]
        if n in ("done", "fail") and self.mouse_held: do.append({"mouse": {"buttons": {"left_up": True}}}); self.mouse_held = False
        if n in ("mousedown", "mouseup", "click", "double", "triple", "drag"): self.mouse_held = n == "mousedown"
        if not do: return
        mods = [self.key(k) for k in held if self.key(k) not in self.held]
        self.send(*({"keyboard": {"key_down": k}} for k in mods), *do, *({"keyboard": {"key_up": k}} for k in reversed(mods)))
        if xy: self.at = tuple(xy)

    def _let_go(self): self.typed = ""; self._act("done", [], [])


def check(relay):
    lib = os.environ.get("LIVENET_LIB") or str(Path(os.getenv("CARGO_TARGET_DIR", ROOT / ".target")) / "release/liblivenet.so")
    link = wire.Net(lib).connect(relay); print(f"live server at {relay}: round trip {link.rtt():.2f} ms"); link.close()


def main():
    began = time.perf_counter(); E = os.environ.get; setup_key(); relay = E("FLASHCUA_RELAY", "127.0.0.1:9000")
    if sys.argv[1] == "--check": check(relay); return
    from cua_speedrun.client import Computer
    url, task = sys.argv[1:3]; size = tuple(int(x) for x in E("FLASHCUA_SIZE", "1920x1088").split("x"))
    out = Path(E("FLASHCUA_OUT") or ROOT / "site/osworld") / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug(task)}"; computer = Computer(url); looks = Computer(url)       # (requests' sessions are not for two threads)
    options = {"machine": "an Ubuntu Linux computer", "sizes": [list(size)], **json.loads(E("FLASHCUA_OPTIONS") or "{}")}; most = int(E("FLASHCUA_ACTIONS", "500"))
    screen = Screen(looks, size); hands = screen.hands = Remote(computer, screen); done = threading.Event()

    class Task(Run):
        def carried(self, k, at):
            super().carried(k, at)
            if k >= most: self.finish("too many actions")

    def ended(status, text):                                                                # (the benchmark's clock stops here, not after our own tidying up)
        if status == "fail": computer.step([{"action_type": "FAIL"}])
        computer.done(); done.set()
    run = Task(argparse.Namespace(frames="changed"), task + HINT, out, screen, hands); run.on_end = ended
    r = run.go(relay, options, float(E("FLASHCUA_TIMEOUT", "300")) - (time.perf_counter() - began))
    if not done.is_set(): computer.done()
    sp = lambda v: dict(n=len(v), total=round(sum(v), 3), median_ms=round(1e3 * float(np.median(v)), 1) if v else None)
    print(json.dumps(dict(status=r["status"], text=r.get("text"), seconds=r["seconds"], screenshots=sp(screen.spent), requests=sp(hands.spent), out=str(out))))


if __name__ == "__main__": main()
