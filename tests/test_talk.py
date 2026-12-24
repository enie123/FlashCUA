"""Talk mode without a model, a server or a desktop: the session of cli.py, the socket of talk.py and the recorder script."""
import io
import json
import os
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live"))
import cli
import talk
import wire


class Desk:
    name, W, H, size = ":test", 64, 32, (64, 32)

    def look(self): return np.zeros((32, 64, 3), np.uint8), time.perf_counter()
    def pointer(self): return 0, 0
    def grab(self): return None


class Hands:
    """Like desk.Hands, but the steps are carried out only when carry() is called."""
    def __init__(self): self.queue, self.steps, self.drops = [], [], 0
    def run(self, step, done): self.queue.append((step, done))
    def drop(self): self.queue.clear(); self.drops += 1

    def carry(self):
        while self.queue:
            step, done = self.queue.pop(0)
            if step[1] != "noop": self.steps.append(step)
            done(time.perf_counter())


class Link:
    def __init__(self): self.sent, self.incoming, self.closed = [], deque(), False
    def send(self, kind, data): self.sent.append((kind, bytes(data)))
    def waiting(self): return 0
    def rtt(self): return 0
    def close(self): self.closed = True

    def recv(self, ms):
        if self.closed: raise ConnectionError("closed")
        if self.incoming: return self.incoming.popleft()
        time.sleep(.002)

    def ctrl(self): return [json.loads(d) for k, d in self.sent if k == wire.CTRL]


def until(true, seconds=3):
    t = time.time()
    while not true():
        if time.time() - t > seconds: raise AssertionError("it did not happen in time")
        time.sleep(.002)


class Scratch(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup); self.dir = Path(d.name)
        p = patch.dict(os.environ, FLASHCUA_TALK=str(self.dir / "talk.sock")); p.start(); self.addCleanup(p.stop)


class SessionTest(Scratch):
    def setUp(self):
        super().setUp(); self.told = []; self.hands = Hands(); self.words = deque()
        self.t = cli.Talk(SimpleNamespace(frames="none"), self.dir / "out", Desk(), self.hands, self.words, threading.Event(), lambda *x: self.told.append(x))
        self.t.link = Link(); self.addCleanup(self.t.ev.close); self.addCleanup(self.t.saver.shutdown)

    def act(self, n, text, final=True): self.t.on_act(n, 0, final, text, self.t.ms())

    def test_an_ending_is_not_the_end(self):
        self.act(1, "«click!5,6»"); self.act(2, '«done!"Clicked it"»'); self.hands.carry()
        self.assertEqual(self.told, [("act", "click!5,6"), ("done", "Clicked it")])
        self.assertFalse(self.t.over.is_set()); self.assertEqual(self.t.acted, 2)
        self.act(3, "«click!7,8»"); self.act(4, '«answer!"42"»'); self.hands.carry()
        self.assertEqual([s[2] for s in self.hands.steps if s[1] == "click"], [["5", "6"], ["7", "8"]])
        self.assertEqual(self.told[-1], ("answer", "42")); self.assertFalse(self.t.over.is_set())

    def test_stop(self):
        self.act(1, "«click!5,6»"); self.act(2, '«type!"hello', final=False)
        self.t.stop()
        self.assertEqual(self.hands.drops, 1); sent = self.t.link.ctrl(); self.assertEqual(sent[-2], {"stop": True})
        self.act(2, '«type!"hello and more"»'); self.act(3, "«click!1,1»")                 # on their way as the user pressed the key
        self.hands.carry()
        self.assertEqual(self.hands.steps, []); self.assertEqual(self.t.acted, 3); self.assertEqual(self.told, [])
        self.t.pong({"pong": sent[-1]["ping"], "at": 0}, self.t.ms())                      # the server has it: from here on everything counts again
        self.act(3, "«click!1,1»"); self.act(4, "«click!7,8»"); self.hands.carry()
        self.assertEqual([s[2] for s in self.hands.steps], [["7", "8"]]); self.assertEqual(self.t.acted, 4)

    def test_new_words_count_even_if_the_stop_was_not_confirmed(self):
        self.t.stop(); self.t.say("go on"); self.act(1, "«click!7,8»"); self.hands.carry()
        self.assertEqual(len(self.hands.steps), 1); self.assertEqual(list(self.words), ["go on"])

    def test_the_picture_after_an_action_shows_what_it_did(self):
        """A program needs a moment to draw what a click did. A picture from before that must not go up as one from after it."""
        t, link, drawn = self.t, self.t.link, [None]
        def look(): at = time.perf_counter(); return np.full((32, 64, 3), 9 * bool(drawn[0] and at > drawn[0]), np.uint8), at
        frames = lambda: [wire.parse_frame(d) for k, d in link.sent if k == wire.FRAME]       # number, time, base, width, height, action, pointer x and y, pixels
        with patch.object(t.desk, "look", look, create=True):
            playing = threading.Thread(target=t.play, args=(float("inf"),)); playing.start()
            try:
                until(lambda: len(frames()) >= 2); self.act(1, "«click!5,6»"); self.hands.carry(); drawn[0] = time.perf_counter() + .03
                until(lambda: any(f[5] == 1 for f in frames())); first = next(f for f in frames() if f[5] == 1)
                self.assertTrue(first[8], "nothing has changed on it"); self.assertLess(first[1] - t.ms(drawn[0]), 40, "it waits no longer than necessary")
                self.act(2, "«noop!»"); at = t.ms(); self.hands.carry(); until(lambda: any(f[5] == 2 for f in frames()))
                self.assertLess(next(f for f in frames() if f[5] == 2)[1] - at, 25, "nothing was done: no waiting")
            finally: t.finish("interrupted"); playing.join(5)

    def test_no_pictures_at_rest(self):
        self.t.AWAKE = .3; link = self.t.link; kinds = lambda: [k for k, _ in link.sent if k in (wire.FRAME, wire.SAY)]
        playing = threading.Thread(target=self.t.play, args=(float("inf"),)); playing.start()
        try:
            until(lambda: kinds().count(wire.FRAME) >= 3); time.sleep(.5); n = len(kinds()); time.sleep(.3)
            self.assertEqual(len(kinds()), n)                                              # it rests
            self.t.say("first"); until(lambda: wire.SAY in kinds())
            self.assertEqual(kinds()[n:n + 2], [wire.FRAME, wire.SAY])                     # a new picture goes ahead of the words
            time.sleep(.6); n = len(kinds()); self.t.wake(); until(lambda: len(kinds()) > n)
            self.assertLess(len(kinds()) - n, 4)                                           # (and the ticks it slept through are not made up for)
        finally: self.t.finish("interrupted"); playing.join(5)
        self.assertFalse(playing.is_alive()); self.assertTrue(link.closed)


class CommandTest(Scratch):
    def command(self, first, steps):
        """cmd_talk with servers of our own. first(k): what the k-th connection hears at once, or None if nobody answers; steps(links, out): what the user does and sees. -> links, hands"""
        import signal
        links, out, tried, hands, result = [], [], [], Hands(), []

        class Net:
            def __init__(self, lib): pass
            def connect(self, relay):
                tried.append(1); m = first(len(tried))
                if m is None: raise ConnectionError("could not connect")
                links.append(Link()); links[-1].incoming.append((wire.LOG, wire.ctrl(**m))); return links[-1]

        def user():
            try: steps(links, out); result.append("ok")
            except BaseException as e: result.append(repr(e))
            os.kill(os.getpid(), signal.SIGTERM)
        for s in (signal.SIGTERM, signal.SIGHUP): self.addCleanup(signal.signal, s, signal.getsignal(s))
        a = SimpleNamespace(out=str(self.dir / "out"), relay="x:1", frames="none", notify=False)
        with patch.object(cli, "setup_env", lambda a: ({}, Desk(), hands)), patch.object(wire, "Net", Net), patch("builtins.print", lambda *x, **k: out.append(" ".join(map(str, x)))), patch.object(sys, "stdin", io.StringIO()):
            threading.Thread(target=user).start(); cli.cmd_talk(a)
        self.assertEqual(result, ["ok"]); return links, hands

    def test_a_lost_session_keeps_the_words(self):
        """The server goes away while something is said, and comes back: the words open a new session. Then a stop, and the end."""
        said = lambda link: [wire.parse_say(d)[1] for k, d in link.sent if k == wire.SAY]
        def steps(links, out):
            until(lambda: "ready" in "".join(out)); talk.send({"say": " open  the\nsettings "}); until(lambda: said(links[0]) == ["open the settings"])
            links[0].incoming.append((wire.LOG, wire.ctrl(error="the session failed: test"))); until(lambda: "server error" in "".join(out))
            talk.send({"say": "nobody there"}); until(lambda: "Nothing was sent" in "".join(out)); time.sleep(.1); self.assertEqual(len(links), 1)
            talk.send({"say": "try again"}); until(lambda: len(links) == 2 and said(links[1]) == ["try again"])
            talk.send({"say": "Stop."}); until(lambda: {"stop": True} in links[1].ctrl())
        links, hands = self.command(lambda k: None if k == 2 else {"units": [63, 31]}, steps)
        self.assertEqual(said(links[1]), ["try again"]); self.assertGreater(hands.drops, 0)
        self.assertEqual(next(m["options"] for m in links[0].ctrl() if "options" in m), {"dump": False})
        self.assertFalse(talk.path().exists())

    def test_a_server_that_refuses_every_session(self):
        """It is asked once for each instruction, not again and again."""
        def steps(links, out):
            until(lambda: "ready" in "".join(out)); links[0].incoming.append((wire.LOG, wire.ctrl(error="gone"))); until(lambda: "starts a new" in "".join(out))
            for k in (2, 3): talk.send({"say": "try this"}); until(lambda: "".join(out).count("Nothing was sent") == k - 1); time.sleep(.3); self.assertEqual(len(links), k)
        self.command(lambda k: {"units": [63, 31]} if k == 1 else {"error": "the session failed: test"}, steps)


class SocketTest(Scratch):
    def test_messages(self):
        got = []
        def take(m):
            if m.get("say") == "bad": raise ValueError("no")
            got.append(m)
        with self.assertRaisesRegex(ConnectionError, "not running"): talk.send({})
        with talk.serve(take):
            self.assertEqual(stat.S_IMODE(talk.path().stat().st_mode), 0o600)
            talk.send({"say": "«ü»"}); talk.send({"stop": True}); self.assertEqual(got, [{"say": "«ü»"}, {"stop": True}])
            with self.assertRaisesRegex(ValueError, "no"): talk.send({"say": "bad"})
            with self.assertRaisesRegex(SystemExit, "already running"), talk.serve(take): pass
            talk.send({"listen": True}); self.assertEqual(got[-1], {"listen": True})
        self.assertFalse(talk.path().exists())
        talk.path().write_text("")                                                         # left behind
        with talk.serve(take): talk.send({"say": "x"})

    def test_what_stops_at_once(self):
        for x in ("stop", "Stop.", " STOP! ", "Stop it.", "stop now"): self.assertTrue(talk.STOP.fullmatch(x), x)
        for x in ("stop the music", "don't stop", "", "non-stop"): self.assertFalse(talk.STOP.fullmatch(x), x)


def wav(text, rate=16000):
    """The header of a recording, and the words where the sound would be."""
    b = text.encode(); return b"RIFF" + struct.pack("<I", 36 + len(b)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(b)) + b


class ScriptTest(Scratch):
    """talk.sh with a recorder that writes what it is told, and a transcriber that prints what follows the header."""
    def setUp(self):
        super().setUp(); self.bin = self.dir / "bin"; self.bin.mkdir()
        for name, text in dict(audio='[ "$1" = transcribe ] && tail -c +45 "$2"', ffmpeg='for f; do :; done; { head -c 44 "$HEADER"; echo converted; } > "$f"', **{"notify-send": f'shift 5; echo "$@" >> {self.dir}/notes'},
                               **{"pw-record": 'for f; do :; done; trap \'cat "$HEADER" > "$f"; exit 0\' INT TERM; : > "$f"; while :; do sleep .02; done'}).items():
            (self.bin / name).write_text("#!/bin/bash\n" + text + "\n"); (self.bin / name).chmod(0o755)
        (self.dir / "header").write_bytes(wav("  Open the\n settings.\n"))
        self.env = {**{k: v for k, v in os.environ.items() if k != "SSH_CONNECTION"}, "HEADER": str(self.dir / "header"), "PATH": f"{self.bin}:{os.environ['PATH']}", "AUDIO_BIN": str(self.bin / "audio"), "XDG_RUNTIME_DIR": str(self.dir), "UFV_VENV": sys.prefix}

    def script(self, *a, input=b"", **env):
        r = subprocess.run([str(ROOT / "live/talk.sh"), *a], env={**self.env, **env}, capture_output=True, timeout=15, input=input); r.stdout, r.stderr = r.stdout.decode(), r.stderr.decode(); return r
    def left(self): return [p.name for p in self.dir.glob("flashcua-talk*")]

    def test_two_presses(self):
        got = []
        with talk.serve(got.append):
            r = self.script("toggle"); self.assertEqual(r.returncode, 0, r.stderr); self.assertEqual(got, [{"listen": True}]); self.assertEqual(len(self.left()), 2)
            time.sleep(.1)
            r = self.script("toggle"); self.assertEqual(r.returncode, 0, r.stderr); self.assertEqual(got[1:], [{"say": "Open the settings."}]); self.assertEqual(self.left(), [])
            self.script("stop"); self.script("say", "go", "back"); self.assertEqual(got[2:], [{"stop": True}, {"say": "go back"}])

    def test_a_recording_that_ended_by_itself(self):
        """A press just after that sends it. Much later it is a first press again."""
        got = []; (self.dir / "header").write_bytes(wav("A long story. " * 100))
        with talk.serve(got.append):
            for old in (False, True):
                got.clear(); self.script("toggle", MAX_REC_SECS=".2"); rec, = self.dir.glob("*.wav"); until(lambda: rec.stat().st_size); time.sleep(.1)
                if old: os.utime(rec, (time.time() - 600,) * 2)
                r = self.script("toggle"); self.assertEqual((r.returncode, "Only the first" in r.stdout), (0, not old), r.stderr); self.assertFalse(rec.exists())
                self.assertEqual([next(iter(m)) for m in got], ["listen", "listen" if old else "say"])
            time.sleep(.1); self.script("toggle"); self.assertEqual(self.left(), [])

    def test_which_server(self):
        """Talk mode uses the server that runs, and starts one if none does, whatever the endpoint file says. A server only takes its own file away."""
        live = self.dir / "repo/live"; live.mkdir(parents=True); end = self.dir / "run/endpoint"; end.parent.mkdir(); calls = self.dir / "calls"
        for name in ("talk.sh", "local.sh"): shutil.copy(ROOT / "live" / name, live)
        (self.bin / "python").write_text(f"""#!/bin/bash
case "$*" in
  *talk.py*) exit 1 ;;
  *server.py*) echo server >> {calls}; [[ ! -e {self.dir}/broken ]] || exit 1; touch "${{@: -1}}/ready"; exec sleep 9 ;;
  *cli.py*) echo "talk $(<{end})" >> {calls} ;;
  *) echo key ;;
esac
"""); (self.bin / "python").chmod(0o755)
        env = {**self.env, "UFV_VENV": str(self.dir), "LIVENET_LIB": str(self.dir / "header"), "LIVE_RUN": str(end.parent), "LIVE_PORT": "1", "TALK_DISPLAY": ":0"}
        def run(name): calls.write_text(""); r = subprocess.run([str(live / name)], env=env, capture_output=True, timeout=15); return r.returncode, calls.read_text().splitlines()
        for stale in ("", "127.0.0.1:1", "127.0.0.1:2", "nonsense"):
            end.write_text(stale); self.assertEqual(run("talk.sh"), (0, ["server", "talk 127.0.0.1:1"]), stale); self.assertFalse(end.exists())
        with socket.create_server(("127.0.0.1", 0)) as s:
            at = "127.0.0.1:%d" % s.getsockname()[1]; end.write_text(at); self.assertEqual(run("talk.sh"), (0, ["talk " + at])); self.assertTrue(end.exists())
            env["LIVE_PORT"] = at.rpartition(":")[2]; (self.dir / "broken").touch(); self.assertEqual(run("local.sh"), (1, ["server"])); self.assertEqual(end.read_text(), at)

    def test_a_recording_from_elsewhere(self):
        got = []
        with talk.serve(got.append):
            r = self.script("hear", input=wav("Go  back.\n")); self.assertEqual((r.returncode, r.stdout), (0, "You: Go back.\n"), r.stderr)
            self.script("hear", input=wav("x", rate=48000)); self.assertEqual(got, [{"say": "Go back."}, {"say": "converted"}])
            r = self.script("hear", input=wav(" \n")); self.assertEqual((r.returncode, len(got)), (0, 2)); self.assertIn("No speech", r.stdout)
            self.assertEqual(self.script("listen").returncode, 0); self.assertEqual(got[-1], {"listen": True}); self.assertEqual(self.left(), [])
        r = self.script("hear", input=wav("Go back.")); self.assertEqual(r.returncode, 1); self.assertIn("not running", r.stdout); self.assertEqual(self.script("status").returncode, 1)

    def test_failures_are_told(self):
        r = self.script("toggle"); self.assertEqual(r.returncode, 1); self.assertIn("not running", (self.dir / "notes").read_text()); self.assertEqual(self.left(), [])
        self.assertEqual(self.script("stop").returncode, 1); self.assertEqual(self.script("nonsense").returncode, 2)
        with talk.serve(lambda m: None):
            r = self.script("toggle", AUDIO_BIN="/nowhere/audio"); self.assertEqual(r.returncode, 1); self.assertIn("AUDIO_BIN", r.stderr); self.assertEqual(self.left(), [])      # (said before anyone has spoken)
            self.script("toggle"); time.sleep(.1); r = self.script("toggle", AUDIO_BIN="/bin/false")
            self.assertEqual(r.returncode, 1); self.assertIn("could not be transcribed", r.stdout); self.assertEqual(self.left(), [])


if __name__ == "__main__": unittest.main()
