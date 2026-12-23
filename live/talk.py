#!/usr/bin/env python3
"""What the user says, on its way into talk mode (cli.py talk), over a Unix socket that only this user can open. talk.sh uses it for a key press.

  talk.py say "open the settings"     an instruction: a new one, or a word to the one in progress
  talk.py listen                      the user starts to speak
  talk.py stop                        stop what it is doing; the session stays
  talk.py status                      is talk mode running?

Exit code 1 and the reason when it did not get there. The socket: $FLASHCUA_TALK, else flashcua-talk.sock in $XDG_RUNTIME_DIR, else live/.run/talk.sock.
One line of JSON each: {"say": "..."}, {"listen": true}, {"stop": true}, {}; the answer is ok, or what was wrong. (Only the standard library: a key press must not wait for numpy.)"""
import contextlib
import json
import os
import re
import socket
import sys
from pathlib import Path

STOP = re.compile(r"\W*stop(\s+(it|that|now))?\W*", re.I)              # said alone, this is not an instruction for the model: it stops at once
TITLES = dict(done="Done", answer="Answer", fail="Could not do it", ready="Ready", stopped="Stopped")


def path():
    if os.getenv("FLASHCUA_TALK"): return Path(os.environ["FLASHCUA_TALK"])
    if os.getenv("XDG_RUNTIME_DIR"): return Path(os.environ["XDG_RUNTIME_DIR"]) / "flashcua-talk.sock"
    return Path(__file__).resolve().parent / ".run/talk.sock"


def send(m):
    """ConnectionError when nobody listens there, ValueError with what was wrong."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(3)
        try: s.connect(str(path()))
        except (FileNotFoundError, ConnectionRefusedError): raise ConnectionError("talk mode is not running (start it with live/talk.sh)") from None
        s.sendall(json.dumps(m).encode() + b"\n"); answer = s.makefile().readline().strip()
    if answer != "ok": raise ValueError(answer or "no answer")


@contextlib.contextmanager
def serve(take):
    """take(message) for each one that arrives, on a thread of its own, for as long as the with block lasts."""
    p = path()
    try: send({})
    except ConnectionError: p.unlink(missing_ok=True)                  # (left behind by one that was killed)
    else: sys.exit("talk mode is already running")
    p.parent.mkdir(parents=True, exist_ok=True); s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); old = os.umask(0o177)
    try: s.bind(str(p))
    finally: os.umask(old)
    s.listen(8)

    def loop():
        while True:
            try: c, _ = s.accept()
            except OSError: return
            with c, contextlib.suppress(OSError):
                c.settimeout(2)
                try: take(json.loads(c.makefile("rb").readline(1 << 16))); answer = "ok"
                except OSError: continue
                except Exception as e: answer = repr(e)[:300]
                c.sendall(answer.encode() + b"\n")
    import threading; threading.Thread(target=loop, daemon=True, name="talk").start()
    try: yield
    finally: s.close(); p.unlink(missing_ok=True)


def notify(kind, text):
    import subprocess
    with contextlib.suppress(OSError):
        subprocess.Popen(["notify-send", "-a", "FlashCUA", "-t", "8000" if kind == "answer" else "4000", "--", TITLES.get(kind, kind.capitalize()), text], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    what, *words = sys.argv[1:] or [""]
    if what not in ("say", "listen", "stop", "status") or bool(words) != (what == "say"): sys.exit(__doc__)
    try: send({"say": " ".join(words)} if words else {} if what == "status" else {what: True})
    except (OSError, ValueError) as e: sys.exit(str(e))


if __name__ == "__main__": main()
