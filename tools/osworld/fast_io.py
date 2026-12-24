"""Fast screenshots and input for CUA-Speedrun's local OSWorld desktops, through the hooks the harness has for it (nothing of the harness is changed).

The harness as published takes a screenshot with ffmpeg over SSH and carries out actions with Python over SSH, then waits 300 ms: seconds for every step, whatever the
agent does. Its library also has the Fast I/O of the paper (QEMU's own display and input), which the published adapter cannot use. Here it can:
  fast_io.py [--fast] [--files http://...] <benchmark folder> <new folder> [task name part ...]     a copy of the benchmark, or of some of its tasks,; --fast: with Fast I/O; --files: with their downloads from there (mirror.py)
Either copy also gets two corrections, without which version 0.3.14 prepares desktops wrongly on this machine:
  - it restarts osworld_server.service, which its own desktop image calls osworld.service: no desktop starts;
  - it opens web pages and at once closes one by its address. On a slow connection the page has no address yet and stays open: the task is not what it says."""
import argparse
import hashlib
import io
import os
import shutil
import sys
from pathlib import Path


CLOSE = "def _chrome_close_tabs(urls_to_close: list[str]) -> None:"
PATIENT = '''def _chrome_close_tabs(urls_to_close):
    left = {u.rstrip("/") for u in urls_to_close}; end = time.time() + 30
    while left and time.time() < end:
        port = _wait_for_chrome(timeout=20)
        for tab in (_chrome_json(port, "/json") or []) if port else []:
            url = (tab.get("url") or "").rstrip("/")
            if url not in left: continue
            try: _chrome_json(port, f"/json/close/{tab.get('id')}")
            except ValueError: pass                                                         # (it answers in words, not in JSON)
            left.discard(url)
        time.sleep(.5)
    if left: raise RuntimeError(f"these pages never opened: {left}")


'''


# The library's fast keyboard writes to a virtual device. Its buffer holds about 16 keys: when the desktop is busy the rest is lost (in LibreOffice, just started, 2 of 2 times),
# and its check for that sees nothing. Here X gets the keys of a whole text at once, as from desk.Hands: none is lost, and X itself keeps them PACE ms apart, however busy it is.
PACE = 1                                                                                    # ms from one press or release to the next: 2 for a character, 4 for a capital
XTEST = '''
def _x_keys():
    t, begin = ctypes.CDLL("libXtst.so.6"), X11State.__init__; t.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]; shown = []
    def init(self, name): begin(self, name); shown[:] = [self._display]
    def key(self, code, down): t.XTestFakeKeyEvent(shown[0], code + 8, down, PACE); (self.pressed.add if down else self.pressed.discard)(code)      # (X counts its keys from 8)
    X11State.__init__ = init; UInputKeyboard.key_down = lambda self, code: key(self, code, 1); UInputKeyboard.key_up = lambda self, code: key(self, code, 0)
    UInputKeyboard.release_all = lambda self: [key(self, code, 0) for code in sorted(self.pressed, reverse=True)]


_x_keys()
'''.replace("PACE", str(PACE))


def png(image):
    """A screenshot as the harness wants it: it checks that each one is a valid PNG and keeps it. The same pixels in a tenth of the time that Pillow needs (3 ms, not 29, at 1920x1080):
    no filters, and a faster compressor. NORMAL_PNG=1: Pillow's."""
    if os.environ.get("NORMAL_PNG"): b = io.BytesIO(); image.save(b, "PNG", compress_level=1); return b.getvalue()
    import struct
    import zlib

    import numpy as np
    from isal import isal_zlib
    w, h = image.size; rows = np.zeros((h, 1 + 3 * w), np.uint8); rows[:, 1:] = np.asarray(image).reshape(h, 3 * w)      # (each row begins with the number of its filter: 0, none)
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(data, zlib.crc32(kind)))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", isal_zlib.compress(rows, 1)) + part(b"IEND", b"")


def prepare(env):
    """prepare_entrypoint: before the desktop starts."""
    import tempfile
    os.environ.setdefault("GYM_ANYTHING_QEMU_FAST_IO_BACKEND", "dbus"); runner = env._runner
    assert runner.supports_fast_io(), f"{env.runner_name} has no Fast I/O"
    if env.runner_name == "QemuNativeRunner": runner._ensure_dbus_display_container = lambda: None      # (it would build a container for a QEMU with this display; the native one must have it: qemu-system-modules-opengl)
    env.fast_io = True; runner.set_fast_io(True); ssh = runner._ssh_command
    runner._ssh_command = lambda command, *a, **k: ssh(command.replace("--x11-display :1 ", f"--x11-display {os.environ.get('GYM_ANYTHING_QEMU_X11_DISPLAY', ':1')} "), *a, **k)      # (its fast keyboard knows only display :1)
    theirs = runner._fast_input_agent_script().read_text(); main = 'if __name__ == "__main__":'; assert theirs.count(main) == 1
    ours = Path(tempfile.mkdtemp(prefix="fast-io-")) / "fast_inputd.py"; ours.write_text(theirs.replace(main, XTEST + "\n\n" + main)); runner._fast_input_agent_script = lambda: ours


def adapter(env, env_spec, env_dir, workdir, settle_sec):
    """adapter_entrypoint: the harness's own adapter, but screenshots come from QEMU's display."""
    from cua_speedrun.envs.base import Observation, PreparedEnv
    from cua_speedrun.envs.gym_anything import GymAnythingAdapter
    from cua_speedrun.envs.keyboard import keyboard_script

    keys = env._runner._get_fast_input_client(); keys.close(); keys.timeout = 60             # (after 1 s without an answer it would send the same keys once more)

    class Fast(GymAnythingAdapter):
        def observe(self):
            image = self._env.capture_screenshot_image(); return Observation(png=png(image.convert("RGB")), meta={"resolution": list(image.size), "io": "fast"})

        def step(self, actions):
            r = {"done": False}
            for a in actions:
                k = a.get("keyboard") or {}
                # The fast keyboard has the keys of a US keyboard only, and as names of keys none that need Shift. The harness's own can type everything, but takes 0.4 s to start.
                if k.get("text", "").isascii() and all(len(x) > 1 or x.isalnum() for x in k.get("keys", [])): r = super().step([a])
                else: self._env._runner._run_guest_python(keyboard_script(k))
            return r
    words = getattr(env.task_spec, "natural_language", None); words = words.get("prompt") if isinstance(words, dict) else words
    return PreparedEnv(adapter=Fast(env, settle_sec=settle_sec), description=words or getattr(env.task_spec, "description", ""), prepare_time_sec=0.0, info={"fast_io": True})


def main():
    import yaml
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("source", type=Path); ap.add_argument("out", type=Path); ap.add_argument("only", nargs="*"); ap.add_argument("--fast", action="store_true"); ap.add_argument("--files"); a = ap.parse_args()
    if a.out.exists(): sys.exit(f"{a.out} exists already")
    shutil.copytree(a.source, a.out); m = yaml.safe_load((a.out / "manifest.yaml").read_text())
    m["tasks"] = [t for t in m["tasks"] if not a.only or any(x in t for x in a.only)]; m["name"] = a.out.name; (a.out / "manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    p = a.out / "environment/env.json"; p.write_text(p.read_text().replace("osworld_server.service", "osworld.service"))
    p = a.out / "environment/tasks/_shared/osworld_setup.py"; t = p.read_text(); i = t.index(CLOSE); j = t.index("\ndef ", i) + 1; p.write_text(t[:i] + PATIENT + t[j:])
    if a.files:
        from mirror import SOURCE
        for p in (x for x in (a.out / "environment/tasks").rglob("*") if x.suffix in (".json", ".py")): p.write_text(p.read_text().replace(SOURCE, a.files.rstrip("/")))
    if a.fast:
        shutil.copy2(__file__, a.out / "environment/fast_io.py")
        for t in m["tasks"]:
            p = a.out / t / "task.yaml"; d = yaml.safe_load(p.read_text()); d["env"].update(prepare_entrypoint="fast_io:prepare", adapter_entrypoint="fast_io.py:adapter", action_settle_ms=0); p.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))
    h = hashlib.sha256()                                                                    # (the harness keeps benchmarks by name and version, and refuses a changed one under the old version)
    for p in sorted(x for x in a.out.rglob("*") if x.is_file()): h.update(str(p.relative_to(a.out)).encode() + b"\0" + p.read_bytes())
    m["version"] = f"{m['version']}-{h.hexdigest()[:8]}"; (a.out / "manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    print(f"{a.out}: {len(m['tasks'])} tasks" + (", Fast I/O" if a.fast else ""))


if __name__ == "__main__": main()
