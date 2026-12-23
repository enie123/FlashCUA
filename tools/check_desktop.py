"""Run a scripted Live session through real Rust links and a private Xvfb.

Starts its own virtual display. The desktop, client, parser, wire protocol and
server session are real. Frame storage and model tokens are CPU test doubles,
except that the ninfer profile stores frames and writes prompts with its own code.
No model, relay, Modal account or existing desktop is used.
"""
import argparse
import asyncio
import ctypes as C
import os
import socket
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "live"), str(ROOT / "tests")]


def pair(lib):
    """Use ln_open over two local sockets so no public listener is needed."""
    import wire
    net = wire.Net(str(lib))
    start = net.l.ln_open
    start.restype = C.c_void_p
    start.argtypes = [C.c_int, C.c_char_p, C.c_int]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as a, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as b:
        for sock in (a, b):
            sock.bind(("127.0.0.1", 0))
        addrs = [("%s:%d" % sock.getsockname()).encode("ascii") for sock in (a, b)]
        with ThreadPoolExecutor(1) as pool:
            server = pool.submit(start, b.detach(), addrs[0], 1)
            client = start(a.detach(), addrs[1], 0)
            other = server.result()
        if not client or not other:
            raise ConnectionError("Could not open the loopback pair")
        return wire.Link(net.l, client), wire.Link(net.l, other)


async def exercise(name, size, units, out, engine=None):
    """One session. With an engine (check_ninfer.py) its model answers instead of the script, and any place on the stripe will do."""
    import cli
    import session
    import wire
    from desk import Desk, Hands

    lib = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / ".target")) / "release/liblivenet.so"
    client, server = pair(lib)
    desk = Desk(os.environ["DISPLAY"], size)
    hands = Hands(desk)
    # A stripe at the target row and distractors immediately above and below.
    colors = [0xD33A23, 0x25C789, 0x3758E6]
    target = (511, 413)
    tall = 48 if engine else 16                                       # a model aims at the middle only to within some 10 pixels
    for i, color in enumerate(colors):
        desk.root.fill_rectangle(desk.root.create_gc(foreground=color), 0, target[1] - tall * 3 // 2 + tall*i, desk.W, tall)
    desk.x.sync()
    task = "Click the green stripe and finish."
    options = dict(dump=False, sizes=[list(size)], prime=False, ahead=False, shrink_ahead=False, small=[])
    if name == "ninfer":
        import ninfer
        frames = ninfer.Frames(engine)
        s = ninfer.Session(engine, server, frames, dict(dump=False) if engine else options)
    else:
        from test_live import Frames
        frames = Frames(name)
        s = session.Session(frames.engine, server, frames, options)
    assert s.units == units
    x = round(target[0] * units[0] / (desk.W - 1))
    y = round(target[1] * units[1] / (desk.H - 1))
    point = f"{x},{y}"
    if name == "deepseek":
        point = f"<｜point｜>[[{point}]]<｜/point｜>"
    replies = iter([f"click!{point}»", 'done!"Stripe selected"»'])
    received = []

    async def scripted(ids, images, budget):
        assert budget > 1 and images
        f = images[-1][1]
        assert (f.w, f.h) == size
        col = round(target[0] * (f.w - 1) / (desk.W - 1))
        row = round(target[1] * (f.h - 1) / (desk.H - 1))
        i = (row * f.w + col) * 3
        if name == "ninfer":
            assert s.ctx.parts(ids, images).count({"type": "image", "id": f.ident, "width": f.w, "height": f.h}) == 1
            seen = f.raw[i:i + 3]
        else: seen = frames.stored[f.ident][i:i + 3]
        assert seen == colors[1].to_bytes(3, "big"), seen
        received.append(f.n)
        text = ("" if s.ctx.lead else "ok" + s.ctx.mark + "«") + next(replies)
        # Exercise split tokens and an action that arrives in fragments.
        for offset in range(0, len(text), 3):
            chunk = text[offset:offset + 3]
            output = SimpleNamespace(text=chunk, token_ids=list(chunk.encode()))
            yield SimpleNamespace(outputs=[output], finished=offset + 3 >= len(text), num_cached_tokens=0)
            await asyncio.sleep(0)

    if engine is None: s._request = scripted
    run = cli.Run(SimpleNamespace(frames="changes"), task, out / name, desk, hands)
    service = asyncio.create_task(s.run())
    # Only connection establishment is substituted. Packet reads, writes and
    # parsing run through the production Rust library and both Python clients.
    with patch.object(wire.Net, "connect", return_value=client):
        result = await asyncio.to_thread(run.go, "loopback", {}, 20 if engine else 8)
    await asyncio.wait_for(service, 5)
    server.close()
    client.close()  # idempotent
    try:
        client.waiting()
    except ConnectionError:
        pass
    else:
        raise AssertionError("released native handle is still accessible")
    if engine is not None:
        cursor = desk.pointer()
        assert result["status"] == "done" and result["errors"] == 0, result
        assert target[1] - tall // 2 <= cursor[1] < target[1] + tall // 2, (cursor, "is not on the green stripe", [t["text"] for t in s.log if "first" in t])
        print(f"{name} {size[0]}x{size[1]}   the model clicked {cursor}, on the green stripe   {result['seconds']} s   {result['text']}")
        return
    assert result["status"] == "done" and result["text"] == "Stripe selected", result
    assert result["errors"] == 0 and len(received) == 2 and received[1] > received[0]
    turns = [t for t in s.log if "first" in t]
    assert turns[0]["say"] == task and turns[0]["text"] == f"«click!{x},{y}»"
    cursor = desk.pointer()
    assert cursor == target, (name, cursor, target)
    print(f"{name} {size[0]}x{size[1]}   input {x},{y}   target {target}   cursor {cursor}   {result['status']}")


async def check(out):
    for name, size, units in [
        ("qwen4", (1280, 736), (1279, 735)),
        ("inkling", (1280, 736), (1279, 735)),
        ("deepseek", (1600, 896), (999, 999)),
        ("glimmer", (1344, 896), (999, 999)),
        ("ninfer", (1280, 736), (1279, 735)),
    ]:
        await exercise(name, size, units, Path(out))


def on_xvfb(code, *args):
    """Run Python code with a virtual display of its own; the code finds this file and `args` in sys.argv."""
    cmd = ["xvfb-run", "-a", "-s", "-screen 0 1280x736x24 -nolisten tcp", sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve()), *args]
    subprocess.run(cmd, check=True, env={k: v for k, v in os.environ.items() if k not in ("DISPLAY", "XAUTHORITY", "LIVE_KEY", "LIVENET_LIB")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save synthetic reports in a new folder")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out = args.out or Path(tmp) / "reports"
        out.mkdir(parents=True)
        on_xvfb("import runpy,sys,asyncio; asyncio.run(runpy.run_path(sys.argv[1])['check'](sys.argv[2]))", str(out.resolve()))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions for the desktop checks")
    main()
