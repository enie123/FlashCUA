"""The live server: our vLLM and the session loop in one process.   python server.py <run dir> <vllm serve arguments...>
With LIVE_ENGINE=ninfer the model runs in a ninfer server on this machine instead (ninfer.py; started by local.sh, no arguments).
It answers distance probes from the first second; the model is loaded once <run dir>/go exists; <run dir>/ready appears when sessions are taken."""
import asyncio
import contextlib
import ctypes  # noqa: F401
import importlib
import json
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import wire

sys.dont_write_bytecode = True
LOCAL = os.environ.get("LIVE_ENGINE") == "ninfer"


def options(run):  # settings can change between sessions without a restart
    p = run / "options.json"
    return json.loads(p.read_text()) if p.exists() else {}


@contextlib.asynccontextmanager
async def engine_client(argv):
    if LOCAL:
        import ninfer
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)     # (how local.sh stops it: no screenshot may stay in shared memory)
        async with ninfer.Engine(os.environ.get("NINFER_URL", "http://127.0.0.1:8000"), os.environ.get("NINFER_MODEL", "qwen4-35b-a3b"), os.environ.get("NINFER_API_KEY", "")) as engine: await engine.check(); yield engine
        return
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client_from_engine_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    args = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser()).parse_args(argv)
    async with build_async_engine_client_from_engine_args(AsyncEngineArgs.from_cli_args(args)) as engine: yield engine


def profile():
    """The module whose Frames and Session run the engine."""
    import session
    if not LOCAL: return session
    import ninfer; return ninfer


def reload():
    """New code for the next session, without a restart."""
    import session
    importlib.reload(wire); importlib.reload(session)
    if LOCAL: importlib.reload(profile())
    return profile()


async def warm(engine, frames, session, sizes, steps=12):
    """A few turns on synthetic screens: compiles what is compiled on first use."""
    class Quiet:
        def send(self, *a): return 0
        def recv(self, ms): time.sleep(ms / 1e3)
        def rtt(self): return 0
        def waiting(self): return 0
    import numpy as np
    for w, h in sizes:
        frames.template(w, h); s = session.Session(engine, Quiet(), frames, {"max_tokens": 24, "sizes": [[w, h]]}); r = np.random.default_rng(0); s._say(0, 0, "Click the middle of the screen, then type a long greeting.")
        s.resting = False; base = np.ascontiguousarray(r.integers(0, 255, (-(-h // 32), -(-w // 32), 3), np.uint8).repeat(32, 0).repeat(32, 1)[:h, :w]); t = asyncio.create_task(s.run())
        for n in range(steps):
            base[: 32 * (n + 1)] = n * 20; raw = bytearray(base.tobytes()); s._pixels(time.perf_counter() * 1e3, wire.frame(n, 0, wire.NONE, w, h, 0, wire.whole(raw))); await asyncio.sleep(.25); s.resting = False
        s.closed = True; s.wake.set(); await t
        L = [x for x in s.log if "first" in x]
        print(f"warm-up {w}x{h}: {len(L)} turns, first token after the frame: " + ", ".join(f"{x['first'] - (x['got'] or x['p']):.0f}" for x in L) + " ms", flush=True)


async def touch(p):
    """Shows that somebody is connected; without that the server stops by itself after a while."""
    while True: p.touch(); await asyncio.sleep(5)


async def hear(run, s):
    """Connects a session's sound to ears.py and its sentences to the session."""
    if not (run / "ears.sock").exists(): return None
    r, w = await asyncio.open_unix_connection(str(run / "ears.sock")); w.write(b"\0\0\0\0"); loop = asyncio.get_running_loop()
    s.o["audio"] = lambda t, b: loop.call_soon_threadsafe(w.write, len(b[4:]).to_bytes(4, "little") + b[4:])      # (number, time, samples) -> (time, samples)
    async def back():
        try:
            while line := await r.readline():
                m = json.loads(line)
                if "sentence" in m: s.heard(m)
                else: s.link.send(wire.LOG, wire.ctrl(words=m["words"]))
        finally: w.close()
    return asyncio.create_task(back())


async def main(run, argv):
    net = wire.Net(os.environ["LIVENET"]); listener = net.listen(int(os.environ.get("LIVE_PORT", "9000"))); links = queue.Queue(); serving = False
    if not listener: sys.exit(f"cannot listen on port {os.environ.get('LIVE_PORT', '9000')}")
    def accept():
        while True:
            l = net.accept(listener, 1000)
            if l is None: continue
            if serving: links.put(l)
            else: l.send(wire.LOG, wire.ctrl(error="the model is still loading")); time.sleep(.3); l.close()
    threading.Thread(target=accept, daemon=True).start()
    while not (run / "go").exists(): await asyncio.sleep(.1)
    t0 = time.time()
    async with engine_client(argv) as engine:
        session = profile()
        frames = session.Frames(engine); sizes = [tuple(x) for x in options(run).get("sizes", [[1280, 736]] if LOCAL else [[1920, 1088]])]
        while True:                                                                    # an error here must not cost the loaded model: wait for new code
            try: await warm(engine, frames, session, sizes, 1 if LOCAL else 12); break      # (ninfer has long been warm: one turn shows that everything fits together)
            except Exception:
                if LOCAL: raise
                import traceback; traceback.print_exc(); print("warm-up failed; waiting for new code", flush=True); m = Path(session.__file__).stat().st_mtime
                while Path(session.__file__).stat().st_mtime == m: await asyncio.sleep(.3)
                await asyncio.sleep(.3); session = reload(); frames = session.Frames(engine)
        ears_p = None
        async def ears_up():                                                           # speech to text, its own process on the same GPU; only now, so that the engine measured an empty GPU
            nonlocal ears_p
            import subprocess
            me, sock = Path(__file__).parent / "ears.py", run / "ears.sock"
            if not os.environ.get("ASR_DIR") or (ears_p and ears_p.poll() is None and ears_p.m == me.stat().st_mtime): return
            if ears_p: ears_p.kill(); ears_p.wait()
            sock.unlink(missing_ok=True); ears_p = subprocess.Popen([sys.executable, str(me), str(sock)]); ears_p.m = me.stat().st_mtime; t = time.time()
            while not sock.exists() and ears_p.poll() is None and time.time() - t < 240: await asyncio.sleep(.2)
        await ears_up()
        serving = True; (run / "ready").write_text(f"{time.time() - t0:.0f}"); print(f"ready after {time.time() - t0:.0f} s", flush=True); k = 0
        while True:
            try: link = links.get_nowait()
            except queue.Empty: await ears_up(); await asyncio.sleep(.02); continue
            k += 1; session = reload(); o = options(run); print(f"session {k}: round trip {link.rtt():.1f} ms, options {o}", flush=True); frames.__class__ = session.Frames
            try: s = session.Session(engine, link, frames, o)
            except Exception as e:                                                     # (options it cannot work with: the next session may have better ones)
                import traceback; traceback.print_exc()
                with contextlib.suppress(ConnectionError): link.send(wire.LOG, wire.ctrl(error=f"the session failed: {e}"[:500]))
                await asyncio.sleep(.5); link.close(); continue
            ears = await hear(run, s); beat = asyncio.create_task(touch(run / "active"))
            async def newest():                                                        # a new connection (it knows the key) takes over: the old one may be dead without having said so
                while links.empty() and not s.closed: await asyncio.sleep(.02)
                s.closed = True; s.wake.set()
            over = asyncio.create_task(newest())
            try: await s.run()
            except asyncio.CancelledError: link.close(); raise                         # (the server is stopped: the client need not wait for the time-out)
            except Exception as e:
                import traceback; traceback.print_exc(); s.closed = True
                with contextlib.suppress(ConnectionError): link.send(wire.LOG, wire.ctrl(error=f"the session failed: {e}"[:500]))
            beat.cancel(); over.cancel()
            if ears: ears.cancel()
            if s.dumping: await asyncio.gather(*s.dumping, return_exceptions=True)
            # Only complete logs may be picked up by the launcher.
            log = run / f"session{k:05d}.json"
            tmp = log.with_suffix(".tmp")
            tmp.write_text(json.dumps(s.log))
            tmp.replace(log)
            print(f"session {k} over: {len(s.log)} entries", flush=True)
            await asyncio.sleep(.5)
            link.close()


if __name__ == "__main__":
    try: asyncio.run(main(Path(sys.argv[1]), sys.argv[2:]))
    except (KeyboardInterrupt, asyncio.CancelledError): pass
    except Exception as e:
        if type(e).__name__ == "NinferError": sys.exit(str(e))                           # (says all there is to say: no server there, another model, a refused request)
        raise
