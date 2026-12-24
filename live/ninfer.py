"""The local engine: a ninfer server on this machine (Qwen4 with DFlash2) in place of the patched vLLM.

ninfer is reached over HTTP at its route /v1/chat/serialized, which takes the conversation as session.py writes it: text, the tokens of earlier answers, and screenshots
by name. A screenshot's pixels go there once, through shared memory. So this module has its own frame store, its own writing of the prompt and its own client; the turn
loop, the history, the stamps and the reading of answers are session.py's. Needs numpy, Pillow and aiohttp; no PyTorch and no tokenizer."""
import asyncio
import contextlib
import json
import mmap
import os
import signal
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ril"))
import session
from frame_codec import apply_delta

# Session options where this engine differs. ninfer keeps the state of a prompt at the marks set in Context.prompt, so nothing has to be read ahead for that.
DEFAULTS = {"full_keep": 8, "ahead": False, "shrink_ahead": False, "prepare": False}
IMAGE_TOKENS = 32768        # what ninfer takes in one prompt
KEEP = 24                   # screenshots that stay when the older ones are collapsed. That changes the start of the history, and the prompt is read anew: up to two seconds in a long session
PRIME_MS = 500              # an idle session reads a changed screen at most this often: the GPU is shared
ROUTE = "/v1/chat/serialized"
MARK = {"type": "cache_boundary"}
LEAST = 16384               # tokens of context below which a session could hardly remember a thing (ninfer's own default is 8192)
BUSY = (.2, .5, 1, 2, 4)    # s; when ninfer is busy with others and refuses a turn (429, 503), it is asked again after each of these


class NinferError(RuntimeError):
    """What ninfer answered instead of a stream."""
    code, status = "", 0


def grammar(one=True):
    """RIL (prompt.txt) as GBNF: an answer is one program, with one event in it unless `one` is off. It holds for the answer only, never for the thinking.
    Strings are written with [...]* on purpose: with a rule for each character ninfer types at 10-50 tokens/s instead of 250-400 (tools/check_ninfer.py watches this).
    type! takes no empty string. Now and then the model leaves the quotes out: type!A1:G2001. Held to a quote, it closed it at once, typed nothing, and did so again and again."""
    plain = r'[^"\\«»\x00-\x1f]'; escape = r'"\\" (["\\/ntr] | "u" [0-9a-fA-F]{4})'
    return r'''
root ::= "«" event %s "»"
event ::= click | place | area | scroll | press | keyup | button | words | end | note | "noop!" | "clear!"
click ::= ("click!" | "right!") (xy held?)?
place ::= ("middle!" | "double!" | "triple!" | "move!" | "point!") xy held?
area ::= ("drag!" | "mark!" | "arrow!") xy "," xy held?
scroll ::= "scroll!" "-"? [0-9]{1,2} ("," xy)? held?
press ::= ("key!" | "keydown!") keys
keyup ::= "keyup!" keys?
button ::= ("mousedown!" | "mouseup!") (xy held?)?
words ::= "type!" "\"" (PLAIN | ESCAPE) rest | "answer!" string
end ::= ("done!" | "fail!") string?
note ::= "note!" xy "," string
xy ::= [0-9]{1,4} "," [0-9]{1,4}
held ::= ",(" keys ","? ")"
keys ::= key ("," key)*
key ::= [a-zA-Z_] [a-zA-Z0-9_]* | string
string ::= "\"" rest
rest ::= PLAIN* (ESCAPE PLAIN*)* "\""
'''.strip().replace("PLAIN", plain).replace("ESCAPE", escape) % ("" if one else '(">" event)*')


# ---- the client
class Pixels:
    """Shared memory that takes screenshots to ninfer. A block is used again as soon as ninfer has read it."""
    ROOT = Path("/dev/shm")

    def __init__(self):
        self.free = []
        for p in self.ROOT.glob("ninfer-flashcua-*"):                                        # (left by a process that was killed)
            if not Path("/proc", p.name.split("-")[2]).exists():
                with contextlib.suppress(OSError): p.unlink()

    def write(self, pictures):
        """-> the block with the pixels of all pictures, one after the other"""
        size = sum(len(raw) for raw in pictures); block = next((b for b in self.free if len(b.map) >= size), None)
        if block: self.free.remove(block)
        else:
            fd, path = tempfile.mkstemp(prefix=f"ninfer-flashcua-{os.getpid()}-", dir=self.ROOT)      # (only this user can open it)
            try: os.ftruncate(fd, size); block = SimpleNamespace(name=Path(path).name, map=mmap.mmap(fd, size))
            finally: os.close(fd)
        at = 0
        for raw in pictures: block.map[at:at + len(raw)] = raw; at += len(raw)
        return block

    def drop(self, block):
        """for a block that ninfer may still be reading: it keeps what it has opened, the name goes"""
        with contextlib.suppress(OSError): (self.ROOT / block.name).unlink()
        block.map.close()

    def close(self):
        while self.free: self.drop(self.free.pop())


class Engine:
    def __init__(self, url, model, key=""):
        self.url, self.model, self.limit = url.rstrip("/"), model, 0; self.headers = {"Authorization": f"Bearer {key}"} if key else {}; self.http = self.pixels = None

    async def __aenter__(self):
        # The connection is kept from one turn to the next: ninfer takes 7 ms to accept a new one. It closes an idle one after 5 s, so none is used after 4.
        # Closing it in the middle of an answer is how ninfer learns that the answer is no longer wanted.
        self.http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(keepalive_timeout=4, limit=0), headers=self.headers, timeout=aiohttp.ClientTimeout(total=None, sock_connect=3, sock_read=300))
        self.pixels = Pixels(); return self

    async def __aexit__(self, *a): self.pixels.close(); await self.http.close()

    async def check(self):
        """Is it there, does it serve the model with enough context, and does it have the route?"""
        try:
            async with self.http.get(self.url + "/v1/models") as r: models = {m["id"]: m for m in (await self._json(r))["data"]}
            async with self.http.post(self.url + ROUTE, json={}) as r: known = r.status != 404         # (an empty request: refused where the route exists)
        except (aiohttp.ClientError, TimeoutError) as e: raise NinferError(f"no ninfer server at {self.url}: {getattr(e, 'os_error', e)}") from None
        if self.model not in models: raise NinferError(f"{self.url} serves {', '.join(models)}, not {self.model}")
        if not known: raise NinferError(f"the ninfer server at {self.url} has no {ROUTE}: it must be built from the branch flashcua-live (live/README.md)")
        self.limit = int(models[self.model].get("max_model_len") or 0)
        if 0 < self.limit < LEAST: raise NinferError(f"the ninfer server at {self.url} takes {self.limit} tokens, and a session needs at least {LEAST}: start it with a larger --max-context (live/README.md)")

    @staticmethod
    async def _json(r):
        b = await r.read()
        try: m = json.loads(b)
        except ValueError: m = {}
        if r.status != 200: e = m.get("error") or {}; x = NinferError(f"ninfer answered {r.status}: {e.get('message') or b[:300].decode(errors='replace')}"); x.code, x.status = e.get("code") or "", r.status; raise x
        return m

    async def _post(self, body):
        for again in (True, False):
            try: return await self.http.post(self.url + ROUTE, data=body, headers={"Content-Type": "application/json"})
            except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError, ConnectionResetError) as e:      # (a kept connection that ninfer closed just now: nothing has been answered yet)
                if not again or isinstance(e, aiohttp.ClientConnectorError): raise

    async def _ask(self, options, prompt, pictures):
        """-> the response to a prompt. pictures: the frames of its images, in order. Those that ninfer does not have yet go along."""
        waits, all_again = iter(BUSY if options["max_tokens"] > 1 else ()), True                 # (reading ahead is not worth waiting for)
        while True:
            new = [f for f in pictures if not f.sent]; block = self.pixels.write([f.raw for f in new]) if new else None; at, images = 0, (x for x in prompt if isinstance(x, dict) and x["type"] == "image")
            for f, x in zip(pictures, images, strict=True):
                x.pop("pixels", None)
                if not f.sent: x["pixels"] = {"shared_memory": block.name, "offset": at}; at += len(f.raw)
            try: r = await self._post(json.dumps({**options, "prompt": prompt}).encode())
            except BaseException:
                if block: self.pixels.drop(block)
                raise
            if block: self.pixels.free.append(block)                                         # (ninfer reads the pixels before it answers anything)
            try:
                if r.status != 200: await self._json(r)
            except NinferError as e:
                if e.code == "missing_image" and all_again:
                    all_again = False
                    for f in pictures: f.sent = False                                        # (pushed out by other users' pictures: all of them once more)
                elif e.status in (429, 503) and (wait := next(waits, None)): await asyncio.sleep(wait)
                else: raise
                continue
            for f in pictures: f.sent = True
            return r

    async def generate(self, prompt, pictures, max_tokens, sampling, thinking=False, rules=None, wrote=None):
        """The answer as vLLM's outputs look to session.py: .outputs[0].text is what is new, the thinking first, then </think> and the answer. Also the token counts so far.
        wrote: a list that gets the answer's tokens once it is complete, also when the last of it was not waited for"""
        options = {"model": self.model, "stream": True, "timings_per_token": True, "max_tokens": max_tokens, "starts_in_reasoning": thinking, "presence_penalty": 0.0, "frequency_penalty": 0.0, **sampling}
        if rules: options["structured_outputs"] = {"grammar": rules}
        r = await self._ask(options, prompt, pictures); last, whole = "", False; out = SimpleNamespace(outputs=[SimpleNamespace(text="", token_ids=[])], finished=False, num_cached_tokens=None, made=0, prompt=0)
        def ended(c):
            if c.get("finish_reason") == "stop" and wrote is not None: wrote[:] = c.get("token_ids") or []
            return bool(c.get("finish_reason"))
        try:
            events = self._events(r)
            async for m in events:
                if t := m.get("timings"): out.num_cached_tokens, out.prompt, out.made = t["cache_n"], t["cache_n"] + t["prompt_n"], t["predicted_n"]
                if not m.get("choices"): continue
                c = m["choices"][0]; d = c.get("delta") or {}; text = d.get("reasoning_content") or ""
                if d.get("content"): text += ("</think>" if thinking else "") + d["content"]; thinking = False; last = d["content"]
                whole = ended(c)
                if not text and not whole: continue
                out.outputs[0].text, out.finished = text, whole
                yield out
                if whole: return
            raise NinferError("the answer broke off")
        finally:
            # After a complete program only the end of the stream is missing. Let it come: it brings the tokens, the request finishes, and the connection can be used again.
            # Anything else is cancelled by closing.
            if whole or rules and last.endswith("»"):
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(.1):
                        async for m in events: any(map(ended, m.get("choices") or []))
            r.close()                                                                        # (does nothing to a stream that was read to its end)

    @staticmethod
    async def _events(r):
        """The JSON objects of the event stream."""
        buf = b""
        async for b in r.content.iter_any():
            buf += b
            while (k := buf.find(b"\n\n")) >= 0:
                e, buf = buf[:k], buf[k + 2:]
                if not e.startswith(b"data: ") or e == b"data: [DONE]": continue
                m = json.loads(e[6:])
                if m.get("error"): raise NinferError(f"ninfer: {m['error'].get('message') or m['error']}")
                yield m


@contextlib.asynccontextmanager
async def client():
    """The engine for server.py. What NinferError says is all there is to say: no server there, another model, a refused request."""
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)      # (how local.sh stops it: no screenshot may stay in shared memory)
    try:
        async with Engine(os.environ.get("NINFER_URL", "http://127.0.0.1:8000"), os.environ.get("NINFER_MODEL", "qwen4-35b-a3b"), os.environ.get("NINFER_API_KEY", "")) as engine: await engine.check(); yield engine
    except NinferError as e: sys.exit(str(e))


# ---- screenshots
class Store:
    """The newest frame as pixels: session.py takes no delta that builds on another."""
    last = None, 0, 0, b""
    _frame_buffer = staticmethod(bytearray)
    def _store_raw_frame(self, *frame): self.last = frame

    def _apply_frame_delta(self, base, w, h, payload):
        if self.last[:3] != (base, w, h): raise ValueError(f"no {w}x{h} frame {base} to build on")
        return apply_delta(payload, self.last[3], w, h)


class Frames:
    """Received frames stay as they came: raw pixels, at the size that the model sees."""
    glimmer = inkling = deepseek = False; raw = True

    def __init__(self, engine): self.engine, self.mi = engine, Store()

    def template(self, w, h):
        """(as session.Frames, but ninfer writes the picture's tokens itself: only their number is needed here, one for 32x32 pixels)"""
        return None, (), SimpleNamespace(length=(w // 32) * (h // 32))

    def item(self, w, h, raw): return ()


# ---- the conversation
class Piece(str):
    """A piece of the prompt: text, which ninfer turns into tokens, or an answer with the tokens it was written in."""
    tokens = ()


class Context(session.Context):
    """The conversation as session.Context writes it, but as a list of pieces of text instead of one of tokens: the places in it count pieces."""

    # A mark on the newest screenshot takes 9 ms, and a turn whose answer was finished does not need it: the next one goes on from there. But ninfer drops
    # the state of a request that is cancelled, and what comes next then starts from the last mark. So it is marked when that is likely: after new words, as more
    # may follow, and always if this is set.
    keep = False

    def __init__(self, frames): self.fr, self.tok, self.turns, self.cut, self.full_from = frames, None, [], 0, 0; self.marks, self.wrote = set(), []

    @staticmethod
    def enc(s): return [Piece(s)] if s else []

    def start(self, system, words=False, format="qwen4", role="tool", effort="off"):
        if format != "qwen4": raise ValueError(f"ninfer.py writes Qwen4's format, not {format}")
        super().start(system, True, format, role, effort)                                    # (the reply is not begun for the model: the grammar starts at its «)

    @staticmethod
    def size(pieces): return sum(len(x.tokens) or len(x) // 3 + 1 for x in pieces)

    def prompt(self, upto, cut, frame=None, say="", stamp="", tail=True, small_all=False):
        ids, at, seen = super().prompt(upto, cut, frame, say, stamp, tail, small_all); small = {id(x.small) for x in self.turns}; full = next((k for k, f in at if id(f) not in small), None)
        self.marks = {len(self.head)}
        if full is not None and (cut or at[0][0] != full): self.marks.add(full)                # (when the next screenshots become small, all before the first full one stays)
        if frame is not None and (self.keep or say): self.marks.add(seen)
        return ids, at, seen

    def parts(self, ids, at):
        """The prompt as ninfer takes it."""
        shown, out = dict(at), []
        for i in range(len(ids) + 1):
            if i in self.marks: out.append(MARK)
            if f := shown.get(i): out.append({"type": "image", "id": f.ident, "width": f.w, "height": f.h})
            if i < len(ids): out.append(ids[i].tokens or ids[i])
        return out

    def reply(self, text, toks, act, thought):
        if self.wrote: p = Piece(text + self.end); p.tokens = tuple(self.wrote); toks = [p]
        else: toks = self.enc(thought + self.mark + text.partition(self.mark)[2] if self.effort != "off" else text) + [self.end]
        return super().reply(text, toks, act, thought)


# ---- the session
class Session(session.Session):
    Context = Context

    def __init__(self, engine, link, frames, o):
        self.primed_view, self.primed_at = None, 0.0; super().__init__(engine, link, frames, {**DEFAULTS, **o})

    def _settings(self):
        super()._settings()
        if limit := getattr(self.engine, "limit", 0): self.full = min(self.full, limit - int(self.o.get("max_tokens", 1500)) - 2500)       # (the answer; the newest screenshot and words, which come on top)
        self.rules = grammar(self.one) if self.o.get("constrain", True) and not self.words else None; self.ctx.keep = self.rules is None      # (without the grammar an answer does not end with its program: it is cut off there)

    def _frame(self, f, raw):
        if (last := self.latest) is not None and last.view == f.view: f.ident, f.sent = last.ident, last.sent       # (nothing has changed: ninfer may have read this picture already, under that name)
        super()._frame(f, raw)

    def _request(self, ids, at, max_tokens):
        self.nreq += 1; c = self.ctx; c.wrote = []; sample = self.sample
        if max_tokens == 1: c.marks.add(len(ids))                                            # (read ahead: something is to follow)
        elif c.effort != "off" and (most := self.o.get("max_thinking")): sample = {**sample, "thinking_budget": int(most)}      # (there ninfer ends the thought itself, and the answer follows)
        return self.engine.generate(c.parts(ids, at), [f for _, f in at], max_tokens, sample, c.effort != "off", self.rules if max_tokens > 1 else None, c.wrote)

    def _cut(self):
        c, cut = self.ctx, self.ctx.cut
        while c.shown(cut) > self.keep[0]: cut += 1
        return cut

    async def prime(self, f):
        if f.view == self.primed_view or session.now() - self.primed_at < PRIME_MS: self.primed = f.n; return
        self.primed_view, self.primed_at = f.view, session.now(); c = self.ctx
        if c.shown(c.cut) > self.keep[1] // 2: c.cut, c.full_from = self._cut(), len(c.turns)    # (now nobody waits for it)
        try: await super().prime(f)
        except (NinferError, aiohttp.ClientError, TimeoutError) as e: print(f"picture {f.n} was not read ahead: {e}", flush=True)      # (the turn that needs it will say so if ninfer is really gone)

    async def turn(self, f):
        if f is not None and "keep" not in self.o:                                               # as many as ninfer takes, next to the full ones; they are counted only when a batch of these becomes small
            small, full = (self.frames.template(*x)[2].length for x in (self.small or (f.w, f.h), (f.w, f.h))); self.keep = KEEP, (IMAGE_TOKENS - (self.full_keep + 1) * full) // small - self.full_keep
        await super().turn(f); c = self.ctx
        for i, x in enumerate(c.turns[:max(c.cut, c.full_from)]):                               # Pixels are kept for as long as a prompt shows them: ninfer may ask for them again.
            if x.frame is not None and (x.small or i < c.cut): x.frame.raw = None
            if x.small is not None and i < c.cut: x.small.raw = None

    def _asked(self, ids): return "".join(ids).replace("<|vision_start|><|vision_end|>", "<|vision_start|><|image_pad|><|vision_end|>")
