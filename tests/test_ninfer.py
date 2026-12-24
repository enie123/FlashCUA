"""CPU checks of the local engine: frames, history, the action grammar and the HTTP client against a stand-in for ninfer. No model, no GPU."""
import asyncio
import base64
import io
import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
import numpy as np
from aiohttp import web
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "live"), str(ROOT / "ril"), str(ROOT / "tests")]
import ninfer
import ril
import session
import wire
from frame_codec import apply_delta, delta_frame
from test_live import Frames as TokenFrames, Link

W, H = 1280, 736


def make_session(engine=None, **options):
    with patch.object(session.Session, "_receive", lambda _: None):
        return ninfer.Session(engine, Link(), ninfer.Frames(engine), {"dump": False, **options})


def scripted(s, answer="«click!511,413»", thought="look"):
    """Replaces the requests: every prompt is kept."""
    s.requests = []

    async def generate(ids, at, max_tokens):
        s.requests.append((list(ids), list(at), max_tokens))
        yield SimpleNamespace(outputs=[SimpleNamespace(text=f"{thought}</think>{answer}", token_ids=[])], finished=True, num_cached_tokens=0)
    s._request = generate


def frame(s, n, w=W, h=H, color=None):
    raw = bytearray(bytes(color or (n % 256, 90, 160)) * (w * h))
    return session.Frame(n, 1000.0 + 100 * n, w, h, n, f"f{n}", s.frames.item(w, h, raw), 100.0 * n, n, (500, 500), raw=raw)


def written(parts):
    """The text of a prompt as ninfer is asked for it."""
    out = "".join(p if isinstance(p, str) else "<|image_pad|>" if isinstance(p, dict) and p["type"] == "image" else "" for p in parts)
    assert not [p for p in parts if not isinstance(p, (str, dict))], "an answer's tokens are not text"; return out


SPECIAL = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]


def encode(text):
    """Special tokens are one token each, everything else goes by the byte."""
    return [t for x in re.split("(" + "|".join(map(re.escape, SPECIAL)) + ")", text) for t in ([2000 + SPECIAL.index(x)] if x in SPECIAL else x.encode())]


def decode(ids):
    out = b"".join(SPECIAL[x - 2000].encode() if x >= 2000 else b"\xff" if x == 1000 else bytes([x]) for x in ids)       # (1000: what the stand-in puts for each token of a picture)
    return re.sub(rb"\xff+", b"<|image_pad|>", out).decode()


def pattern(gbnf):
    """The grammar as a regular expression: none of its rules refers to itself."""
    rules = dict(re.split(r" ::= ", x, maxsplit=1) for x in gbnf.splitlines())
    token = re.compile(r'\s+|"((?:[^"\\]|\\.)*)"|([a-z]+)|(\[(?:[^\]\\]|\\.)*\]|\{[\d,]+\}|[()|?*+])')

    def expand(name):
        out, k = "", 0
        while k < len(rules[name]):
            m = token.match(rules[name], k)
            assert m, rules[name][k:]
            k = m.end()
            if m[1] is not None: out += re.escape(re.sub(r"\\(.)", r"\1", m[1]))
            elif m[2]: out += expand(m[2])
            elif m[3]: out += m[3]
        return f"(?:{out})"
    return re.compile(expand("root"))


class FrameTest(unittest.IsolatedAsyncioTestCase):
    def test_delta_round_trip(self):
        r = np.random.default_rng(1); a = r.integers(0, 256, (96, 128, 3), np.uint8)
        for changed in ([], [(0, 0)], [(33, 70), (95, 127)], [(y, x) for y in range(0, 96, 32) for x in range(0, 128, 32)]):
            b = a.copy()
            for y, x in changed: b[y, x] ^= 255
            _, payload, share = delta_frame(b, a, "b", "a")
            self.assertEqual(apply_delta(payload, a.tobytes(), 128, 96), b.tobytes())
            self.assertEqual(share, len(changed) / 12)
        flat = np.full_like(a, 7); _, payload, _ = delta_frame(flat, a, "b", "a")
        self.assertEqual(payload[6] & 1, 1, "this one is meant to be deflated")
        self.assertEqual(apply_delta(payload, a.tobytes(), 128, 96), flat.tobytes())
        for bad in (b"", b"RTD1", payload[:13], payload[:-9], b"XXXX" + payload[4:]):
            with self.assertRaises(ValueError): apply_delta(bad, a.tobytes(), 128, 96)
        with self.assertRaises(ValueError): apply_delta(payload, a.tobytes()[:-3], 128, 96)

    async def test_session_rebuilds_frames(self):
        s = make_session(); s.busy = True; r = np.random.default_rng(2); a = r.integers(0, 256, (H, W, 3), np.uint8); b = a.copy(); b[100:140, 200:300] = 9
        async def send(n, base, payload):
            s._pixels(1.0, wire.frame(n, 0, base, W, H, 0, payload)); await asyncio.sleep(0); return s.latest
        f1 = await send(1, wire.NONE, wire.whole(a.tobytes()))
        f2 = await send(2, 1, delta_frame(b, a, "", "")[1])
        self.assertEqual((bytes(f1.raw), bytes(f2.raw)), (a.tobytes(), b.tobytes())); self.assertNotEqual(f1.ident, f2.ident); self.assertGreater(f2.view, f1.view)
        f2.sent = True; f3 = await send(3, 2, b"")
        self.assertIs(f3.raw, f2.raw, "an unchanged screen is not copied"); self.assertEqual((f3.n, f3.view, f3.ident, f3.sent), (3, f2.view, f2.ident, True))
        await send(4, 99, delta_frame(a, b, "", "")[1])
        self.assertTrue(s.lost); self.assertEqual(json.loads(s.link.messages[-1][1])["resync"], 4)
        f5 = await send(5, wire.NONE, wire.whole(a.tobytes())); self.assertFalse(f5.sent)
        self.assertFalse(s.lost); self.assertEqual(f5.n, 5); self.assertEqual(bytes(f5.raw), a.tobytes())

    async def test_pixels_are_kept_while_they_are_shown(self):
        """ninfer may ask for the pixels of any screenshot in the prompt, and nothing else is worth its memory."""
        for options in ({}, {"small": []}):
            s = make_session(full_keep=3, keep=[4, 8], **options); scripted(s); s._say(0, 0, "go"); names = set()
            for n in range(40):
                await s.turn(frame(s, n)); _, at, _ = s.requests[-1]; self.assertTrue(all(len(f.raw) == f.w * f.h * 3 for _, f in at))
                names |= {f.ident for _, f in at}; kept = [f for x in s.ctx.turns for f in (x.frame, x.small) if f and f.raw is not None]
                self.assertLessEqual(len(kept), len(at) + 1 + 3 * bool(s.small)); self.assertEqual(len({f.ident for _, f in at}), len(at))
            self.assertEqual(len(names), 40 + (len([n for n in names if n.endswith("-s")]))); self.assertEqual(any(n.endswith("-s") for n in names), bool(s.small))


class HistoryTest(unittest.IsolatedAsyncioTestCase):
    async def test_same_layout_as_the_tokens(self):
        """The pieces, put together, are the text that session.Context writes for Qwen4; pictures and marks are where they belong."""
        plain = session.Context(TokenFrames()); plain.enc = encode; ours = ninfer.Context(ninfer.Frames(None))
        for role in ("tool", "user"):
            for c in (plain, ours): c.turns = []; c.start("Be quick.", False, "qwen4", role, "low")
            s = make_session()
            for i, (seen, say, stamp) in enumerate([(1, "Open «it»\nnow", "The pointer is at 3,4."), (1, "", "Taken 0.10 s after your last action."), (1, "And then?", "Taken 0.20 s after your last action."),
                                                   (0, "Stop there.", ""), (1, "", ""), (1, "Last \"one\".", "Taken 9.00 s after your last action.")]):
                act = f"«click!{i},7»"; words = f"I see {i}.</think>{act}"; f = frame(s, i) if seen else None; g = f and session.Frame(i, 0, 448, 256, i, f"{i}-s", (), 0)
                for c in (plain, ours): c.turns.append(session.Turn(f, say, c.reply(words, encode(words) + [c.end], act, f"I see {i}."), stamp, g))
            for upto, cut, small_all, tail in [(0, 0, False, True), (1, 0, False, True), (6, 0, False, True), (6, 0, True, True), (6, 3, False, True), (6, 6, True, True), (6, 2, True, False)]:
                f = frame(s, 50); args = dict(frame=f, say="Go on.", stamp="Taken 1.00 s after your last action.", tail=tail, small_all=small_all)
                ids, at, _ = plain.prompt(upto, cut, **args); pieces, at2, seen = ours.prompt(upto, cut, **args); parts = ours.parts(pieces, at2)
                self.assertEqual(written(parts), decode(ids), (role, upto, cut)); self.assertEqual([x.ident for _, x in at], [x.ident for _, x in at2])
                self.assertEqual([(x["id"], x["width"], x["height"]) for x in parts if isinstance(x, dict) and x["type"] == "image"], [(x.ident, x.w, x.h) for _, x in at])
                self.assertEqual(parts[1], ninfer.MARK); self.assertLessEqual(parts.count(ninfer.MARK), 3)
                if tail: k = len(parts) - 1 - parts[::-1].index(ninfer.MARK); self.assertEqual((parts[k - 2]["id"], parts[k - 1]), ("f50", "<|vision_end|>"))
                self.assertEqual(ninfer.Session._asked(None, pieces), decode(ids))

    async def test_long_session(self):
        """The image tokens stay below ninfer's limit, a prompt goes on from the one before it, and when it cannot, from its last mark."""
        for w, h, turns, collapsed in ((1280, 736, 230, 216), (1920, 1088, 130, 120)):
            s = make_session(); scripted(s); s._say(0, 0, "Play the game."); before, rewritten, cuts = None, 0, []
            for n in range(turns):
                await s.turn(frame(s, n, w, h)); ids, at, _ = s.requests[-1]; parts = s.ctx.parts(ids, at)
                self.assertLessEqual(sum((f.w // 32) * (f.h // 32) for _, f in at), 32768)
                self.assertEqual((at[-1][1].w, at[-1][1].h), (w, h)); self.assertLessEqual(parts.count(ninfer.MARK), 3)
                clean = [p for p in parts if p != ninfer.MARK]
                if before and clean[:len(before)] != before:
                    rewritten += 1; same = next(i for i, (a, b) in enumerate(zip(clean, before)) if a != b); marks = [i - k for k, i in enumerate(i for i, p in enumerate(old) if p == ninfer.MARK)]
                    self.assertGreater(max(m for m in marks if m <= same), 0, "nothing to build on")
                    if s.ctx.cut == cut and rewritten > 1: self.assertIn(same, marks, "all that stays was marked")
                if before and s.ctx.cut != cut: cuts.append(n)
                before, old, cut = clean, parts, s.ctx.cut
            self.assertEqual(rewritten, turns // 8); self.assertEqual(len(s.requests), turns, "no requests besides the turns"); self.assertEqual(cuts, [collapsed], "the start of the history changes as seldom as possible")
            self.assertIn("Play the game.", written(parts))

    async def test_a_rest_is_used_to_collapse(self):
        """What a long prompt costs when its start changes is paid while nobody waits. A short history stays as it is."""
        for turns, shown in ((100, 100), (110, 24)):
            s = make_session(); scripted(s); s._say(0, 0, "Play the game.")
            for n in range(turns): await s.turn(frame(s, n))
            f = frame(s, turns); await s.prime(f); self.assertEqual(s.ctx.shown(s.ctx.cut), shown); read = s.requests[-1][0]
            s._say(0, 0, "Again."); await s.turn(f); self.assertEqual(s.requests[-1][0][:len(read)], read, "the turn goes on from what was read")

    async def test_reply(self):
        s = make_session(); s._say(0, 0, "go"); said = lambda: "".join(s.ctx.turns[-1].reply)
        scripted(s, "«click!5,6", "  so \"it\" is\n"); await s.turn(frame(s, 1)); self.assertEqual(said(), "  so \"it\" is\n</think>«click!5,6»<|im_end|>")
        scripted(s, "I am not sure."); await s.turn(frame(s, 2)); self.assertEqual(said(), "look</think>I am not sure.<|im_end|>"); self.assertIn(session.NOTHING, s.errors[2])

    async def test_answers_stay_the_tokens_they_were(self):
        c = make_session().ctx; reply = lambda text, act, wrote: (setattr(c, "wrote", wrote), c.reply(text, [c.end], act, "so"))[1]
        p, = reply("so</think>«click!1,2»", "«click!1,2»", [5, 6, 7]); self.assertEqual((p, p.tokens), ("so</think>«click!1,2»<|im_end|>", (5, 6, 7)))
        p, = reply("so</think>Well.", "Well.", [5, 7]); self.assertEqual(p.tokens, (5, 7))
        for text, act, wrote in (("so</think>«click!1,2", "«click!1,2»", [5]), ("so</think>«click!1,2»", "«click!1,2»", [])):       # (repaired; cut off)
            r = reply(text, act, wrote); self.assertEqual(("".join(r), [x.tokens for x in r]), ("so</think>«click!1,2»<|im_end|>", [(), ()]))

    async def test_priming_is_sparing(self):
        s = make_session(); scripted(s); clock = [1000.0]
        with patch.object(session, "now", lambda: clock[0]):
            for n, view, t, asked in [(1, 1, 0, 1), (2, 1, 900, 1), (3, 2, 1000, 2), (4, 3, 1100, 2), (5, 3, 1600, 3)]:
                f = frame(s, n); f.view = view; clock[0] = 1000.0 + t; await s.prime(f)
                self.assertEqual((s.primed, len(s.requests)), (n, asked))
        ids, at, budget = s.requests[0]; self.assertEqual((budget, ids[-1], at[0][1].ident), (1, "<|vision_end|>", "f1"))
        s._say(0, 0, "go"); await s.turn(frame(s, 5)); self.assertEqual(s.requests[-1][0][:len(ids)], ids)

    async def test_marks(self):
        """The newest screenshot is marked only where the request may be cancelled, or was made to be built on."""
        for options, ordinary in (({}, False), ({"constrain": False}, True), ({"words": True}, True)):
            seen = []
            async def generate(parts, pictures, max_tokens, *a):
                seen.append(ninfer.MARK in parts[max(k for k, p in enumerate(parts) if isinstance(p, dict) and p["type"] == "image"):])
                yield SimpleNamespace(outputs=[SimpleNamespace(text="so</think>«click!1,2»", token_ids=[])], finished=True, num_cached_tokens=0)
            s = make_session(SimpleNamespace(generate=generate), **options)
            await s.prime(frame(s, 1)); self.assertTrue(seen[-1], "read ahead of its words")
            s._say(0, 0, "go"); await s.turn(frame(s, 2)); self.assertTrue(seen[-1], "more words may follow")
            await s.turn(frame(s, 3)); self.assertEqual(seen[-1], ordinary, options)

    async def test_dump(self):
        s = make_session(); f = frame(s, 1); d = s._dump(s.ctx.prompt(0, 0, f, "Go.")[0], f)
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>\nGo.", d["asked"]); self.assertEqual(Image.open(io.BytesIO(base64.b64decode(d["jpg"]))).size, (W, H))


class GrammarTest(unittest.TestCase):
    GOOD = ["click!128,128,(shift,)", "click!", "right!", "click!0,0", "double!1,2", "triple!640,12", "middle!1279,735", "move!5,5", "drag!1,2,3,4", "drag!1,2,3,4,(shift,alt)", "keydown!shift,right", "keyup!", "keyup!shift",
            "mousedown!4,5", "mousedown!", "mouseup!", "mouseup!7,8", "scroll!-3,500,500,(ctrl,)", "scroll!10", "scroll!0,4,5", "key!ctrl,a", 'key!ctrl,"+"', 'key!"1"', "key!F5", 'type!"text"', 'type!"x"', r'type!"\n"', r'type!"a \"b\" \\ \n \u00abc\u00bb é 你好 > , !"',
            'answer!"42"', "noop!", 'done!"I did it."', "done!", 'fail!"no"', "point!1,2", "mark!1,2,3,4", "arrow!1,2,3,4", 'note!5,6,"here"', "clear!"]
    BAD = ["click!1", "click!1,2,3", "click", "Click!1,2", "click!-1,2", "click!12345,2", "jump!1,2", 'type!text', 'type!""', 'type!"a', 'type!"a"b"', 'type!"«"', 'type!"\n"', r'type!"\q"', r'type!"\u12"', "key!", "key!1", "scroll!1,2", "noop!:", "drag!1,2", "note!1,2", 'click!1,2:noop!']

    def test_events(self):
        one, many = pattern(ninfer.grammar()), pattern(ninfer.grammar(False))
        for e in self.GOOD:
            with self.subTest(e=e):
                self.assertTrue(one.fullmatch(f"«{e}»")); self.assertFalse(one.fullmatch(f"«{e}")); self.assertFalse(one.fullmatch(e))
                self.assertFalse(one.fullmatch(f"«{e}>noop!»")); self.assertTrue(many.fullmatch(f"«{e}>noop!»"))
                steps = ril.Reader().feed(f"«{e}»"); self.assertTrue(steps); self.assertEqual([ril.problem(x) for x in steps], [None] * len(steps), steps)
                self.assertEqual(session.program(f"«{e}»", True, True)[0], f"«{e}»")
        for e in self.BAD:
            with self.subTest(e=e): self.assertFalse(one.fullmatch(f"«{e}»"))

    def test_every_event_of_the_prompt(self):
        named = set(re.findall(r"\b([a-z]+)!", (ROOT / "live/prompt.txt").read_text()))
        self.assertEqual(named, set(re.findall(r'"([a-z]+)!', ninfer.grammar())))


class ClientTest(unittest.IsolatedAsyncioTestCase):
    """The client over real sockets."""

    async def asyncSetUp(self):
        self.asked, self.left, self.ports, self.script, self.held, self.limit = [], [], [], None, {}, 262144
        app = web.Application(client_max_size=1 << 28); app.router.add_get("/v1/models", self.models); app.router.add_post(ninfer.ROUTE, self.chat)
        self.runner = web.AppRunner(app, handler_cancellation=True); await self.runner.setup(); site = web.TCPSite(self.runner, "127.0.0.1", 0); await site.start()
        self.url = "http://127.0.0.1:%d" % site._server.sockets[0].getsockname()[1]; self.engine = await ninfer.Engine(self.url + "/", "qwen", "secret").__aenter__()

    async def asyncTearDown(self): await self.engine.__aexit__(); await self.runner.cleanup()

    async def models(self, r): return web.json_response({"data": [{"id": "qwen", "max_model_len": self.limit}]})

    async def chat(self, r):
        self.assertEqual(r.headers["Authorization"], "Bearer secret"); a = await r.json()
        if not a: return web.json_response({"error": {"message": "missing required field: model"}}, status=400)
        n = len(self.asked); self.asked.append(a); self.ports.append(r.transport.get_extra_info("peername")[1]); missing = []
        for x in a["prompt"]:                                                                # (as ninfer: pixels are read when they are sent, and otherwise known by name)
            if not isinstance(x, dict) or x["type"] != "image": continue
            if p := x.get("pixels"): size = x["width"] * x["height"] * 3; self.held[x["id"]] = (Path("/dev/shm") / p["shared_memory"]).read_bytes()[p["offset"]:p["offset"] + size]; self.assertEqual(len(self.held[x["id"]]), size)
            elif x["id"] not in self.held: missing.append(x["id"])
        if missing: return web.json_response({"error": {"message": "pixels are needed for these images: " + ", ".join(missing), "code": "missing_image"}}, status=409)
        steps = self.script(n)
        if steps is None: r.transport.abort(); return web.Response()
        if isinstance(steps, web.Response): return steps
        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"}); await out.prepare(r)
        try:
            for x in steps:
                if isinstance(x, (int, float)): await asyncio.sleep(x)
                else: await out.write(x)
        except (asyncio.CancelledError, ConnectionError): self.left.append(n); raise
        return out

    @staticmethod
    def event(made=0, finish=None, tokens=None, **delta): return b"data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish, **({"token_ids": tokens} if tokens else {})}], "timings": {"cache_n": 900, "prompt_n": 40, "predicted_n": made}}).encode() + b"\n\n"

    def answer(self, thought, act):
        e = self.event; return [e(role="assistant"), e(2, reasoning_content=thought[:3]), e(4, reasoning_content=thought[3:]), e(6, content=act[:4]), e(9, content=act[4:]), e(9, "stop", [7, 8, 9]), b"data: [DONE]\n\n"]

    async def test_turn(self):
        raw = b"".join(self.answer("I see é.", "«click!511,413»")); self.script = lambda n: [x for i in range(0, len(raw), 7) for x in (raw[i:i + 7], 0)]      # (events and characters cut anywhere)
        s = make_session(self.engine); s._say(0, 0, "Click it."); await s.turn(frame(s, 1)); rec, a = s.log[-1], self.asked[0]
        self.assertEqual((rec["text"], rec["thought"], rec["cached"], rec["prompt"], rec["tokens"]), ("«click!511,413»", "I see é.", 900, 940, 9))
        self.assertEqual([t for k, m in s.link.messages if k == wire.TOKENS for *_, t in wire.parse_tokens(m)][-1], "«click!511,413»")
        self.assertEqual({k: a[k] for k in ("model", "stream", "max_tokens", "starts_in_reasoning", "temperature", "top_p", "top_k", "presence_penalty")},
                         dict(model="qwen", stream=True, max_tokens=1500, starts_in_reasoning=True, temperature=1.0, top_p=.95, top_k=20, presence_penalty=0.0))
        self.assertEqual(a["structured_outputs"], {"grammar": ninfer.grammar()}); self.assertNotIn("stop", a); self.assertNotIn("logit_bias", a); self.assertTrue(written(a["prompt"]).endswith("Click it.<|im_end|>\n<|im_start|>assistant\n<think>"))
        await asyncio.sleep(.02); self.assertEqual(self.left, [], "an answer that is complete is not cancelled")

    async def test_thinking_limit(self):
        """`max_thinking` goes to ninfer with every answer that thinks, and only when it is set."""
        self.script = lambda n: self.answer("hm", "«click!1,1»")
        for options, limit in (({}, None), ({"max_thinking": 400}, 400), ({"max_thinking": 400, "effort": "off"}, None)):
            s = make_session(self.engine, **options); s._say(0, 0, "x"); await s.prime(frame(s, 1)); await s.turn(frame(s, 2)); read, asked = self.asked[-2:]
            self.assertEqual((read["max_tokens"], read.get("thinking_budget"), asked.get("thinking_budget")), (1, None, limit), options)

    async def test_pixels_are_sent_once(self):
        """Over a session with its small copies: what ninfer holds is what was on the screen. When it has lost some, it gets them again."""
        s = make_session(self.engine, full_keep=3); s._say(0, 0, "Click."); self.script = lambda n: self.answer("hm", "«click!1,1»"); sent = lambda a: [x["id"] for x in a["prompt"] if isinstance(x, dict) and "pixels" in x]
        for n in range(8): f = frame(s, n); raw = bytes(f.raw); await s.turn(f); self.assertEqual(self.held[f"f{n}"], raw)
        self.assertEqual([sent(a) for a in self.asked], [["f0"], ["f1"], ["f2"], ["f0-s", "f1-s", "f2-s", "f3"], ["f4"], ["f5"], ["f3-s", "f4-s", "f5-s", "f6"], ["f7"]])
        self.assertEqual(self.held["f4-s"], bytes([4, 90, 160]) * (448 * 256)); self.assertEqual([p for p in self.asked[-1]["prompt"] if isinstance(p, list)], [[7, 8, 9]] * 7)
        self.held.clear(); await s.turn(frame(s, 8)); self.assertEqual((sent(self.asked[-2]), sent(self.asked[-1])), (["f8"], ["f0-s", "f1-s", "f2-s", "f3-s", "f4-s", "f5-s", "f6", "f7", "f8"]))
        self.assertEqual(len(set(self.held.values())), 9); mine = [p for p in ninfer.Pixels.ROOT.glob(f"ninfer-flashcua-{ninfer.os.getpid()}-*")]; self.assertTrue(0 < len(mine) <= 3, mine)
        s.engine.pixels.close(); self.assertFalse([p for p in mine if p.exists()])

    async def test_pixels_of_a_cancelled_request(self):
        """ninfer may still be reading them: that memory is not written again."""
        s = make_session(self.engine); self.script = lambda n: self.answer("hm", "«click!1,1»"); f = frame(s, 1); pool = self.engine.pixels; names = []; write = pool.write
        pool.write = lambda raws: (names.append(write(raws)), names[-1])[1]; slow = self.engine._post
        async def post(body): await asyncio.sleep(1 if len(names) == 1 else 0); return await slow(body)
        self.engine._post = post; asyncio.get_running_loop().call_later(.05, lambda: t.cancel()); t = asyncio.create_task(s.turn(f))
        with self.assertRaises(asyncio.CancelledError): await t
        self.assertFalse(f.sent); self.assertEqual(pool.free, []); s._say(0, 0, "x"); await s.turn(f); self.assertNotEqual(names[0].name, names[1].name); self.assertEqual(self.held["f1"], bytes(f.raw)); self.assertEqual(pool.free, [names[1]])

    def test_leftovers_of_killed_processes(self):
        dead, alive = (ninfer.Pixels.ROOT / f"ninfer-flashcua-{pid}-test-{ninfer.os.getpid()}" for pid in (99999999, ninfer.os.getpid()))
        try:
            for p in (dead, alive): p.write_bytes(b"x")
            ninfer.Pixels(); self.assertEqual((dead.exists(), alive.exists()), (False, True))
        finally:
            for p in (dead, alive): p.unlink(missing_ok=True)

    async def test_options(self):
        self.script = lambda n: self.answer("", "«noop!»")[3:]; s = make_session(self.engine, effort="off", constrain=False, sampling={"temperature": .5}); s._say(0, 0, "x"); await s.turn(frame(s, 1)); a = self.asked[0]
        self.assertEqual((a["starts_in_reasoning"], a["temperature"], "structured_outputs" in a, s.log[-1]["text"], s.log[-1]["thought"]), (False, .5, False, "«noop!»", ""))
        self.assertIsNone(make_session(self.engine, words=True).rules); self.assertIn(">", make_session(self.engine, one=False).rules)
        with self.assertRaises(ValueError): make_session(self.engine, format="deepseek")

    async def test_connection_is_kept(self):
        s = make_session(self.engine); s._say(0, 0, "Click."); self.script = lambda n: self.answer("hm", "«click!1,1»")
        for n in range(3): await s.turn(frame(s, n))
        self.assertEqual((len(self.ports), len(set(self.ports)), self.left), (3, 1, []))
        self.script = lambda n: [*self.answer("hm", "«click!1,1»")[:-2], 5]; await asyncio.wait_for(s.turn(frame(s, 3)), 1)              # (the end of the stream does not come: not waited for)
        self.script = lambda n: self.answer("hm", "«click!1,1»"); await s.turn(frame(s, 4)); await asyncio.sleep(.02)
        self.assertEqual(self.ports[3], self.ports[0]); self.assertNotEqual(self.ports[4], self.ports[0]); self.assertEqual(self.left, [3])

    async def test_kept_connection_that_was_closed(self):
        """ninfer closes a connection that was idle: a request that meets this is sent once more, on a new one."""
        s = make_session(self.engine); s._say(0, 0, "Click."); self.script = lambda n: None if n == 1 else self.answer("hm", "«click!1,1»")
        for n in range(2): await s.turn(frame(s, n))
        self.assertEqual(self.asked[1], self.asked[2]); self.assertEqual((len(self.asked), self.ports[0] == self.ports[1], self.ports[1] == self.ports[2], s.log[-1]["text"]), (3, True, False, "«click!1,1»"))
        self.script = lambda n: None
        with self.assertRaises(aiohttp.ClientError): await s.turn(frame(s, 2))
        self.assertEqual(len(self.asked), 5)

    async def test_new_words_cancel_the_request(self):
        s = make_session(self.engine); s._say(0, 0, "Click red."); self.script = lambda n: [.2, *[x for y in self.answer("hm", "«click!1,1»") for x in (y, .05)]] if n == 0 else self.answer("ok", "«click!2,2»")
        asyncio.get_running_loop().call_later(.05, lambda: s._say(0, 0, "No, blue.")); await s.turn(frame(s, 1)); await asyncio.sleep(.05)
        self.assertEqual((len(self.asked), self.left), (2, [0])); self.assertEqual((s.log[-1]["text"], s.log[-1]["redo"]), ("«click!2,2»", 1)); self.assertIn("Click red. No, blue.", written(self.asked[1]["prompt"]))

    async def test_a_busy_server_is_asked_again(self):
        full = lambda code: web.json_response({"error": {"message": "the queue is full", "code": "server_overloaded"}}, status=code)
        with patch.object(ninfer, "BUSY", (.01, .01)):
            s = make_session(self.engine); s._say(0, 0, "Click."); self.script = lambda n: full(429 if n else 503) if n < 2 else self.answer("hm", "«click!1,1»")
            await s.turn(frame(s, 1)); self.assertEqual((len(self.asked), s.log[-1]["text"]), (3, "«click!1,1»")); self.assertEqual(self.held["f1"], bytes([1, 90, 160]) * (W * H))
            self.script = lambda n: full(429); await s.prime(frame(s, 2)); self.assertEqual(len(self.asked), 4, "reading ahead is not worth it")
            with self.assertRaisesRegex(ninfer.NinferError, "429: the queue is full"): await s.turn(frame(s, 3))
            self.assertEqual(len(self.asked), 7)

    async def test_context_of_the_server(self):
        await self.engine.check(); self.assertEqual(make_session(self.engine).full, session.FULL)
        self.limit = 32768; await self.engine.check(); s = make_session(self.engine); self.script = lambda n: self.answer("hm " * 100, "«click!1,1»"); size = []
        for n in range(80): s._say(0, 0, "Click.") if n % 9 == 0 else None; await s.turn(frame(s, n, 1920, 1088)); size.append(s.log[-1]["est"])
        self.assertLess(max(size) + 1500, 32768); self.assertGreater(max(size), 16384)
        self.limit = 8192
        with self.assertRaisesRegex(ninfer.NinferError, "takes 8192 tokens.*--max-context"): await self.engine.check()

    async def test_stop_cancels_the_request(self):
        s = make_session(self.engine); s._say(0, 0, "Write."); e = self.event; self.script = lambda n: [e(1, reasoning_content="so"), *[x for i in range(200) for x in (e(i, reasoning_content="and "), .01)]]
        asyncio.get_running_loop().call_later(.1, lambda: s._ctrl(0, wire.ctrl(stop=True))); await asyncio.wait_for(s.turn(frame(s, 1)), 2); await asyncio.sleep(.05); self.assertEqual(self.left, [0]); self.assertTrue(s.resting)

    async def test_errors(self):
        for script, said in [(lambda n: web.json_response({"error": {"message": "too many pictures"}}, status=400), "400: too many pictures"), (lambda n: web.Response(text="<html>", status=502), "502: <html>"),
                             (lambda n: [self.event(1, reasoning_content="a"), b'data: {"error":{"message":"out of memory"}}\n\n'], "out of memory"), (lambda n: [self.event(1, reasoning_content="a")], "broke off")]:
            with self.subTest(said=said):
                self.script = script; s = make_session(self.engine); s._say(0, 0, "x")
                with self.assertRaisesRegex(ninfer.NinferError, said): await s.turn(frame(s, 1))
        await self.engine.check(); self.engine.model = "other"
        with self.assertRaisesRegex(ninfer.NinferError, "serves qwen, not other"): await self.engine.check()
        self.engine.model = "qwen"
        with patch.object(ninfer, "ROUTE", "/v1/other"), self.assertRaisesRegex(ninfer.NinferError, "flashcua-live"): await self.engine.check()
        async with ninfer.Engine("http://127.0.0.1:9", "qwen") as nobody:
            with self.assertRaisesRegex(ninfer.NinferError, "no ninfer server at"): await nobody.check()


if __name__ == "__main__":
    unittest.main()
