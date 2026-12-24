"""tools/osworld/play.py: what the model writes, as the actions of the benchmark. Needs neither the benchmark nor a desktop."""
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "tools/osworld"), str(ROOT / "live")]
try: import play
except ImportError as e: raise unittest.SkipTest(f"the Linux client's packages are missing: {e}")
from ril import Reader                                          # noqa: E402


class Computer:
    def __init__(self): self.sent = []
    def step(self, actions): self.sent.append(actions); return {"ok": True}


class Desk: W, H = 1920, 1080


class Actions(unittest.TestCase):
    def carry_out(self, *programs):
        c = Computer(); h = play.Remote(c, Desk); h.units = (999, 999); done = threading.Event()
        for p in programs:
            for s in Reader().feed(p): h.run(s, lambda t: None)
        h.run(("event", "noop", [], []), lambda t: done.set()); self.assertTrue(done.wait(5)); return c.sent, h

    def test_mouse(self):
        sent, h = self.carry_out("«click!999,999»", "«double!0,0»", "«right!»", "«drag!0,0,999,999»")
        self.assertEqual(sent, [[{"mouse": {"left_click": [1919, 1079]}}], [{"mouse": {"double_click": [0, 0]}}], [{"mouse": {"buttons": {"right_down": True, "right_up": True}}}], [{"mouse": {"left_click_drag": [[0, 0], [1919, 1079]]}}]])
        self.assertEqual(h.at, (1919, 1079))                                                # (the model is told where the pointer is)

    def test_scrolling_down_is_negative_for_the_model_and_positive_there(self):
        self.assertEqual(self.carry_out("«scroll!-3,0,0»", "«scroll!2»")[0], [[{"mouse": {"move": [0, 0], "scroll": 3}}], [{"mouse": {"scroll": -2}}]])

    def test_typed_text_is_one_request(self):
        c = Computer(); h = play.Remote(c, Desk); r = Reader(); done = threading.Event()
        for piece in ("«type!\"hel", "lo «w", "orld»\\n\"»"):
            for s in r.feed(piece): h.run(s, lambda t: None)
        h.run(("event", "noop", [], []), lambda t: done.set()); self.assertTrue(done.wait(5)); self.assertEqual(c.sent, [[{"keyboard": {"text": "hello «world»\n"}}]])

    def test_keys(self):
        self.assertEqual(self.carry_out("«key!ctrl,shift,t»", "«key!return»", "«key!super»", "«key!ctrl,\"+\"»")[0],
                         [[{"keyboard": {"keys": ["ctrl", "shift", "t"]}}], [{"keyboard": {"keys": ["enter"]}}], [{"keyboard": {"keys": ["super"]}}], [{"keyboard": {"keys": ["ctrl", "+"]}}]])

    def test_a_held_key_goes_down_before_the_click_and_up_after_it(self):
        self.assertEqual(self.carry_out("«click!0,0,(ctrl,)»")[0], [[{"keyboard": {"key_down": "ctrl"}}, {"mouse": {"left_click": [0, 0]}}, {"keyboard": {"key_up": "ctrl"}}]])

    def test_what_is_held_is_let_go_at_the_end(self):
        self.assertEqual(self.carry_out("«keydown!shift,a»", "«click!0,0,(shift,)»", "«done!\"x\"»")[0],
                         [[{"keyboard": {"key_down": "shift"}}, {"keyboard": {"key_down": "a"}}], [{"mouse": {"left_click": [0, 0]}}], [{"keyboard": {"key_up": "a"}}, {"keyboard": {"key_up": "shift"}}]])

    def test_a_held_mouse_button_is_let_go_at_the_end(self):
        up = [{"mouse": {"buttons": {"left_up": True}}}]
        self.assertEqual(self.carry_out("«mousedown!0,0»", "«move!999,999»", "«done!»")[0][-1], up)
        sent, h = self.carry_out("«mousedown!0,0»"); h._let_go(); self.assertEqual(sent[-1], up)
        self.assertEqual(len(self.carry_out("«mousedown!0,0»", "«mouseup!9,9»", "«done!»")[0]), 2)


class Screenshots(unittest.TestCase):
    def test_the_fast_png_has_the_same_pixels(self):
        try: import isal  # noqa: F401
        except ImportError: self.skipTest("isal is missing")
        import io

        import fast_io
        import numpy as np
        from PIL import Image
        a = np.random.default_rng(0).integers(0, 256, (54, 96, 3), np.uint8); a[:30] = a[0]; data = fast_io.png(Image.fromarray(a)); Image.open(io.BytesIO(data)).verify()      # (what the harness checks)
        im = Image.open(io.BytesIO(data)); self.assertEqual((im.format, im.mode, im.size), ("PNG", "RGB", (96, 54))); self.assertTrue((np.asarray(im) == a).all())


class ClosingPages(unittest.TestCase):
    """The correction that fast_io.py puts into its copy of the benchmark's setup script."""
    def close(self, answers):
        import fast_io
        asked, pages = [], iter(answers)
        def chrome(port, path):
            asked.append(path)
            if path != "/json": raise ValueError("Target is closing")                        # (Chrome's answer to a close is not JSON)
            return next(pages)
        clock = iter(range(0, 1000, 5)); names = dict(_wait_for_chrome=lambda timeout: 9222, _chrome_json=chrome, time=type("T", (), dict(time=lambda: next(clock), sleep=lambda s: None)))
        exec(fast_io.PATIENT, names); names["_chrome_close_tabs"](["https://b.org"]); return asked

    def test_waits_until_the_page_has_its_address(self):
        a = {"id": "A", "url": "https://a.org/"}
        self.assertEqual(self.close([[a, {"id": "B", "url": ""}], [a, {"id": "B", "url": "https://b.org/"}]]), ["/json", "/json", "/json/close/B"])

    def test_a_page_that_never_opens_is_an_error_not_a_wrong_task(self):
        with self.assertRaises(RuntimeError): self.close([[]] * 50)


if __name__ == "__main__": unittest.main()
