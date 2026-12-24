#!/usr/bin/env python3
"""The files that OSWorld's tasks and checks download from Hugging Face, once and from this machine: with a connection that drops now and then, a failed download repeats a whole task.
Runs in the harness's Python, which has huggingface_hub.
  mirror.py get <benchmark folder> <folder>      download them (run it again until nothing is missing)
  mirror.py serve <folder> [address:port]        serve them; then make the benchmark's copy with fast_io.py --files http://address:port"""
import re
import sys
import time
import urllib.parse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPOSITORY = "xlangai/ubuntu_osworld_file_cache"; SOURCE = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/main"


def get(benchmark, folder):
    from huggingface_hub import snapshot_download
    text = "\n".join(p.read_text() for p in (benchmark / "environment/tasks").rglob("*") if p.suffix in (".json", ".py"))
    paths = sorted({urllib.parse.unquote(m.split("?")[0]) for m in re.findall(re.escape(SOURCE) + r"/([^\"'\\\s]+)", text)}); missing = lambda: [p for p in paths if not (folder / p).is_file()]
    for attempt in range(20):
        if not missing(): break
        try: snapshot_download(REPOSITORY, repo_type="dataset", local_dir=folder, allow_patterns=missing(), max_workers=4, token=False)      # (it is public: no login is sent)
        except Exception as e: print(f"{len(missing())} missing: {type(e).__name__}", flush=True); time.sleep(1)
    print(f"{len(paths) - len(missing())} of {len(paths)} files in {folder}", *missing(), sep="\n"); return bool(missing())


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("get", "serve"): sys.exit(__doc__)
    if sys.argv[1] == "get": sys.exit(get(Path(sys.argv[2]), Path(sys.argv[3])))
    host, port = (sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1:8899").split(":"); print(f"http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, int(port)), partial(SimpleHTTPRequestHandler, directory=sys.argv[2])).serve_forever()


if __name__ == "__main__": main()
