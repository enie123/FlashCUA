"""Before the clock starts: FlashCUA's live server (live/local.sh) must already run on this machine, and its client must start."""
import os
import subprocess
from pathlib import Path

root = Path(os.environ["FLASHCUA_ROOT"]); python = os.environ.get("FLASHCUA_PYTHON") or str(root / ".venv/bin/python")
subprocess.run([python, str(root / "tools/osworld/play.py"), "--check"], check=True)
