"""FlashCUA for CUA-Speedrun: python agent.py <env_url> <task>. The harness runs this in a Python of its own, so the client starts in FlashCUA's."""
import os
import sys
from pathlib import Path

import cua_speedrun

root = Path(os.environ["FLASHCUA_ROOT"]); python = os.environ.get("FLASHCUA_PYTHON") or str(root / ".venv/bin/python")
os.environ["PYTHONPATH"] = str(Path(cua_speedrun.__file__).resolve().parents[1])
os.execv(python, [python, str(root / "tools/osworld/play.py"), *sys.argv[1:3]])
