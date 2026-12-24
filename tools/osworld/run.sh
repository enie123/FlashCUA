#!/usr/bin/env bash
# FlashCUA on OSWorld-50 (CUA-Speedrun 0.3.14), on this machine. QEMU runs in a container: nothing is installed on the machine itself. See README.md.
#   run.sh setup                     once: the harness, the desktop image (12 GB to download, 24 GB on disk), the tasks' files, the container. Goes on where it stopped
#   run.sh NAME [task part ...]      a run of all 50 tasks, or of those whose name contains a part; needs live/local.sh. Then: score.py NAME ...
# OSWORLD_DIR=.build/osworld  FLASHCUA_PYTHON=.venv/bin/python (needs requests, too)  NORMAL_IO=1 (the harness's own input and screenshots)  NORMAL_PNG=1 (Pillow's slow PNG, as before)
# FLASHCUA_SIZE, FLASHCUA_TIMEOUT, FLASHCUA_OPTIONS='{"max_thinking":400}': see play.py  OSWORLD_FILES=172.17.0.1:8899 (where the desktops fetch the tasks' files)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; T="$ROOT/tools/osworld"; O="${OSWORLD_DIR:-$ROOT/.build/osworld}"; IMAGE=flashcua-osworld:7
COMMIT=be17c72 QCOW="$O/cs-home/cache/gym-anything/qemu/osworld_ubuntu.qcow2" FILES="${OSWORLD_FILES:-172.17.0.1:8899}"      # (Docker's own network: the desktops reach it, other machines do not)
export CUA_SPEEDRUN_HOME="$O/cs-home"

box() {      # a command in the container, as this user, with KVM and this machine's network
  docker run --rm --init --network host --ipc host --device /dev/kvm --group-add "$(stat -c %g /dev/kvm)" --user "$(id -u):$(id -g)" -v "$ROOT:$ROOT:ro" -v "$O:$O" -w "$O/cua-speedrun" \
    -e HOME="$O/home" -e CUA_SPEEDRUN_HOME -e OSWORLD_QEMU_BASE_IMAGE="$QCOW" -e PATH="$O/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" "${ARGS[@]}" "$IMAGE" "$@"
}

[[ $# -gt 0 ]] || { sed -n '2,7s/^# \{0,1\}//p' "$0"; exit 2; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -t "$IMAGE" "$T"
if [[ "$1" == setup ]]; then
  mkdir -p "$O/home" "$(dirname "$QCOW")"
  [[ -d "$O/cua-speedrun" ]] || git clone https://github.com/cua-speedrun/cua-speedrun "$O/cua-speedrun"
  git -C "$O/cua-speedrun" checkout -q "$COMMIT"; git -C "$O/cua-speedrun" submodule update --init --depth 1
  [[ -x "$O/venv/bin/python" ]] || uv venv --python /usr/bin/python3.12 "$O/venv"                                # (the container has the same Python in the same place)
  uv pip install --python "$O/venv/bin/python" --torch-backend cpu pip -e "$O/cua-speedrun[osworld]" isal
  "$O/venv/bin/cua-speedrun" install --skip-python-deps --skip-osworld-image
  if [[ ! -s "$QCOW.provenance.json" ]]; then
    ARGS=(-e LIBGUESTFS_BACKEND=direct); K=$(box bash -c 'ls /boot | sed -n "s/^vmlinuz-\([0-9].*\)/\1/p" | tail -1')
    ARGS+=(-e LIBGUESTFS_KERNEL_VERSION="$K"); box bash scripts/prepare_osworld_qcow2.sh
  fi
  R="$O/cs-home/runtime/cua-speedrun"
  [[ -d "$O/bench/osworld-50" ]] || PYTHONPATH="$R/scripts" "$O/venv/bin/python" -c 'import sys, pathlib, build_osworld_subset as b; b.materialize(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))' "$R/benchmarks/osworld-50/benchmark-source.yaml" "$O/bench/osworld-50"
  HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 "$O/venv/bin/python" "$T/mirror.py" get "$O/bench/osworld-50" "$O/files"; echo "Ready."; exit
fi

NAME="$1"; shift; LOG="$O/$NAME.log"; PY="${FLASHCUA_PYTHON:-$ROOT/.venv/bin/python}"; COPY="$O/bench/of-$NAME"
[[ ! -e "$LOG" && ! -e "$COPY" ]] || { echo "There is a run $NAME already" >&2; exit 1; }
"$PY" -c 'import requests, numpy, PIL' || { echo "$PY needs: requests numpy pillow" >&2; exit 1; }
export LIVENET_LIB="${LIVENET_LIB:-${CARGO_TARGET_DIR:-$ROOT/.target}/release/liblivenet.so}"
"$PY" "$T/play.py" --check >/dev/null || { echo "Start live/local.sh first" >&2; exit 1; }
IO=(--fast); [[ -z "${NORMAL_IO:-}" ]] || IO=()
"$O/venv/bin/python" "$T/fast_io.py" "${IO[@]}" --files "http://$FILES" "$O/bench/osworld-50" "$COPY" "$@"
"$O/venv/bin/python" "$T/mirror.py" serve "$O/files" "$FILES" & trap 'kill %1 2>/dev/null || true' EXIT
sleep 1; kill -0 %1 2>/dev/null || { rm -rf "$COPY"; echo "The tasks' files cannot be served at $FILES: set OSWORLD_FILES to an address that the desktops reach" >&2; exit 1; }
ARGS=(-e PYTHONPATH="$T" -e FLASHCUA_ROOT="$ROOT" -e FLASHCUA_PYTHON="$PY" -e FLASHCUA_OUT="$O/runs/$NAME" -e LIVENET_LIB)
for v in NORMAL_PNG FLASHCUA_SIZE FLASHCUA_TIMEOUT FLASHCUA_ACTIONS FLASHCUA_OPTIONS FLASHCUA_RELAY; do [[ -z "${!v:-}" ]] || ARGS+=(-e "$v"); done
echo "Running; the harness writes to $LOG"
box cua-speedrun benchmark --dataset "$COPY" --agent "$T/agent" --compute local --environment local --no-gpu --json --no-input --name "$NAME" > "$LOG" 2>&1 || { tail -5 "$LOG" | cut -c1-600 >&2; exit 1; }
"$O/venv/bin/python" "$T/score.py" "$LOG"
