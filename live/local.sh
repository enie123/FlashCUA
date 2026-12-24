#!/usr/bin/env bash
# The live server on this machine, with Qwen4 in a ninfer server that already runs here. No Modal, no vLLM. ninfer itself is only used: never started, stopped or changed.
#   live/local.sh setup     once: the Python packages (.venv) and the Rust link
#   live/local.sh           serve until Ctrl-C; then, in another shell: python live/cli.py run "..." --xvfb 1280x736
# NINFER_URL=http://127.0.0.1:8000  NINFER_MODEL=qwen4-35b-a3b  NINFER_API_KEY=...
# LIVE_PORT=9000  LIVE_BIND=127.0.0.1 (clients on this machine only)  LIVE_OPTIONS='{"dump":false}' (session options)  LIVE_RUN=live/.run
set -euo pipefail
umask 077
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; L="$ROOT/live"; VENV="${UFV_VENV:-$ROOT/.venv}"; PY="$VENV/bin/python"
export LIVE_RUN="${LIVE_RUN:-$L/.run}" LIVE_PORT="${LIVE_PORT:-9000}" LIVE_BIND="${LIVE_BIND:-127.0.0.1}" LIVE_ENGINE=ninfer
export LIVENET="${LIVENET_LIB:-${CARGO_TARGET_DIR:-$ROOT/.target}/release/liblivenet.so}"

case "${1:-serve}" in
  setup)
    if command -v uv >/dev/null; then
      [[ -x "$PY" ]] || uv venv --no-managed-python --python 3.12 "$VENV"
      uv pip install --python "$PY" -r "$ROOT/tools/requirements-ninfer.txt"
    else
      [[ -x "$PY" ]] || python3.12 -m venv "$VENV"
      "$PY" -m pip install -r "$ROOT/tools/requirements-ninfer.txt"
    fi
    "$L/net/build.sh" ;;
  serve)
    [[ -x "$PY" && -s "$LIVENET" ]] || { echo "First run: live/local.sh setup" >&2; exit 1; }
    mkdir -p "$L/.run" "$LIVE_RUN"
    [[ -s "$L/.run/key" ]] || "$PY" -c 'import secrets; print(secrets.token_hex(12))' > "$L/.run/key"
    chmod 600 "$L/.run/key"; LIVE_KEY=$(<"$L/.run/key"); export LIVE_KEY
    RUN="$LIVE_RUN/local-$(date +%Y%m%d-%H%M%S)-$$"; mkdir "$RUN"; touch "$RUN/go"      # each start has its own folder: session logs, options.json
    [[ -z "${LIVE_OPTIONS:-}" ]] || "$PY" -c 'import json, sys; o = json.loads(sys.argv[1]); assert isinstance(o, dict); print(json.dumps(o))' "$LIVE_OPTIONS" > "$RUN/options.json"
    HOST="$LIVE_BIND"; [[ "$HOST" != 0.0.0.0 ]] || HOST=127.0.0.1
    END="$LIVE_RUN/endpoint" OURS=""                                                     # (OURS: the file is about this server, not about another one that runs)
    "$PY" -u "$L/server.py" "$RUN" & SERVER=$!
    trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; [[ -z "$OURS" || "$(cat "$END" 2>/dev/null)" != "$HOST:$LIVE_PORT" ]] || rm -f "$END"' EXIT
    trap 'exit 130' INT; trap 'exit 143' TERM
    until [[ -e "$RUN/ready" ]]; do kill -0 "$SERVER" 2>/dev/null || { wait "$SERVER"; exit; }; sleep .1; done
    echo "$HOST:$LIVE_PORT" > "$END"; OURS=1
    echo "Serving on $HOST:$LIVE_PORT. Logs: $RUN (options.json there: settings for the next session)"
    wait "$SERVER" ;;
  *) echo "Usage: live/local.sh [setup | serve]" >&2; exit 2 ;;
esac
