#!/usr/bin/env bash
# Talk to FlashCUA: a desktop in a window, and a key that listens. Linux, with PipeWire and the live server of local.sh.
#   live/talk.sh              the live server (unless one runs), a desktop with Firefox in a window (Xephyr), and talk mode, until Ctrl-C or the window is closed
#   live/talk.sh toggle       for a key: the first press records, the second sends what was said; also while it works
#   live/talk.sh stop         for a key: stop what it is doing
#   live/talk.sh say "..."    the same without a microphone
#   live/talk.sh hear < x.wav  what was recorded somewhere else     live/talk.sh listen    the user starts to speak there
# AUDIO_BIN=~/git/audio/target/release/audio ("$AUDIO_BIN transcribe x.wav" prints the text; 16 kHz, mono)  MAX_REC_SECS=300
# TALK_DISPLAY=:1 (this X display instead of a new window)  TALK_SIZE=1280x736  TALK_APP="firefox ..." (what starts in the window; empty: nothing)
set -euo pipefail
umask 077
PATH="$PATH:/usr/local/bin:/usr/bin:/bin:/snap/bin"                                        # (a key binding's environment can be bare)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; L="$ROOT/live"; PY="${UFV_VENV:-$ROOT/.venv}/bin/python"
AUDIO_BIN="${AUDIO_BIN:-$HOME/git/audio/target/release/audio}"; RT="${XDG_RUNTIME_DIR:-$L/.run}"; REC="$RT/flashcua-talk.rec"      # REC: the recorder's process and its file

note() { echo "$1: $2"; [[ -z "${SSH_CONNECTION:-}" ]] || return 0; notify-send -a FlashCUA -t 3000 -- "$1" "$2" >/dev/null 2>&1 || true; }
tell() { "$PY" -I -S "$L/talk.py" "$@" 2>&1; }
recording() { [[ -s "$REC" ]] && read -r PID WAV < "$REC" && tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | grep -qF -- "$WAV"; }      # (that very recorder, not another process that got its number)

transcribe() {                                                                             # a recording -> its text; one in another format goes through ffmpeg
  [[ -x "$AUDIO_BIN" ]] || { note "Not sent" "no $AUDIO_BIN (set AUDIO_BIN)" >&2; return 1; }
  if [[ "$(od -An -j20 -N8 -tu2 "$1" | tr -s ' ')" != " 1 1 16000 0" ]] || ! "$AUDIO_BIN" transcribe "$1" 2>/dev/null; then                      # (PCM, one channel, 16 kHz)
    ffmpeg -nostdin -v error -y -i "$1" -ar 16000 -ac 1 -c:a pcm_s16le "$1.16k.wav" 2>/dev/null && "$AUDIO_BIN" transcribe "$1.16k.wav" 2>/dev/null
  fi
}

hear() {                                                                                   # a recording -> an instruction; the file goes
  trap 'rm -f "$WAV" "$WAV.16k.wav"' EXIT
  text=$(transcribe "$WAV") || { note "Not sent" "The recording could not be transcribed"; exit 1; }
  text=$(tr -s '[:space:]' ' ' <<<"$text"); text="${text# }"; text="${text% }"
  [[ -n "$text" ]] || { note "Not sent" "No speech in the recording"; exit 0; }
  why=$(tell say "$text") || { note "Not sent" "$why"; exit 1; }
  note "You" "$text"
}

toggle() {
  if ! recording; then
    if [[ -s "$REC" ]]; then                                                               # one that ended by itself, at MAX_REC_SECS:
      read -r _ WAV < "$REC"; rm -f "$REC"
      if [[ -n "$(find "$WAV" -size +1k -mmin -1 2>/dev/null)" ]]; then note "Too long" "Only the first ${MAX_REC_SECS:-300} s were recorded"; hear; return; fi      # (just now: this press was meant to send it)
      rm -f "$WAV"
    fi
    [[ -x "$AUDIO_BIN" ]] || { note "Not listening" "no $AUDIO_BIN (set AUDIO_BIN)" >&2; exit 1; }
    WAV="$RT/flashcua-talk-$$.wav"
    timeout -s INT -k 5 "${MAX_REC_SECS:-300}" pw-record --rate 16000 --channels 1 --format s16 "$WAV" </dev/null >/dev/null 2>&1 &
    PID=$!; echo "$PID $WAV" > "$REC"; disown "$PID"
    why=$(tell listen) || { rm -f "$REC"; kill -INT "$PID" 2>/dev/null || true; sleep .2; rm -f "$WAV"; note "Not listening" "$why"; exit 1; }
    note "Listening" "Press again to send"; return
  fi
  rm -f "$REC"; kill -INT "$PID" 2>/dev/null || true
  for _ in {1..250}; do kill -0 "$PID" 2>/dev/null || break; sleep .02; done              # (it is not our child, and completes the file's header as it ends)
  hear
}

up() {                                                                                     # wait until something that was started is ready: its process, its log, a command that says so
  local pid="$1" log="$2"; shift 2
  until "$@"; do kill -0 "$pid" 2>/dev/null || { tail -n 20 "$log" >&2; exit 1; }; sleep .05; done
}
down() {                                                                                   # end a process, and wait for it
  [[ -n "$1" ]] || return 0
  kill -TERM "$1" 2>/dev/null || true; for _ in {1..100}; do kill -0 "$1" 2>/dev/null || break; sleep .05; done
}

desktop() {                                                                                # an X display in a window of this session: DISPLAY and XEPHYR
  command -v Xephyr >/dev/null || { echo "The window needs Xephyr (apt install xserver-xephyr openbox), or set TALK_DISPLAY" >&2; exit 1; }
  local n=80; while [[ -e "/tmp/.X11-unix/X$n" || -e "/tmp/.X$n-lock" ]]; do n=$((n + 1)); done
  setsid Xephyr ":$n" -screen "$SIZE" -title FlashCUA -no-host-grab -sw-cursor -nolisten tcp </dev/null >"$TMP/xephyr.log" 2>&1 & XEPHYR=$!
  up "$XEPHYR" "$TMP/xephyr.log" test -e "/tmp/.X11-unix/X$n"
  export DISPLAY=":$n"
  if command -v openbox >/dev/null; then                                                   # (its usual settings, with every window over the whole screen)
    sed 's|</applications>|<application type="normal"><maximized>yes</maximized></application></applications>|' /etc/xdg/openbox/rc.xml > "$TMP/openbox.xml" 2>/dev/null || true
    [[ -s "$TMP/openbox.xml" ]] && set -- --config-file "$TMP/openbox.xml" || set --
    setsid openbox "$@" </dev/null >/dev/null 2>&1 &
  fi
}

app() {                                                                                    # Firefox with a profile of its own: none of the user's logins, and it keeps what is done in it
  if [[ -n "${TALK_APP+x}" ]]; then
    [[ -z "$TALK_APP" ]] || { setsid bash -c "$TALK_APP" </dev/null >"$TMP/app.log" 2>&1 & APP=$!; }; return
  fi
  command -v firefox >/dev/null || { echo "No Firefox here: the window stays empty (TALK_APP starts something else)" >&2; return 0; }
  local P="${XDG_DATA_HOME:-$HOME/.local/share}/flashcua/firefox"; [[ ! -d "$HOME/snap/firefox/common" ]] || P="$HOME/snap/firefox/common/flashcua"      # (a snap reads nothing else)
  if [[ ! -d "$P" ]]; then
    mkdir -p "$P"
    printf 'user_pref("%s", %s);\n' browser.aboutwelcome.enabled false browser.shell.checkDefaultBrowser false datareporting.policy.dataSubmissionPolicyBypassNotification true browser.sessionstore.resume_from_crash false > "$P/user.js"
  fi
  env -u WAYLAND_DISPLAY MOZ_ENABLE_WAYLAND=0 setsid firefox --no-remote --profile "$P" </dev/null >"$TMP/app.log" 2>&1 & APP=$!
}

finish() {                                                                                 # only what was started here, the last first
  trap '' INT TERM HUP
  down "$TALK"
  [[ -z "$APP" ]] || kill -TERM -- "-$APP" 2>/dev/null || true                             # (all that it started)
  down "$APP"
  [[ -z "$XEPHYR" ]] || kill "$XEPHYR" 2>/dev/null || true                                 # (openbox goes with it)
  [[ -z "$SERVER" ]] || { kill -TERM "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; }
  rm -rf "$TMP"
}

answers() {                                                                                # does something listen at the address in this file? (it stays behind when a server is killed)
  local at; at=$(cat "$1" 2>/dev/null) && [[ "$at" == *:* ]] && timeout 3 bash -c 'exec 3<>"/dev/tcp/$1/$2"' - "${at%:*}" "${at##*:}" 2>/dev/null
}

start() {
  [[ -x "$PY" ]] || { echo "First run: live/local.sh setup" >&2; exit 1; }
  if tell status >/dev/null; then echo "Talk mode is already running" >&2; exit 1; fi
  SIZE="${TALK_SIZE:-1280x736}" TALK="" APP="" XEPHYR="" SERVER="" TMP=$(mktemp -d "$RT/flashcua-talk.XXXXXX"); trap finish EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP      # (HUP: the terminal was closed)
  local END="${LIVE_RUN:-$L/.run}/endpoint"
  if ! answers "$END"; then
    setsid "$L/local.sh" </dev/null >"$TMP/server.log" 2>&1 & SERVER=$!
    up "$SERVER" "$TMP/server.log" grep -q "^Serving on" "$TMP/server.log"
  fi
  if [[ -n "${TALK_DISPLAY:-}" ]]; then export DISPLAY="$TALK_DISPLAY"; else desktop; app; fi
  [[ -n "${SSH_CONNECTION:-}" ]] || set -- --notify "$@"
  "$PY" "$L/cli.py" talk --display "$DISPLAY" --size "$SIZE" "$@" <&0 & TALK=$!            # (typed lines work too)
  wait -n "$TALK" ${XEPHYR:+"$XEPHYR"}
}

case "${1:-start}" in
  start) shift || true; start "$@" ;;
  hear) WAV=$(mktemp "$RT/flashcua-talk-XXXXXX.wav"); cat > "$WAV"; hear ;;
  listen | status) why=$(tell "$1") || { echo "$why" >&2; exit 1; } ;;
  toggle) toggle ;;
  stop) why=$(tell stop) || { note "FlashCUA" "$why"; exit 1; } ;;
  say) shift; why=$(tell say "$*") || { echo "$why" >&2; exit 1; } ;;
  *) echo "Usage: live/talk.sh [start | toggle | stop | say \"...\" | hear < x.wav | listen | status]" >&2; exit 2 ;;
esac
