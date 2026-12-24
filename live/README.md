# Live computer use

Live has a small Swift panel on macOS and a command-line client for Linux. A Rust link transports frames, microphone samples or text, and streamed actions. The [server](server.py) feeds the newest available image and context to the model through [session.py](session.py). The model runs in a patched vLLM on Modal, or in a [ninfer server on your own machine](#run-locally-with-ninfer). Live handles one active session. A new connection can replace an older connection.

See the [architecture and live task diagrams](FLOW.md) for the path from screen capture to desktop action.

## Profiles

| `LIVE_MODEL` | Hardware for each candidate | Default warm-up frames | Action coordinates | Speculative decoding |
| --- | --- | --- | --- | --- |
| `qwen4` (default) | One B300 or B200 | 1280×736 and 1920×1088 | 0–1279, 0–735 | MTP, 5 draft tokens, 6-token verify kernel |
| `inkling` | Two B300s | 1280×736 | Pixels of the first configured size | DSpark, 7 draft tokens |
| `deepseek` | Four B300s by default, two with `DS_TP=2` | 1600×896 | 0–999 on each axis | DSpark |
| `glimmer` | One B300 | 1344×896 | 0–999 on each axis | DFlash, 15 draft tokens |

`SIZES` is a JSON list of `[width, height]` pairs, for example `SIZES='[[1280,736]]'`. It does not change the capture size on a client. Set the client's size separately, using multiples of 32. For Inkling, keep its size equal to the first configured pair. For Qwen4, the historical system prompt names 1280×720 and the client maps to a 1280×736 frame. The mapping is retained for compatibility. Changing the prompt or coordinate system is a separate experiment.

DeepSeek uses the specialized decode backend and FP8 KV cache at TP4. Its TP2 profile uses the standard backend. The default prompt asks for point tags. `{"calls":true}` selects the experimental tool-call format. The image path pads a scaled frame to the patch grid. When resizing, Live uses bilinear interpolation and the upstream processor uses bicubic. [The CPU comparison](../tools/check_vllm.py) checks the padding and reports the channel differences on sample screens.

## Set up the server

Follow the [local build instructions](../README.md#build-and-check-the-source) on Linux. Use a Modal account with access to the requested GPUs. The launcher uses the active environment or `UFV_VENV`, falling back to the checkout's `.modal_venv` if it exists. Set `MODAL_PROFILE` and `MODAL_ENVIRONMENT` as needed. The optional files `.local/MODAL_PROFILE` and `.local/MODAL_ENVIRONMENT` provide per-checkout defaults for the Bash launchers.

Live expects an existing Modal volume named `rt-vllm-models` mounted at `/models`. Place these assets in it for the profile you use.

| Profile | Path relative to the volume root |
| --- | --- |
| Qwen4 | `hf/RadixArk__Qwen4-35B-A3B-NVFP4` and compatible tokenizer and processor files from `ril/q38_27b_ril_nothink_s260_nvfp4` |
| Inkling | `hf/thinkingmachines__Inkling-2-Small` |
| DeepSeek | `hf/deepseek-ai__DeepSeek-V4.1-Flash-1214` |
| Glimmer | `hf/meta-models__Muse-Glimmer-1.5-30B-NVFP4` and `hf/meta-models__Muse-Glimmer-1.5-30B-NVFP4-assistant` |

The Qwen4 profile loads the NVFP4 weights and uses a different processor directory for the prompt and tokenizer conventions. Set `LIVE_QWEN_PROCESSOR=/models/path/to/processor` to supply compatible files. Only the processor and tokenizer subset is linked from that directory. Check token IDs before substituting another processor.

The image build installs PyAV and checks that it can create the HEVC decoder for Mac frames. Voice input on the server is enabled by default. It requires `X2Streaming-ASR-4B-1009` in a second volume named `rt-asr` mounted at `/v`. Set `LIVE_ASR=0` for typed input without this volume. The Mac client also supports local speech recognition.

## Run

Preparing the sources and Linux transport is local. It can download Rust dependencies and pinned upstream files.

```bash
live/serve.sh prepare
```

**The following command allocates cloud GPUs.** This example requests a single B300 for Qwen4 with server speech disabled. Use the same value of `LIVE_RUN` in all shells when running multiple servers.

```bash
N=1 HOURS=1 IDLE=20 GPU=B300 LIVE_ASR=0 LIVE_MODEL=qwen4 live/serve.sh
```

With `N` omitted, the launcher probes four candidates for Qwen4 or Glimmer and two for Inkling or DeepSeek. Each candidate requests the GPU count in the table. Only the worker with the lowest measured round trip proceeds to model loading. Probing can itself incur charges. `WHICH` selects comma-separated Modal regions and defaults to `us-east`. The default duration is three hours. The function timeout is four hours including startup. `IDLE` is in minutes and zero disables the idle limit.

The controller runs with Modal's detach flag. Keep the local process attached to receive session files. Use another shell for these commands.

```bash
live/serve.sh log
live/serve.sh push '{"dump":false}'
live/serve.sh stop
```

`push` reloads the session, wire, speech and prompt files for the next session. A supplied JSON object replaces the prior override object. A code-only push keeps the overrides. A new launch is needed for engine flags, models and kernels.

The default run directory is `live/.run`. Set `LIVE_RUN` to an absolute path for a separate run ID, endpoint and logs. The key is shared from `live/.run/key`. The optional `MAC` setting names a machine registered with the external `ut` tool. It probes from that Mac and copies the endpoint to `~/live/endpoint.json`. Without `MAC`, probing runs on the launcher host.

## Run locally with ninfer

[local.sh](local.sh) runs the live server on this machine and sends the model's work to a [ninfer](https://github.com/Neroued/ninfer) server that is already running. It never starts, stops or reconfigures ninfer. Input is text: typed, or spoken with [talk.sh](#talk-to-it-on-linux).

ninfer must be built from the branch `flashcua-live` of our fork (`git clone -b flashcua-live https://github.com/enie123/ninfer.git`). That branch adds the route `/v1/chat/serialized`, which FlashCUA needs and upstream ninfer does not have. Its other routes work as before. The server must run on the same machine and as the same user as `local.sh`, and not in a container, because screenshots reach it through shared memory.

ninfer must serve Qwen4-35B-A3B with vision. Turn on speculative decoding there, for example with `--spec dflash2 --draft-tokens 7`. Give it a context of 128,000 tokens or more (`--max-context 131072`): its default of 8,192 is too small, and with less the session forgets earlier. Below 16,384 the launcher refuses to start. Then run:

```bash
live/local.sh setup
live/local.sh
```

Run `setup` again after an update that changes [requirements-ninfer.txt](../tools/requirements-ninfer.txt).

The launcher writes the endpoint and key that the Linux client reads, and removes the endpoint when it stops. Each start keeps its session logs in its own `live/.run/local-*` folder. Edits to the session code and to `options.json` in that folder apply to the next session.

| Variable | Default | Meaning |
| --- | --- | --- |
| `NINFER_URL`, `NINFER_MODEL` | `http://127.0.0.1:8000`, `qwen4-35b-a3b` | The server and its model ID |
| `NINFER_API_KEY` | none | Sent as a bearer token |
| `LIVE_PORT`, `LIVE_BIND` | `9000`, `127.0.0.1` | Where clients connect. By default only from this machine |
| `LIVE_OPTIONS` | none | Session options as JSON, for example `{"dump":false}` |

[ninfer.py](ninfer.py) replaces the vLLM parts of the session. The differences from the Modal profile are:

- **The session writes the prompt, and ninfer tokenizes it.** A request is a list of text pieces, the tokens of earlier answers, and screenshots by name. It has the same layout as the Modal profile's prompt.
- **Screenshots go to ninfer once, as raw pixels.** They pass through a file in `/dev/shm` that only your user can read. Later requests only name them. If ninfer has dropped one from its cache, it answers `missing_image` and the session sends the pixels again.
- **A grammar limits each answer to one valid RIL event.** It replaces the ban on `<tool_call>`, which ninfer does not accept. `{"constrain":false}` turns it off.
- **Thinking can be limited.** `{"max_thinking":400}` ends a thought after 400 tokens, and the answer follows. Without it only `max_tokens` (1,500) stops a long thought, and then there is no answer at all. It is off unless set.
- **The history is shorter.** ninfer takes at most 32,768 image tokens in a prompt. Screenshots become small in batches of 8 (`full_keep`). When the small ones reach the limit, all but 24 are collapsed to text. That is after about 210 screenshots at 1280×736 and 120 at 1920×1088. `keep` sets both numbers by hand.
- **Collapsing waits for a rest.** It changes the start of the history, so ninfer has to read the whole prompt again. In a long session that takes up to two seconds. Once half of the limit is reached, the session does it as soon as it has nothing to do. Only a task of more than about 100 steps can meet it while it works.
- **Nothing is prepared ahead.** `ahead`, `shrink_ahead` and `prepare` are off, because ninfer keeps its state at cache marks in the prompt. While idle, a changed screen is read at most twice a second.

**Run ninfer with `--kv-dtype k8v4` or `fp8`, not `nvfp4`.** The format decides how much context fits in the same memory, and can cost clicks. Turns take equally long with all three. This is the share of answers that hit a button on the same synthetic screens, in 4 to 8 sessions (240 to 480 answers) per cell:

| Screen, button in pixels | `fp8` | `k8v4` | `nvfp4` |
| --- | ---: | ---: | ---: |
| Context in 3.5 GiB, tokens | ~330,000 | ~414,000 | ~570,000 |
| 1280×736, 120×48 | 99.2% | 99.2% | 97.5% |
| 1280×736, 80×20 | 95.3% | 94.7% | 93.6% |
| 1280×736, 40×12 | 85.4% | 83.8% | 81.7% |
| 1280×736, 16×16 | 79.2% | 85.0% | 81.7% |
| 1920×1088, 120×48 | 99.6% | 99.6% | 99.2% |
| 1920×1088, 80×20 | 96.5% | 99.2% | 91.7% |
| 1920×1088, 40×12 | 94.2% | 93.3% | 90.4% |
| 1920×1088, 16×16 | 85.0% | 84.6% | 82.9% |

No single cell differs reliably. Over all sessions `k8v4` equals `fp8`, and `nvfp4` loses about 3 points at 1920×1088. FlashCUA itself does not need a larger cache: ninfer's limit of 32,768 image tokens in a prompt is reached first.

The ninfer server can be shared. Its other users then compete for request slots, and FlashCUA's prompts can push theirs out of the cache. When its queue is full, a turn is tried again for about 8 seconds before the session ends.

**Measured latency.** These figures come from four 60-turn sessions of [check_ninfer.py](../tools/check_ninfer.py) on an RTX 5090 (DFlash2, 7 draft tokens, 1280×736, low effort, otherwise idle). They leave out screen capture, transport and the click itself.

| From the frame's arrival | Median of each session |
| --- | --- |
| To the first token, ordinary turn | 73–76 ms |
| To the complete click, ordinary turn | 107–134 ms, depending on how much the model thinks |
| To the first token, when a batch of screenshots becomes small | 148–197 ms |
| To the first token, when the oldest screenshots are collapsed (once per session, at turn 216 of three 300-turn sessions) | 709–774 ms |

About 67 ms of the first figure is the GPU: 34 ms for the vision model and 33 ms for prefill. Everything else takes 7 to 9 ms. An ordinary turn does not get slower as the session grows. Collapsing does, because it reads the whole prompt again. In three sessions sent as messages with JPEG images to the same server, the first token took 100–106 ms. [Latency by stage](../docs/latency.md) breaks this down and compares it with the original system. Text that arrives before the first token restarts the turn. That usually adds about 100 ms, and up to about 370 ms when ninfer has to continue from an older mark.

## Clients

### macOS

Use macOS 26, Xcode with Swift 6.2, and Rust. From the repository root on the Mac, build the Rust static library first. SwiftPM expects the default Cargo target directory shown below.

```bash
(cd live/net && CARGO_TARGET_DIR=target cargo build --release --locked)
cd live/mac
swift build -c release
swift test -c release
LIVE_SIGN_IDENTITY=- bash bundle.sh
```

The example creates a local ad hoc signed `Live.app`. Set `LIVE_SIGN_IDENTITY` to a signing identity for a stable local identity across rebuilds. Without the variable, the script looks for an Apple Development or Developer ID Application identity, then falls back to ad hoc signing. The optional `MAC=my-mac live/push_mac.sh` helper transfers the client sources and builds them in `~/live` using `ut`.

The panel reads `~/live/endpoint.json`, a private JSON object with string fields `relay`, `key` and optionally `asr` (`"0"` or `"1"`). If configuring manually, copy the printed relay and the key from `live/.run/key` over a trusted channel and restrict the file to its owner. Run `.build/release/Live app --size 1280x736 --tick 100` for explicit settings. Saved preferences can override the defaults when flags are omitted. A 100 ms tick is the screen sampling period, not a measured answer time.

- Allow Screen Recording and Accessibility for the client. Start by typing a request and pressing Return. From pause this starts with the microphone off.
- The microphone button starts voice input. Server recognition sends audio to the configured server. Setting the `voice` preference to `mac` uses the system recognizer and sends text. Voice modes may require Microphone and Speech Recognition permissions.
- Escape stops the current action and cancels a queued request. Hover over the panel and use × to pause. Using × again while paused quits.

### Linux

`python live/cli.py --help` lists the X11 client commands. It reads the endpoint from `LIVE_RUN` or `live/.run` and accepts `--relay`. Set `LIVE_KEY` or use the launcher's key file. For an isolated test with no cloud model or existing desktop, use `python tools/check_desktop.py` from the repository root.

`run` and `batch` give each task a session of its own. `talk` keeps one session open and takes one instruction after the other. The model remembers the earlier ones. Words that arrive while it works reach it after the action in progress, so you can correct it or change its mind. `done!`, `fail!` and `answer!` end the instruction, not the session.

#### The 40 ms wait after each action

**The Linux client waits 40 ms after every action before it takes the next screenshot.** The constant is `DRAWN` in [cli.py](cli.py). The macOS app does not have this wait.

- **Why:** a program needs a moment to draw what a click did. Without the wait, the screenshot was taken 0.1 ms after the click and still showed the old screen. The model then believed that it had missed, and clicked again.
- **What it does:** it only delays the screenshot. It reads nothing from the page and applies to every action in every program. `noop!`, the endings and drawings for the user have no wait, because they change nothing.
- **It counts.** The wait is part of every time measured with this client, also of the scores of games, whose clocks keep running.
- **Where 40 ms comes from:** one page, the Aim Trainer of Human Benchmark in Firefox at 1280×736. It showed the new target after 26 ms in the median, and within 40 ms in 26 of 31 clicks. The slowest took 74 ms. So a page can still be captured too early, and on a faster one part of the wait is wasted.

58 games in random order, each in a new session, on the real page:

| | Before (commit 0bf0a82) | Now, without the wait | Now, with the wait |
| --- | ---: | ---: | ---: |
| Games | 19 | 20 | 19 |
| Time per target, median (95% interval) | 374 ms (331–407) | 326 ms (284–346) | **165 ms (160–176)** |
| Range | 251–702 ms | 230–476 ms | 156–268 ms |
| Steps per game, mean, for 31 targets | 62 | 63 | 33 |

The wait alone saves 140 ms per target on average (95% interval 111 to 170, p < 0.001 in a permutation test). It almost halves the steps, because one look per target is enough. All of this is one page and one machine, so it says little about other programs.

These times do not show that the local profile is faster than the original with the 219 ms in the [main README](../README.md). That was measured on other hardware, and the post does not give the screen size or the connection. In an earlier typing test a wait of 50 ms brought no benefit: 0.62 s per task instead of 0.57 s.

### Talk to it on Linux

[talk.sh](talk.sh) starts everything for talk mode on this machine: the live server of [local.sh](local.sh) unless one runs, a separate desktop in a window, Firefox in it, and `cli.py talk`. Ctrl-C or closing the window ends what it started. You need `Xephyr` and `openbox` (`sudo apt install xserver-xephyr openbox`) and PipeWire's `pw-record`. To speak, you also need a program that turns a recording into text. None is included: set `AUDIO_BIN` to yours (see the table below). Without one you can type.

```bash
live/talk.sh
```

**FlashCUA sees and controls only that window.** It works through X11, so it cannot act on a Wayland desktop. Its Firefox has a profile of its own, without your logins. The profile is kept, in `~/snap/firefox/common/flashcua` or `~/.local/share/flashcua/firefox`. Delete the folder to start afresh.

Bind two keys to speak and to stop, for example in sway:

```
bindsym $mod+Shift+f exec /path/to/FlashCUA/live/talk.sh toggle
bindsym $mod+Shift+g exec /path/to/FlashCUA/live/talk.sh stop
```

- **Speak:** the first press records, the second sends what you said, also while it works. The recording is transcribed on this machine and then deleted. It ends by itself after 300 seconds (`MAX_REC_SECS`); a press within the next minute still sends it.
- **Stop:** nothing more is carried out, and held keys are let go. The session stays, and waits for the next instruction. Saying only "stop" does the same.
- **Without a microphone:** type in the terminal of `talk.sh`, or use `live/talk.sh say "open the settings"`.

Notifications show what was understood and how each instruction ended. After 10 seconds without anything to do, the client sends no more pictures, so an open session does not use the GPU. It starts again when you press the key. If the server goes away, the next thing you say opens a new session, without the memory of the old one.

| Variable | Default | Meaning |
| --- | --- | --- |
| `AUDIO_BIN` | `~/git/audio/target/release/audio` | Turns speech into text: `$AUDIO_BIN transcribe x.wav` prints the text of a 16 kHz mono recording |
| `TALK_DISPLAY` | none | Use this X display, for example `:1`, instead of opening a window |
| `TALK_APP` | Firefox | The command that starts in the window. Empty for nothing |
| `TALK_SIZE` | `1280x736` | Size of the window and of the pictures, multiples of 32 |

## Context and timing

This section describes the Modal profiles. The [local profile](#run-locally-with-ninfer) has other defaults. The Live engine uses a 131,072-token limit by default. The server can prefill a frame while waiting for a request. The turn loop normally waits for the client to report an applied action before using a new frame. It can proceed after a 1.5-second fallback if the acknowledgment has not arrived.

- Each captured turn can prepare a smaller image during generation. By default the session switches the previous batch to small images after 16 eligible screenshots. Waits are retained unless `keep_waits` is disabled.
- `shrink_ahead` prepares the future small-image prefix in groups of four turns and handles any final remainder. It waits for at least three gap samples and compares recent gaps against measured prefill time. It skips preparation when a fresh frame or instruction is queued. The foreground turn commits the change. This predicts idle time and cannot guarantee a latency reduction.
- `keep` defaults to `[120,240]`. The normal history path collapses older screenshots in batches. The `full` threshold of 115,000 estimated tokens can force earlier shortening. DeepSeek defaults to `shots=1`, keeping the newest screenshot even on a text-only follow-up.
- For a controlled comparison, use `{"shrink_ahead":false}`. This leaves the older prefix prefill (`ahead`) and history collapse preparation (`prepare` in the code) separate. Inspect the `shrunk` and `prepared` records in session logs to see what actually ran.

## Privacy and deployment

Treat this as a research system for trusted environments. The rendezvous sends the shared key over an unencrypted TCP relay. The direct QUIC implementation does not authenticate a public server certificate. Restrict network access to trusted peers. Do not expose the controller, reload interface, or development servers to untrusted clients.

The server saves session JSON with instructions, actions, timings, and by default screenshots and rendered prompts. `{"dump":false}` disables screenshot and prompt dumps for subsequent sessions. Other session records remain. The Linux client writes its own screenshots and reports. Talk mode keeps the words, the actions and one final screenshot in `site/cli/*-talk`, and asks the server not to save its screenshots and prompts. Generated HTML can contain sensitive content. Keep these files private. Only run trusted replay data, shell setup and check commands, and serialized Python inputs.

For local review, use `python live/viewer.py PATH_TO_SESSION OUTPUT.html`. The [design notes](DESIGN.md) document historical experiments.
