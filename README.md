<div align="center">
  <h1>FlashCUA</h1>
  <p><strong>Real-time computer use with open‑source VLMs</strong></p>
  <p>
    <a href="https://x.com/PranjalAggarw16">Pranjal Aggarwal</a> &nbsp;·&nbsp;
    <a href="https://wellecks.com">Sean Welleck</a><br>
    Carnegie Mellon University
  </p>
  <p>
    <a href="https://cmu-l3.github.io/blog/2026/flashcua/"><img src="https://img.shields.io/badge/Blog-C84124?style=for-the-badge" alt="Blog"></a>
    <a href="https://cmu-l3.github.io/blog/2026/flashcua/#hero-comparison"><img src="https://img.shields.io/badge/Demos-2563EB?style=for-the-badge" alt="Demos"></a>
    <a href="#quickstart"><img src="https://img.shields.io/badge/Quickstart-0F766E?style=for-the-badge" alt="Quickstart"></a>
    <a href="live/README.md"><img src="https://img.shields.io/badge/Docs-414856?style=for-the-badge" alt="Live guide"></a>
  </p>
</div>

> ## This fork runs locally on a single RTX 5090
>
> The same Qwen4-35B-A3B model, on your own machine. No cloud, no Modal account and no vLLM. You can also talk to it, and interrupt it while it works.
>
> | | This fork, one RTX 5090 | Original, one B300 |
> | --- | ---: | ---: |
> | From screenshot to finished click, 1280×736 | **118 ms** | not published |
> | From screenshot to finished click, 1080p | **252 ms** | ~100 ms |
> | [Aim Trainer](#aim-trainer), time per target, 1280×736 | **165 ms** | 219 ms (screen size not published) |
> | [Aim Trainer](#aim-trainer), time per target, 1080p | **279 ms** | 219 ms (the same figure) |
> | OSWorld-50, average score | **73.6%** (3 runs) | 75.8% |
> | OSWorld-50, median time for a task | **12.7 s** | 6.4 s |
>
> The Aim Trainer setups differ, so those rows do not show which system is faster. Ours are medians of 19 games at 1280×736 and 16 at 1080p, on one machine without a network. They include a 40 ms wait after each click that we tuned on this game at 1280×736.
>
> ![FlashCUA plays Human Benchmark's Aim Trainer on one RTX 5090 at normal speed and scores 157 ms](docs/aim-trainer-5090.gif)
>
> **Aim Trainer at 1× speed, on one RTX 5090.** The middle one of five games recorded in a row: 157 ms per target at 1280×736, including a 40 ms wait after each click.
>
> **[Run it locally](#run-it-locally-with-ninfer)** · **[What changed, all results and their limits](#on-one-rtx-5090-changes-and-results)** · **[Talk to it](live/README.md#talk-to-it-on-linux)**
>
> It needs Linux and [our fork of ninfer](https://github.com/enie123/ninfer/tree/flashcua-live). This is a fork of [FlashCUA](https://github.com/Pranjal2041/FlashCUA) by Pranjal Aggarwal and Sean Welleck. Except for the local parts, everything below is their work.

Give FlashCUA a typed or spoken instruction. A vision-language model reads your screen and streams clicks and keystrokes back to your desktop. With **Qwen4-35B-A3B on a single B300** and no additional training, the original authors measured [**~100 ms from screen capture to action**](https://cmu-l3.github.io/blog/2026/flashcua/#overview) on short turns.

[![FlashCUA and Skydive playing Human Benchmark Aim Trainer side by side at normal speed](docs/aim-trainer.gif)](https://cmu-l3.github.io/blog/2026/flashcua/#qual-aim)

**Aim Trainer at 1× speed, the original on a B300.** Across 30 targets, FlashCUA averaged **219 ms per target** with Qwen4, compared with **504 ms** for Skydive. The next target appears only after a hit, so the [game clock](https://cmu-l3.github.io/blog/2026/flashcua/#results-reaction) also includes the wait for the browser to draw it and the client to capture it.

**More demos** &nbsp; [Search Google Flights](https://cmu-l3.github.io/blog/2026/flashcua/#qual-flights) · [Write a 2,000-word story in 15.2 seconds](https://cmu-l3.github.io/blog/2026/flashcua/#qual-story)

## Quickstart

### Build and check the source

Try a click on a private virtual desktop. This uses the real client, transport and session loop with scripted model replies. You can run it without a GPU, weights or cloud credentials.

Use Linux x86-64 with Python 3.12, Git, Bash, a C compiler, current stable Rust with Cargo, `Xvfb`, `xvfb-run` and `xauth`.

```bash
git clone -b ninfer-local https://github.com/enie123/FlashCUA.git
cd FlashCUA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
python -m pip install -r tools/requirements-test.txt

live/net/build.sh
python tools/check_desktop.py --out .build/demo
```

All five profiles should click the green stripe at **`(511, 413)`**. Open `.build/demo/qwen4/index.html` in a browser to inspect the frames and actions. Use a new output directory for each run, or omit `--out` to discard the reports.

### Run it locally with ninfer

With a [ninfer](https://github.com/Neroued/ninfer) server for Qwen4-35B-A3B running on this machine (with vision, and DFlash2 for speculative decoding), you need no Modal account, vLLM or PyTorch. FlashCUA only sends it requests. The server must have the route `/v1/chat/serialized`, which upstream ninfer does not have: [build it from our fork](live/README.md#run-locally-with-ninfer).

```bash
live/local.sh setup     # once: Python packages in .venv, and the Rust link
live/local.sh           # serve until Ctrl-C; expects ninfer at http://127.0.0.1:8000
```

From another terminal, give the model a virtual X11 display of its own, or use `--display :0` for a real one:

```bash
.venv/bin/python live/cli.py run "Click the center of the screen, then finish." \
  --xvfb 1280x736 --timeout 30
```

To talk to it, run `live/talk.sh`. It opens a desktop in a window, and a key press sends what you say to the same session, also while it works. See [Talk to it on Linux](live/README.md#talk-to-it-on-linux).

The [Live guide](live/README.md#run-locally-with-ninfer) covers settings, limits and measured latency. [Latency by stage](docs/latency.md) compares it with the original on a B300.

### Run Qwen4 on a live desktop

[Set up Modal and the model volume](live/README.md#set-up-the-server) first. You need B300 access and the Qwen4 NVFP4 weights, tokenizer and compatible processor in the `rt-vllm-models` volume. You supply these files separately.

**This launches a paid GPU.** Live can operate your desktop and saves screenshots and prompts by default. Use an isolated desktop on a trusted network and read the [privacy and deployment notes](live/README.md#privacy-and-deployment) before connecting.

```bash
# Start one B300 with typed input and a 20-minute idle timeout.
N=1 HOURS=1 IDLE=20 GPU=B300 LIVE_ASR=0 LIVE_MODEL=qwen4 live/serve.sh
```

Keep that terminal open. Once the server is ready, run a request from another terminal in the same checkout. This example gives the model its own virtual X11 display.

```bash
source .venv/bin/activate
python live/cli.py run "Click the center of the screen, then finish." \
  --xvfb 1280x736 --timeout 30
```

For the floating **Live** panel, follow the [macOS build and connection instructions](live/README.md#macos). Type a request and press Return. Press Escape to interrupt an action. The [Live guide](live/README.md) also covers voice input, screen size and session playback.

When finished, run `live/serve.sh stop`. The server runs detached and can keep billing after you close the terminal.

## How it works

A click is just `«click!511,413»` in FlashCUA’s real-time interaction language (RIL). For longer actions such as `«type!"Hello">key!return»`, the client can start typing **Hello** while the model is still generating the rest of the command.

| Stage | What happens |
| --- | --- |
| [Capture and upload](live/net/) | The client keeps a QUIC connection open. [Linux](live/cli.py) sends changed tiles and [macOS](live/mac/Sources/Live/Video.swift) can stream HEVC video. |
| [Read the screen](live/session.py) | A [patched vLLM engine](live/vllm.patch) can process a frame before the instruction arrives. Live uses gaps between turns to [compact older screenshots](live/README.md#context-and-timing). |
| [Decode](q4/kern/) | Qwen4 proposes up to five tokens with multi-token prediction. A custom CUDA kernel checks the draft alongside the current token in one pass. |
| Execute | The [Python](live/ril.py) and [Swift](live/mac/Sources/Live/Ril.swift) parsers emit text as it arrives and dispatch each complete action. |

Read the [engineering walkthrough](https://cmu-l3.github.io/blog/2026/flashcua/#efficient-kernels) or follow the [developer guide](docs/development.md) to rebuild the vLLM patches, compile the CUDA kernels and run the tests.

## Models and results

Each [Aim Trainer time](https://cmu-l3.github.io/blog/2026/flashcua/#results-reaction) is an average over 30 targets. Use `LIVE_MODEL` to select a [serving profile](live/README.md#profiles).

| Model | Time per target | `LIVE_MODEL` | GPUs per worker |
| --- | ---: | --- | --- |
| [Qwen4-35B-A3B](q4/) | **219&nbsp;ms** | `qwen4` | 1 × B300 or B200 |
| [Inkling 2 Small](inkling/) | 235&nbsp;ms | `inkling` | 2 × B300 |
| [DeepSeek-V4.1-Flash-1214](deepseek/) | 352&nbsp;ms | `deepseek` | 4 × B300 by default |
| [Muse Glimmer 1.5 30B](glimmer/) | 383&nbsp;ms | `glimmer` | 1 × B300 |

On some tasks, Inkling and DeepSeek place clicks [about 40 pixels above or below the target](https://cmu-l3.github.io/blog/2026/flashcua/#limitations). The quickstart tests coordinate mapping with fixed replies. It cannot measure how accurately a model picks a target.

## On one RTX 5090: changes and results

This fork runs FlashCUA with Qwen4-35B-A3B on a single RTX 5090, without a cloud. The model runs in a local [ninfer](https://github.com/Neroued/ninfer) server. All results below were measured on 23 and 24 December 2026, on one machine.

### What changed

| Change | What it does | Details |
| --- | --- | --- |
| Local server | `live/local.sh` uses a ninfer server on the same machine in place of vLLM on Modal. Screenshots reach it through shared memory, once each | [Run locally](live/README.md#run-locally-with-ninfer) |
| Action grammar | Limits each answer to one valid action. It also rules out typing an empty text, which the model sometimes repeated without end | [ninfer.py](live/ninfer.py) |
| Talk mode | One open session that you speak to and can interrupt | [Talk to it](live/README.md#talk-to-it-on-linux) |
| Shorter pauses | Old screenshots are collapsed after about 210 steps, not 24, and mostly while the session is idle | [Run locally](live/README.md#run-locally-with-ninfer) |
| 40 ms wait | The Linux client lets the screen redraw after an action before it takes the next screenshot. It counts in the OSWorld-50 times and in the last Aim Trainer column. The latency of one turn leaves it out | [Why](live/README.md#the-40-ms-wait-after-each-action) |
| Thinking limit | `{"max_thinking":400}` ends a thought after 400 tokens. Off by default, see the results | [Run locally](live/README.md#run-locally-with-ninfer) |
| OSWorld-50 | Scripts that run the benchmark on this machine, with fast screenshots and input | [tools/osworld](tools/osworld/README.md) |

ninfer needs changes too: the route `/v1/chat/serialized` and, for the thinking limit, the field `thinking_budget` in it. They are on the branch `flashcua-live` of [our fork](https://github.com/enie123/ninfer/tree/flashcua-live).

### OSWorld-50

50 desktop tasks from [CUA-Speedrun](https://github.com/cua-speedrun/cua-speedrun) 0.3.14, with three full runs for each of our columns:

| | B300, published | 1920×1088 | 1920×1088, thinking limit 400 | 1280×736 |
| --- | ---: | ---: | ---: | ---: |
| Average score | 75.8% | 73.6% | 71.6% | 67.0% |
| Score of each run | one run | 75.6, 75.6, 69.6 | 69.6, 65.6, 79.6 | 63.8, 71.6, 65.6 |
| Tasks passed | 37 of 50 | 105 of 150 | 102 of 150 | 96 of 150 |
| Median time | 6.4 s | 12.7 s | 14.0 s | 11.0 s |
| Mean time | 16.1 s | 39.1 s | 33.3 s | 46.5 s |
| Median and mean steps | 11 and 22.9 | 17 and 30.6 | 19 and 38.2 | 19 and 39.5 |
| Stopped at our limit of 5 minutes | not published | 7 | 2 | 14 |

- **Score:** at 1920×1088 we see no difference from the published result, but 50 tasks could not show a small one. The uncertainty of our 73.6% is about 10 points either way.
- **Time:** a typical task takes about twice as long as on the B300, and the average is 2.4 times as long.
- **Thinking limit:** without it, 342 answers in 150 tasks thought up to the 1,500-token maximum and then did nothing. The limit ends that, but the model then takes about a quarter more steps. The differences in score and time are within chance, so it stays off.
- **1280×736:** the first token comes after 85 ms, not 189 ms, but tasks do not get reliably faster. Spreadsheets suffer most: 12 of 30 passed, against 18 of 30 at 1920×1088. All other tasks passed about as often (84 and 87 of 120). The differences in total score (-6.7 points, 95% interval -16.0 to +2.8) and time are within chance.
- **Conditions differed a little.** The last two columns use a faster PNG packer, which saves about 25 ms for each screenshot. Runs 2 and 3 at 1280×736 shared the machine with other work and used a 4 GiB model cache, not 6 GiB. The model's own speed was about the same as in run 1 (474 and 527 tokens/s against 495).
- **Do not read these as leaderboard results.** Our copy of the benchmark has faster input and screenshots, two corrections to its setup and a limit of five minutes for a task. [What differs](tools/osworld/README.md#what-differs-from-the-published-run).

**Why ours takes longer.** Average time for a task in the three runs at 1920×1088 without the limit:

| Stage | Seconds | Share |
| --- | ---: | ---: |
| Writing tokens, 93% of them thinking | 21.7 | 56% |
| Waiting for the first token: reading the screenshot | 9.2 | 24% |
| Carrying out the actions | 3.6 | 9% |
| Taking and sending screenshots | 2.5 | 6% |
| Waiting for the next picture, with the 40 ms | 1.6 | 4% |
| Start and end | 0.5 | 1% |

Most of the gap is the speed of the GPU. The B300 is published with 1,019 tokens/s and 44.7 ms to the first token. We measured 470 tokens/s and 189 ms. With their speeds, our recorded answers would have taken 6.4 s in the median and 20.1 s on average. That is a calculation, not a run. It does not explain everything: our tasks take more steps, and the tokens of the published run are not known.

### Latency of one turn

Median from the screenshot to the finished click, on short turns:

| | B300, 1080p (published) | RTX 5090, 1920×1088 | RTX 5090, 1280×736 |
| --- | ---: | ---: | ---: |
| Reading the screenshot (vision and prefill) | 36 ms | 162 ms | 67 ms |
| Writing the answer | ~19 ms | 55 ms | 35 ms |
| Everything else | ~45 ms | 35 ms | 16 ms |
| **Total** | **~100 ms** | **252 ms** | **118 ms** |

The totals are sums of the stages. "Everything else" includes a network only on the B300. Before the route `/v1/chat/serialized` the totals were 289 and 144 ms. [All stages and how they were measured](docs/latency.md).

### Aim Trainer

58 games on the real page at 1280×736, in random order:

| | First local version | Fixed, without the 40 ms wait | Fixed, with the wait |
| --- | ---: | ---: | ---: |
| Games | 19 | 20 | 19 |
| Time per target, median | 374 ms | 326 ms | **165 ms** |
| 95% interval | 331–407 ms | 284–346 ms | 160–176 ms |

The 165 ms do not show that this fork is faster than the original with its 219 ms. That was measured on other hardware, and the post does not give the screen size or the connection. We also chose the 40 ms wait on this very page.

At 1080p the median is **279 ms** over 16 games, with the wait. 15 of them took 268 to 304 ms, and the first one took 449 ms. The screen was 1920×1080 and the pictures sent were 1920×1088. Five games at 1280×736, played in between as a check, had a median of 164 ms.

### Click accuracy and the cache format

Share of answers that hit a button on synthetic screens, by the format of ninfer's cache. Each figure is the average of four button sizes from 120×48 down to 16×16 pixels:

| Screen | `fp8` | `k8v4` | `nvfp4` |
| --- | ---: | ---: | ---: |
| 1280×736 | 89.8% | 90.7% | 88.6% |
| 1920×1088 | 93.8% | 94.2% | 91.1% |
| Context in 3.5 GiB, tokens | ~330,000 | ~414,000 | ~570,000 |

`k8v4` is as accurate as `fp8` and holds more context. `nvfp4` holds the most, but loses about 3 points at 1920×1088. [All sizes](live/README.md#run-locally-with-ninfer).

### Repeat the measurements

```bash
.venv/bin/python tools/check_ninfer.py --desktop          # accuracy and latency, about a minute
.venv/bin/python tools/ninfer_stages.py --log ninfer.log  # latency by stage
```

OSWorld-50 needs Docker and 60 GB of disk: [setup and runs](tools/osworld/README.md).

## Citation

If you use FlashCUA in your research, please cite the [blog post](https://cmu-l3.github.io/blog/2026/flashcua/).

```bibtex
@misc{aggarwal2026flashcua,
  title  = {{FlashCUA}: Turning Open-Source {VLMs} into Real-Time Computer-Use},
  author = {Aggarwal, Pranjal and Welleck, Sean},
  year   = {2026},
  url    = {https://cmu-l3.github.io/blog/2026/flashcua/}
}
```
