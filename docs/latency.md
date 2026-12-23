# Latency by stage: the original and the local ninfer profile

How long each stage of a turn takes, from screen capture to the finished click. The first column is the original FlashCUA system. The others are this repository's [local profile](../live/README.md#run-locally-with-ninfer) on one RTX 5090.

"Before" is the first design of the local profile: Chat Completions messages, with every screenshot sent again as JPEG in each request. "Now" is the route `/v1/chat/serialized` of ninfer's branch `flashcua-live`: text pieces, tokens of earlier answers, and screenshots by name.

| Stage (median ms) | Original: B300, 1080p | Ours before: 5090, 1080p | Ours now: 5090, 1080p | Ours before: 5090, 1280×736 | Ours now: 5090, 1280×736 | Saved at 1080p / 1280×736 | Why |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Capture and upload | ~25 | 6.6 | 6.6 | 3.3 | 3.3 | 0 / 0 | The original crosses a network. Here everything is on one machine |
| Prepare the request | not published | 9.0 | 2.8 | 5.0 | 1.8 | 6 / 3 | No JPEG encoding, no messages to build |
| Send, unpack, return the first text | not published | 18 | 0.8 | 9.9 | 0.7 | 17 / 9 | The request names old screenshots. New pixels go through shared memory |
| Prepare images and text in the server | not published | 20 | 7.2 | 14 | 1.5 | 13 / 12 | Prepared screenshots are found by name; answers are sent as tokens |
| Schedule in the server | not published | 12 | 13 | 5.0 | 2.7 | -1 / 2 | Not examined yet |
| **Request overhead, together** | ~2–9 (inferred) | **59** | **24** | **34** | **6.7** | **35 / 27** | **The stage that this work changed** |
| Vision encoder | 16 | 103 | 103 | 34 | 34 | 0 / 0 | Same model and pixels in both versions |
| Prefill | 20 | 59 | 59 | 33 | 33 | 0 / 0 | Same. In other sessions the old version sometimes needed a second pass, about 4 ms |
| Decode | ~19 | 56 | 55 | 35 | 35 | 1 / 0 | Same: answers of 25 to 30 tokens |
| Return and click | ~20 | 5.4 | 5.4 | 5.5 | 5.5 | 0 / 0 | The original crosses a network |
| **Capture to finished click** | **~100** | **289** | **252** | **144** | **118** | **37 / 27** |  |

At 1080p a turn now takes about 252 ms here, against about 100 ms on the B300. At 1280×736, the local default, it takes about 118 ms.

**Not in this table: the Linux client waits 40 ms after each action** before it takes the next screenshot, so that the screenshot shows what the action did. From one action to the next, add it to the total. [Why, and what it brings](../live/README.md#the-40-ms-wait-after-each-action).

- **Request overhead** fell from 59 to 24 ms at 1080p and from 34 to 7 ms at 1280×736. The GPU stages did not change.
- **About half of the remaining overhead at 1080p** is 13 ms between ninfer's preparation and the end of the prompt that is neither vision nor prefill. Its cause has not been examined.
- **What remains is mostly the GPU.** At 1080p, vision and prefill take 162 ms here and 36 ms on the B300. Vision accounts for most of that gap.
- **Capture, upload and return** are shorter here only because no network is involved.

## Where the numbers come from

**Original.** The stages are the rounded figures of the [FlashCUA blog post](https://cmu-l3.github.io/blog/2026/flashcua/), Figure 2: a single turn at 1080p on one B300. It has no row for request overhead. The range is inferred: the post's time to first token on the server is 44.7 ms, about 9 ms more than vision and prefill together. [DESIGN.md](../live/DESIGN.md) reports 39 to 41 ms for the same two stages at 16 and 21.5 ms, which leaves about 2 to 3 ms.

**Ours.** Each figure is the median of three sessions, and each session's figure is the median of its ordinary turns 24 to 47, late enough for a long history. Turns that make a batch of screenshots small are left out. The sessions alternated between both versions on the same ninfer build and were discarded if another user's request came in. Settings: Qwen4-35B-A3B, DFlash2 with 7 draft tokens, FP8 KV, low effort, synthetic screens.

- [ninfer_stages.py](../tools/ninfer_stages.py) measures everything except the first and last row. Vision and prefill come from ninfer's GPU counters.
- Capture and click were measured once, with the real client on a virtual X11 screen playing an aim trainer. This work does not touch them.
- Decode is the median over the answers of 25 to 30 tokens, the usual length of a short thought and a click: 57 to 209 answers per column, taken from ninfer's log. Comparing whole sessions would mislead, because the model thinks longer in some than in others. The blog does not say how many tokens its decode stage covers.
- The totals are sums of the stages, not measured medians.

## The sessions

Times in milliseconds. "Clicks" counts what the model did in the timed session. The button stays where it is after a wrong click, so one mistake is often counted several times.

| Session | Clicks | Prepare | Send, return | Server prepare | Schedule | Vision | Prefill | To first token | Answer (tokens) | To complete action | Request |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1280×736, now, 1 | 48 hits, 0 waits, 0 stops, 0 others | 1.9 | 0.7 | 1.6 | 2.8 | 33.8 | 33.6 | 75 | 30 (27) | 109 | 24 kB |
| 1280×736, now, 2 | 48 hits, 0 waits, 0 stops, 0 others | 1.8 | 6.6 | 1.2 | 2.6 | 33.7 | 33.3 | 80 | 22 (13) | 102 | 21 kB |
| 1280×736, now, 3 | 48 hits, 0 waits, 0 stops, 0 others | 1.8 | 0.6 | 1.5 | 2.7 | 33.7 | 33.3 | 74 | 29 (16) | 107 | 22 kB |
| 1280×736, before, 1 | 33 hits, 3 waits, 0 stops, 12 others | 4.8 | 10.3 | 13.4 | 5.0 | 33.9 | 33.3 | 102 | 40 (28) | 143 | 3,087 kB |
| 1280×736, before, 2 | 46 hits, 1 waits, 0 stops, 1 others | 5.2 | 9.9 | 14.1 | 5.1 | 33.7 | 33.3 | 103 | 35 (33) | 146 | 3,088 kB |
| 1280×736, before, 3 | 48 hits, 0 waits, 0 stops, 0 others | 5.0 | 9.5 | 13.6 | 4.2 | 33.7 | 33.2 | 101 | 52 (49) | 154 | 3,081 kB |
| 1920×1088, now, 1 | 48 hits, 0 waits, 0 stops, 0 others | 2.8 | 0.8 | 6.9 | 11.5 | 103.3 | 58.7 | 182 | 50 (28) | 241 | 25 kB |
| 1920×1088, now, 2 | 48 hits, 0 waits, 0 stops, 0 others | 2.8 | 0.8 | 7.2 | 15.4 | 103.4 | 58.6 | 189 | 51 (26) | 245 | 23 kB |
| 1920×1088, now, 3 | 48 hits, 0 waits, 0 stops, 0 others | 3.2 | 0.8 | 7.3 | 12.8 | 103.2 | 58.5 | 184 | 50 (25) | 240 | 23 kB |
| 1920×1088, before, 1 | 48 hits, 0 waits, 0 stops, 0 others | 18.9 | 24.4 | 40.0 | 19.0 | 103.3 | 60.0 | 286 | 53 (26) | 339 | 3,519 kB |
| 1920×1088, before, 2 | 45 hits, 2 waits, 0 stops, 1 others | 9.0 | 17.6 | 18.9 | 10.8 | 103.1 | 59.4 | 221 | 25 (13) | 249 | 3,507 kB |
| 1920×1088, before, 3 | 48 hits, 0 waits, 0 stops, 0 others | 8.4 | 11.3 | 20.5 | 11.5 | 103.0 | 58.5 | 214 | 64 (36) | 282 | 3,503 kB |
