# FlashCUA on OSWorld-50

[CUA-Speedrun](https://github.com/cua-speedrun/cua-speedrun) runs 50 tasks of OSWorld in virtual desktops and measures score and time. These files connect FlashCUA with a local ninfer server to version 0.3.14, the one that was current when FlashCUA's own result was published.

```bash
tools/osworld/run.sh setup                      # once; needs 60 GB of disk while it prepares, 45 GB afterwards. With Docker, /dev/kvm, uv and /usr/bin/python3.12; no root
live/local.sh                                   # in another shell, see ../../live/README.md
tools/osworld/run.sh first                      # all 50 tasks, about 46 minutes and 10 GB; or: run.sh try gimp vlc
```

The container uses `.venv`, which must come from `/usr/bin/python3.12`, not from a Python that uv downloaded. The tasks' files are served at Docker's usual address `172.17.0.1:8899`. If your Docker has another one, set `OSWORLD_FILES`, for example to `10.0.0.1:8899`.

Options for a run, all off by default:

| Option | Effect |
|---|---|
| `FLASHCUA_OPTIONS='{"max_thinking":400}'` | Ends a thought after 400 tokens |
| `FLASHCUA_SIZE=1280x736` | Smaller screenshots for the model |
| `NORMAL_PNG=1` | Pillow's slow PNG, as in runs A to C |
| `NORMAL_IO=1` | The harness's own input and screenshots |

Do not use the ninfer server or edit `live/` during a run: the times would be wrong, and the code is loaded anew for each task.

## Results

RTX 5090, qwen4-35b-a3b, k8v4 cache, screenshots at 1920x1088, 2026-12-24. Three runs of the same code:

| | Run A | Run B | Run C | Together | Published (B300) |
|---|---|---|---|---|---|
| Average score | 75.6% | 75.6% | 69.6% | 73.6% | 75.8% |
| Passed | 36 | 36 | 33 | 35 of 50 on average | 37 of 50 |
| Median time | 14.7 s | 11.5 s | 12.2 s | 12.7 s | 6.4 s |
| Mean time | 43.7 s | 37.9 s | 35.7 s | 39.1 s | 16.1 s |

Later the same day, three more runs with each of two options. Both also have the faster PNG packing:

| | `max_thinking` 400, 1920x1088 | No limit, 1280x736 |
|---|---|---|
| Average score, each run | 69.6, 65.6, 79.6% | 63.8, 71.6, 65.6% |
| Average score, together | 71.6% | 67.0% |
| Passed | 102 of 150 | 96 of 150 |
| Median time | 14.0 s | 11.0 s |
| Mean time | 33.3 s | 46.5 s |

Neither option is reliably better or worse than runs A to C. During runs 2 and 3 at 1280x736 other work kept the machine busy (load 15 on average), and ninfer had a cache of 4 GiB, not 6 GiB.

With 50 tasks the score is uncertain by about 10 points either way (95%, tasks drawn anew: 64 to 83%), so the difference to the published score says nothing. A run before these scored 59.8%. It is left out because typed text was lost and delayed in it, which led to the corrections below.

Half of the time goes into the 17% of answers for which the model thinks for 400 tokens or more.

## What differs from the published run

It is not known how FlashCUA was connected to the benchmark there. Here:

- **Fast I/O.** The harness's own way costs about 0.85 s for an action and 0.4 s for a screenshot. The paper describes a fast one, which the harness has but cannot use. `fast_io.py` turns it on. `NORMAL_IO=1` runs without it.
- **Typing.** The fast keyboard lost characters in busy programs, and could take seconds for a line. Keys now go to the X server directly.
- **Screenshots pass through PNG.** The harness checks that each one is a valid PNG and keeps it, so that step cannot be left out. `fast_io.py` packs the same pixels faster, which takes about 11 ms in place of 44. `NORMAL_PNG=1` packs them as in runs A to C.
- **40 ms wait** after each action before the next screenshot, as always on Linux (`live/README.md`).
- **Five minutes for a task.** The benchmark allows 11 hours. In runs A to C two or three tasks each reached the limit.
- **Two corrections to the tasks' preparation**, without which desktops do not start here or start wrongly. They are described in `fast_io.py`.
- **Files from this machine.** The tasks' files come from a local copy. Live websites do not: tasks that need them can fail when the connection is bad.
- The model is told what the harness's own agents are told: the password, and that a task may be impossible.
