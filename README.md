# Change your mind while the robot is moving: one line for pi0.5

[pi0.5](https://github.com/Physical-Intelligence/openpi), Physical Intelligence's open robot model, gets lost when its instruction changes in the middle of a move. This line fixes most of that, without training:

```python
from interruptible import Interruptible

policy = Interruptible(WebsocketClientPolicy(host, port))   # the rest of your openpi loop stays as it is
```

![The same order, changed after 3 seconds: pi0.5 above, pi0.5 with the line below](docs/one-line.gif)

*One of three examples in the [full video](docs/one-line.mp4), at normal speed. They were picked to show the difference; the table has every try.*

| New instruction 3 s into a move | openpi's own server, unchanged | my server |
|---|---|---|
| pi0.5 as it is | 11 of 45 (24 %) | 9 of 45 (20 %) |
| **with the line** | **36 of 45 (80 %)** | **38 of 45 (84 %)** |

When the prompt changes, the arm opens its hand, goes back to the position and wrist angle it started from (about 2 s), and only then does pi0.5 get the new words. Copy [`interruptible.py`](interruptible.py), 60 lines that need only numpy.
It is written for LIBERO's Franka; for another arm, write three small methods. **On a real robot, check first that going straight back is safe and that a held object may be dropped.** Tried in simulation only.

(The same 45 pairs of the ten LIBERO-Goal tasks both times, one start each, in openpi's own rhythm of one look and five moves. On openpi's server the gain is 56 points, 95 % interval 38 to 71; on mine 64, 49 to 78.
Going back costs about 2 s. `stock.sh` repeats the first column.)

Going back to the start is [not a new idea](#what-was-known-before); this makes it one line. The rest of this page is the study behind it.

# When should a robot ask, and what should it do with the answer?

pi0.5 always does *something*. Told to "move the bowl", it puts it on the plate 10 times out of 10 and never wonders
whether you meant the stove. This project tests what helps: 6,356 simulated episodes in LIBERO-Goal, a scene with one table and ten trained tasks, where only the instruction says what to do.
Nothing here needs training.

**1. If the task changes, go back to the start first.** Told a new task after 1.25 s, pi0.5 does it 36 % of the time. If the arm first opens its hand, rises and returns to where it began, 86 %.
Opening the hand alone does nothing. All 90 pairs of tasks, pass mark written down before the run (at least 20 points better).

**So pi0.5 can follow the new order, but struggles to start it from the middle of a move.** Same model, same words; only where the arm starts from has changed. It is not simply finishing the old task either: of the 116 misses, it completed
the old task in 41 and neither task in 75. Going back also resets what the cameras see, so this does not separate the arm's position from its view.

**The hand's angle matters too.** The return above only brings back the hand's position. On 45 pairs not used before, two starts each, turning the hand back to its starting angle as well does much better, most of all after a longer move:

| new task after | carry straight on | back to position | back to position and angle | undo own movements |
|---|---|---|---|---|
| 1.25 s | 29 % | 82 % | **97 %** | 93 % |
| 3 s | 20 % | 57 % | **91 %** | 93 % |

"Undo" plays the arm's own movements backwards and puts a held object down where it was taken. It does about as well as going straight back and finishes 0.5 to 1.2 s sooner, but it narrowly missed the mark set beforehand
(not more than 10 points worse, with certainty, at 1.25 s: the interval is -11 to +3). Stopping the undo early, once the plans under the old and new words differ, did not pay off.

![Straight on above, back to the start below](docs/back-to-start.gif)

![Changing the task halfway](docs/backoff.png)

**2. Ask before moving.** An answer within half a second still works 93 % of the time. After one second a third of the tasks are lost, unless the arm backs off.

![When the answer arrives](docs/answers.png)

**3. Rewrite the sentence before the robot sees it.** On 40 clear but unusual sentences ("scoot the plate along the table to the front edge of the stove") pi0.5 is right 74 % of the time. A small chat model (Qwen2.5-7B) picks the
trained instruction that was meant for all 40, and that instruction works 98 % of the time.

**4. Two opinions warn of trouble before the arm moves.** Compare the task the chat model reads in the sentence with the task the robot's planned motion looks like. When they agree the robot is right
95 % of the time, when they differ 35 % (AUROC 0.90, 0.85 to 0.94, on those 40 sentences, against about 0.6 for the text alone and 0.76 for the best signal from the robot alone).

**What did not work:** noticing a *vague* sentence from the robot's own plans. How much its samples disagree, the usual kind of alarm, scores 0.65. Another signal looked good on easy sentences (0.91) and fell to 0.65 on harder ones.
Where the robot has a habit it is confident and wrong. The chat model alone does better (0.98 easy, 0.90 harder).

## Limits
- One simulated scene, one checkpoint (`pi05_libero`). Not tried on a real arm; there "back to the start" also has to be safe, and things may be dropped on the way.
- Backing off costs up to 2.25 s. It cannot undo what is done: after "open the middle drawer" or "wine bottle on the rack" it still fails 6 or 7 times out of 10.
- 3 and 4 need the list of tasks the robot knows.
- 22 vague and 60 reworded sentences, all written by one author, who also decided what each could mean. Answers are perfect and instant.

## What was known before
**Going back to the start is not my idea, nor new.** [Li et al., November 2026](https://arxiv.org/abs/2611.34280) test the same scripted return with pi0.5 in LIBERO-Goal: 25 % to 98 % when the task changes at step 20, 15 % to 90 % at step 40
(6 task pairs, 48 trials). I found that paper after my runs. This repository repeats the result on all 90 task pairs, splits the move into its parts (the hand alone does nothing, the return does most), and applies it to
late answers. Others change the policy or steer it instead: [DeRail](https://arxiv.org/abs/2611.28803), [Causeway](https://arxiv.org/abs/2609.30913), [Talk2Switch](https://arxiv.org/abs/2612.37610) (which also rewrites
instructions into trained wording) and [SwitchVLA](https://arxiv.org/abs/2506.03574). I have not searched as thoroughly for earlier work on points 2 and 4.

[Backtrack](https://arxiv.org/abs/2610.32941) already plays a frozen policy's movements backwards, hand included, after a failure predicted by a trained head.

## Run it
Linux, NVIDIA GPU with 24 GB (used: L40S and L4). `setup.sh sim` installs everything; `jobs.py` and `more.py` write the episode lists; `up.sh` starts pi0.5; `queue.sh probe answer clear late backoff` plays them.
`try_interruptible.py` tests the one line, `stock.sh` does it on openpi's own server, and `film_line.py`, `redraw.py` and `make_video3.py` make its video. `signals.py`, `words.py`, `compare.py`, `clear.py`, `answers.py`, `late.py` and `backoff.py` give the numbers, `plots.py` the charts. Compact results are in `results/`.
`NOTEBOOK.md` has both designs as written before their runs, and what went wrong.
