# When should a robot ask, and what should it do with the answer?

Physical Intelligence's open robot model [pi0.5](https://github.com/Physical-Intelligence/openpi) always does *something*. Told to "move the bowl", it puts it on the plate 10 times out of 10 and never wonders
whether you meant the stove. This project tests what helps: 4,871 simulated episodes in LIBERO-Goal, a scene with one table and ten trained tasks, where only the instruction says what to do.
Nothing here needs training.

**1. If the task changes, go back to the start first.** Told a new task after 1.25 s, pi0.5 does it 36 % of the time. If the arm first opens its hand, rises and returns to where it began, 86 %.
Opening the hand alone does nothing. All 90 pairs of tasks, pass mark written down before the run (at least 20 points better).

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
- Mid-task changes have been studied with the same model and scenes: [DeRail](https://arxiv.org/abs/2611.28803) (34 % to 44 % at 1.25 s), [Causeway](https://arxiv.org/abs/2609.30913) (30 % to 61 % at 1.5 s). Their protocols differ
  in details, so compare the size, not the points. Neither tests going back to the start, nor do [Talk2Switch](https://arxiv.org/abs/2612.37610) and [Heed](https://arxiv.org/abs/2611.41246), as far as I could find.

## Run it
Linux, NVIDIA GPU with 24 GB (used: L40S and L4). `setup.sh sim` installs everything; `jobs.py` and `more.py` write the episode lists; `up.sh` starts pi0.5; `queue.sh probe answer clear late backoff` plays them.
`signals.py`, `words.py`, `compare.py`, `clear.py`, `answers.py`, `late.py` and `backoff.py` give the numbers, `plots.py` the charts. Compact results are in `results/`.
`NOTEBOOK.md` has both designs as written before their runs, and what went wrong.
