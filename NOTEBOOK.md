# Notebook

## Where things stand
Design written 30 Dec 2026, before any run.

## The question
Failure alarms from pi0.5's action spread are published already (RESCUE, arXiv 2610.13516; Hide-and-Seek, 2605.30834), and they barely help
when the robot can only stop or retry. A person can do more than that: they can say what they meant. So: when an instruction is vague, do pi0.5's
planned actions show it, early enough for an answer to be of use?

Scene: LIBERO-Goal, one table, ten trained tasks. 52 sentences: the ten trained ones, 20 rewordings with one clear meaning, 22 vague ones that fit
two or more of the ten tasks. Which tasks a vague sentence fits is my own judgement, written in `said.py` before any run.

1. **probe** (520 episodes): what the robot does with each sentence; 16 action draws at every look during the first 40 steps (2 s), for the sentence itself
   and for each of the ten trained instructions from the same view.
2. **answer** (2,232 episodes): the vague sentence first, then the exact instruction at step 1, 5, 10, 15, 20, 30, 45 or 60, for every task it could have meant.

Signals to compare, all available before asking:
- spread of the draws;
- gap: how much closer the planned motion is to the nearest trained task's motion than to the second nearest;
- words only, no robot: how much closer the sentence is to its nearest trained instruction in pi0.5's own word vectors. **The robot signals have to beat this one.**
- time passed, and chance.

## What would count
- Vague told from clear (rewordings only, exact ones left out) with AUROC of at least 0.8, by sentence and not by episode, and better than words only.
- Main number: tasks gained per question asked, against the same number of questions asked at random.
- The shortlist: how often the meant task is among the two nearest ones, since that is what the robot would read out.

## Known limits
- 22 vague sentences are few; intervals are over sentences.
- The answer is always perfect and instant. A real person takes a second or two, about 20 to 40 steps.

## Log
**Probe run done (520 episodes, 30 Dec 06:07).** Exact sentences 98 of 100, rewordings 184 of 200. Given a vague sentence the robot nearly always does *something* it was trained on, with firm habits:
"move the bowl" goes on the plate 10 of 10, "do something with the stove" turns it on 10 of 10.

**The robot signal fails its own test.** Before the arm moves, distance from the planned motion to the nearest trained task's motion ("nearest") tells vague from reworded with AUROC 0.91
[0.81, 0.97]. Against the words-only signal named in the design (pi0.5's own word vectors, 0.81) the lead of 0.10 is not certain [-0.07, +0.27]. That opponent was weak, so stronger ones were added
*after* seeing the robot's numbers: MiniLM 0.93, bge-base 0.99 [0.96, 1.00], entropy of a chat model's yes/no answers (Qwen2.5-7B) 0.98. bge beats the robot signal by 0.08 [0.01, 0.18].
So for noticing a vague sentence, read the sentence; the robot adds nothing. Spread of the draws, the published kind of alarm, is the worst signal here (0.65).
Why the robot signal misses: where it has a habit, its plan looks exactly like a trained task (every bowl sentence scores as low as a clear one). It is confident and wrong.
The chat model's shortlist is better too: the task meant is among its first two 74 % of the time (most possible 74 %), the robot's 49 %.

**Mid-task corrections (960 episodes, run for `pi05-voice`).** Told task A, then task B at step s; success on B over 30 task pairs. Straight on: 92 % at step 10, 32 at 25, 27 at 50, 14 at 75.
If the arm first opens its hand, lifts and goes back to its start position (45 steps, 2.25 s): 91, 82, 70, 52. This was planned as a side question, so it gets its own confirmation below.
Published numbers in the same scenes with the same model: DeRail (2611.28803) 34 % at step 25, 44 with its method; Causeway (2609.30913) 30 % at step 30, 61 with its method. Their protocols
differ from mine in details. Backing off to the start is not tested in either, nor in Talk2Switch (2612.37610) or Heed (2611.41246) (read 30 Dec, two of them partly through summaries).

## Second round, written 30 Dec 11:35, before any of it ran
The first round moved the question from "can the robot tell?" (no, the text can) to "what should it do?". Three runs, lists in `more.py`:

1. **backoff** (1,440 episodes): all 90 ordered task pairs, start positions 10 and 11 (never used for corrections), corrected at step 25 and 60. Four ways: straight on; hand opens in place;
   hand opens and rises to starting height; the same and back to the start. All get 45 steps for this and 300 more; straight on gets 345. *Confirmed* if back-to-start beats straight on
   by at least 20 points with the 95 % interval over task pairs above zero, at both steps. The two in between show which part matters.
2. **clear** (400 episodes): 40 new sentences, harder than the first 20, each with one clear meaning. Text cannot show that a clear sentence will go wrong, the robot's plan might. Signals at step 0 against
   failure: nearest, gap, votes, and *two opinions* (the plan looks like another trained task than the one a chat model reads in the sentence). *Counts* if AUROC is at least 0.8 and the interval of its lead
   over the best text signal, over sentences, is above zero. Also: what if every sentence is first rewritten into the trained instruction the chat model picks?
3. **late** (279 episodes): vague sentence, answer at step 30, back to the start first. Compared with the same episodes without backing off.

**The 40 harder sentences correct the first round (30 Dec 12:05, robot episodes still running).** A chat model and bge both name the right task for 40 of 40. But bge's distance, 0.99 on the first 20 rewordings, was
mostly measuring unusual wording: with the demo's cut of 0.905 the arm would ask about 27 of these 40 clear sentences. See the table of the text signals against the harder set below.
*Own mistakes:* importing `jobs.py` made a folder named after the first argument, which blocked a results file; Hugging Face limited the machine's requests, so stored models are now used offline.

**clear, done 30 Dec 12:28 (400 episodes, no errors).** Robot right 74 %, another trained task done instead 22 %. Worst: everything about pushing the plate (10 to 30 %), "the second drawer down needs to be open" (20 %).
- *Two opinions passes the mark set beforehand:* the share of the 16 draws that look like another task than the one the chat model reads predicts failure with AUROC 0.90 [0.85, 0.94], before the arm moves; lead over the best
  text signal +0.28 [+0.15, +0.42]. The robot's plan alone does not pass: gap 0.76, nearest 0.72, votes 0.67.
- *The cure is simpler than the alarm:* the chat model picks the right trained instruction for 40 of 40, and that instruction from the same starts works 98 % of the time instead of 74. Both need the list of known tasks.
- For telling vague from clear, the robot's "nearest" falls from 0.91 to 0.65 on this harder set, as bge's distance does (0.99 to 0.72). The chat model's entropy holds best (0.98 to 0.90).

**late, done 12:41 (279 episodes).** Answer after 1.5 s: straight on 60 %, back to the start first 88 %, difference +27 [17, 37] over sentences.

**backoff, done 14:11 (1,440 episodes, no errors).** *Confirmed by the rule above.* Straight / open / lift / back to start: step 25 36 / 31 / 48 / 86 %, step 60 26 / 32 / 40 / 69 %. Back to start minus straight on: +51 [41, 61]
and +43 [34, 53]. Opening the hand alone: -5 [-11, +1] and +6 [-2, +13], so nothing. Rising helps some, the return does most. It fails most after "wine bottle on the rack" (28 to 31 %) and "open the middle
drawer" (17 to 39 %); why was not looked into. Two kinds of GPU shared this run; the few episodes played on both ended differently in 3 of 20 cases (answer run 2 of 17, this run 1 of 3).

**Correction, 30 Dec 15:50: the back-off fix was already published.** Before posting, a wider search found arXiv 2611.34280 (Wuhan University and others, 25 Nov 2026). Its "retreat-and-restart" row is the same move: pi0.5 in
LIBERO-Goal 25.0 to 97.9 % at step 20 and 14.6 to 89.6 % at step 40, 48 trials over 6 pairs. My earlier statement that it was not tested came from reading only four papers that I already knew. Main text of that paper read word for
word, the details of its retreat only through a summary. DeRail and Causeway, read again: neither tests it. *Lesson:* search for the fix itself, not only for papers on the problem, before running a confirmation.

**Video, 30 Dec 15:55.** `film.py` replays an episode, keeps its motion 60 times a second and renders it afterwards in high resolution; `make_video.py` puts two pairs together. Four runs from the back-off test were played again for it:
all ended as counted (straight on fails, back to the start works). One differs on the way: carrying on to the stove, the arm turned it on in the counted run and did not manage to here. The two pairs were picked because they are easy to
see, not at random.

## Third round, written 30 Dec 16:06, before any of it ran: undo only as far as needed
Going all the way back works but always costs 2.25 s, and it drops what the hand holds on the spot. Better, perhaps: play the arm's own last movements backwards, put a held object down where it was taken, and stop as soon as the
new words count again. *The rule:* from the same view, ask pi0.5 for its plan under the old and under the new instruction. While the two plans are the same, the words are being ignored; go on backing up. When they differ, stop. This needs
no training and only the two instructions.

**Known already (searched first this time):** Backtrack (arXiv 2610.32941) plays the commands of a frozen policy backwards, hand included, when a trained head predicts failure, and stops when that head is content (for pi0.5: always 50
steps). It reports no change of instruction. Rewind-IL (2604.16683) restarts from a stored checkpoint. 2612.32277 finds that pi0.5 follows 24 % of early and 11 % of late switches in LIBERO kitchens, and offers no fix. I found nobody who
uses the plans under the old and new words as the rule for when to stop. That is what a few searches showed, not proof.

1. **Pilot** (450 episodes): 45 of the 90 task pairs (drawn with a fixed seed), start 10, new order at step 25 or 60, undo 0, 25, 50, 75 or 100 % of the way. At the point where pi0.5 takes over again, its plans for all ten instructions are
   saved. From this the rule's threshold is chosen, and it is checked whether the signal predicts success at all. *If it does not (AUROC under 0.65 over episodes), the rule is dropped and the best fixed share is used instead.*
2. **Confirmation** (720 episodes): the other 45 pairs, starts 12 and 13, never used. Straight on / back to the start / full undo / undo by the rule. Everyone gets 345 steps after the new order.
   *Counts as better than going back to the start* if, at both steps, (a) it beats straight on by at least 20 points, interval above zero; (b) the lower end of its interval against back-to-start is not under -10 points; and (c) where both
   succeed, it is done sooner, interval below zero. Intervals over task pairs.

**Building it, 30 Dec 16:10.** The first undo chased its path at double speed and then waited for the arm: 55 to 62 steps, slower than going straight home (45). Now it steers for a point 6 cm ahead on the path: 30 to 49. Seen on video: the
bowl is carried back, set down where it was, and the new task works from there. On the four trial episodes one ended differently from run to run, so single episodes say little.

**Pilot, done 30 Dec 16:46 (450 episodes, no errors).** 45 pairs, start 10. Straight on and back-to-start are from the second round, same pairs and start.

| new order at | straight on | back to start | undo 0 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|---|---|
| step 25 | 36 | 84 | 38 | 56 | 78 | 93 | **100** |
| step 60 | 31 | 73 | 33 | 29 | 33 | 51 | **100** |

*The rule for stopping early does not pay.* Its signal does predict success (AUROC 0.75, over the 0.65 set beforehand), but no threshold comes near the full undo: at the strictest one tried 89 and 91 %, for 3 steps saved. Going part of the way
back is worse than expected, most of all after 3 s: the last quarter of the way takes success from 51 to 100 %.

**Change of plan, written 16:47 before the confirmation starts.**
- The early stop is dropped although its signal passed, because the pilot shows nothing to gain. **Full undo is now what is being tested.**
- My back-to-start only brings the hand's position back, not its angle, and drops what it holds. The undo restores both. To be fair, a stronger back-to-start is added in the free place: position *and* angle ("homepose"), still dropping the object.
- 720 episodes: the 45 unused pairs, starts 12 and 13, straight / home / homepose / undo. *Counts as better than going back* if, at both steps, undo (a) beats straight on by at least 20 points, interval above zero; (b) is not worse than
  homepose by more than 10 points at the lower end of the interval; (c) is done sooner than homepose where both succeed, interval below zero. "More successful" is only said where the interval against homepose is above zero.
- Extra, only to look: new order at step 100, when the first task is often finished or nearly so (135 episodes, start 12, straight / homepose / undo).

**Confirmation, done 30 Dec 17:38 (720 + 135 episodes, no errors).** 45 unused pairs, two new starts each, success in %, intervals over pairs.

| new order at | straight on | position only ("home") | position and angle ("homepose") | undo | undo minus homepose | done sooner than homepose |
|---|---|---|---|---|---|---|
| step 25 | 29 | 82 | 97 | 93 | -3 [-11, +3] | 23 steps [17, 28] |
| step 60 | 20 | 57 | 91 | 93 | +2 [-4, +10] | 10 steps [6, 16] |
| step 100 (45 episodes a way, only to look) | 16 | - | 82 | 82 | 0 [-9, +9] | -2 [-9, +5], no gain |

- **The undo misses the mark set beforehand, narrowly.** (a) and (c) hold at both steps; (b) fails at step 25, where the interval reaches -11 and -10 was allowed. So: about as successful as going straight back to the full starting pose, and 0.5
  to 1.2 s sooner, but "not worse" is not shown at 1.25 s. The pilot's 90 of 90 became 168 of 180 on new pairs.
- **What made the pilot look so good was my weak opponent.** Turning the hand back to its starting *angle*, and not only its position, is worth +14 points [3, 27] at step 25 and +34 [22, 47] at step 60. It was put in for fairness and was not
  the question beforehand; the comparison was on unused pairs all the same. The second round's "back to the start" (86 and 69 %) was therefore the weaker move; Li et al.'s 98 and 90 % fit the full pose.
- Putting the held object back brings nothing measurable here: homepose drops it and does as well.
- At step 100 the undo fails mostly where the first task was already finished (5 of 8), and it takes longer.

**Second video, 30 Dec 17:50** (`make_video2.py`): one pair, three ways. Of three pairs filmed, one replayed differently (position only worked on "bowl on the stove, then wine bottle on the rack"), so it is not shown as a failure. The one shown
was picked because the tilted wrist is easy to see, not at random.

**The one line, 30 Dec 19:45** (`interruptible.py`, `try_interruptible.py`). Goal: anyone's openpi loop, unchanged, with one line around the policy. 45 pairs of the last test, start 14 (used for the first time), new order at step 60, openpi's rhythm
(one look, five moves). With the line 38 of 45, without 9 of 45; difference 64 points [49, 78], resampling pairs. Less than the 91 % of the third round, where the way back was steered at every step instead of every fifth. Median way back 35 moves.


**The one line on openpi's own server, 30 Dec 20:24** (`stock.sh`: `scripts/serve_policy.py --env LIBERO`, commit 215abfb, not changed). Same 45 pairs and start: with the line 36 of 45, without 11 of 45, difference 56 points [38, 71]. No errors in 90 runs.
openpi's server draws its own noise, so single pairs differ from the run on my server; the totals agree. This is a check that the line works there, not a second independent sample: the pairs and the start are the same.

**Video of the one line, 30 Dec 22:30** (`film_line.py`, `redraw.py`, `make_video3.py`, docs/one-line.mp4). Three of the pairs where plain pi0.5 fails and the line succeeds, picked for that; openpi's own server, true speed. Of five pairs filmed again,
plain pi0.5 did one this time (cream cheese, then the stove), so that one is not shown. The numbers at the end are the full 45 pairs.
