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
