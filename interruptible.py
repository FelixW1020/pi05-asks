"""Change your mind while the robot is moving. One line around an openpi policy:

    policy = Interruptible(WebsocketClientPolicy(host, port))      # then use it as before

As long as the prompt stays the same it only passes things through. When the prompt changes while the arm is away from its start, it first returns moves that open
the hand, lift, and go back to the starting position and wrist angle; then the unchanged policy gets the new words. No training. Call reset() when a new episode begins.

Measured with pi0.5 in LIBERO-Goal, new order after 3 s, 45 pairs of tasks: 38 done with this line, 9 without it (try_interruptible.py).
Going back to the start is not new: Li et al., arXiv 2611.34280.
Made for LIBERO's Franka: state = position (3), axis-angle (3), fingers (2); action = small move (3), small turn (3), hand (-1 open, 1 closed). For another arm, write
its own `Arm` with the same three methods. On a real robot, check first that going straight back is safe and that a held object may be dropped."""
import math

import numpy as np


def _matrix(v):   # axis-angle to rotation matrix
    a = float(np.linalg.norm(v))
    if a < 1e-9: return np.eye(3)
    x, y, z = np.asarray(v, float) / a; k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def _axis_angle(m):
    a = math.acos(min(1.0, max(-1.0, (np.trace(m) - 1) / 2)))
    if a < 1e-6: return np.zeros(3)
    if a > math.pi - 1e-3: w, v = np.linalg.eigh(m); return v[:, int(np.argmax(w))] * a   # half a turn: either way round will do
    return a / (2 * math.sin(a)) * np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])


class LiberoArm:
    """Where the hand is, how far that is from a target, and a move towards it."""
    def pose(self, obs): s = np.asarray(obs["observation/state"], float); return s[:3].copy(), _matrix(s[3:6])
    def off(self, now, target): return float(np.linalg.norm(target[0] - now[0])), float(np.linalg.norm(_axis_angle(target[1] @ now[1].T)))
    def move(self, now, target, gain): return np.r_[np.clip((target[0] - now[0]) * 15 * gain, -1, 1), np.clip(_axis_angle(target[1] @ now[1].T) * 1.5 * gain, -1, 1), -1.0]


class Interruptible:
    def __init__(self, policy, arm=None, chunk=5, near=(0.02, 0.1), longest=60):
        self.policy, self.arm, self.chunk, self.near, self.longest = policy, arm or LiberoArm(), chunk, near, longest; self._clear()

    def _clear(self): self.home = self.prompt = None; self.left = 0

    def reset(self): self._clear(); getattr(self.policy, "reset", lambda: None)()

    @property
    def going_back(self): return self.left > 0

    def infer(self, obs):
        now = self.arm.pose(obs)
        if self.home is None: self.home, self.prompt = now, obs["prompt"]   # the first look of an episode is the start
        if obs["prompt"] != self.prompt: self.prompt, self.left, self.low = obs["prompt"], self.longest, True
        if self.left > 0:
            d, turn = self.arm.off(now, self.home)
            if d < self.near[0] and turn < self.near[1]: self.left = 0
            else:   # first up, then back; one look for `chunk` moves, so gently
                if now[0][2] > self.home[0][2] - 0.03 or self.longest - self.left >= 12: self.low = False
                goal = (np.array([now[0][0], now[0][1], self.home[0][2]]), self.home[1]) if self.low else self.home
                self.left = max(0, self.left - self.chunk); return {"actions": np.repeat(self.arm.move(now, goal, 0.6)[None], self.chunk, 0), "going_back": True}
        return self.policy.infer(obs)
