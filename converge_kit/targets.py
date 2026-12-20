"""What is predicted at step t, and which steps are scored (steps: see steps.py).

Task 1: the blockage class of camera frame t + horizon (6 frames = 500 ms).
Task 2: the serving beam at step t + horizon, i.e. the beam of the newest SRS of that step
        (6 beam updates = 12 SRS = 480 ms), as a position 0-5 in BEAM_IDS order.

A step is scored if t >= warmup_steps, t + horizon is inside the recording and the target exists
(Task 1: the frame's state is a scored state of the chosen class set).
Targets are -1 at steps that are not scored.
"""
import numpy as np

from .config import BEAM_POS, TASK1_STATE_TO_CLASS
from .steps import timeline


def scored_window(n_steps, cfg):
    t = np.arange(n_steps)
    return (t >= cfg.warmup_steps) & (t + cfg.horizon_steps < n_steps)


def shift(a, k, fill=-1):
    """out[t] = a[t + k], fill past the end."""
    out = np.full_like(a, fill)
    out[: max(len(a) - k, 0)] = a[k:]
    return out


def state_classes(states, cfg):
    """Class index of each frame's state (-1 if that state is not scored)."""
    m = TASK1_STATE_TO_CLASS[cfg.task1_classes]
    return np.array([m.get(s, -1) for s in states], np.int64)


def task1_targets(rec, cfg):
    if rec.states is None:
        raise ValueError(f"{rec.session_id}: no labels")
    y = shift(state_classes(rec.states, cfg), cfg.horizon_steps)
    return np.where(scored_window(rec.n_frames, cfg), y, -1)


def beam_positions_at_steps(rec):
    """Task 2: serving beam at each step (beam of the step's newest SRS), as a position 0-5."""
    tl = timeline(rec, 2)
    b = rec.beam_srs[tl.srs[:, -1]]
    return np.array([BEAM_POS[x] for x in b], np.int64)


def task2_targets(rec, cfg):
    tl = timeline(rec, 2)
    y = shift(beam_positions_at_steps(rec), cfg.horizon_steps)
    return np.where(scored_window(tl.n, cfg), y, -1)


def targets(rec, task, cfg):
    return task1_targets(rec, cfg) if task == 1 else task2_targets(rec, cfg)
