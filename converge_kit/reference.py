"""Reference predictions that need no learning (one value per step).

Task 2, two most frequent beams: the same two beams at every step, the two most frequent Task 2
targets of the training data (TASK2_FREQUENT_BEAMS; check_reference recomputes them).

Task 2, current + previous beam (NOT a valid model): first choice = the serving beam now (newest SRS
of the step), second = the beam served before the current one. Before the first change the second
choice repeats the first (one guess only). Task 2 models do not get the serving beam, so this only
shows how far keeping the current beam would go.

Task 1, always none: predicts "none" everywhere.
Task 1, current label (NOT a valid model): predicts the label of frame t for frame t + horizon.
It uses the hidden label of the current frame, so it only shows how much the state changes
within the horizon.
"""
import numpy as np

from .config import BEAM_IDS, BEAM_POS, N_BEAMS
from .steps import timeline
from .targets import state_classes

# the two most frequent Task 2 targets of the training recordings, first the more frequent one
TASK2_FREQUENT_BEAMS = (65, 34)


def frequent_beams(targets):
    """Beam IDs of the two most frequent values of Task 2 targets (positions, -1 = not scored)."""
    y = np.concatenate(targets)
    cnt = np.bincount(y[y >= 0], minlength=N_BEAMS)
    order = np.argsort(-cnt, kind="stable")
    return tuple(BEAM_IDS[i] for i in order[:2])


def task2_frequent(rec, beams=TASK2_FREQUENT_BEAMS):
    """first, second: beam positions per Task 2 step, the same at every step."""
    n = timeline(rec, 2).n
    return np.full(n, BEAM_POS[beams[0]], np.int64), np.full(n, BEAM_POS[beams[1]], np.int64)


def previous_other(beams):
    """For each SRS, the beam served before the current run of equal beams (or the current beam)."""
    out = np.empty_like(beams)
    prev = None
    for i, b in enumerate(beams):
        if i and b != beams[i - 1]:
            prev = beams[i - 1]
        out[i] = b if prev is None else prev
    return out


def task2_current_previous(rec):
    """first, second: beam positions per Task 2 step. Uses the serving beam, which Task 2 models
    do not get: NOT a valid model."""
    last = timeline(rec, 2).srs[:, -1]
    pos = np.vectorize(BEAM_POS.get, otypes=[np.int64])
    return pos(rec.beam_srs[last]), pos(previous_other(rec.beam_srs)[last])


def task1_always_none(rec, cfg):
    return np.zeros(rec.n_frames, np.int64)


def task1_current_label(rec, cfg):
    """Class of the current frame's label (-1 where that label is not a scored state)."""
    return state_classes(rec.states, cfg)
