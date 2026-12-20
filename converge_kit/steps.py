"""What the model may see at each step, and in which form. The two tasks have different steps.

Task 1: one step = one camera frame (every 83.3 ms). Step t is at the capture time of frame t and
  gives frame t and the SRS that arrived after frame t-1 and at or before frame t (gNB time <= capture
  time): 2 or 3 of them, at most MAX_SRS_PER_STEP, oldest first, padded with zeros.

Task 2: one step = one beam update (every 80 ms). The SRS come exactly every 40 ms and the gNB changes
  the receive beam at most every second SRS, so the beam is a sequence with one value per 80 ms.
  Step k gives SRS 2k and 2k+1 of the recording (always both) and the newest camera frame captured at
  or before the time of SRS 2k+1, which is the step time t. Frames come every 83.3 ms, so about 4 % of
  the steps get the same frame as the step before. A last SRS without a partner is not used.

Anything older the model must keep in its own state (see interface.py).
"""
from typing import NamedTuple

import numpy as np

from .config import MAX_SRS_PER_STEP, N_RX, N_SUBCARRIERS, SRS_PER_BEAM_STEP


class Timeline(NamedTuple):
    """The steps of one recording for one task."""
    t: np.ndarray        # float64 [N]     step time (Task 1: frame capture time; Task 2: time of the newest SRS)
    srs: np.ndarray      # int64 [N, K]    SRS indices of each step, oldest first, -1 = empty slot
    mask: np.ndarray     # float32 [N, K]  1 for a real SRS, 0 for an empty slot
    frame: np.ndarray    # int64 [N]       newest frame captured at or before t (-1: none yet)

    @property
    def n(self):
        return len(self.t)


def srs_slots(t_srs, t_frame, max_srs=MAX_SRS_PER_STEP):
    """Task 1: which SRS belong to which frame step.

    Returns
    -------
    idx  : int64 [F, max_srs]   SRS indices, oldest first, -1 = empty slot
    mask : float32 [F, max_srs] 1 for a real SRS, 0 for an empty slot
    n_dropped : int             SRS that did not fit (more than max_srs since the last frame); 0 in our data
    """
    end = np.searchsorted(t_srs, t_frame, side="right")        # SRS with t <= t_frame[i] are [0, end[i])
    start = np.r_[0, end[:-1]]
    idx = np.full((len(t_frame), max_srs), -1, np.int64)
    n_dropped = 0
    for i, (a, b) in enumerate(zip(start, end)):
        if b - a > max_srs:                                     # keep the newest ones
            n_dropped += b - a - max_srs
            a = b - max_srs
        idx[i, : b - a] = np.arange(a, b)
    return idx, (idx >= 0).astype(np.float32), n_dropped


def frame_timeline(t_srs, t_frame):
    idx, mask, _ = srs_slots(t_srs, t_frame)
    return Timeline(np.asarray(t_frame, np.float64), idx, mask, np.arange(len(t_frame), dtype=np.int64))


def beam_timeline(t_srs, t_frame):
    n = len(t_srs) // SRS_PER_BEAM_STEP
    idx = np.arange(n * SRS_PER_BEAM_STEP, dtype=np.int64).reshape(n, SRS_PER_BEAM_STEP)
    t = np.asarray(t_srs, np.float64)[idx[:, -1]]
    frame = np.searchsorted(t_frame, t, side="right") - 1
    return Timeline(t, idx, np.ones(idx.shape, np.float32), frame.astype(np.int64))


def timeline(rec, task):
    """Steps of a recording for Task 1 (camera frames) or Task 2 (beam updates); cached on the recording."""
    cache = rec.__dict__.setdefault("_timelines", {})
    if task not in cache:
        cache[task] = (frame_timeline if task == 1 else beam_timeline)(rec.t_srs, rec.t_frame)
    return cache[task]


def beam_at(t_srs, beam_srs, t):
    """Serving beam ID at the times t: beam of the newest SRS at or before t (-1 if none yet)."""
    last = np.searchsorted(t_srs, t, side="right") - 1
    return np.where(last >= 0, beam_srs[np.maximum(last, 0)], -1)


def srs_tensor(H, idx_row):
    """SRS input of one step: float32 [len(idx_row), 2, 1024, 2] (last axis = real, imag), zeros in empty slots."""
    out = np.zeros((len(idx_row), N_RX, N_SUBCARRIERS, 2), np.float32)
    for k, j in enumerate(idx_row):
        if j >= 0:
            out[k, ..., 0] = H[j].real
            out[k, ..., 1] = H[j].imag
    return out


def step_inputs(rec, tl, k, need):
    """Inputs of step k of timeline tl for a model that declares the input names in `need`
    (see interface.step_input_spec). Before the first frame (never in our data) the images are zeros."""
    from .config import FRAME_H, FRAME_W
    f = int(tl.frame[k])
    x = {}
    if "rgb" in need:
        x["rgb"] = rec.color(f) if f >= 0 else np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    if "disparity" in need:
        x["disparity"] = rec.disparity(f) if f >= 0 else np.zeros((FRAME_H, FRAME_W), np.float32)
    if "srs" in need:
        x["srs"] = srs_tensor(rec.H, tl.srs[k])
    if "srs_beam" in need:
        x["srs_beam"] = np.where(tl.srs[k] >= 0, rec.beam_srs[np.maximum(tl.srs[k], 0)], -1).astype(np.int64)
    if "srs_mask" in need:
        x["srs_mask"] = tl.mask[k].copy()
    return x
