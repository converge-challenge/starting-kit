"""Read the released dataset: the index and one recording at a time.

Layout (see the dataset README):
    <root>/index.csv
    <root>/sessions/<session_id>/video/frames.csv, video/color/*.jpg, video/disparity/*.png
    <root>/sessions/<session_id>/radio/srs.npz
    <root>/sessions/<session_id>/annotations/blockage.csv     (Task 1 labels; days 2 and 3 only)
"""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from .config import FRAME_H, FRAME_W


def read_index(root):
    """Rows of <root>/index.csv as dicts. Rows without a `split` column are training data."""
    with open(Path(root) / "index.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.setdefault("split", "train")
    return rows


class Recording:
    """One recording (session). Frames are read from disk on demand; the radio file is loaded once.

    Attributes
    ----------
    t_frame : float64 [F]   capture time of each camera frame (UTC seconds)
    t_srs   : float64 [S]   gNB time stamp of each SRS
    beam_srs: int64 [S]     receive beam ID used for each SRS
    sfn     : int64 [S]     system frame number of each SRS (0-1023, 10 ms each)
    states  : str [F] or None   blockage label of each frame (None if the labels are not given)
    """

    def __init__(self, root, session_id, meta=None, load_channels=True):
        self.root = Path(root)
        self.session_id = session_id
        self.dir = self.root / "sessions" / session_id
        self.meta = dict(meta or {})

        with open(self.dir / "video/frames.csv", newline="") as f:
            fr = list(csv.DictReader(f))
        if [int(r["frame_idx"]) for r in fr] != list(range(len(fr))):
            raise ValueError(f"{session_id}: frame_idx is not 0..F-1")
        self.camera_sequence = np.array([int(r["camera_sequence"]) for r in fr], np.int64)
        self.t_frame = np.array([float(r["t_capture"]) for r in fr], np.float64)
        self.color_files = [r["color_file"] for r in fr]
        self.disparity_files = [r["disparity_file"] for r in fr]
        if np.any(np.diff(self.t_frame) <= 0):
            raise ValueError(f"{session_id}: frame times not increasing")

        z = np.load(self.dir / "radio/srs.npz")
        self.t_srs = z["t"].astype(np.float64)
        self.beam_srs = z["beam_id"].astype(np.int64)
        self.sfn = z["sfn"].astype(np.int64)
        self._H = z["H"] if load_channels else None
        if np.any(np.diff(self.t_srs) <= 0):
            raise ValueError(f"{session_id}: SRS times not increasing")

        lab = self.dir / "annotations/blockage.csv"
        self.states = None
        if lab.exists():
            with open(lab, newline="") as f:
                rows = list(csv.DictReader(f))
            if [int(r["frame_idx"]) for r in rows] != list(range(len(fr))):
                raise ValueError(f"{session_id}: blockage.csv does not have one row per frame")
            self.states = np.array([r["state"] for r in rows])

    def __repr__(self):
        return f"Recording({self.session_id}, {self.n_frames} frames, {self.n_srs} SRS)"

    @property
    def n_frames(self):
        return len(self.t_frame)

    @property
    def n_srs(self):
        return len(self.t_srs)

    @property
    def day(self):
        return self.meta.get("day", "")

    @property
    def H(self):
        """SRS channel estimates, complex64 [S, 2 gNB receive ports, 1024 subcarriers]."""
        if self._H is None:
            self._H = np.load(self.dir / "radio/srs.npz")["H"]
        return self._H

    def color(self, i):
        """Colour frame i, uint8 [768, 1024, 3] (RGB)."""
        img = np.asarray(Image.open(self.dir / self.color_files[i]).convert("RGB"))
        assert img.shape == (FRAME_H, FRAME_W, 3), img.shape
        return img

    def disparity(self, i):
        """Disparity frame i as the camera's 12-bit codes, float32 [768, 1024].
        code / 16 = disparity in pixels; 4095 = no measurement."""
        img = np.asarray(Image.open(self.dir / self.disparity_files[i]), dtype=np.uint16)
        assert img.shape == (FRAME_H, FRAME_W), img.shape
        return img.astype(np.float32)


def load_recordings(root, session_ids=None, load_channels=True):
    """Recordings of <root> (all, or the given session ids in that order)."""
    rows = {r["session_id"]: r for r in read_index(root)}
    ids = list(rows) if session_ids is None else list(session_ids)
    missing = [s for s in ids if s not in rows]
    if missing:
        raise KeyError(f"not in {root}/index.csv: {missing}")
    return [Recording(root, s, rows[s], load_channels) for s in ids]
