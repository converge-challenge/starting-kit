"""Training data for the baselines, one sequence of steps per recording (steps: converge_kit.steps;
Task 1 one step per camera frame, Task 2 one step per beam update).

Decoding 1024x768 frames at every epoch would be slow, so the processed images (features.ImagePre,
the same code that runs inside the exported model) are computed once per recording and frame and cached
as float16 in --cache-dir, keyed by the dataset version. A step reads the frame the evaluation would
give it (Task 2: the newest frame at or before the step). Radio features are cheap and computed on the fly.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from converge_kit import data, steps, targets

from .features import ImagePre, RadioFeatures, uses_beam


def data_version(root):
    p = Path(root) / "BUILD_INFO.json"
    return json.loads(p.read_text())["version"] if p.exists() else "unknown"


def _image_cache_one(job):
    root, sid, mode, factor, path = job
    torch.set_num_threads(1)
    rec = data.Recording(root, sid, load_channels=False)
    pre = ImagePre(factor, mode)
    out = []
    with torch.no_grad():
        for t in range(rec.n_frames):
            rgb = torch.from_numpy(rec.color(t)) if mode in ("rgbd", "rgb") else None
            disp = torch.from_numpy(rec.disparity(t)) if mode in ("rgbd", "disparity") else None
            out.append(pre(rgb, disp).numpy().astype(np.float16))
    arr = np.stack(out)
    tmp = Path(f"{path}.{os.getpid()}.tmp.npy")       # own temporary name: two trainings may fill one cache at once
    np.save(tmp, arr)
    os.replace(tmp, path)
    return sid


def image_cache(root, session_ids, mode, factor, cache_dir, workers=8, say=print):
    """Processed images of each recording, float16 [F, C, 768/factor, 1024/factor] (one row per camera frame)."""
    d = Path(cache_dir) / f"{data_version(root)}_{Path(root).name}_{mode}_f{factor}"
    d.mkdir(parents=True, exist_ok=True)
    todo = [(str(root), s, mode, factor, d / f"{s}.npy") for s in session_ids if not (d / f"{s}.npy").exists()]
    if todo:
        say(f"caching processed images of {len(todo)} recordings in {d} ({workers} processes) ...")
        with ProcessPoolExecutor(workers) as ex:
            for i, s in enumerate(ex.map(_image_cache_one, todo), 1):
                if i % 10 == 0 or i == len(todo):
                    say(f"  {i}/{len(todo)}")
    return {s: np.load(d / f"{s}.npy", mmap_mode="r") for s in session_ids}


def radio_features(rec, task, batch=256):
    """RadioFeatures of every step of a recording, float32 [N, dim] (with the beam in Task 1 only)."""
    tl = steps.timeline(rec, task)
    use_beam = uses_beam(task)
    beam = np.where(tl.srs >= 0, rec.beam_srs[np.maximum(tl.srs, 0)], -1)
    f = RadioFeatures(use_beam)
    out = []
    with torch.no_grad():
        for a in range(0, tl.n, batch):
            srs = np.stack([steps.srs_tensor(rec.H, row) for row in tl.srs[a:a + batch]])
            b = torch.from_numpy(beam[a:a + batch]) if use_beam else None
            out.append(f(torch.from_numpy(srs), b, torch.from_numpy(tl.mask[a:a + batch])).numpy())
    return np.concatenate(out).astype(np.float32)


class Sequences:
    """Per recording: processed images (or None) with the frame index of each step (`frame`), radio
    features (or None), targets `y` (Task 1: class index, 0 none / 1 blocked; Task 2: beam
    position; -1 = not scored, not used in training) and, for Task 2, the beam at each step (`current`)."""

    def __init__(self, root, session_ids, task, cfg, use_image, use_radio, mode="rgbd", factor=8,
                 cache_dir="cache", workers=8, say=print):
        rows = {r["session_id"]: r for r in data.read_index(root)}
        imgs = image_cache(root, session_ids, mode, factor, cache_dir, workers, say) if use_image else {}
        self.ids, self.image, self.frame, self.radio, self.y, self.current = [], [], [], [], [], []
        for s in session_ids:
            rec = data.Recording(root, s, rows[s], load_channels=use_radio)
            tl = steps.timeline(rec, task)
            if use_image and (tl.frame < 0).any():
                raise ValueError(f"{s}: a step before the first camera frame")
            if task == 2:
                self.current.append(targets.beam_positions_at_steps(rec))
            self.ids.append(s)
            self.y.append(targets.targets(rec, task, cfg))
            self.image.append(imgs.get(s))
            self.frame.append(tl.frame)
            self.radio.append(radio_features(rec, task) if use_radio else None)
            rec._H = None

    def __len__(self):
        return len(self.ids)

    def n_steps(self):
        return sum(len(y) for y in self.y)

    def shortest(self):
        return min(len(y) for y in self.y)

    def class_counts(self, n):
        y = np.concatenate(self.y)
        return np.bincount(y[y >= 0], minlength=n)

    def window(self, i, start, length):
        sl = slice(start, start + length)
        img = None
        if self.image[i] is not None:                  # rows of the cached frames, one per step
            img = torch.from_numpy(np.ascontiguousarray(self.image[i][self.frame[i][sl]])).float()
        rad = None if self.radio[i] is None else torch.from_numpy(self.radio[i][sl])
        return img, rad, torch.from_numpy(self.y[i][sl])

    def random_batch(self, rng, batch, length):
        """batch windows of `length` steps (at most the shortest recording, so that all windows have one
        length), recordings drawn in proportion to their length."""
        lens = np.array([len(y) for y in self.y])
        length = min(length, self.shortest())
        rec = rng.choice(len(lens), size=batch, p=lens / lens.sum())
        parts = [self.window(i, rng.integers(0, lens[i] - length + 1), length) for i in rec]
        stack = lambda k: None if parts[0][k] is None else torch.stack([p[k] for p in parts])  # noqa: E731
        return stack(0), stack(1), stack(2)
