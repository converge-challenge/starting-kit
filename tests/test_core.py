"""Consistency checks of converge_kit on the real training data.

    python tests/test_core.py --dataset-root dataset        (or: pytest, with CONVERGE_DATASET set)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from converge_kit import config, data, interface, reference, splits, steps, targets  # noqa: E402

ROOT = os.environ.get("CONVERGE_DATASET", "dataset")


def has_images(rec):
    """True if the colour images and disparity maps of this recording were downloaded
    (with only the base archive, the radio data, labels and frame lists are there, but no images)."""
    return (rec.dir / rec.color_files[0]).exists() and (rec.dir / rec.disparity_files[0]).exists()


def check_inputs(rec, tl, task, k):
    """Step inputs of step k have the interface shapes and types and the right content."""
    spec = interface.step_input_spec(task)
    images = has_images(rec)
    need = set(spec) if images else set(spec) - {"rgb", "disparity"}
    x = steps.step_inputs(rec, tl, k, need)
    assert set(x) == need, (task, sorted(x))
    for name, (typ, shape) in ((n, spec[n]) for n in sorted(need)):
        assert x[name].shape == shape, (task, name, x[name].shape)
        assert x[name].dtype == interface.STATE_TYPES[typ], (task, name, x[name].dtype)
    j = tl.srs[k, 0]
    assert np.allclose(x["srs"][0, ..., 0] + 1j * x["srs"][0, ..., 1], rec.H[j])
    assert (x["srs"][tl.mask[k] == 0] == 0).all()
    if images:
        assert np.array_equal(x["rgb"], rec.color(tl.frame[k]))
        assert x["disparity"].max() <= config.DISPARITY_INVALID
    if task == 1:
        assert x["srs_beam"][0] == rec.beam_srs[j] and (x["srs_beam"][tl.mask[k] == 0] == -1).all()


def check_task1(rec, cfg):
    tl = steps.timeline(rec, 1)
    idx, mask = tl.srs, tl.mask
    n = mask.sum(1)
    assert tl.n == rec.n_frames and (tl.frame == np.arange(rec.n_frames)).all()
    assert steps.srs_slots(rec.t_srs, rec.t_frame)[2] == 0, "SRS dropped"
    first = int(np.argmax(n > 0))
    assert 4 <= first <= 6, (rec.session_id, first)                     # 4-6 frames before the first SRS
    # 2 or 3 SRS per step; the radio stops slightly before the camera, so the last 2 frames may get fewer
    assert set(np.unique(n[first + 1: rec.n_frames - 2])) <= {2, 3}, (rec.session_id, np.unique(n[first + 1:]))
    assert np.allclose(np.diff(rec.t_frame), 1 / 12, atol=5e-4), "camera frame dropped or irregular"
    used = idx[idx >= 0]
    assert len(used) == len(np.unique(used)), "an SRS used twice"
    # every SRS given to step t is at or before frame t and after frame t-1
    for t in range(rec.n_frames):
        for j in idx[t][idx[t] >= 0]:
            assert rec.t_srs[j] <= rec.t_frame[t] and (t == 0 or rec.t_srs[j] > rec.t_frame[t - 1])
    check_inputs(rec, tl, 1, first + 3)
    # targets: shifted by the horizon, -1 outside the scored window
    if rec.states is not None:
        k, w = cfg.horizon_steps, cfg.warmup_steps
        y1 = targets.task1_targets(rec, cfg)
        sc = targets.state_classes(rec.states, cfg)
        assert (y1[:w] == -1).all() and (y1[rec.n_frames - k:] == -1).all()
        assert (y1[w:rec.n_frames - k] == sc[w + k:]).all()


def check_task2(rec, cfg):
    tl = steps.timeline(rec, 2)
    # SRS exactly every 40 ms = 4 radio frames, none missing: 2 SRS per step = one beam update every 80 ms
    assert np.allclose(np.diff(rec.t_srs) * 1e3, config.SRS_PERIOD_MS, atol=0.5), "SRS period not 40 ms"
    assert (np.diff(rec.sfn) % 1024 == config.SFN_PER_SRS).all(), "sfn does not advance by 4 per SRS"
    a = steps.first_beam_srs(rec.sfn)
    assert a in (0, 1) and tl.n == (rec.n_srs - a) // 2 and (tl.mask == 1).all()
    assert (tl.srs.ravel() == a + np.arange(2 * tl.n)).all(), "steps are not consecutive SRS pairs"
    # each step starts at a beam update of the gNB: an SRS with an odd sfn // 4
    assert (rec.sfn[tl.srs[:, 0]] // config.SFN_PER_SRS % 2 == 1).all(), "steps do not follow the beam updates"
    two_beams = int((rec.beam_srs[tl.srs[:, 0]] != rec.beam_srs[tl.srs[:, 1]]).sum())
    assert np.allclose(np.diff(tl.t) * 1e3, config.STEP_MS[2], atol=0.5)
    assert (tl.t == rec.t_srs[tl.srs[:, -1]]).all()
    # the frame of each step: captured at or before t, and the next frame is after t
    f = tl.frame
    assert (f >= 0).all(), "a Task 2 step before the first camera frame"
    assert (rec.t_frame[f] <= tl.t).all()
    nxt = f + 1 < rec.n_frames
    assert (rec.t_frame[f[nxt] + 1] > tl.t[nxt]).all()
    check_inputs(rec, tl, 2, tl.n // 2)
    # targets: the beam 6 steps = 12 SRS = 480 ms later, -1 outside the scored window
    k, w = cfg.horizon_steps, cfg.warmup_steps
    y2 = targets.task2_targets(rec, cfg)
    cur = targets.beam_positions_at_steps(rec)
    assert (y2[:w] == -1).all() and (y2[tl.n - k:] == -1).all()
    assert (y2[w:tl.n - k] == cur[w + k:]).all()
    s = tl.srs[w:tl.n - k, -1] + 2 * k                               # SRS index of each target
    assert np.allclose((rec.t_srs[s] - tl.t[w:tl.n - k]) * 1e3, k * config.STEP_MS[2], atol=0.5)
    assert (y2[w:tl.n - k] == np.array([config.BEAM_POS[b] for b in rec.beam_srs[s]])).all()
    f2, s2 = reference.task2_current_previous(rec)
    assert (f2 == cur).all()
    return int((y2 >= 0).sum()), int((f[1:] == f[:-1]).sum()), tl.n, two_beams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=ROOT)
    ap.add_argument("--max-recordings", type=int, default=None)
    a = ap.parse_args()
    cfg = config.TaskConfig()
    rows = data.read_index(a.dataset_root)
    tr, va = splits.train_val_ids(rows, 2)
    assert len(tr) + len(va) == len(rows) and len(va) == len(splits.VALIDATION_SESSIONS)
    tr1, va1 = splits.train_val_ids(rows, 1)
    assert all(r["day"] != "1" for r in rows if r["session_id"] in tr1 + va1)
    recs = data.load_recordings(a.dataset_root, [r["session_id"] for r in rows][: a.max_recordings])
    n2 = repeats = steps2 = two = 0
    for r in recs:
        check_task1(r, cfg)
        a2, b2, c2, d2 = check_task2(r, cfg)
        n2, repeats, steps2, two = n2 + a2, repeats + b2, steps2 + c2, two + d2
    assert two / steps2 < 0.005, f"the beam changes inside {two / steps2:.1%} of the Task 2 steps"
    task1 = set(tr1 + va1)
    frames = sum(r.n_frames for r in recs)
    frames1 = sum(r.n_frames for r in recs if r.session_id in task1)
    no_images = sum(not has_images(r) for r in recs)
    if no_images:
        print(f"Images not found for {no_images} of {len(recs)} recordings: their image checks were skipped. "
              f"This is expected if you downloaded only the base archive (enough for radio-only models).")
    print(f"OK: {len(recs)} recordings, {frames} camera frames; Task 1 uses the {len(task1)} recordings of days 2 and 3: "
          f"{frames1} steps (one per frame). {steps2} Task 2 steps "
          f"(beam updates; {repeats / steps2:.1%} get the same frame as the step before, {two} with two beams), {n2} scored Task 2 steps; "
          f"Task 2 train/val {len(tr)}/{len(va)}, Task 1 train/val {len(tr1)}/{len(va1)} recordings")


if __name__ == "__main__":
    main()
