"""Checks of the evaluation program (needs torch, onnxruntime and the training data).

    python tests/test_evaluate.py --dataset-root ../dataset

1. Probe models that report what they receive: the step counter kept in the state must restart
   at every recording, and the image, SRS and SRS-mask values must be the ones of that step
   (Task 1: frame t; Task 2: the 2 SRS of the beam update and the newest frame).
2. The reference ONNX models, run by the evaluation program, must give exactly the scores of
   converge_kit.reference (computed directly in numpy).
3. Models that break the interface are rejected with a clear message, including a Task 2 model
   that declares srs_beam (Task 2 models do not get the serving beam) or 3 SRS slots, and models
   that break the file rules (opset below config.MIN_OPSET, weights in a second file, file over
   config.MAX_MODEL_MB, state over config.MAX_STATE_MB). A Task 1 model that outputs probabilities is
   rejected too.
4. Outputs whose shape is only known when the model runs: check_model and the evaluation both reject
   a wrong one.
5. Task 1 outputs that are no class (not 0 or 1) count as a wrong class.
6. The predictions file holds targets and predictions in the same units.
7. The latency penalty and the ranking score at hand-computed values.
"""
import argparse
import contextlib
import csv
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from converge_kit import (check_model, check_reference, config, data, evaluate, metrics, reference_onnx,  # noqa: E402
                          splits, steps)


class Probe(nn.Module):
    """Task 1 probe: its one integer output packs the step count, the mean of the colour frame (in 1e-5)
    and the number of SRS, see unpack."""

    def forward(self, rgb, disparity, srs, srs_beam, srs_mask, state_count):
        c = state_count + 1
        unused = 0.0 * (disparity.mean() + srs.sum() + srs_beam.sum().float())
        image = (rgb.float().mean() / 255.0 * 1e5).round().long()
        n_srs = (srs_mask.sum() + unused).round().long()
        return (c[0].round().long() * 10**7 + image * 10 + n_srs).reshape(1), c


def unpack(p):
    """Step count, frame mean and number of SRS from the outputs [N, 1] of Probe."""
    return p[:, 0] // 10**7, p[:, 0] % 10**7 // 10 / 1e5, p[:, 0] % 10


class Probs(nn.Module):
    """A Task 1 model that gives probabilities instead of 0 or 1."""

    def forward(self, srs_mask):
        return torch.ones(3) / 3 + 0 * srs_mask.sum()


class Probe2(nn.Module):
    """Task 2 probe: beams = [step count, 1e6 * real part of subcarrier 500, port 0, of the newest SRS];
    the frame mean goes to a second state output (a state can be any float tensor)."""

    def forward(self, rgb, srs, srs_mask, state_count, state_img):
        c = state_count + 1
        h = srs[-1, 0, 500, 0] * 1e6 + 0.0 * srs_mask.sum()
        beams = torch.stack([c[0], h]).round().long()
        return beams, c, (rgb.float().mean() / 255.0).reshape(1) + 0 * state_img


class Weights(nn.Module):
    """A Task 1 model with weights."""

    def __init__(self):
        super().__init__()
        self.f = nn.Linear(3, 2)

    def forward(self, srs_mask):
        return self.f(srs_mask).argmax(-1).reshape(1)


def open_shape_model(path, wrong):
    """A Task 1 model with a state; the output `wrong` ("blocked" or "state_x_out") has one value per SRS of the
    step, so its length is known only when the model runs (0, 2 or 3 instead of 1)."""
    from onnx import TensorProto, checker, helper, save
    ints = lambda name, v: helper.make_tensor(name, TensorProto.INT64, [1], [v])     # noqa: E731
    info = lambda name, shape, t=TensorProto.INT64: helper.make_tensor_value_info(name, t, shape)     # noqa: E731
    right = "state_x_out" if wrong == "blocked" else "blocked"
    nodes = [helper.make_node("NonZero", ["srs_mask"], ["nz"]), helper.make_node("Reshape", ["nz", "flat"], ["list"]),
             helper.make_node("Mul", ["list", "zero"], [wrong]), helper.make_node("Mul", ["state_x", "zero"], [right])]
    graph = helper.make_graph(nodes, "g", [info("srs_mask", [3], TensorProto.FLOAT), info("state_x", [1])],
                              [info(wrong, ["n"]), info(right, [1])], [ints("flat", -1), ints("zero", 0)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", config.MIN_OPSET)], ir_version=8)
    checker.check_model(model)
    save(model, str(path))
    return path


class BadState(nn.Module):
    def forward(self, srs_mask, state_x):
        return (srs_mask.sum() + state_x.sum()).long().reshape(1)


class BigState(nn.Module):
    def forward(self, srs_mask, state_x):
        return srs_mask.sum().long().reshape(1), state_x + 1


def export_probe(path, slots=config.SRS_SLOTS[1]):
    n = slots
    args = (torch.zeros(config.FRAME_H, config.FRAME_W, 3, dtype=torch.uint8), torch.zeros(config.FRAME_H, config.FRAME_W),
            torch.zeros(n, 2, 1024, 2), torch.zeros(n, dtype=torch.int64), torch.zeros(n), torch.zeros(1))
    return reference_onnx.export(Probe(), args, ["rgb", "disparity", "srs", "srs_beam", "srs_mask", "state_count"],
                                 ["blocked", "state_count_out"], path)


def export_probe2(path, slots=config.SRS_SLOTS[2]):
    args = (torch.zeros(config.FRAME_H, config.FRAME_W, 3, dtype=torch.uint8), torch.zeros(slots, 2, 1024, 2),
            torch.zeros(slots), torch.zeros(1), torch.zeros(1))
    return reference_onnx.export(Probe2(), args, ["rgb", "srs", "srs_mask", "state_count", "state_img"],
                                 ["beams", "state_count_out", "state_img_out"], path)


def test_probe(root, tmp):
    sess = evaluate.open_session(export_probe(Path(tmp) / "probe.onnx"), threads=2)
    info = evaluate.inspect(sess, 1)
    assert info["modality"] == "both" and info["state_names"] == ["state_count"], info
    rows = [r for r in data.read_index(root) if r["session_id"] in splits.VALIDATION_SESSIONS][:2]
    for r in rows:
        rec = data.Recording(root, r["session_id"], r)
        count, image, n_srs = unpack(evaluate.run_recording(sess, info, rec, 1, []))
        assert np.array_equal(count, np.arange(1, rec.n_frames + 1)), "state not carried over or not reset"
        assert np.array_equal(n_srs, steps.timeline(rec, 1).mask.sum(1))
        for t in (0, rec.n_frames // 2, rec.n_frames - 1):
            assert abs(image[t] - rec.color(t).mean() / 255) < 1e-4, (t, image[t])
    print("Task 1 probe: state carried over and reset per recording, frame and SRS inputs match")

    sess = evaluate.open_session(export_probe2(Path(tmp) / "probe2.onnx"), threads=2)
    info = evaluate.inspect(sess, 2)
    assert info["modality"] == "both" and info["state_names"] == ["state_count", "state_img"], info
    for r in rows:
        rec = data.Recording(root, r["session_id"], r)
        tl = steps.timeline(rec, 2)
        p = evaluate.run_recording(sess, info, rec, 2, [])
        assert len(p) == tl.n
        assert np.array_equal(p[:, 0], np.arange(1, tl.n + 1)), "state not carried over or not reset"
        want = np.round(rec.H[steps.first_beam_srs(rec.sfn) + 2 * np.arange(tl.n) + 1, 0, 500].real.astype(np.float32) * np.float32(1e6))
        assert np.abs(p[:, 1] - want).max() <= 1, "Task 2 steps must get the SRS two by two, from the first beam update on"
        # the frame: run the probe state by hand for a few steps and compare the image mean
        state = evaluate.zero_state(info)
        for k in range(3):
            x = steps.step_inputs(rec, tl, k, info["need"])
            x.update(state)
            out = sess.run(None, x)
            state = {"state_count": out[1], "state_img": out[2]}
            assert abs(out[2][0] - rec.color(tl.frame[k]).mean() / 255) < 1e-4
            assert rec.t_frame[tl.frame[k]] <= tl.t[k] < rec.t_frame[tl.frame[k] + 1]
    print("Task 2 probe: one step per beam update (2 SRS), state reset per recording, newest frame given")


def test_references(root, tmp):
    paths = reference_onnx.export_all(Path(tmp) / "ref")
    cfg = config.TaskConfig()
    rows = data.read_index(root)
    recs = data.load_recordings(root, [r["session_id"] for r in rows], load_channels=False)
    direct = check_reference.score(check_reference.collect(recs, cfg), cfg)
    r2 = evaluate.evaluate(paths[1], 2, root, cfg, split="train", threads=2, verbose=False)
    a, b = r2["scores"]["train"], direct["task2_frequent"]
    assert r2["latency"]["penalty"] == 0 and a["score"] == a["top2"], (r2["latency"], a["score"])
    for k in ("n_steps", "top1", "top2", "top2_on_change"):
        assert a[k] == b[k], (k, a[k], b[k])
    r1 = evaluate.evaluate(paths[0], 1, root, cfg, split="train", threads=2, verbose=False)
    a, b = r1["scores"]["train"], direct["task1_always_none"]
    for k in ("n_steps", "macro_f1", "accuracy"):
        assert a[k] == b[k], (k, a[k], b[k])
    print(f"reference ONNX models = numpy references: Task 2 top2 {r2['scores']['train']['top2']:.3f} "
          f"({r2['scores']['train']['n_steps']} steps), Task 1 macroF1 {r1['scores']['train']['macro_f1']:.3f}; "
          f"latency mean {r2['latency']['mean_ms']:.3f} / {r1['latency']['mean_ms']:.3f} ms")


def expect_reject(path, task, text, what):
    try:
        evaluate.inspect(evaluate.open_session(path, 1), task)
    except evaluate.ModelError as e:
        assert text in str(e), e
    else:
        raise AssertionError(f"{what} not detected")


def test_rejects(tmp):
    p = reference_onnx.export(BadState(), (torch.ones(3), torch.zeros(2)), ["srs_mask", "state_x"], ["blocked"],
                              Path(tmp) / "bad.onnx")
    expect_reject(p, 1, "state_x_out", "missing state output")
    expect_reject(p, 2, "beams", "missing Task 2 output")
    p = reference_onnx.export(Probs(), (torch.ones(3),), ["srs_mask"], ["probs"], Path(tmp) / "probs.onnx")
    expect_reject(p, 1, "needs an output named 'blocked'", "Task 1 model with probabilities")
    p = reference_onnx.export(Probs(), (torch.ones(3),), ["srs_mask"], ["blocked"], Path(tmp) / "float.onnx")
    expect_reject(p, 1, "output blocked: tensor(float)", "Task 1 output of the wrong type and shape")
    expect_reject(export_probe(Path(tmp) / "probe.onnx"), 2, "srs_beam is not given in Task 2", "Task 2 model with srs_beam")
    expect_reject(export_probe2(Path(tmp) / "probe2_3.onnx", slots=3), 2, "Task 2 has 2 SRS slots",
                  "Task 2 model with 3 SRS slots")
    expect_reject(export_probe(Path(tmp) / "probe_2.onnx", slots=2), 1, "Task 1 has 3 SRS slots",
                  "Task 1 model with 2 SRS slots")
    print("interface violations are reported (also srs_beam in Task 2, and the wrong number of SRS slots)")

    # file rules: opset and file size (evaluate.check_file), state size (evaluate.inspect)
    import onnx
    good = export_probe(Path(tmp) / "probe_ok.onnx")
    assert evaluate.check_file(good) == [], evaluate.check_file(good)
    m = onnx.load(str(good))
    for o in m.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = config.MIN_OPSET - 1
    old = Path(tmp) / "probe_old_opset.onnx"
    onnx.save(m, str(old))
    assert any(f"opset {config.MIN_OPSET - 1}" in x for x in evaluate.check_file(old)), evaluate.check_file(old)
    try:
        evaluate.evaluate(old, 1, "unused", config.TaskConfig(), verbose=False)
    except evaluate.ModelError as e:
        assert "opset" in str(e)
    else:
        raise AssertionError("old opset not rejected by evaluate")
    one = reference_onnx.export(Weights(), (torch.ones(3),), ["srs_mask"], ["blocked"], Path(tmp) / "weights.onnx")
    assert evaluate.check_file(one) == [], evaluate.check_file(one)
    two = Path(tmp) / "two_files" / "model.onnx"
    two.parent.mkdir()
    onnx.save(onnx.load(str(one)), str(two), save_as_external_data=True, location="model.onnx.data", size_threshold=0)
    assert (two.parent / "model.onnx.data").exists()
    assert any("outside the model file" in x for x in evaluate.check_file(two)), evaluate.check_file(two)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert not check_model.check(two, 1, n_steps=5, threads=1)
    assert "outside the model file" in out.getvalue(), out.getvalue()
    merged = Path(tmp) / "merged.onnx"                # the way out that the message gives
    onnx.save(onnx.load(str(two)), str(merged))
    assert evaluate.check_file(merged) == [], evaluate.check_file(merged)
    evaluate.inspect(evaluate.open_session(merged, 1), 1)
    limit = config.MAX_MODEL_MB
    try:
        config.MAX_MODEL_MB = 0.001                # a tiny limit instead of a 500 MB test file
        assert any("model file is" in x for x in evaluate.check_file(good))
    finally:
        config.MAX_MODEL_MB = limit
    n = config.MAX_STATE_MB * 2**18 + 1             # float32: just over the limit
    big = reference_onnx.export(BigState(), (torch.ones(3), torch.zeros(n)), ["srs_mask", "state_x"],
                                ["blocked", "state_x_out"], Path(tmp) / "big_state.onnx")
    expect_reject(big, 1, "state inputs take", "state over the size limit")
    print(f"file rules are checked: opset >= {config.MIN_OPSET}, one file <= {config.MAX_MODEL_MB} MB, "
          f"state <= {config.MAX_STATE_MB} MB")


def test_open_shapes(root, tmp):
    """Wrong output lengths that show only when the model runs: rejected by check_model and by the evaluation."""
    sid = next(s for s in splits.VALIDATION_SESSIONS if s.startswith("B1"))
    for wrong in ("blocked", "state_x_out"):
        p = open_shape_model(Path(tmp) / f"open_{wrong}.onnx", wrong)
        evaluate.inspect(evaluate.open_session(p, 1), 1)                      # the file itself gives no reason to reject
        for where in (None, root):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                assert not check_model.check(p, 1, where, n_steps=20, threads=1), f"{wrong}: accepted by check_model"
            assert "FAIL" in out.getvalue() and wrong in out.getvalue(), out.getvalue()
        try:
            evaluate.evaluate(p, 1, root, config.TaskConfig(), sessions=[sid], threads=1, verbose=False)
        except evaluate.ModelError as e:
            assert wrong in str(e), e
        else:
            raise AssertionError(f"{wrong}: accepted by the evaluation")
    print("outputs and states of the wrong length at run time: rejected by check_model and by the evaluation")


def test_predictions_file(root, tmp):
    """Targets and predictions in the file are in the same units: the score can be recomputed from the file."""
    paths = reference_onnx.export_all(Path(tmp) / "ref_csv")
    sids = [s for s in splits.VALIDATION_SESSIONS if s.startswith("B")][:2]
    for task, path, cols, allowed in ((1, paths[0], ["blocked"], {0, 1}), (2, paths[1], ["beam_1", "beam_2"], set(config.BEAM_IDS))):
        f = Path(tmp) / f"predictions_{task}.csv"
        s = evaluate.evaluate(path, task, root, config.TaskConfig(), sessions=sids, threads=1, predictions=f,
                              verbose=False)["scores"]["selected"]
        rows = [r for r in csv.DictReader(open(f)) if int(r["target"]) != -1]
        assert len(rows) == s["n_steps"] and {int(r["target"]) for r in rows} <= allowed, task
        hit = np.mean([r["target"] in [r[c] for c in cols] for r in rows])
        assert np.isclose(hit, s["accuracy" if task == 1 else "top2"]), (task, hit, s)
    print("predictions file: the scores recomputed from it are the same")


def test_task1_scores():
    """Hand-checked scores; an output that is no class counts as a wrong class, whatever its value."""
    names = config.TaskConfig().task1_class_names
    assert names == ("none", "blocked")
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = metrics.task1_scores(y, np.array([0, 0, 0, 1, 1, 1, 0, 0]), names)
    assert s["confusion"] == [[3, 1], [2, 2]] and s["invalid_outputs"] == 0, s
    assert np.isclose(s["f1_none"], 6 / 9) and np.isclose(s["f1_blocked"], 4 / 7) and s["accuracy"] == 5 / 8, s
    assert np.isclose(s["macro_f1"], (6 / 9 + 4 / 7) / 2) and np.isclose(s["blocked_f1"], s["f1_blocked"]), s
    for bad in (-1, 2, 10**12):                     # two steps, one of each class, get an invalid value
        s = metrics.task1_scores(y, np.array([0, 0, bad, 1, 1, bad, 0, 0]), names)
        assert s["invalid_outputs"] == 2 and s["accuracy"] == 3 / 8, s
        assert s["confusion"] == [[2, 2], [3, 1]], s
        assert np.isclose(s["f1_none"], 4 / 9) and np.isclose(s["f1_blocked"], 2 / 7), s     # 2tp / (2tp + fp + fn)
        assert np.isclose(s["blocked_f1"], s["f1_blocked"]), s
        a, b = (metrics.task1_scores([0, 0, 0, 1], [0, 0, v, 1], names) for v in (bad, 1))
        assert a["macro_f1"] == b["macro_f1"] and a["blocked_f1"] == b["blocked_f1"], (a, b)     # no better than wrong
        s = metrics.task1_scores([0, 1, 2], [bad if bad != 2 else 3] * 3, config.TASK1_CLASSES["three"])
        assert s["accuracy"] == 0 and s["macro_f1"] == 0 and s["blocked_f1"] == 0, s
    print("Task 1 scores: hand-checked; outputs that are no class count as a wrong class")


def test_ranking_score():
    """S = P - 0.05 * max(0, L - 80) / 120; a model over 200 ms has no score."""
    for ms, want in ((0.05, 0), (80, 0), (100, 1 / 120), (140, 0.025), (150, 7 / 240), (200, 0.05)):
        assert np.isclose(metrics.latency_penalty(ms), want, atol=1e-12), (ms, metrics.latency_penalty(ms))
        assert np.isclose(metrics.ranking_score(0.8, ms), 0.8 - want), ms
    assert metrics.ranking_score(0.8, 80) == 0.8            # exact, so that equal main scores stay ties
    assert metrics.ranking_score(0.8, 200.01) is None
    for task, key in metrics.MAIN_SCORE.items():
        scores = {"a": {key: 0.8}, "b": {key: 0.6}}
        evaluate.add_ranking_scores(scores, task, 140.0)
        assert np.isclose(scores["a"]["score"], 0.775) and np.isclose(scores["b"]["score"], 0.575), scores
    print("latency penalty and ranking score: hand-checked")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        test_task1_scores()
        test_ranking_score()
        test_rejects(tmp)
        test_open_shapes(a.dataset_root, tmp)
        test_predictions_file(a.dataset_root, tmp)
        test_probe(a.dataset_root, tmp)
        test_references(a.dataset_root, tmp)
    print("OK")


if __name__ == "__main__":
    main()
