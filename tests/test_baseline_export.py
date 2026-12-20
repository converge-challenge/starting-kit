"""Every baseline variant exports to ONNX, follows the interface, and the exported step model gives
the same output as the PyTorch training path on the same steps (Task 1: frames; Task 2: beam updates).
The exported file also gets the network's raw outputs as an extra output, so that the numbers behind
the decision are compared too. Also: a training window longer than the shortest recording.

    python tests/test_baseline_export.py --dataset-root ../dataset
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline.data import Sequences, radio_features  # noqa: E402
from baseline.model import BaselineNet, StepModel  # noqa: E402
from converge_kit import config, data, evaluate, interface, reference_onnx, splits, steps  # noqa: E402

VARIANTS = [(task, inputs, mode, temporal)
            for task in (1, 2) for inputs in ("image", "radio", "both")
            for mode in (("rgbd", "rgb", "disparity") if inputs != "radio" else ("rgbd",))
            for temporal in ("none", "gru")]
seen = set()                  # the Task 1 classes that the exported models gave, over all variants


class StepWithLogits(StepModel):
    """StepModel plus the network's raw outputs (the evaluation ignores outputs it does not know)."""

    def forward(self, *args):
        out = super().forward(*args)
        return (*(out if isinstance(out, tuple) else (out,)), self.logits(*args)[0])


def run_variant(rec, task, inputs, mode, temporal, tmp, n_steps=12):
    torch.manual_seed(0)
    net = BaselineNet(task, inputs, mode, temporal=temporal).eval()
    step = StepWithLogits(net).eval()
    tl = steps.timeline(rec, task)

    def torch_logits():
        """PyTorch training path on the same steps (images processed by the same ImagePre)."""
        with torch.no_grad():
            img = None
            if net.use_image:
                img = torch.stack([net.pre(torch.from_numpy(rec.color(f)) if mode != "disparity" else None,
                                           torch.from_numpy(rec.disparity(f)) if mode != "rgb" else None)
                                   for f in tl.frame[:n_steps]])[None]
            rad = torch.from_numpy(radio_features(rec, task)[:n_steps])[None] if net.use_radio else None
            return net(img, rad)[0][0]

    if task == 1:
        # an untrained network gives the same class at every step: move its threshold into the middle of the steps
        with torch.no_grad():
            lo = torch_logits()
            net.classifier[-1].bias[0] += (lo[:, 1] - lo[:, 0]).median()
    p = reference_onnx.export(step, step.example_inputs(), step.input_names, step.output_names + ["logits"],
                              Path(tmp) / f"t{task}_{inputs}_{mode}_{temporal}.onnx")
    sess = evaluate.open_session(p, 2)
    info = evaluate.inspect(sess, task)
    assert info["modality"] == inputs, (info["modality"], inputs)
    assert not info["need"] & interface.NOT_GIVEN[task], info["need"]
    # ONNX, step by step
    state = evaluate.zero_state(info)
    names = [info["output"]] + [s.name + "_out" for s in info["states"]] + ["logits"]
    onnx_out, onnx_logits = [], []
    for t in range(n_steps):
        x = steps.step_inputs(rec, tl, t, info["need"])
        x.update(state)
        res = sess.run(names, x)
        onnx_out.append(res[0])
        onnx_logits.append(res[-1])
        state = {s.name: v for s, v in zip(info["states"], res[1:-1])}
    logits = torch_logits()
    a, b = torch.softmax(torch.from_numpy(np.stack(onnx_logits)), -1), torch.softmax(logits, -1)
    assert np.allclose(a, b, atol=1e-4), (a - b).abs().max()
    if task == 1:
        got = np.stack(onnx_out)[:, 0]
        ref = logits.argmax(-1).numpy()
        clear = ((b[:, 1] - b[:, 0]).abs() > 1e-4).numpy()                    # steps that are no tie
        assert (got[clear] == ref[clear]).all(), (got, ref, clear)
        seen.update(got[clear].tolist())
    else:
        top = torch.topk(logits, 2).indices.numpy()
        ids = np.array(step.ids)[top]
        assert (np.stack(onnx_out) == ids).all(), (np.stack(onnx_out)[:3], ids[:3])
    return info


def test_long_window(root):
    """Windows longer than the shortest recording are cut to it, so that a batch can be stacked."""
    seqs = Sequences(root, splits.VALIDATION_SESSIONS[4:7], 1, config.TaskConfig(), use_image=False, use_radio=True)
    assert len({len(y) for y in seqs.y}) > 1, "the recordings must differ in length"
    for length in (64, 10**6):
        _, rad, y = seqs.random_batch(np.random.default_rng(0), 16, length)
        assert y.shape == (16, min(length, seqs.shortest())) == rad.shape[:2], (length, y.shape, rad.shape)
    print("OK training windows longer than the shortest recording")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    a = ap.parse_args()
    rows = data.read_index(a.dataset_root)
    r = next(r for r in rows if r["session_id"] == splits.VALIDATION_SESSIONS[4])
    rec = data.Recording(a.dataset_root, r["session_id"], r)
    test_long_window(a.dataset_root)
    with tempfile.TemporaryDirectory() as tmp:
        for v in VARIANTS:
            info = run_variant(rec, *v, tmp)
            print(f"OK task {v[0]} {v[1]:5s} {v[2]:9s} {v[3]:4s} inputs {sorted(info['need'])} state {info['state_names']}")
    assert seen == {0, 1}, f"the Task 1 decision was only compared for the classes {seen}"
    print(f"OK: {len(VARIANTS)} variants export, follow the interface and match PyTorch")


if __name__ == "__main__":
    main()
