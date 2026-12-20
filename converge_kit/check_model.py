"""Check an ONNX model before submitting it.

    python -m converge_kit.check_model model.onnx --task 2 --dataset-root ../dataset
    python -m converge_kit.check_model model.onnx --task 1            # random inputs, no dataset needed

Checks the file rules (one file of at most config.MAX_MODEL_MB MB, opset >= config.MIN_OPSET), the input and
output names, types and shapes and the state rules (interface.py; all state at most
config.MAX_STATE_MB MB), runs the model step by step on one validation recording (or on random
inputs) with the same code as the evaluation, checks the outputs and reports the time per step on the
CPU. The organisers use ONNX Runtime config.ORT_VERSION; a different version here is reported.
"""
import argparse
import os

import numpy as np

from . import config, data, evaluate, interface, metrics, splits, steps


def random_steps(n, need, task, seed=0):
    rng = np.random.default_rng(seed)
    spec = interface.step_input_spec(task)
    slots = config.SRS_SLOTS[task]
    for t in range(n):
        x = {}
        if "rgb" in need:
            x["rgb"] = rng.integers(0, 256, (config.FRAME_H, config.FRAME_W, 3), dtype=np.uint8)
        if "disparity" in need:
            x["disparity"] = rng.integers(0, 4096, (config.FRAME_H, config.FRAME_W)).astype(np.float32)
        # Task 1: no SRS in the first frames, then 2 or 3 per step; Task 2: always 2
        k = (0 if t < 5 else 2 + (t % 12 == 0)) if task == 1 else slots
        mask = np.array([1.0] * k + [0.0] * (slots - k), np.float32)
        if "srs" in need:
            x["srs"] = (rng.normal(0, 1e-3, spec["srs"][1]) * mask[:, None, None, None]).astype(np.float32)
        if "srs_beam" in need:
            x["srs_beam"] = np.where(mask > 0, rng.choice(config.BEAM_IDS, slots), -1).astype(np.int64)
        if "srs_mask" in need:
            x["srs_mask"] = mask
        yield x


def real_steps(rec, n, need, task):
    tl = steps.timeline(rec, task)
    for t in range(min(n, tl.n)):
        yield steps.step_inputs(rec, tl, t, need)


def check(model, task, root=None, n_steps=100, threads=8, cfg=config.TaskConfig()):
    import onnxruntime
    if not onnxruntime.__version__.startswith(config.ORT_VERSION + "."):
        print(f"NOTE: onnxruntime {onnxruntime.__version__} here; the organisers use {config.ORT_VERSION} "
              f"(pip install onnxruntime=={config.ORT_VERSION}.*)")
    print(f"model file: {model} ({os.path.getsize(model) / 2**20:.1f} MB)")
    bad = evaluate.check_file(model)
    if bad:
        print("FAIL: the model file breaks the rules:\n" + "\n".join(bad))
        return False
    sess = evaluate.open_session(model, threads)
    try:
        info = evaluate.inspect(sess, task)
    except evaluate.ModelError as e:
        print("FAIL: the model does not follow the interface:\n" + str(e))
        return False
    print(f"inputs: {sorted(info['need'])} -> {info['modality']}")
    print(f"state: {info['state_names'] or 'none'} ({info['state_mb']:.2f} MB)")
    if root:
        rows = data.read_index(root)
        rid = next(r for r in rows if r["session_id"] in splits.VALIDATION_SESSIONS and splits.used_for_task(r, task))
        rec = data.Recording(root, rid["session_id"], rid)
        print(f"running {min(n_steps, steps.timeline(rec, task).n)} steps of {rec.session_id}")
        it = real_steps(rec, n_steps, info["need"], task)
    else:
        print(f"running {n_steps} steps on random inputs")
        it = random_steps(n_steps, info["need"], task)
    state, ms, outs, problems = evaluate.zero_state(info), [], [], []
    for t, x in enumerate(it):
        try:
            y, state, seconds = evaluate.run_step(sess, info, x, state, f"step {t}")
        except evaluate.ModelError as e:
            print("FAIL: the model does not follow the interface:\n" + str(e))
            return False
        ms.append(seconds * 1e3)
        outs.append(y)
        if task == 1 and not ((y >= 0) & (y < cfg.n_task1_classes)).all():
            problems.append(f"step {t}: blocked {y} is not one of "
                            + ", ".join(f"{i} ({c})" for i, c in enumerate(cfg.task1_class_names)))
        if task == 2:
            ok = (y >= 0) & (y < config.N_BEAMS) if cfg.beam_output == "position" else np.isin(y, config.BEAM_IDS)
            if not ok.all():
                problems.append(f"step {t}: beams {y} are not beam {'positions' if cfg.beam_output == 'position' else 'IDs'}")
    ms = np.array(ms[1:]) if len(ms) > 1 else np.array(ms)
    print(f"last outputs: {outs[-1]}")
    print(f"time per step: mean {ms.mean():.2f} ms, p95 {np.percentile(ms, 95):.2f} ms, max {ms.max():.2f} ms "
          f"(first call not counted; limit {config.LATENCY_LIMIT_MS:.0f} ms mean, provisional)")
    if ms.mean() > config.LATENCY_LIMIT_MS:
        problems.append(f"mean time per step {ms.mean():.1f} ms is over the limit of {config.LATENCY_LIMIT_MS:.0f} ms "
                        "(measured here; the evaluation machine decides)")
    else:
        print(f"latency penalty with this time: {metrics.latency_penalty(ms.mean()):.4f} "
              f"(0 up to {config.LATENCY_FREE_MS:.0f} ms; the evaluation machine decides)")
    for p in problems[:10]:
        print("WARNING:", p)
    if len(problems) > 10:
        print(f"... {len(problems)} warnings in total")
    print("OK" if not problems else "DONE WITH WARNINGS")
    return not problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--task", type=int, choices=[1, 2], required=True)
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    config.add_task_args(ap)
    a = ap.parse_args(argv)
    ok = check(a.model, a.task, a.dataset_root, a.steps, a.threads, config.task_config_from_args(a))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
