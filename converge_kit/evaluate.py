"""Evaluate an ONNX model the way the organisers will: one call per step, state carried over.

    python -m converge_kit.evaluate --model model.onnx --task 2 --dataset-root ../dataset --split validation

A step is one camera frame in Task 1 and one beam update (2 SRS, 80 ms) in Task 2; see steps.py.
For each recording the state inputs start at zero; at every step the model receives the step
inputs it declares (interface.step_input_spec; Task 2 models do not get srs_beam) and its own state
outputs of the previous step.
The model runs on the CPU with onnxruntime (default 8 threads). Only the model call is timed;
reading and decoding the frames is not counted. The ranking score is the main score minus a
penalty for a mean time per step over 80 ms (metrics.ranking_score).

--split: train, validation (suggested validation recordings), fit (train minus validation), all,
a test part name present in <root>/index.csv, or test (every test part, scored per part and pooled;
organisers). --sessions picks recordings by id. When more than one part is scored, "all" pools them.
"""
import argparse
import csv
import json
import os
import time
from collections import OrderedDict

import numpy as np

from . import config, data, interface, metrics, splits, steps, targets


class ModelError(Exception):
    pass


def open_session(path, threads=8):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def check_file(path):
    """The file rules of the guidelines (chapter 6): file size, one file, opset. Returns the problems found."""
    import onnx
    from onnx.external_data_helper import _get_all_tensors, uses_external_data
    problems = []
    mb = os.path.getsize(path) / 2**20
    if mb > config.MAX_MODEL_MB:
        problems.append(f"model file is {mb:.1f} MB; at most {config.MAX_MODEL_MB} MB")
    m = onnx.load(str(path), load_external_data=False)
    if any(uses_external_data(t) for t in _get_all_tensors(m)):
        problems.append("some weights are stored outside the model file; a submission is one file with all weights inside. "
                        "Export with torch.onnx.export(..., external_data=False), or merge the files with "
                        "onnx.save(onnx.load('model.onnx'), 'one_file.onnx')")
    opset = {o.domain or "ai.onnx": o.version for o in m.opset_import}.get("ai.onnx")
    if opset is None or opset < config.MIN_OPSET:
        problems.append(f"opset {opset} of the default ONNX domain; {config.MIN_OPSET} or higher needed "
                        f"(torch.onnx.export(..., opset_version={config.MIN_OPSET}) or later)")
    return problems


def _fixed(shape):
    return all(isinstance(d, int) and d > 0 for d in shape)


def inspect(sess, task):
    """Check the model's inputs and outputs against the interface. Raises ModelError with every problem found."""
    problems = []
    spec = interface.step_input_spec(task)
    outs = {o.name: o for o in sess.get_outputs()}
    need, states = set(), []
    for i in sess.get_inputs():
        if i.name.startswith(interface.STATE_PREFIX):
            if i.type not in interface.STATE_TYPES:
                problems.append(f"state input {i.name}: type {i.type} not allowed ({sorted(interface.STATE_TYPES)})")
            if not _fixed(i.shape):
                problems.append(f"state input {i.name}: shape {i.shape} must be fixed")
            o = outs.get(i.name + "_out")
            if o is None:
                problems.append(f"state input {i.name} has no output {i.name}_out")
            elif o.type != i.type or (_fixed(o.shape) and list(o.shape) != list(i.shape)):
                problems.append(f"{i.name}_out is {o.type} {o.shape}, but {i.name} is {i.type} {i.shape}")
            states.append(i)
        elif i.name in interface.NOT_GIVEN[task]:
            problems.append(f"input {i.name} is not given in Task {task} "
                            f"(allowed: {interface.step_inputs_of(task)} and state*)")
        elif i.name in spec:
            typ, shape = spec[i.name]
            if i.type != typ or list(i.shape) != list(shape):
                why = (f" (Task {task} has {config.SRS_SLOTS[task]} SRS slots per step)"
                       if i.name in interface.RADIO_INPUTS else "")
                problems.append(f"input {i.name}: {i.type} {i.shape}, expected {typ} {list(shape)}{why}")
            need.add(i.name)
        else:
            problems.append(f"unknown input {i.name} (allowed: {interface.step_inputs_of(task)} and state*)")
    if not need:
        problems.append("the model declares no step input")
    name, typ, shape = interface.TASK_OUTPUT[task]
    o = outs.get(name)
    if o is None:
        problems.append(f"Task {task} needs an output named {name!r} ({typ} {list(shape)})")
    elif o.type != typ or (_fixed(o.shape) and list(o.shape) != list(shape)):
        problems.append(f"output {name}: {o.type} {o.shape}, expected {typ} {list(shape)}")
    state_bytes = sum(int(np.prod(s.shape)) * np.dtype(interface.STATE_TYPES[s.type]).itemsize
                      for s in states if s.type in interface.STATE_TYPES and _fixed(s.shape))
    if state_bytes > config.MAX_STATE_MB * 2**20:
        problems.append(f"the state inputs take {state_bytes / 2**20:.1f} MB together; at most {config.MAX_STATE_MB} MB")
    if problems:
        raise ModelError("\n".join(problems))
    return {"need": need, "states": states, "output": name, "output_shape": shape, "modality": interface.modality(need),
            "state_names": [s.name for s in states], "state_mb": state_bytes / 2**20}


def zero_state(info):
    return {s.name: np.zeros(s.shape, interface.STATE_TYPES[s.type]) for s in info["states"]}


def run_step(sess, info, x, state, where):
    """One model call with the step inputs x and the state. Returns the prediction, the new state and the time of
    the call in seconds. Raises ModelError if an output does not have the shape or type of the interface (the
    file may leave shapes open, so inspect cannot see this). Used here and by check_model, so that both accept
    the same models. where: text for the message, e.g. the step."""
    names = [info["output"]] + [s.name + "_out" for s in info["states"]]
    x = {**x, **state}
    t0 = time.perf_counter()
    res = sess.run(names, x)
    seconds = time.perf_counter() - t0
    y = np.asarray(res[0])
    if y.shape != info["output_shape"]:
        raise ModelError(f"{where}: output {info['output']} has shape {y.shape}, expected {info['output_shape']}")
    for s, v in zip(info["states"], res[1:]):
        if v.shape != tuple(s.shape) or v.dtype != interface.STATE_TYPES[s.type]:
            raise ModelError(f"{where}: {s.name}_out is {v.dtype} {v.shape}, expected {s.type} {s.shape}")
    return y, {s.name: v for s, v in zip(info["states"], res[1:])}, seconds


def run_recording(sess, info, rec, task, timings):
    """Model outputs for every step of one recording: [N, 1] class index (Task 1) or [N, 2] beams (Task 2)."""
    tl = steps.timeline(rec, task)
    state = zero_state(info)
    preds = []
    for t in range(tl.n):
        x = steps.step_inputs(rec, tl, t, info["need"])
        y, state, seconds = run_step(sess, info, x, state, f"{rec.session_id} step {t}")
        timings.append(seconds)
        preds.append(y)
    return np.stack(preds)


def beams_to_positions(beams, cfg):
    """Model beams [M, 2] -> positions 0-5; -1 for a value that is not a beam."""
    beams = np.asarray(beams, np.int64)
    if cfg.beam_output == "position":
        return np.where((beams >= 0) & (beams < config.N_BEAMS), beams, -1)
    lut = {b: p for b, p in config.BEAM_POS.items()}
    return np.vectorize(lambda b: lut.get(int(b), -1), otypes=[np.int64])(beams)


def score(task, recs, preds, cfg):
    if task == 1:
        y = np.concatenate([targets.task1_targets(r, cfg) for r in recs])
        p = np.concatenate(preds)[:, 0]
        m = y >= 0
        return metrics.task1_scores(y[m], p[m], cfg.task1_class_names)
    y = np.concatenate([targets.task2_targets(r, cfg) for r in recs])
    cur = np.concatenate([targets.beam_positions_at_steps(r) for r in recs])
    pos = beams_to_positions(np.concatenate(preds), cfg)
    m = y >= 0
    out = metrics.task2_scores(y[m], pos[m, 0], pos[m, 1], cur[m])
    out["invalid_beam_outputs"] = int((pos[m] < 0).sum())
    return out


def latency(timings, task):
    ms = np.asarray(timings) * 1e3
    return {"steps": int(len(ms)), "mean_ms": float(ms.mean()), "p50_ms": float(np.percentile(ms, 50)),
            "p95_ms": float(np.percentile(ms, 95)), "p99_ms": float(np.percentile(ms, 99)), "max_ms": float(ms.max()),
            "step_ms": config.STEP_MS[task], "realtime_factor": float(ms.mean()) / config.STEP_MS[task],
            "free_ms": config.LATENCY_FREE_MS, "limit_ms": config.LATENCY_LIMIT_MS,
            "penalty": metrics.latency_penalty(float(ms.mean()))}


def add_ranking_scores(scores, task, mean_ms):
    """Adds "score" (main score minus latency penalty; None over the limit) to every part of scores."""
    for s in scores.values():
        s["score"] = metrics.ranking_score(s[metrics.MAIN_SCORE[task]], mean_ms)


def select(root, split, sessions, task):
    """Recordings grouped by part: OrderedDict part name -> list of index rows."""
    rows = data.read_index(root)
    if sessions:
        by = {r["session_id"]: r for r in rows}
        missing = [s for s in sessions if s not in by]
        if missing:
            raise SystemExit(f"not in {root}/index.csv: {missing}")
        chosen = [by[s] for s in sessions]
        parts = OrderedDict([("selected", chosen)])
    else:
        val = set(splits.VALIDATION_SESSIONS)
        pick = {"all": lambda r: True, "validation": lambda r: r["session_id"] in val,
                "fit": lambda r: r["split"] == "train" and r["session_id"] not in val,
                "test": lambda r: r["split"].startswith("test")}
        f = pick.get(split, lambda r: r["split"] == split)
        chosen = [r for r in rows if f(r)]
        if not chosen:
            raise SystemExit(f"no recordings for split {split!r} in {root}/index.csv")
        parts = OrderedDict()
        for r in chosen:
            parts.setdefault(split if split in pick and split != "test" else r["split"], []).append(r)
    for k in list(parts):
        parts[k] = [r for r in parts[k] if splits.used_for_task(r, task)]
        if not parts[k]:
            del parts[k]
    return parts


def evaluate(model, task, root, cfg, split="validation", sessions=None, threads=8,
             predictions=None, verbose=True, warmup_calls=10):
    problems = check_file(model)
    if problems:
        raise ModelError("\n".join(problems))
    sess = open_session(model, threads)
    info = inspect(sess, task)
    say = print if verbose else (lambda *a, **k: None)
    say(f"model {model}: Task {task}, {info['modality']} inputs {sorted(info['need'])}, "
        f"state {info['state_names'] or 'none'} ({info['state_mb']:.2f} MB), {threads} CPU threads")
    # untimed calls on the first step, so that first-call set-up is not counted
    rec0 = None
    parts = select(root, split, sessions, task)
    timings, result, pred_rows = [], OrderedDict(), []
    all_recs, all_preds = [], []

    def say_part(part, s):
        if task == 1:
            say(f"  {part:12s} recs {s['recordings']:2d}  steps {s['n_steps']:6d}  macroF1 {s['macro_f1']:.3f}  "
                + "  ".join(f"{c} {s['f1_' + c]:.3f}" for c in cfg.task1_class_names)
                + f"  blocked F1 {s['blocked_f1']:.3f}  invalid {s['invalid_outputs']}")
        else:
            say(f"  {part:12s} recs {s['recordings']:2d}  steps {s['n_steps']:6d}  top2 {s['top2']:.3f}  top1 {s['top1']:.3f}"
                f"  top2 on change {s['top2_on_change']:.3f}  invalid {s['invalid_beam_outputs']}")

    for part, rows in parts.items():
        recs, preds = [], []
        for r in rows:
            rec = data.Recording(root, r["session_id"], r)
            if rec0 is None:
                rec0 = rec
                x = steps.step_inputs(rec, steps.timeline(rec, task), 0, info["need"])
                x.update(zero_state(info))
                for _ in range(max(warmup_calls, 1)):
                    sess.run(None, x)
            if task == 1 and rec.states is None:
                raise SystemExit(f"{rec.session_id}: no labels, cannot score Task 1")
            p = run_recording(sess, info, rec, task, timings)
            recs.append(rec)
            preds.append(p)
            if predictions is not None:
                y = targets.targets(rec, task, cfg)
                if task == 2 and cfg.beam_output == "id":                  # beam IDs, like the predictions
                    y = np.where(y >= 0, np.array(config.BEAM_IDS)[y], -1)
                for t in range(len(p)):
                    pred_rows.append([part, rec.session_id, t, int(y[t])] + [int(v) for v in p[t]])
            rec._H = None                                             # free memory
        result[part] = {"recordings": len(recs), **score(task, recs, preds, cfg)}
        say_part(part, result[part])
        all_recs += recs
        all_preds += preds
    if len(result) > 1:
        result["all"] = {"recordings": len(all_recs), **score(task, all_recs, all_preds, cfg)}
        say_part("all", result["all"])
    lat = latency(timings, task)
    add_ranking_scores(result, task, lat["mean_ms"])
    say(f"  latency per step: mean {lat['mean_ms']:.2f} ms, p95 {lat['p95_ms']:.2f}, max {lat['max_ms']:.2f} "
        f"(no penalty up to {lat['free_ms']:.0f} ms, limit {lat['limit_ms']:.0f} ms, provisional)")
    for part, s in result.items():
        p = s[metrics.MAIN_SCORE[task]]
        say(f"  {part:12s} ranking score " + (f"{p:.4f} - latency penalty {lat['penalty']:.4f} = {s['score']:.4f}"
                                              if s["score"] is not None else "none: over the latency limit, not ranked"))
    if predictions is not None:
        with open(predictions, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["part", "session_id", "step", "target"]
                       + (["blocked"] if task == 1 else ["beam_1", "beam_2"]))
            w.writerows(pred_rows)
    return {"model": str(model), "task": task, "config": cfg.as_dict(), "modality": info["modality"],
            "inputs": sorted(info["need"]), "states": info["state_names"], "state_mb": info["state_mb"],
            "threads": threads, "scores": result, "latency": lat}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", type=int, choices=[1, 2], required=True)
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--sessions", nargs="*")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--warmup-calls", type=int, default=10, help="untimed calls before the first timed step")
    ap.add_argument("--out", help="write the result as JSON")
    ap.add_argument("--predictions", help="write per-step outputs and targets as CSV (target -1: step not scored)")
    config.add_task_args(ap)
    a = ap.parse_args(argv)
    cfg = config.task_config_from_args(a)
    try:
        res = evaluate(a.model, a.task, a.dataset_root, cfg, a.split, a.sessions, a.threads,
                       a.predictions, warmup_calls=a.warmup_calls)
    except ModelError as e:
        raise SystemExit(f"MODEL DOES NOT FOLLOW THE INTERFACE:\n{e}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
