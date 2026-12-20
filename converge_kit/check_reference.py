"""Scores of the no-learning references on the training data (and, for organisers, the test parts).

    python -m converge_kit.check_reference --dataset-root dataset
    python -m converge_kit.check_reference --dataset-root dataset --private-root private   # organisers
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from . import config, data, metrics, reference, splits, targets


def collect(recs, cfg):
    acc = defaultdict(list)
    for rec in recs:
        y2 = targets.task2_targets(rec, cfg)
        first, second = reference.task2_current_previous(rec)
        f2, s2 = reference.task2_frequent(rec)
        cur = targets.beam_positions_at_steps(rec)
        m = y2 >= 0
        acc["y2"].append(y2[m]); acc["f"].append(first[m]); acc["s"].append(second[m]); acc["c"].append(cur[m])
        acc["f2"].append(f2[m]); acc["s2"].append(s2[m])
        if rec.states is not None and splits.used_for_task(rec.meta, 1):
            y1 = targets.task1_targets(rec, cfg)
            pc = reference.task1_current_label(rec, cfg)
            m1 = y1 >= 0
            acc["y1"].append(y1[m1])
            acc["cur1"].append(np.where(pc[m1] >= 0, pc[m1], 0))   # unknown current label -> none
            acc["n1_rec"].append(1)
        acc["n2_rec"].append(1)
    return {k: np.concatenate(v) if k not in ("n1_rec", "n2_rec") else len(v) for k, v in acc.items()}


def score(a, cfg):
    out = {"task2_recordings": a["n2_rec"],
           "task2_frequent": metrics.task2_scores(a["y2"], a["f2"], a["s2"], a["c"]),
           "task2_current_previous_NOT_A_MODEL": metrics.task2_scores(a["y2"], a["f"], a["s"], a["c"])}
    if "y1" in a:
        names = cfg.task1_class_names
        out["task1_recordings"] = a["n1_rec"]
        out["task1_always_none"] = metrics.task1_scores(a["y1"], np.zeros_like(a["y1"]), names)
        out["task1_current_label_NOT_A_MODEL"] = metrics.task1_scores(a["y1"], a["cur1"], names)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--private-root", default=None, help="organisers only: folder with the test parts")
    ap.add_argument("--json", default=None, help="also write the scores to this file")
    config.add_task_args(ap)
    a = ap.parse_args(argv)
    cfg = config.task_config_from_args(a)
    print("config:", cfg.as_dict())

    rows = data.read_index(a.dataset_root)
    train = data.load_recordings(a.dataset_root, [r["session_id"] for r in rows], load_channels=False)
    val = set(splits.VALIDATION_SESSIONS)
    parts = {"train (all)": train,
             "train minus validation": [r for r in train if r.session_id not in val],
             "validation": [r for r in train if r.session_id in val]}
    if a.private_root:
        prow = data.read_index(a.private_root)
        for sp in sorted({r["split"] for r in prow}):
            parts[sp] = data.load_recordings(a.private_root, [r["session_id"] for r in prow if r["split"] == sp],
                                             load_channels=False)

    freq = reference.frequent_beams([targets.task2_targets(r, cfg) for r in train])
    print(f"two most frequent Task 2 targets in the training recordings: {freq}"
          + ("" if freq == reference.TASK2_FREQUENT_BEAMS else
             f"  -- DIFFERENT from reference.TASK2_FREQUENT_BEAMS {reference.TASK2_FREQUENT_BEAMS}"))
    res = {}
    for name, recs in parts.items():
        res[name] = score(collect(recs, cfg), cfg)

    for name, r in res.items():
        print(f"\n== {name}")
        for key, label in (("task2_frequent", "two most frequent"), ("task2_current_previous_NOT_A_MODEL", "current+previous*")):
            if key in r:
                t = r[key]
                print(f"  Task 2 {label:18s} recs {r['task2_recordings']:2d}  steps {t['n_steps']:6d}  top2 {t['top2']:.3f}"
                      f"  top1 {t['top1']:.3f}  change {t['change_share']:.3f}  top2 on change {t['top2_on_change']:.3f}")
        if "task1_always_none" in r:
            for key, label in (("task1_always_none", "always none"), ("task1_current_label_NOT_A_MODEL", "current label*")):
                t = r[key]
                per = "  ".join(f"{c} {t['f1_' + c]:.3f}" for c in cfg.task1_class_names)
                print(f"  Task 1 {label:15s} recs {r['task1_recordings']:2d}  steps {t['n_steps']:6d}  macroF1 {t['macro_f1']:.3f}"
                      f"  ({per})  blocked F1 {t['blocked_f1']:.3f}")
    print("\n* not available to a model, shown for scale only: current label = the hidden label of frame t;"
          "\n  current+previous = the serving beam, which Task 2 models do not get.")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"config": cfg.as_dict(), "scores": res}, f, indent=1)


if __name__ == "__main__":
    main()
