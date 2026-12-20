"""Scores. All scores pool the scored steps of all recordings of a test part (not averaged per recording)."""
import numpy as np

from . import config

MAIN_SCORE = {1: "macro_f1", 2: "top2"}        # P in the ranking score


def latency_penalty(mean_ms):
    """Subtracted from the main score: 0 up to LATENCY_FREE_MS, then linear, LATENCY_PENALTY at LATENCY_LIMIT_MS."""
    over = max(0.0, mean_ms - config.LATENCY_FREE_MS)
    return config.LATENCY_PENALTY * over / (config.LATENCY_LIMIT_MS - config.LATENCY_FREE_MS)


def ranking_score(main, mean_ms):
    """S = P - latency penalty. None for a model over the latency limit, which is not ranked."""
    return None if mean_ms > config.LATENCY_LIMIT_MS else main - latency_penalty(mean_ms)


def confusion(y, p, n):
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (y, p), 1)
    return cm


def f1_from_confusion(cm):
    """Per-class F1; nan for a class that is neither in the truth nor predicted."""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / den, np.nan)


def task1_scores(y, pred, class_names):
    """y, pred: class indices at the scored steps (two classes: 0 none, 1 blocked).
    Main score: macro F1 over the classes. Also: accuracy, per-class F1, and F1 of 'blocked' (any
    class but none) against none. A prediction that is no class index counts as a wrong class (blocked if
    the truth is none, none if it is blocked), so it never scores better than a wrong answer."""
    y, pred = np.asarray(y), np.asarray(pred)
    n = len(class_names)
    ok = (pred >= 0) & (pred < n)
    pred = np.where(ok, pred, np.where(y > 0, 0, n - 1))
    cm = confusion(y, pred, n)
    f1 = f1_from_confusion(cm)
    yb, pb = y > 0, pred > 0
    tp = np.sum(yb & pb)
    den = 2 * tp + np.sum(~yb & pb) + np.sum(yb & ~pb)
    out = {"n_steps": int(len(y)), "macro_f1": float(np.nanmean(f1)), "accuracy": float(np.mean(y == pred)),
           "blocked_f1": float(2 * tp / den) if den else float("nan")}
    out.update({f"f1_{c}": float(v) for c, v in zip(class_names, f1)})
    out["confusion"] = cm.tolist()
    out["invalid_outputs"] = int((~ok).sum())
    return out


def task2_scores(y, first, second, current):
    """y, first, second, current: beam positions 0-5 at the scored steps.
    current = serving beam at step t (to find the steps where the beam changes by t + horizon).
    Main score: top-2 (correct if y is the first or the second choice)."""
    y, first, second, current = map(np.asarray, (y, first, second, current))
    hit2 = (y == first) | (y == second)
    chg = y != current
    return {
        "n_steps": int(len(y)),
        "top2": float(hit2.mean()),
        "top1": float((y == first).mean()),
        "mean_beam_distance": float(np.abs(y - first).mean()),   # in positions, first choice
        "change_share": float(chg.mean()),
        "top2_on_change": float(hit2[chg].mean()) if chg.any() else float("nan"),
        "top1_on_change": float((y == first)[chg].mean()) if chg.any() else float("nan"),
    }
