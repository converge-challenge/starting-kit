"""Which recordings are used for what.

The validation recordings are only a suggestion for local model selection (whole recordings,
spread over cases, days and phone carriers). Participants may split the training data as they like.
"""
from .config import TASK1_EXCLUDED_DAYS

VALIDATION_SESSIONS = (
    # day 1: Task 2 only
    "M1_L3_C", "M2_CN_A", "M4_C_B", "M5_1_A",
    # days 2 and 3: both tasks
    "B1_P1_34_A", "B1_P2_14_B", "B1_P4_34sb_C", "B5_P1_L_A",
    "B5_P2_R_A", "B2_CM_C", "G1_2_B",
)


def used_for_task(row, task):
    """Task 1 skips day 1: no blockage was planned, and its recordings have no labels."""
    return task != 1 or row["day"] not in TASK1_EXCLUDED_DAYS


def task_session_ids(rows, task, split=None):
    return [r["session_id"] for r in rows
            if (split is None or r["split"] == split) and used_for_task(r, task)]


def train_val_ids(train_rows, task, validation=VALIDATION_SESSIONS):
    ids = task_session_ids(train_rows, task, "train")
    missing = sorted(set(validation) - {r["session_id"] for r in train_rows})
    if missing:
        raise KeyError(f"validation sessions not in the training index: {missing}")
    val = set(validation)
    return [s for s in ids if s not in val], [s for s in ids if s in val]
