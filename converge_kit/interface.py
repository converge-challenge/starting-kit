"""The ONNX model interface: one call per step, no batch dimension.

A step is one camera frame in Task 1 (every 83.3 ms) and one beam update in Task 2 (every 80 ms:
the SRS come every 40 ms and the gNB changes the receive beam at most every second SRS). See steps.py.

Step inputs. A model declares only the ones it uses; the evaluation loads nothing else.
This is how image-only, radio-only and image + radio models are told apart.
K = number of SRS slots: 3 in Task 1 (2 or 3 SRS arrive per frame), 2 in Task 2 (always 2).
In Task 1, a few steps at the start and the end of a recording have fewer SRS or none. With none,
srs_mask is all zeros: a model that averages over the SRS must not divide by its sum.

    rgb        uint8   [768, 1024, 3]     colour frame (RGB): Task 1 frame t; Task 2 the newest frame at or before t
    disparity  float32 [768, 1024]        disparity of the same frame, raw 12-bit codes (code/16 = px, 4095 = none)
    srs        float32 [K, 2, 1024, 2]    the step's SRS, oldest first; [slot, gNB receive port, subcarrier, re/im]
    srs_beam   int64   [K]                receive beam ID of each slot, -1 for an empty slot.
                                          Task 1 only: Task 2 predicts the beam, so its models do not get it
                                          (NOT_GIVEN; a Task 2 model that declares it is rejected).
    srs_mask   float32 [K]                1 = slot holds an SRS, 0 = empty (zeros). Always 1 1 in Task 2.

State. Any number of inputs whose names start with "state", each with a fixed shape and a
float32 / int64 / uint8 type. For every state input X the model must have an output X + "_out"
of the same shape and type. The evaluation passes X_out of step t as X at step t+1 and gives
zeros at the start of each recording. Nothing else carries over between steps.

Outputs.
    Task 1:  blocked  int64 [1]   1 = the UE is blocked (partly or fully) in frame t + horizon, 0 = it is not.
                                  The model decides; the evaluation sees no probabilities. With another
                                  class set (TaskConfig.task1_classes) the value is the class index.
    Task 2:  beams    int64 [2]   first and second choice of the serving beam at step t + horizon
                                  (beam IDs, or positions 0-5 if beam_output = "position")
    A value that is no class (Task 1) or no beam (Task 2) counts as wrong.
"""
import numpy as np

from .config import FRAME_H, FRAME_W, N_RX, N_SUBCARRIERS, SRS_SLOTS

STATE_PREFIX = "state"
STATE_TYPES = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(uint8)": np.uint8}
TASK_OUTPUT = {1: ("blocked", "tensor(int64)", (1,)), 2: ("beams", "tensor(int64)", (2,))}
NOT_GIVEN = {1: set(), 2: {"srs_beam"}}        # step inputs a task's models do not get
RADIO_INPUTS = {"srs", "srs_beam", "srs_mask"}
IMAGE_INPUTS = {"rgb", "disparity"}
ALL_STEP_INPUTS = IMAGE_INPUTS | RADIO_INPUTS


def step_input_spec(task):
    """name -> (ONNX type, shape) of the step inputs a model of this task may declare."""
    k = SRS_SLOTS[task]
    spec = {
        "rgb": ("tensor(uint8)", (FRAME_H, FRAME_W, 3)),
        "disparity": ("tensor(float)", (FRAME_H, FRAME_W)),
        "srs": ("tensor(float)", (k, N_RX, N_SUBCARRIERS, 2)),
        "srs_beam": ("tensor(int64)", (k,)),
        "srs_mask": ("tensor(float)", (k,)),
    }
    return {n: v for n, v in spec.items() if n not in NOT_GIVEN[task]}


def step_inputs_of(task):
    """Names of the step inputs a model of this task may declare."""
    return sorted(step_input_spec(task))


def modality(names):
    """'image', 'radio' or 'both' from a set of declared step-input names."""
    img, rad = bool(set(names) & IMAGE_INPUTS), bool(set(names) & RADIO_INPUTS)
    return "both" if img and rad else "image" if img else "radio" if rad else "none"
