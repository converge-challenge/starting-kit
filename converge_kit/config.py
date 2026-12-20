"""Task settings shared by the data loader, the evaluation and the baselines.

The organisers evaluate every submission with the default values of `TaskConfig` and the constants here.
Other values are only for your own experiments.
"""
from dataclasses import asdict, dataclass

# ---- camera
FRAME_H, FRAME_W = 768, 1024           # colour and disparity frames
DISPARITY_INVALID = 4095               # 12-bit code meaning "no measurement"; code / 16 = disparity in pixels
FRAME_PERIOD_MS = 1000 / 12            # 12 frames/s

# ---- radio
N_RX = 2                               # gNB receive ports in the SRS tensor = the two polarizations (+45 and -45 deg); called rx_antenna in the metadata
N_SUBCARRIERS = 1024                   # FFT size; only VALID_BINS carry signal, the rest are zero
VALID_BINS = slice(116, 884)           # 768 occupied subcarriers
SRS_PERIOD_MS = 40.0                   # one SRS exactly every 40 ms, none missing in the data
SFN_PER_SRS = 4                        # the same in radio frames of 10 ms (`sfn` in srs.npz, 0-1023)
MAX_SRS_PER_STEP = 3                   # Task 1: SRS every 40 ms, frame every 83.3 ms: 2 SRS per step (91.7 %) or 3
SRS_PER_BEAM_STEP = 2                  # Task 2: the gNB changes the receive beam at most every second SRS (80 ms),
                                       # so one Task 2 step = one beam update = 2 SRS

# ---- steps: Task 1 = one camera frame, Task 2 = one beam update (see steps.py)
STEP_MS = {1: FRAME_PERIOD_MS, 2: SRS_PER_BEAM_STEP * SRS_PERIOD_MS}     # 83.3 ms and 80 ms
SRS_SLOTS = {1: MAX_SRS_PER_STEP, 2: SRS_PER_BEAM_STEP}                 # SRS slots of the step input `srs`
# Latency = mean time per step on the evaluation machine, CPU, 8 threads (provisional). It lowers the ranking
# score (metrics.ranking_score): S = P - LATENCY_PENALTY * max(0, L - LATENCY_FREE_MS) / (LATENCY_LIMIT_MS - LATENCY_FREE_MS)
LATENCY_FREE_MS = 80.0                 # no penalty up to here: about one step, the model keeps up with the data
LATENCY_LIMIT_MS = 200.0               # a slower model is not ranked
LATENCY_PENALTY = 0.05                 # penalty at the limit

# ---- submission rules (participant guidelines, chapter 6); checked by evaluate.check_file / inspect and check_model
ORT_VERSION = "1.32"                   # ONNX Runtime version used by the organisers
MIN_OPSET = 17                         # lowest accepted opset of the default ONNX domain
MAX_MODEL_MB = 500                     # model file
MAX_STATE_MB = 64                      # all state inputs together

# Beam IDs in spatial order (as seen from the gNB). The class index used everywhere in the
# code is the position in this tuple; models may output IDs or positions (TaskConfig.beam_output).
BEAM_IDS = (42, 81, 34, 65, 0, 66)
BEAM_POS = {b: i for i, b in enumerate(BEAM_IDS)}
N_BEAMS = len(BEAM_IDS)

# ---- Task 1 (blockage)
# Label states that can be scored. `out_of_view` (phone outside the picture) and `unknown` never are.
BLOCKAGE_STATES = ("none", "partial", "full")
TASK1_CLASSES = {
    "three": ("none", "partial", "full"),
    "partial_as_full": ("none", "blocked"),        # partial counted as blocked
    "partial_ignored": ("none", "full"),           # partial frames not scored
}
TASK1_STATE_TO_CLASS = {
    "three": {"none": 0, "partial": 1, "full": 2},
    "partial_as_full": {"none": 0, "partial": 1, "full": 1},
    "partial_ignored": {"none": 0, "full": 1},
}
# No blockage was planned on day 1: Task 1 does not use its recordings, and they have no labels.
TASK1_EXCLUDED_DAYS = ("1",)               # values of `day` in index.csv


@dataclass(frozen=True)
class TaskConfig:
    horizon_steps: int = 6         # predict the label of step t + horizon_steps:
                                   # Task 1 6 frames = 500 ms; Task 2 6 beam updates = 480 ms
    warmup_steps: int = 6          # the first steps of a recording are fed to the model but not scored
    task1_classes: str = "partial_as_full"   # key of TASK1_CLASSES. Default: two classes, none and blocked =
                                             # partial + full, as in the guidelines. Task 1 models output the
                                             # class index (0 none, 1 blocked)
    beam_output: str = "id"        # "id": model outputs beam IDs; "position": 0-5 in BEAM_IDS order

    def __post_init__(self):
        if self.horizon_steps < 1:
            raise ValueError("horizon_steps must be >= 1")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if self.task1_classes not in TASK1_CLASSES:
            raise ValueError(f"task1_classes must be one of {sorted(TASK1_CLASSES)}")
        if self.beam_output not in ("id", "position"):
            raise ValueError("beam_output must be 'id' or 'position'")

    @property
    def task1_class_names(self):
        return TASK1_CLASSES[self.task1_classes]

    @property
    def n_task1_classes(self):
        return len(self.task1_class_names)

    def horizon_ms(self, task):
        return self.horizon_steps * STEP_MS[task]

    def as_dict(self):
        return asdict(self)


def add_task_args(parser):
    """Add the TaskConfig fields to an argparse parser. Submissions are evaluated with the defaults."""
    d = TaskConfig()
    parser.add_argument("--horizon-steps", type=int, default=d.horizon_steps,
                        help="predict the label this many steps ahead (default %(default)s: "
                             "Task 1 = 500 ms, Task 2 = 480 ms)")
    parser.add_argument("--warmup-steps", type=int, default=d.warmup_steps,
                        help="steps at the start of each recording that are not scored (default %(default)s)")
    parser.add_argument("--task1-classes", choices=sorted(TASK1_CLASSES), default=d.task1_classes,
                        help="Task 1 classes (default %(default)s, used for the ranking)")
    parser.add_argument("--beam-output", choices=["id", "position"], default=d.beam_output,
                        help="Task 2 output: beam IDs or positions 0-5 (default %(default)s, used for the ranking)")
    return parser


def task_config_from_args(a):
    return TaskConfig(horizon_steps=a.horizon_steps, warmup_steps=a.warmup_steps,
                      task1_classes=a.task1_classes, beam_output=a.beam_output)
