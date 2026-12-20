# CONVERGE 2027 starting kit

Starting kit of the CONVERGE Challenge (ICASSP 2027 Signal Processing Grand Challenge). The rules are
in the participant guidelines and at https://converge-challenge.github.io. Contents:
- `converge_kit`: the shared code that every baseline and the evaluation use;
- the evaluation program and the model check;
- the no-learning references as ONNX models;
- `baseline`: the Task 1 and Task 2 baselines (image, radio or both);
- `examples`: a transformer that keeps its window of past steps in the state.

## Quick start

    conda env create -f environment.yml      # or environment.gpu.yml for training on a GPU
    conda activate converge2027
    pip install -e .

    python -m converge_kit.reference_onnx --out reference_models
    python -m converge_kit.check_model reference_models/task2_frequent.onnx --task 2 --dataset-root ../dataset
    python -m converge_kit.evaluate --model reference_models/task2_frequent.onnx --task 2 \
        --dataset-root ../dataset --split validation

`check_model` checks a model against the interface and times it. `evaluate` runs it exactly as the
organisers will on the hidden test data: one call per step, state carried over, CPU, 8 threads.

## Submission format

One ONNX file per task. The interface is in `converge_kit/interface.py`:

- **Step inputs.** Declare only those you use: `rgb`, `disparity`, `srs`, `srs_beam`, `srs_mask`. `srs` has 3 SRS slots in Task 1 (2 or 3 SRS arrive per frame; empty slots are zeros, `srs_mask` 0) and 2 in Task 2 (always 2 per step, `srs_mask` always 1 1). `srs_beam` (the serving beam of each SRS) is for Task 1 only: Task 2 predicts the beam, so a Task 2 model that declares it is rejected. The training data still contain the beams, which give the Task 2 labels.
- **State.** Any number of `state*` inputs with fixed shapes, of type float32, int64 or uint8. Each needs a `state*_out` output of the same shape and type. Every recording starts with zeros.
- **Output.** Task 1: `blocked` int64 [1], 1 if the UE is blocked (partly or fully) and 0 if it is not. Task 2: `beams` int64 [2],
  the first and second choice of beam ID. Any other value counts as wrong.
- **File rules.** One file with all weights inside. Recent PyTorch versions put the weights into a second file
  (`model.onnx.data`) unless you give `torch.onnx.export(..., external_data=False)`; `check_model` rejects such a
  model. ONNX opset 17 or higher; the model file at most 500 MB; all `state*` inputs together at
  most 64 MB (`config.MIN_OPSET`, `config.MAX_MODEL_MB`, `config.MAX_STATE_MB`). The organisers run the
  models with ONNX Runtime 1.32, the version the environment files install; `check_model` says so when
  another version is installed. ONNX Runtime 1.32 needs Python 3.11 or newer and exists for Windows and
  Linux (x86-64 and ARM, Linux with glibc 2.28 or newer) and for Apple-silicon Macs with macOS 14 or
  newer, not for Intel Macs. On other machines, develop with the newest version that installs (remove
  the `==1.32.*` from the environment file) and run `check_model` on the final model once with 1.32,
  for example in Docker, a Linux VM or Google Colab.

`converge_kit/reference_onnx.py` shows two small complete models without state. For state, see the baselines (GRU) and the example below.

`examples/transformer_state.py` shows a transformer over the last 32 steps. The window of step
embeddings is kept in the state. The ONNX model run step by step gives the same outputs as the
PyTorch model run over whole windows.

**Latency and ranking score (provisional).** The latency L is the mean time per step in ms on the evaluation
machine, CPU only, 8 threads. It lowers the ranking score:

    S = P - 0.05 * max(0, L - 80) / 120

P is macro F1 (Task 1) or top-2 accuracy (Task 2), between 0 and 1. Up to 80 ms, about the length of one
step, there is no penalty; at 100 ms it is 0.008, at 150 ms 0.029, at 200 ms 0.05. A model over 200 ms is not
ranked. `evaluate` prints S; `check_model` prints the penalty for the time measured on your machine. The
constants are in `config.py` (`LATENCY_FREE_MS`, `LATENCY_LIMIT_MS`, `LATENCY_PENALTY`). How fast common
image backbones run (8 threads, per step) gives an idea of what fits:

| backbone | 96×128 | 192×256 | 384×512 | 768×1024 |
|---|---|---|---|---|
| ResNet18 | 4 ms | 9 ms | 24 ms | 90 ms |
| ResNet50 | 7 ms | 17 ms | 53 ms | 208 ms |
| ConvNeXt-Tiny | 10 ms | 27 ms | 88 ms | 353 ms |

These figures were measured on an Intel Core Ultra 7 265K. The evaluation machine may differ.

The figures are for one frame. To use several frames, store the features of past frames in the state instead
of running the image network on all frames at every step, which multiplies the time per step.

## The tasks in short

A model is called once per step. It receives the step's inputs and nothing else; whatever it wants
to remember it keeps in its own state. It predicts the situation `horizon_steps` steps later
(default 6). A step follows the clock of what is predicted:

- Task 1 (blockage): one step = one camera frame (12 frames/s, every 83.3 ms). At step t the model
  gets frame t and the SRS that arrived since frame t-1 (2 or 3, with their serving beams; fewer or none in a
  few steps at the start and the end of a recording). It gives
  1 if the UE is blocked in frame t + 6, i.e. 500 ms later, and 0 if it is not. Both partial and full
  count as blocked (`--task1-classes`, default `partial_as_full`). Blocked steps are the minority, so
  the threshold behind the decision is worth choosing with care; it is part of your model.
- Task 2 (beam): one step = one beam update. The SRS come exactly every 40 ms and the gNB updates
  the receive beam every second SRS (80 ms), so 6 beam updates are exactly 480 ms. At step t (the
  time of its newer SRS) the model gets the step's 2 SRS and the newest frame captured at or before t
  (frames come every 83.3 ms, so about 4 % of the steps get the same frame as the step before). It
  gives the first and second choice of the serving beam 6 steps later, i.e. the beam of the SRS
  12 SRS = 480 ms later. The beam can change between the 2 SRS of a step; the label is always the beam of
  the newer one.

The first `warmup_steps` steps of a recording (default 6) are fed but not scored, and so are
the last `horizon_steps` steps, which have no label. Scores pool all scored steps of a test part.

## Baselines

Run these from this folder (`pip install -e .` installs `converge_kit` only, not `baseline`):

    python -m baseline.train --task 1 --inputs both --dataset-root ../dataset --out runs/task1_both
    python -m baseline.train --task 2 --inputs both --dataset-root ../dataset --out runs/task2_both

Each run trains with fixed settings, keeps the checkpoint with the best validation score, exports
`runs/<name>/model.onnx` and scores the ONNX file step by step on the validation recordings, as the
organisers will. The scores are printed and saved in `runs/<name>/result.json`.

The network follows the 2026 baselines. An image branch (a 3-layer CNN on the frame averaged down to
96×128, which keeps the 4:3 shape) and a radio branch (an MLP on the powers of the step's SRS, plus the
serving beam in Task 1) are concatenated and followed by a classifier. The Task 2 baseline adds a GRU
whose hidden state is the ONNX state. The input processing runs inside the exported model, so the model
takes the raw step inputs. The Task 1 network is a plain two-class classifier (none, blocked); its training
loss gives the rarer class more weight.

Scores on the validation recordings with the default settings, mean ± standard deviation over the seeds
42, 43 and 44, ONNX model run step by step:

| model | Task 1: macro F1 (two classes) | Task 2: top-2 accuracy |
|---|---|---|
| reference (always none; two most frequent beams) | 0.404 | 0.453 |
| image | 0.565 ± 0.035 | 0.790 ± 0.049 |
| radio | 0.774 ± 0.005 | 0.599 ± 0.013 |
| both | 0.745 ± 0.014 | 0.831 ± 0.032 |

The same recordings pick the checkpoint, so these scores are optimistic, and they move a lot from epoch
to epoch. Do not read much into small differences.

| option | values |
|---|---|
| `--inputs` | `image`, `radio`, `both` (default) |
| `--video-mode` | `rgbd` (default: colour and disparity), `rgb`, `disparity` |
| `--backbone` | `simple` (default) or `resnet18`; with `--pretrained` for ImageNet weights, `--freeze-backbone` |
| `--image-factor` | average-pool factor, default 8 (96×128) |
| `--temporal` | `none` (Task 1 default) or `gru` (Task 2 default) |
| `--task1-classes` | `partial_as_full` (default: two classes, partial counted as blocked), `three`, `partial_ignored` |
| `--window` | steps per training window, default 64, at most the length of the shortest training recording |

The first run with images processes every training frame once and caches the result in `--cache-dir`
(default `cache/`, about 2 GB). Later runs reuse it. The image models train much faster on a GPU
(`environment.gpu.yml`). The radio-only models train on a CPU.

## converge_kit

| module | content |
|---|---|
| `config.py` | constants (beam IDs in spatial order, valid subcarriers, ...) and `TaskConfig`: horizon, warm-up, Task 1 class set, beam output as IDs or positions |
| `data.py` | `read_index`, `Recording` (frame times, SRS, labels; frames read on demand) |
| `steps.py` | the steps of each task (Task 1 camera frames, Task 2 beam updates): which SRS and which frame each step gets; the step inputs |
| `interface.py` | ONNX input and output names, shapes and types; state rules |
| `targets.py` | Task 1 and Task 2 targets at t + horizon, -1 at steps that are not scored |
| `metrics.py` | Task 1: macro F1 (main), accuracy, per-class F1, blocked-vs-none F1. Task 2: top-2 (main), top-1, mean beam distance, scores on the steps where the beam changes. The latency penalty and the ranking score |
| `reference.py` | no-learning references: Task 2 two most frequent beams; Task 1 always none (and, for scale only, Task 2 current + previous beam and Task 1 current label, which use data a model does not get) |
| `splits.py` | suggested validation recordings; Task 1 does not use day 1 |
| `check_reference.py` | scores of the references: `python -m converge_kit.check_reference --dataset-root ../dataset` |
| `evaluate.py` | the evaluation program (ONNX, step by step) |
| `check_model.py` | check a model before submitting |
| `reference_onnx.py` | the references as ONNX models (examples of the interface) |

`--horizon-steps`, `--warmup-steps`, `--task1-classes partial_as_full|three|partial_ignored` and
`--beam-output id|position` change the task. They are only for your own experiments: submissions are always
evaluated with the defaults.

## Checks

    python tests/test_core.py --dataset-root ../dataset
    python tests/test_evaluate.py --dataset-root ../dataset
    python tests/test_baseline_export.py --dataset-root ../dataset

`test_core` checks every training recording:
- Task 1: 2 or 3 SRS per step, and none dropped; no SRS is ever given before its time;
- Task 2: SRS exactly every 40 ms; each step is the next 2 SRS (80 ms); its frame is the newest one
  captured at or before the step; the target is the beam 12 SRS = 480 ms later;
- the step inputs have the interface shapes;
- targets are shifted by exactly the horizon.

`test_evaluate` checks the evaluation program:
- the state is passed on from step to step and reset for each recording;
- the inputs of each step are right, in both tasks;
- the reference ONNX models score exactly as the numpy references;
- broken models are rejected, also a Task 1 model that outputs probabilities and a Task 2 model that declares
  `srs_beam` or the wrong number of SRS slots; Task 1 outputs other than 0 and 1 count as a wrong class;
- `check_model` and the evaluation both reject outputs and states that have the wrong length at run time;
- the file rules are checked: one file, opset, file size, state size;
- the predictions file (`--predictions`) gives the same scores again;
- the latency penalty and the ranking score, at hand-computed values.

`test_baseline_export` exports every variant of the baseline (task, inputs, video mode, memory) and checks
that the ONNX model run step by step gives the same outputs as the PyTorch model.

## License

The code is released under the MIT license, see `LICENSE`. The dataset has its own license (CC BY-NC 4.0).
