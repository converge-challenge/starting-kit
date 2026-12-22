# CONVERGE Challenge 2027 starting kit

This is the starting kit for the CONVERGE Challenge 2027, an ICASSP 2027 Signal Processing Grand Challenge and part of the IEEE SPS Challenge Program. It has everything you need to go from the data to a valid submission:

- `converge_kit/`: data loading, the evaluation program and a model check
- `baseline/`: baselines for both tasks, using images, radio data or both
- `examples/`: a transformer that remembers past steps

This page shows how to use the kit. The tasks, the rules and the complete submission format are described in the [participant guidelines](CONVERGE_Challenge_2027_Guidelines.pdf). For dates, news and registration, see the challenge website: https://converge-challenge.github.io.

## 1. Install

With conda installed, download the kit, create the environment and install `converge_kit`:

```bash
git clone https://github.com/converge-challenge/starting-kit.git
cd starting-kit
conda env create -f environment.yml
conda activate converge2027
pip install -e .
```

To train on an NVIDIA GPU, use `environment.gpu.yml` instead of `environment.yml`. If ONNX Runtime 1.32 does not install on your machine, see [Common problems](#6-common-problems).

## 2. Get the data

Register your team on the [challenge website](https://converge-challenge.github.io). After you submit the registration form, you get the link and the password to download the training data.

Unpack all archives next to the kit, so that the two folders sit side by side:

```text
├── starting-kit/     this repository
└── dataset/          the training data
```

If you only want to work with the radio data, the base archive is enough.

All commands below are run from `starting-kit/` and look for the data in `../dataset`.

## 3. Try the evaluation

Before you train anything, you can test your setup with a reference model. It involves no learning: for Task 2, it always answers with the two most frequent beams of the training data.

```bash
# write the reference models
python -m converge_kit.reference_onnx --out reference_models

# check that the model follows the submission rules
python -m converge_kit.check_model reference_models/task2_frequent.onnx --task 2 --dataset-root ../dataset

# score it on the validation recordings
python -m converge_kit.evaluate --model reference_models/task2_frequent.onnx --task 2 --dataset-root ../dataset
```

The last command should report a top-2 accuracy of 0.453.

The validation recordings are a part of the training data that we suggest for comparing models. You are free to split the data differently.

## 4. Train a baseline

```bash
python -m baseline.train --task 1 --inputs both --dataset-root ../dataset --out runs/task1_both
python -m baseline.train --task 2 --inputs both --dataset-root ../dataset --out runs/task2_both
```

Each run trains a model, exports it to `runs/<name>/model.onnx` and scores the exported file on the validation recordings. To use only one modality, replace `both` with `image` or `radio`. Models that use images train much faster on a GPU; for radio-only models, a CPU is enough.

With the default settings, the baselines reach these validation scores (mean ± standard deviation over three runs):

| Model | Task 1: macro F1 | Task 2: top-2 accuracy |
|---|---|---|
| Reference, no learning | 0.404 | 0.453 |
| Baseline, image | 0.565 ± 0.035 | 0.755 ± 0.021 |
| Baseline, radio | 0.774 ± 0.005 | 0.613 ± 0.016 |
| Baseline, image and radio | 0.745 ± 0.014 | 0.830 ± 0.037 |

The [baseline README](baseline/README.md) describes the network and its options. It also lists how long common image backbones take per step, which helps you to choose one that is fast enough.

## 5. Build your own model

You submit one ONNX file per task. The evaluation calls it once per step, and each time the model predicts what happens 6 steps later:

- **Task 1 (blockage):** one step is one camera frame, every 83.3 ms. The model receives this frame and the SRS channel estimates that arrived since the previous one. It predicts whether the UE (the phone) will be blocked 500 ms later.
- **Task 2 (beam):** one step is one beam update, every 80 ms. The model receives the two SRS of this step and the newest camera frame. It gives its first and second choice for the serving beam 480 ms later.

The inputs and outputs have fixed names. Declare only the inputs that your model uses:

| | Task 1 | Task 2 |
|---|---|---|
| Image inputs | `rgb`, `disparity` | `rgb`, `disparity` |
| Radio inputs | `srs`, `srs_mask`, `srs_beam` | `srs`, `srs_mask` |
| Output | `blocked`: 1 if blocked, 0 if not | `beams`: two beam IDs, best first |

The model sees only the current step. To remember earlier steps, it can keep its own memory in `state*` inputs and `state*_out` outputs, which the evaluation passes from one step to the next.

These files are good places to start:

- [interface.py](converge_kit/interface.py) defines all names, shapes and types, and the rules for the state.
- [reference_onnx.py](converge_kit/reference_onnx.py) shows the smallest complete models, without state.
- [transformer_state.py](examples/transformer_state.py) shows a transformer that keeps the last 32 steps in its state.

Before you submit, check and score your model:

```bash
python -m converge_kit.check_model my_model.onnx --task 1 --dataset-root ../dataset
python -m converge_kit.evaluate --model my_model.onnx --task 1 --dataset-root ../dataset
```

`check_model` tells you whether the file follows the submission rules and how long it takes per step. `evaluate` runs the model in the same way as the organizers do on the hidden test data.

## 6. Common problems

**The weights are in a second file.** Recent PyTorch versions save the weights separately, in `model.onnx.data`. A submission must be a single file, so pass `external_data=False` to `torch.onnx.export`.

**Some steps in Task 1 have no SRS.** This happens in a few steps at the start and the end of a recording, where `srs_mask` is all zeros. If your model averages over the SRS, make sure that it does not divide by zero. A NaN that gets into the state can spoil the rest of the recording.

**The Task 1 model outputs a probability.** The output `blocked` must be the decision itself, 0 or 1. The threshold is therefore part of your model.

**The Task 2 model is rejected because of `srs_beam`.** The serving beam is what Task 2 asks you to predict, so this input exists only in Task 1.

**The model is too slow.** Above 80 ms per step, the score is reduced; above 200 ms, the model is not ranked. The organizers measure this time on an AMD EPYC 7742 CPU with 8 threads. If you want to use several frames, store their features in the state. Processing all of them again at every step takes much longer.

**ONNX Runtime 1.32 does not install.** The organizers run all models with this version. It needs Python 3.11 or newer, and it is available for Windows, Linux (glibc 2.28 or newer) and Apple-silicon Macs (macOS 14 or newer), but not for Intel Macs. On other machines, remove `==1.32.*` from the environment file and work with the newest version that installs. Before you submit, run `check_model` once with version 1.32, for example in Docker or Google Colab.

## 7. Find your way around the code

| File | What it does |
|---|---|
| `converge_kit/data.py` | reads the recordings |
| `converge_kit/steps.py`, `targets.py` | build the steps, the model inputs and the targets |
| `converge_kit/config.py` | holds the constants, such as the beam IDs in spatial order |
| `converge_kit/splits.py` | lists the suggested validation recordings |
| `converge_kit/evaluate.py`, `metrics.py` | run the evaluation and compute the scores |
| `tests/` | check the kit itself, for example with `python tests/test_core.py --dataset-root ../dataset` |

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The dataset has its own license (CC BY-NC 4.0).
