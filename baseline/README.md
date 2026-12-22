# Baselines

Run the baselines from the main folder of the kit, one level above this one:

```bash
python -m baseline.train --task 1 --inputs both --dataset-root ../dataset --out runs/task1_both
python -m baseline.train --task 2 --inputs both --dataset-root ../dataset --out runs/task2_both
```

Each run keeps the checkpoint with the best validation score, exports it to `runs/<name>/model.onnx`, and evaluates this file step by step on the validation recordings. The scores are printed and saved in `runs/<name>/result.json`.

The first run with images takes longer, because it prepares every training frame once and stores the result in `cache/` (about 2 GB). Later runs reuse it.

## Network

The network follows the 2026 baselines and has three parts:

- **Image branch:** the frame is averaged down to 96×128 pixels and passed through a 3-layer CNN.
- **Radio branch:** the SRS of the step are reduced to their signal powers and passed through an MLP. In Task 1, the serving beam is added.
- **Classifier:** the features of both branches are concatenated and classified. In Task 2, a GRU before the classifier remembers past steps; its hidden state is the `state` of the ONNX model.

All input processing is part of the exported model, so the model takes the raw inputs of each step. Blocked steps are rarer than unblocked ones, so the training loss of Task 1 gives them more weight.

## Options

| Option | Values |
|---|---|
| `--inputs` | `image`, `radio` or `both` (default) |
| `--video-mode` | `rgbd` (default, color and disparity), `rgb` or `disparity` |
| `--backbone` | `simple` (default) or `resnet18` |
| `--pretrained` | start the ResNet18 from ImageNet weights |
| `--freeze-backbone` | keep the backbone weights fixed |
| `--image-factor` | how much the frame is averaged down; default 8, which gives 96×128 |
| `--temporal` | `none` (default in Task 1) or `gru` (default in Task 2) |
| `--window` | number of steps in a training window, default 64 |
| `--cache-dir` | where the prepared frames are stored, default `cache/` |

`python -m baseline.train --help` lists the remaining options.

Four options change the task itself: `--horizon-steps`, `--warmup-steps`, `--task1-classes` and `--beam-output`. They are only for your own experiments. Submissions are always evaluated with the default values.

## About the scores

The scores in the [main README](../README.md#4-train-a-baseline) are averages over the random seeds 42, 43 and 44. The validation recordings are also used to choose the checkpoint, so these scores are somewhat optimistic. They also change a lot from epoch to epoch, so do not read too much into small differences.

## How long image backbones take

The table gives the approximate time per step for one frame at different image sizes, measured on the CPU used for the official timing (AMD EPYC 7742, 8 threads). Other CPUs can differ, especially for ConvNeXt. As a reminder, the score is reduced above 80 ms, and a model above 200 ms is not ranked.

| Backbone | 96×128 | 192×256 | 384×512 | 768×1024 |
|---|---|---|---|---|
| ResNet18 | 5 ms | 9 ms | 25 ms | 88 ms |
| ResNet50 | 8 ms | 17 ms | 55 ms | 210 ms |
| ConvNeXt-Tiny | 14 ms | 36 ms | 121 ms | 427 ms |
