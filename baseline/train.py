"""Train a baseline, export it to ONNX and evaluate the ONNX file like the organisers do.

    python -m baseline.train --task 2 --inputs both --dataset-root ../dataset --out runs/task2_both
    python -m baseline.train --task 1 --inputs image --video-mode rgb --out runs/task1_rgb

Defaults: Task 1 has no memory (--temporal none, as in 2026); Task 2 uses a GRU (--temporal gru).
Steps (converge_kit.steps): Task 1 one per camera frame, Task 2 one per beam update (2 SRS, 80 ms);
--window counts steps.
Validation: the suggested validation recordings (converge_kit.splits); the checkpoint with the best
validation score (Task 1 macro F1, Task 2 top-2) is kept. No tuning: fixed settings for all variants.

Task 1 classes (--task1-classes): the network has one output per class, and the exported model gives the
class with the larger output.
  partial_as_full  (default) two classes: none, blocked (partial or full)
  three            three classes: none, partial, full
  partial_ignored  two classes: none, full; frames labelled partial are left out of training and scoring
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from converge_kit import config, data, evaluate, metrics, reference_onnx, splits

from .data import Sequences
from .model import BaselineNet, StepModel


def default_temporal(task):
    return "none" if task == 1 else "gru"


@torch.no_grad()
def validate(net, seqs, task, cfg, device):
    """Run each validation recording from a zero state, like the evaluation, and score it."""
    net.eval()
    ys, outs, curs = [], [], []
    for i in range(len(seqs)):
        img, rad, _ = seqs.window(i, 0, len(seqs.y[i]))
        logits, _ = net(None if img is None else img[None].to(device), None if rad is None else rad[None].to(device))
        logits = logits[0].float().cpu()
        y = seqs.y[i]
        m = y >= 0
        ys.append(y[m])
        outs.append(logits[torch.from_numpy(m)])
        if task == 2:
            curs.append(seqs.current[i][m])
    y = np.concatenate(ys)
    out = torch.cat(outs)
    if task == 1:
        s = metrics.task1_scores(y, out.argmax(-1).numpy(), cfg.task1_class_names)
        return s["macro_f1"], s
    top = torch.topk(out, 2).indices.numpy()
    s = metrics.task2_scores(y, top[:, 0], top[:, 1], np.concatenate(curs))
    return s["top2"], s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=int, choices=[1, 2], required=True)
    ap.add_argument("--inputs", choices=["image", "radio", "both"], default="both")
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--video-mode", choices=["rgbd", "rgb", "disparity"], default="rgbd")
    ap.add_argument("--backbone", choices=["simple", "resnet18"], default="simple")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--image-factor", type=int, default=8, help="average-pool factor: 8 -> 96x128 (keeps 4:3)")
    ap.add_argument("--temporal", choices=["none", "gru"], default=None, help="default: none for Task 1, gru for Task 2")
    ap.add_argument("--class-weights", choices=["none", "auto"], default=None, help="default: auto for Task 1, none for Task 2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps-per-epoch", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--window", type=int, default=64, help="steps per training window (at most the shortest training recording)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--workers", type=int, default=8)
    config.add_task_args(ap)
    a = ap.parse_args(argv)
    cfg = config.task_config_from_args(a)
    a.temporal = a.temporal or default_temporal(a.task)
    a.class_weights = a.class_weights or ("auto" if a.task == 1 else "none")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "a")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    rows = data.read_index(a.dataset_root)
    tr_ids, va_ids = splits.train_val_ids(rows, a.task)
    say(f"Task {a.task}, inputs {a.inputs}, video {a.video_mode}, backbone {a.backbone}, temporal {a.temporal}; "
        f"{len(tr_ids)} training / {len(va_ids)} validation recordings; config {cfg.as_dict()}")
    use_img, use_rad = a.inputs in ("image", "both"), a.inputs in ("radio", "both")
    kw = dict(task=a.task, cfg=cfg, use_image=use_img, use_radio=use_rad, mode=a.video_mode, factor=a.image_factor,
              cache_dir=a.cache_dir, workers=a.workers, say=say)
    tr, va = Sequences(a.dataset_root, tr_ids, **kw), Sequences(a.dataset_root, va_ids, **kw)
    if a.window > tr.shortest():
        say(f"NOTE: the shortest training recording has {tr.shortest()} steps; training windows have this length, not {a.window}")

    net = BaselineNet(a.task, a.inputs, a.video_mode, a.backbone, a.pretrained, a.freeze_backbone, a.temporal,
                      a.image_factor, n_classes=cfg.n_task1_classes).to(a.device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    say(f"trainable parameters: {n_params}")
    weight = None
    if a.class_weights == "auto":
        cnt = tr.class_counts(net.n_out).astype(float)
        weight = torch.tensor(cnt.sum() / (len(cnt) * np.maximum(cnt, 1)), dtype=torch.float32, device=a.device)
        say(f"class counts {cnt.astype(int).tolist()} -> weights {np.round(weight.cpu().numpy(), 2).tolist()}")
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.weight_decay)

    best, history = -1.0, []
    for ep in range(1, a.epochs + 1):
        net.train()
        t0, losses = time.time(), []
        for _ in range(a.steps_per_epoch):
            img, rad, y = tr.random_batch(rng, a.batch_size, a.window)
            logits, _ = net(None if img is None else img.to(a.device), None if rad is None else rad.to(a.device))
            y = y.to(a.device)
            loss = F.cross_entropy(logits.reshape(-1, net.n_out), y.reshape(-1), weight=weight, ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        score, s = validate(net, va, a.task, cfg, a.device)
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "val": s})
        mark = ""
        if score > best:
            best, mark = score, "  *"
            torch.save(net.state_dict(), out / "best.pt")
        say(f"epoch {ep:3d}  loss {np.mean(losses):.4f}  val {'macroF1' if a.task == 1 else 'top2'} {score:.4f}"
            f"  ({time.time() - t0:.0f} s){mark}")

    net.load_state_dict(torch.load(out / "best.pt", map_location=a.device))
    net = net.cpu().eval()
    step = StepModel(net, cfg.beam_output).eval()
    onnx_path = reference_onnx.export(step, step.example_inputs(), step.input_names, step.output_names, out / "model.onnx")
    say(f"exported {onnx_path} with inputs {step.input_names}")
    val_torch = validate(net, va, a.task, cfg, "cpu")[1]
    res = evaluate.evaluate(onnx_path, a.task, a.dataset_root, cfg, split="validation", verbose=False)
    val_onnx = res["scores"]["validation"]
    key = "macro_f1" if a.task == 1 else "top2"
    say(f"validation {key}: torch {val_torch[key]:.4f}, ONNX step by step {val_onnx[key]:.4f}; "
        f"ONNX latency mean {res['latency']['mean_ms']:.2f} ms, p95 {res['latency']['p95_ms']:.2f} ms")
    if abs(val_torch[key] - val_onnx[key]) > 0.002:
        say("WARNING: the ONNX model scores differently from the PyTorch model")
    json.dump({"args": vars(a), "config": cfg.as_dict(), "trainable_parameters": n_params, "history": history,
               "validation_torch": val_torch, "validation_onnx": res}, open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
