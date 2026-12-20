"""Baseline network, shared by both tasks. It follows the 2026 baselines:
image branch (3-layer CNN, or ResNet18 with its first layer adapted to the number of channels)
+ radio branch (MLP) -> concatenation -> classifier.

Changes from 2026:
- the radio input is the SRS channel, reduced to powers (features.RadioFeatures) instead of E2 KPIs;
  Task 1 adds the serving beam, which Task 2 models do not get;
- --inputs image|radio|both chooses the branches;
- optional GRU before the classifier (--temporal gru), whose hidden state is the ONNX state;
- the input processing runs inside the exported model, which takes the raw step inputs;
- one step is one camera frame in Task 1 and one beam update (2 SRS, 80 ms) in Task 2 (converge_kit.steps).
"""
import torch
from torch import nn

from converge_kit.config import BEAM_IDS, N_BEAMS, SRS_SLOTS

from .features import ImagePre, RadioFeatures, image_channels, uses_beam


def simple_cnn(in_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1), nn.Flatten())


def resnet18(in_ch, pretrained):
    from torchvision import models
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    if in_ch != 3:                                           # as in 2026: average the RGB filters for extra channels
        old = net.conv1
        new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        with torch.no_grad():
            mean = old.weight.mean(1, keepdim=True)
            new.weight.copy_(mean if in_ch == 1 else torch.cat([old.weight, mean.expand(-1, in_ch - 3, -1, -1)], 1))
        net.conv1 = new
    net.fc = nn.Identity()
    return net


class BaselineNet(nn.Module):
    def __init__(self, task, inputs="both", video_mode="rgbd", backbone="simple", pretrained=False,
                 freeze_backbone=False, temporal="none", image_factor=8, radio_dim=64, hidden=64, gru_hidden=96,
                 n_classes=2):
        """n_classes: Task 1 classes (2: none, blocked); Task 2 always has one output per beam."""
        super().__init__()
        assert inputs in ("image", "radio", "both") and temporal in ("none", "gru")
        self.task, self.inputs, self.video_mode, self.temporal = task, inputs, video_mode, temporal
        self.use_image, self.use_radio = inputs in ("image", "both"), inputs in ("radio", "both")
        self.n_out = n_classes if task == 1 else N_BEAMS
        width = 0
        if self.use_image:
            self.pre = ImagePre(image_factor, video_mode)
            c = image_channels(video_mode)
            self.visual = simple_cnn(c) if backbone == "simple" else resnet18(c, pretrained)
            width += 64 if backbone == "simple" else 512
            if freeze_backbone:
                for p in self.visual.parameters():
                    p.requires_grad = False
        if self.use_radio:
            self.radio_features = RadioFeatures(uses_beam(task))
            self.radio = nn.Sequential(nn.Linear(self.radio_features.dim, radio_dim), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                       nn.Linear(radio_dim, radio_dim), nn.ReLU(inplace=True))
            width += radio_dim
        if temporal == "gru":
            self.gru = nn.GRU(width, gru_hidden, batch_first=True)
            width = gru_hidden
        self.classifier = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                        nn.Linear(hidden, self.n_out))

    def forward(self, image=None, radio=None, h0=None):
        """Training path. image: [B, T, C, h, w] already processed by self.pre; radio: [B, T, radio dim]
        from self.radio_features. Returns logits [B, T, n_out] and the last GRU state (or None)."""
        feats = []
        if self.use_image:
            b, t = image.shape[:2]
            feats.append(self.visual(image.flatten(0, 1)).reshape(b, t, -1))
        if self.use_radio:
            feats.append(self.radio(radio))
        x = torch.cat(feats, -1)
        h = None
        if self.temporal == "gru":
            x, h = self.gru(x, h0)
        return self.classifier(x), h


class StepModel(nn.Module):
    """One evaluation step, for ONNX export: raw step inputs (+ state) -> blocked / beams (+ state)."""

    def __init__(self, net, beam_output="id"):
        super().__init__()
        self.net = net
        self.beam_output = beam_output
        self.register_buffer("ids", torch.tensor(BEAM_IDS, dtype=torch.int64))
        names = []
        if net.use_image:
            names += {"rgbd": ["rgb", "disparity"], "rgb": ["rgb"], "disparity": ["disparity"]}[net.video_mode]
        if net.use_radio:
            names += ["srs", "srs_beam", "srs_mask"] if net.radio_features.use_beam else ["srs", "srs_mask"]
        self.input_names = names + (["state_h"] if net.temporal == "gru" else [])
        self.output_names = ["blocked" if net.task == 1 else "beams"] + (["state_h_out"] if net.temporal == "gru" else [])

    def logits(self, *args):
        """The network's outputs at this step [n_out] and the GRU state (or None)."""
        x = dict(zip(self.input_names, args))
        image = radio = None
        if self.net.use_image:
            image = self.net.pre(x.get("rgb"), x.get("disparity"))[None, None]     # [1, 1, C, h, w]
        if self.net.use_radio:
            radio = self.net.radio_features(x["srs"], x.get("srs_beam"), x["srs_mask"])[None, None]
        logits, h = self.net(image, radio, x.get("state_h"))
        return logits[0, 0], h

    def forward(self, *args):
        logits, h = self.logits(*args)
        if self.net.task == 1:
            out = logits.argmax(-1).reshape(1)                                     # 0 none, 1 blocked
        else:
            top = torch.topk(logits, 2).indices
            out = top if self.beam_output == "position" else self.ids[top]
        return (out, h) if self.net.temporal == "gru" else out

    def example_inputs(self):
        from converge_kit.config import FRAME_H, FRAME_W
        n = SRS_SLOTS[self.net.task]                     # SRS slots per step: 3 in Task 1, 2 in Task 2
        ex = {"rgb": torch.zeros(FRAME_H, FRAME_W, 3, dtype=torch.uint8), "disparity": torch.zeros(FRAME_H, FRAME_W),
              "srs": torch.zeros(n, 2, 1024, 2), "srs_beam": torch.full((n,), -1, dtype=torch.int64),
              "srs_mask": torch.zeros(n)}
        if self.net.temporal == "gru":
            ex["state_h"] = torch.zeros(1, 1, self.net.gru.hidden_size)
        return tuple(ex[k] for k in self.input_names)
