"""Input processing inside the model (exported to ONNX with it), shared by both baselines.

Radio: per SRS, received power of each of the 2 gNB receive ports (dB) and the power of 16 subbands relative to the
total (dB): the raw channel's common phase and delay jump from SRS to SRS, so the baseline uses
powers only. Per step: the mean over the SRS of the step (Task 1: 2 or 3, Task 2: always 2), the beam
of the newest SRS (one-hot; Task 1 only, Task 2 models do not get the beam) and a flag telling whether
the step has any SRS (always 1 in Task 2).
2 + 16 + 6 + 1 = 25 numbers with the beam, 19 without.

Image: RGB-D in 0..1 (no disparity measurement -> 0), average-pooled by an integer factor
(default 8: 768x1024 -> 96x128, keeps 4:3).
"""
import torch
import torch.nn.functional as F
from torch import nn

from converge_kit import interface
from converge_kit.config import BEAM_IDS, DISPARITY_INVALID, VALID_BINS

N_SUBBANDS = 16
RADIO_DIM = 2 + N_SUBBANDS + len(BEAM_IDS) + 1          # with the beam one-hot
RADIO_DIM_NO_BEAM = 2 + N_SUBBANDS + 1


def uses_beam(task):
    """Whether the radio features of this task include the serving beam (Task 2 models do not get it)."""
    return "srs_beam" not in interface.NOT_GIVEN[task]
# rough centring of the dB values (training data: receive-port power median 51 dB, 1-99 % 36-68 dB
# in the units of the SRS file); the exact values do not matter
POWER_DB_CENTRE, POWER_DB_SCALE = 50.0, 10.0


class RadioFeatures(nn.Module):
    """srs [..., K, 2, 1024, 2], srs_beam [..., K], srs_mask [..., K] -> [..., self.dim] (K SRS slots: 3 or 2).
    use_beam=False: no beam one-hot, srs_beam is not used (pass None)."""

    def __init__(self, use_beam=True):
        super().__init__()
        self.use_beam = use_beam
        self.dim = RADIO_DIM if use_beam else RADIO_DIM_NO_BEAM
        self.register_buffer("ids", torch.tensor(BEAM_IDS, dtype=torch.int64))

    def forward(self, srs, srs_beam, srs_mask):
        h = srs[..., VALID_BINS.start:VALID_BINS.stop, :]
        p = (h ** 2).sum(-1)                                              # |H|^2 [..., 3, 2, 768]
        port = 10 * torch.log10(p.mean(-1) + 1e-20)                       # [..., 3, 2] per receive port
        sb = p.sum(-2).reshape(p.shape[:-2] + (N_SUBBANDS, -1)).sum(-1)    # [..., 3, 16]
        rel = 10 * torch.log10(sb / (sb.sum(-1, keepdim=True) + 1e-20) + 1e-6)
        per_srs = torch.cat([(port - POWER_DB_CENTRE) / POWER_DB_SCALE, rel / POWER_DB_SCALE], -1)  # [..., 3, 18]
        m = srs_mask.unsqueeze(-1)
        n = srs_mask.sum(-1, keepdim=True)
        mean = (per_srs * m).sum(-2) / n.clamp(min=1.0)                   # [..., 18]
        if not self.use_beam:
            return torch.cat([mean, (n > 0).float()], -1)
        # beam of the newest SRS: slots are oldest first, so take the last slot with mask 1
        k = torch.arange(srs_mask.shape[-1], device=srs_mask.device)
        last = (srs_mask * (k + 1)).argmax(-1, keepdim=True)              # index of the newest real slot
        newest = torch.gather(srs_beam, -1, last)                         # [..., 1]
        onehot = (newest == self.ids).float() * (n > 0).float()           # [..., 6]
        return torch.cat([mean, onehot, (n > 0).float()], -1)


class ImagePre(nn.Module):
    """rgb uint8 [..., 768, 1024, 3], disparity float32 codes [..., 768, 1024] -> float [..., C, H/f, W/f].
    mode: rgbd (4 channels), rgb (3) or disparity (1)."""

    def __init__(self, factor=8, mode="rgbd"):
        super().__init__()
        self.factor, self.mode = factor, mode

    def forward(self, rgb=None, disparity=None):
        chans = []
        if self.mode in ("rgbd", "rgb"):
            nd = rgb.dim()                     # explicit positive permutation (ONNX Transpose has no negative axes)
            chans.append(rgb.permute(*range(nd - 3), nd - 1, nd - 3, nd - 2).float() / 255.0)
        if self.mode in ("rgbd", "disparity"):
            d = torch.where(disparity < DISPARITY_INVALID, disparity / (16.0 * 255.0), torch.zeros_like(disparity))
            chans.append(d.unsqueeze(-3))
        x = torch.cat(chans, -3) if len(chans) > 1 else chans[0]
        if self.factor > 1:
            lead = x.shape[:-3]
            x = F.avg_pool2d(x.reshape((-1,) + tuple(x.shape[-3:])), self.factor)
            x = x.reshape(tuple(lead) + tuple(x.shape[-3:]))
        return x


def image_channels(mode):
    return {"rgbd": 4, "rgb": 3, "disparity": 1}[mode]
