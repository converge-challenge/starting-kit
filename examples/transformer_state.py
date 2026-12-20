"""Example: a transformer over the last K steps, as an ONNX model with state.

The evaluation calls the model once per step (here Task 2: one beam update, 2 SRS, every 80 ms), so a
transformer cannot see the whole recording at once. Instead the model keeps the last K step embeddings in its state (a sliding window):

    state_buf [K, D]   embeddings of the last K steps, oldest first (zeros at the start of a recording)
    state_n   [1]      how many of them are real (0 at the start, at most K)

At every step it embeds the new inputs, drops the oldest row of the buffer and appends the new one,
then runs the transformer over the K rows (rows that are not real yet are masked out) and reads the
output of the newest row. Training uses the same windows, so training and evaluation agree.
Cost per step: one transformer pass over K tokens (K = 32 here: 2.6 s of history).

This model is untrained; it only shows the mechanism. Check that the ONNX model, run step by step by
the evaluation program, gives the same output as the PyTorch model run over whole windows:

    python examples/transformer_state.py --dataset-root ../dataset
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline.data import radio_features  # noqa: E402
from baseline.features import RADIO_DIM_NO_BEAM, RadioFeatures  # noqa: E402
from converge_kit import data, evaluate, reference_onnx, splits  # noqa: E402
from converge_kit.config import BEAM_IDS, N_BEAMS, SRS_SLOTS  # noqa: E402


class Block(nn.Module):
    """Pre-norm transformer layer with a key mask (written out, so it exports to any opset)."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, key_ok):                        # x [B, K, D], key_ok [B, K] bool
        b, k, d = x.shape
        q, kk, v = self.qkv(self.n1(x)).reshape(b, k, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        att = (q @ kk.transpose(-1, -2)) / (d // self.h) ** 0.5
        att = att.masked_fill(~key_ok[:, None, None, :], -1e9).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(b, k, d))
        return x + self.mlp(self.n2(x))


class WindowTransformer(nn.Module):
    def __init__(self, k=32, d=32, heads=4, layers=2):
        super().__init__()
        self.k = k
        self.embed = nn.Linear(RADIO_DIM_NO_BEAM, d)          # Task 2: radio features without the beam
        self.pos = nn.Parameter(torch.randn(k, d) * 0.02)    # position in the window (k-1 = newest)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.head = nn.Linear(d, N_BEAMS)

    def forward_window(self, emb, n):
        """emb [B, K, D] (oldest first, newest last), n [B] number of real rows -> logits [B, 6]."""
        key_ok = torch.arange(self.k, device=emb.device)[None, :] >= (self.k - n)[:, None]
        x = emb + self.pos
        for blk in self.blocks:
            x = blk(x, key_ok)
        return self.head(x[:, -1])

    def forward_sequence(self, radio):
        """Training path: radio features of a whole recording [T, RADIO_DIM_NO_BEAM] -> logits [T, 6],
        each step seeing only its own window of the last K steps."""
        e = self.embed(radio)
        pad = torch.cat([e.new_zeros(self.k - 1, e.shape[1]), e])
        win = pad.unfold(0, self.k, 1).permute(0, 2, 1)       # [T, K, D]
        n = torch.clamp(torch.arange(1, len(e) + 1, device=e.device), max=self.k)
        return self.forward_window(win, n)


class Step(nn.Module):
    """ONNX step model: raw SRS inputs + state -> beams + state."""

    def __init__(self, net):
        super().__init__()
        self.net, self.features = net, RadioFeatures(use_beam=False)
        self.register_buffer("ids", torch.tensor(BEAM_IDS, dtype=torch.int64))

    def forward(self, srs, srs_mask, state_buf, state_n):
        e = self.net.embed(self.features(srs, None, srs_mask))              # [D]
        buf = torch.cat([state_buf[1:], e[None]], 0)                         # drop oldest, append newest
        n = torch.clamp(state_n + 1, max=float(self.net.k))
        logits = self.net.forward_window(buf[None], n)[0]
        return self.ids[torch.topk(logits, 2).indices], buf, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-root", default="dataset")
    a = ap.parse_args()
    torch.manual_seed(0)
    net = WindowTransformer().eval()
    step = Step(net).eval()
    n = SRS_SLOTS[2]                                          # Task 2: 2 SRS per step
    ex = (torch.zeros(n, 2, 1024, 2), torch.zeros(n),
          torch.zeros(net.k, net.embed.out_features), torch.zeros(1))
    rows = data.read_index(a.dataset_root)
    r = next(r for r in rows if r["session_id"] == splits.VALIDATION_SESSIONS[4])
    rec = data.Recording(a.dataset_root, r["session_id"], r)
    with tempfile.TemporaryDirectory() as tmp:
        p = reference_onnx.export(step, ex, ["srs", "srs_mask", "state_buf", "state_n"],
                                  ["beams", "state_buf_out", "state_n_out"], Path(tmp) / "transformer.onnx")
        sess = evaluate.open_session(p, 8)
        info = evaluate.inspect(sess, 2)
        print(f"ONNX model: inputs {sorted(info['need'])}, state {info['state_names']} ({info['state_mb'] * 1024:.1f} KB)")
        timings = []
        onnx_beams = evaluate.run_recording(sess, info, rec, 2, timings)
    with torch.no_grad():
        logits = net.forward_sequence(torch.from_numpy(radio_features(rec, 2)))
    torch_beams = np.array(BEAM_IDS)[torch.topk(logits, 2).indices.numpy()]
    same = (onnx_beams == torch_beams).all(1).mean()
    print(f"{rec.session_id}: {len(onnx_beams)} steps; ONNX step by step = PyTorch whole windows on {same:.1%} of steps; "
          f"{np.mean(timings) * 1e3:.2f} ms per step")
    assert same == 1.0


if __name__ == "__main__":
    main()
