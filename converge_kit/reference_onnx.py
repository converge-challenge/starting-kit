"""The no-learning references as ONNX models, also small examples of the interface.

    python -m converge_kit.reference_onnx --out reference_models

task2_frequent.onnx      always the two most frequent beams of the training data
                         (reference.TASK2_FREQUENT_BEAMS; declares srs_mask [2] only, and ignores it).
task1_always_none.onnx   predicts none at every step (declares srs_mask [3] only, and ignores it).

For a model with state, see the baselines (GRU) and examples/transformer_state.py.
"""
import argparse
from pathlib import Path

import torch
from torch import nn

from .config import SRS_SLOTS
from .reference import TASK2_FREQUENT_BEAMS


class FrequentBeams(nn.Module):
    def __init__(self, beams=TASK2_FREQUENT_BEAMS):
        super().__init__()
        self.register_buffer("beams", torch.tensor(beams, dtype=torch.int64))

    def forward(self, srs_mask):
        return self.beams + 0 * srs_mask.sum().long()


class AlwaysNone(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("blocked", torch.zeros(1, dtype=torch.int64))          # 0 = none

    def forward(self, srs_mask):
        return self.blocked + 0 * srs_mask.sum().long()


def export(model, args, input_names, output_names, path):
    model.eval()
    # the older exporter (dynamo=False) writes one file; with dynamo=True also give external_data=False
    kw = dict(input_names=input_names, output_names=output_names, opset_version=17)
    try:
        torch.onnx.export(model, args, str(path), dynamo=False, **kw)
    except TypeError:                                            # older torch without the dynamo argument
        torch.onnx.export(model, args, str(path), **kw)
    return path


def export_all(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p2 = export(FrequentBeams(), (torch.ones(SRS_SLOTS[2]),), ["srs_mask"], ["beams"], out / "task2_frequent.onnx")
    p1 = export(AlwaysNone(), (torch.ones(SRS_SLOTS[1]),), ["srs_mask"], ["blocked"], out / "task1_always_none.onnx")
    return [p1, p2]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="reference_models")
    a = ap.parse_args(argv)
    for p in export_all(a.out):
        print("wrote", p)


if __name__ == "__main__":
    main()
