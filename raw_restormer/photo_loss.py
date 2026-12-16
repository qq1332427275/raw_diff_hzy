"""L1 loss after the inverse to sRGB, for training (project-written, E012; tele E014).

The VST-domain L1 cannot know how much a sample's inverse enlarges its colour errors (saturation, channel scales,
darkening). Here the prediction and the label go through the sample's own inverse, the torch version of
srgb_inverse.to_srgb for night samples, and are compared as sRGB images.

The inverse is affine per pixel, then a curve:  srgb = encode((matrix @ linear - offset) / shading).
Night: shading is the darkening alone (folded into the matrix) and the curve x^(1/2.2). Tele: shading is the darkening times
a brightness ramp whose direction depends on the sample (srgb_inverse.shading), so it is cut out at the crop's position;
the curve is the sRGB one.
Differences from to_srgb, for training only:
  - Below TOE the curve continues as a straight line, because x^(1/2.2) has an infinite slope at 0 and clipping there
    would stop the gradient. The line ends at FLOOR: to_srgb clips at 0, so an error must not grow without bound.
  - A sample pulls on the output with at most GAIN_CAP times the strength of the VST L1. The inverse enlarges an error
    by 79 times in the median but by up to 126000 times in a few samples.
Without these two, 1% of the samples made 90% of the loss and the first E012 run got worse from its first epoch
(stopped 2026-12-15). Prediction and label share the curve.
Samples that testset.screen would reject (pasted squares, forced over-exposure, label too damaged) get weight 0.

    python -m baseline_restormer.photo_loss ROWS_DIR OUT.npz      rows written by `testset screen`-style jsonl files
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from .data import linear_from_vst
from .srgb_inverse import undo_colour

FLOOR = -0.02    # linear value below which nothing changes any more (about -60 of 255 in sRGB on the straight line)
GAIN_CAP = 500   # largest mean enlargement of one sample that counts in full; 90% of the usable samples are below it
TOE = 0.002      # linear value below which the curve is a straight line (about 15 of 255 in sRGB)
SIZE = 18        # numbers per sample: matrix (9), offset (3), valid, tele, darker, ramp x, ramp y, orientation
NIGHT_TAIL = [0.0, 1.0, 0.0, 0.0, 0.0]   # what files of 13 numbers (E012, E013) mean: night, no ramp


def inverse_numbers(row):
    """One screening row (srgb_inverse.screen) -> SIZE numbers; all zero when the row is not usable."""
    if not row.get("keep"):
        return np.zeros(SIZE)
    to_yuv, to_rgb = undo_colour(row)
    if row["scene"] == "night":
        if any(row["slope"]):
            return np.zeros(SIZE)
        matrix = to_rgb @ to_yuv / row["gain"] / row["darker"]
        offset = to_rgb @ np.array([row["bias"], 0, 0]) / row["darker"]
        return np.concatenate([matrix.ravel(), offset, [1.0], NIGHT_TAIL])
    matrix = to_rgb @ to_yuv / row["gain"]
    offset = to_rgb @ np.array([row["bias"], 0, 0])
    return np.concatenate([matrix.ravel(), offset, [1.0, 1.0, row["darker"], *row["slope"], row["orientation"]]])


def load_numbers(path):
    """{sample name: SIZE float32 numbers} from the file main() writes."""
    with np.load(path) as f:
        numbers = f["numbers"].astype(np.float32)
        if numbers.shape[1] == 13:
            numbers = np.concatenate([numbers, np.tile(np.float32(NIGHT_TAIL), (len(numbers), 1))], 1)
        return dict(zip(f["names"].tolist(), numbers))


def encode(x):
    """Linear -> sRGB as srgb_inverse.encode for night, with a straight line from TOE down to FLOOR; capped at 1."""
    power = 1 / 2.2
    x = torch.clamp(x, min=FLOOR)
    start = TOE ** power
    curve = torch.clamp(x, min=TOE, max=1.0) ** power
    return torch.where(x < TOE, start + power * start / TOE * (x - TOE), curve)


def encode_srgb(x):
    """Linear -> sRGB with the standard curve (srgb_inverse.encode for tele); straight 12.92 x down to FLOOR; capped at 1."""
    x = torch.clamp(x, min=FLOOR)
    curve = 1.055 * torch.clamp(x, min=0.0031308, max=1.0) ** (1 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, 12.92 * x, curve)


def ramp(numbers, corner, height, width):
    """Tele brightness map of one sample at a crop: srgb_inverse.shading in torch, cut at corner (y, x)."""
    from .srgb_inverse import MARGIN, PATCH
    darker, sx, sy, k = numbers[14], numbers[15], numbers[16], int(round(float(numbers[17])))
    r = torch.arange(PATCH, device=numbers.device, dtype=torch.float32) / PATCH
    full = (1 - sx * r)[None, :] * (1 - sy * r)[:, None] * darker
    full = torch.rot90(torch.flip(full, (1,)) if k >= 4 else full, k % 4, (0, 1))[MARGIN:-MARGIN, MARGIN:-MARGIN]
    y, x = int(corner[0]), int(corner[1])
    return full[y:y + height, x:x + width]


def to_photo(vst, terms, numbers, clip, corner=None):
    """VST-domain batch (B,3,H,W) -> sRGB, with each sample's ivst terms (B,5), inverse numbers (B,SIZE) and crop corner (B,2)."""
    linear = linear_from_vst(vst, terms, clip)
    matrix, offset = numbers[:, :9].reshape(-1, 3, 3), numbers[:, 9:12]
    rgb = torch.einsum("bij,bjhw->bihw", matrix, linear) - offset[:, :, None, None]
    tele = numbers[:, 13] > 0.5
    if not tele.any():
        return encode(rgb)
    if corner is None:
        corner = torch.zeros(len(vst), 2, dtype=torch.int64)
    h, w = rgb.shape[-2:]
    shade = torch.stack([ramp(numbers[i], corner[i], h, w) if tele[i] else torch.ones(h, w, device=rgb.device)
                         for i in range(len(rgb))])[:, None]
    return torch.where(tele[:, None, None, None], encode_srgb(rgb / shade), encode(rgb))


def photo_l1(pred, target, terms, numbers, corner=None):
    """Mean absolute sRGB error over the usable samples of the batch, each weighted down to GAIN_CAP; 0 when there is none.

    A sample's gain is the mean |d sRGB error / d output| over its values, measured at the current output.
    """
    use = numbers[:, 12] > 0
    if not use.any():
        return pred.sum() * 0
    if corner is None:
        corner = torch.zeros(len(pred), 2, dtype=torch.int64, device=pred.device)
    pred, target, terms, numbers, corner = (t[use] for t in (pred, target, terms, numbers, corner))
    with torch.no_grad():
        label = to_photo(target, terms, numbers, True, corner)
    error = lambda x: (to_photo(x, terms, numbers, False, corner) - label).abs().mean((1, 2, 3))
    with torch.enable_grad():
        probe = pred.detach().requires_grad_()
        gain = torch.autograd.grad(error(probe).sum(), probe)[0].abs().mean((1, 2, 3)) * probe[0].numel()
    return (torch.clamp(GAIN_CAP / gain.clamp(min=1e-12), max=1) * error(pred)).mean()


def main():
    """Collect screening rows into one file for training."""
    rows = [json.loads(line) for f in sorted(Path(sys.argv[1]).glob("*.jsonl")) for line in f.open()]
    if len({r["name"] for r in rows}) != len(rows):
        raise ValueError("The same sample name was screened twice")
    numbers = np.stack([inverse_numbers(r) for r in rows])
    np.savez_compressed(sys.argv[2], names=np.array([r["name"] for r in rows]), numbers=numbers)
    print(f"{len(rows)} samples, {int(numbers[:, 12].sum())} usable for the sRGB loss")


if __name__ == "__main__":
    main()
