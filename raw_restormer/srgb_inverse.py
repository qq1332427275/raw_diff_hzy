"""Map a linear RGB image back to the sRGB photo it was degraded from (project-written).

Every exported sample was made from an sRGB photo: decode to linear, change contrast and
saturation in YUV, darken, mix colours (ccm), scale channels (color_ratio). Those steps are
affine per pixel, so undoing them is one 3x3 matrix, one offset and a brightness slope:

    srgb = encode((linear @ matrix.T + offset) / shading)

The same transform is applied to the label and to a model's output, so a perfect linear
prediction gives a perfect sRGB image.

Two numbers the transform needs were not exported. `recover` finds them by comparing the label
with the exported photo (`srgb_input`):
  bias  the constant the contrast change added (it depends on the mean of the uncropped patch)
  gain  night only: the factor of the forced over-exposure, 1 for ordinary samples
Tele samples with a brightness slope also need the random rotation; the best of 8 is taken.
"""

import numpy as np

from .data import PARAM_FIELD, linear_target

# OpenCV's float RGB<->YUV constants, chroma centred on 0 (the 0.5 shift cancels out here).
RGB_TO_YUV = np.array([[0.299, 0.587, 0.114], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
RGB_TO_YUV[1] = 0.492 * (np.array([0, 0, 1.0]) - RGB_TO_YUV[0])
RGB_TO_YUV[2] = 0.877 * (np.array([1.0, 0, 0]) - RGB_TO_YUV[0])
YUV_TO_RGB = np.array([[1, 0, 1.140], [1, -0.395, -0.581], [1, 2.032, 0]])

PATCH, MARGIN = 544, 16   # both exports crop the label from the middle of a 544-pixel patch
CELL = 16                 # `recover` compares 16x16 block means
TOLERANCE = 0.05          # a block is an outlier beyond 5% of the photo's brightness range
MAX_OUTLIERS = 0.02       # pasted squares cover 7% of the image or more
GAIN_MARGIN = 0.05        # a fitted gain within 5% of 1 counts as 1
MAX_FLAT = 0.03           # share of blocks that are one exact colour in the label but not in the photo
MIN_ROUNDTRIP = 25.0      # dB between the inverted label and the photo; below it the label has lost too much


def decode(srgb, scene):
    """sRGB -> linear with the curve that scene's degradation used."""
    x = np.clip(srgb, 0, 1)
    if scene == "tele":
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return x ** 2.2


def encode(linear, scene):
    """Linear -> sRGB, the inverse of `decode`, clipped to [0, 1]."""
    x = np.clip(linear, 0, 1)
    if scene == "tele":
        return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return x ** (1 / 2.2)


def sample_params(field, scene):
    """Read the exported augmentation parameters of one sample into a plain dict."""
    aug = [float(v) for v in field("aug_params")]
    params = dict(scene=scene, ccm=field("ccm").astype(float).tolist(),
                  color_ratio=field("color_ratio").astype(float).tolist(),
                  bias=0.0, gain=1.0, orientation=0)
    if scene == "tele":
        params.update(darker=aug[0], slope=aug[1:3], contrast=aug[3], saturation=aug[5], scale=1.0)
    else:
        info = np.asarray(field("ivst_info"), dtype=float)
        # The photo was divided by the N-frame exposure, ivst_info[7] * ivst_info[8].
        params.update(darker=1 / aug[0], slope=[0.0, 0.0], contrast=aug[1], saturation=aug[3],
                      scale=float(info[7] * info[8]))
    return params


def shading(params):
    """Brightness map the photo was multiplied by, (512, 512): darkening times a linear slope."""
    sx, sy = params["slope"]
    if sx == 0 and sy == 0:
        return np.full((PATCH - 2 * MARGIN,) * 2, params["darker"])
    ramp = np.arange(PATCH) / PATCH
    full = (1 - sx * ramp)[None, :] * (1 - sy * ramp)[:, None] * params["darker"]
    k = params["orientation"]
    full = np.rot90(np.fliplr(full) if k >= 4 else full, k % 4)
    return full[MARGIN:-MARGIN, MARGIN:-MARGIN].copy()


def undo_colour(params):
    """(to_yuv, to_rgb): linear RGB -> YUV after the contrast change -> RGB before it."""
    mix = np.diag(params["color_ratio"]) @ np.array(params["ccm"]) @ YUV_TO_RGB
    to_yuv = np.linalg.inv(mix) * params["scale"]
    stretch = np.diag([params["contrast"], params["saturation"], params["saturation"]])
    return to_yuv, np.linalg.inv(stretch @ RGB_TO_YUV)


def to_srgb(linear, params):
    """Linear RGB (3, H, W) -> sRGB (3, H, W) in [0, 1]. Used for labels and predictions alike."""
    to_yuv, to_rgb = undo_colour(params)
    matrix = to_rgb @ to_yuv / params["gain"]
    offset = to_rgb @ np.array([params["bias"], 0, 0])
    rgb = np.einsum("ij,jhw->ihw", matrix, linear.astype(np.float64)) - offset[:, None, None]
    return encode(rgb / shading(params), params["scene"]).astype(np.float32)


def block_means(image):
    """Mean of each CELL x CELL block of a 2-D array, flattened."""
    h, w = (n // CELL for n in image.shape)
    return image[:h * CELL, :w * CELL].reshape(h, CELL, w, CELL).mean((1, 3)).ravel()


def outlier_share(x, y, slope, bias, saturated):
    """Share of blocks that do not lie on y = slope * x + bias.

    A saturated block only shows a lower bound of its brightness, so it may lie below the line but
    not above it: that is a bright square pasted on a darker picture.
    """
    spread = np.percentile(x, 99) - np.percentile(x, 1)
    miss = y - slope * x - bias
    limit = TOLERANCE * slope * max(spread, 1e-6)
    return float(np.where(saturated, miss > limit, np.abs(miss) > limit).mean())


def fit_line(x, y, usable, rng, draws=2000):
    """Line through most blocks (RANSAC, then least squares on the blocks that fit)."""
    index = np.flatnonzero(usable)
    i, j = rng.choice(index, draws), rng.choice(index, draws)
    spread = np.percentile(x, 99) - np.percentile(x, 1)
    ok = np.abs(x[i] - x[j]) > 0.1 * spread
    if not ok.any():
        return None
    slope = (y[i][ok] - y[j][ok]) / (x[i][ok] - x[j][ok])
    bias = y[i][ok] - slope * x[i][ok]
    keep = slope > 0
    if not keep.any():
        return None
    slope, bias = slope[keep], bias[keep]
    fits = (np.abs(y[index] - slope[:, None] * x[index] - bias[:, None])
            <= TOLERANCE * slope[:, None] * spread)
    inside = index[fits[fits.sum(1).argmax()]]
    if len(inside) < 10:
        return None
    slope, bias = np.polyfit(x[inside], y[inside], 1)
    return (slope, bias) if slope > 0 else None


def recover(label, photo, params, rng):
    """Fill in bias, gain and orientation; return (params, outlier share).

    In YUV after undoing the colour mix, label brightness must be a straight line of the photo's
    brightness: slope = contrast * gain. Blocks off that line are content the photo does not
    have, i.e. the squares the degradation pastes into some labels.
    """
    scene = params["scene"]
    to_yuv, _ = undo_colour(params)
    y = block_means(np.einsum("j,jhw->hw", to_yuv[0], label.astype(np.float64)))
    saturated = block_means((label.max(0) >= 0.98).astype(float)) > 0.1
    if (~saturated).sum() < 100:
        return params, 1.0   # nearly everything is saturated, nothing to compare
    luma = np.einsum("j,jhw->hw", RGB_TO_YUV[0], decode(photo.astype(np.float64), scene))
    best = None
    for k in range(8 if any(params["slope"]) else 1):
        trial = dict(params, orientation=k)
        x = block_means(luma * shading(trial))
        bias = float(np.median((y - params["contrast"] * x)[~saturated]))
        share = outlier_share(x, y, params["contrast"], bias, saturated)
        miss = float(np.abs(y - params["contrast"] * x - bias)[~saturated].sum())
        trial.update(bias=bias, gain=1.0)
        if best is None or (share, miss) < best[1:3]:
            best = (trial, share, miss, x)
    trial, share, _, x = best
    if share > MAX_OUTLIERS:
        line = fit_line(x, y, ~saturated, rng)
        if line:
            slope, bias = line
            gain = slope / params["contrast"]
            fitted = outlier_share(x, y, slope, bias, saturated)
            if fitted < share and (scene == "night" or abs(gain - 1) < GAIN_MARGIN):
                gain = 1.0 if abs(gain - 1) < GAIN_MARGIN else gain
                trial.update(gain=float(gain), bias=float(bias / gain))
                share = fitted
    return trial, share


def flat(image):
    """1 where a pixel equals its right and lower neighbours in every channel, (H, W)."""
    image = np.pad(image, ((0, 0), (0, 1), (0, 1)), mode="edge")
    step = np.maximum(np.abs(image[:, 1:, :-1] - image[:, :-1, :-1]), np.abs(image[:, :-1, 1:] - image[:, :-1, :-1]))
    return (step.max(0) < 1e-7 * max(float(np.abs(image).max()), 1e-12)).astype(float)


def flat_share(label, photo):
    """Share of blocks that are one colour in the label only: a pasted square, or saturated detail.

    Whole blocks, because dark labels have scattered equal pixels from their 16-bit rounding.
    """
    return float(((block_means(flat(label)) > 0.95) & (block_means(flat(photo.astype(np.float64))) < 0.5)).mean())


def psnr(a, b):
    """PSNR in dB of two arrays in [0, 1]."""
    return float(-10 * np.log10(np.mean((a - b) ** 2) + 1e-12))


def screen(field, scene, seed=0):
    """Check one exported sample. Returns a JSON-friendly row; row["keep"] says if it is usable."""
    label = linear_target(np.asarray(field("target"), dtype=np.float64),
                          field(PARAM_FIELD[scene]), scene)
    photo = field("srgb_input")
    params, share = recover(label, photo, sample_params(field, scene), np.random.default_rng(seed))
    row = dict(params, outliers=round(share, 4), flat=round(flat_share(label, photo), 4),
               roundtrip_psnr=round(psnr(to_srgb(label, params), photo), 2))
    row["keep"] = bool(share <= MAX_OUTLIERS and row["flat"] <= MAX_FLAT
                       and row["roundtrip_psnr"] >= MIN_ROUNDTRIP)
    return row
