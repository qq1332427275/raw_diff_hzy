"""Project-written readers for exported training samples. All arrays use CHW."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CHANNELS = {"tele": 15, "night": 8, "night-raw": 8}
BLACK_LEVEL = 1 / 16  # normalized black level for exports using the analytic noise model


def sample_paths(root: Path) -> list[Path]:
    """List NPZ samples and the exporter's equivalent per-sample NPY directories."""
    paths = sorted(p for p in root.glob("train_data_*")
                   if (p.is_file() and p.suffix == ".npz") or (p / "data.npy").is_file())
    if not paths:
        raise ValueError(f"No train_data_*.npz files or train_data_*/data.npy under {root}")
    return paths


@contextmanager
def open_sample(path):
    """Yield a field reader and close compressed archives after each sample."""
    if path.is_dir():
        yield lambda key: np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as archive:
            yield archive.__getitem__


PARAM_FIELD = {"tele": "vst_par", "night": "ivst_info", "night-raw": "ivst_info"}


def ivst_terms(params, scene):
    """Reduce one sample's stored VST parameters to (scale, ceiling, offset_r, offset_g, offset_b).

    These five numbers are all that inverting the VST needs, see `linear_target`.
    Tele parameter layout follows the degradation export (vst_par, 21 values).
    """
    params = np.asarray(params, dtype=np.float64)
    if scene == "tele":
        if params.shape != (21,):
            raise ValueError(f"Expected 21 tele VST parameters, got {params.shape}")
        wb = params[:3]
        scale, a_long, b_long, ev_long, ceiling = params[[6, 10, 11, 14, 15]]
        if min(scale, a_long, ev_long) <= 0:
            raise ValueError("Invalid tele VST scale")
        alignment = ev_long * scale / a_long
        noise_ratio = b_long / a_long**2
    else:
        if params.shape != (10,):
            raise ValueError(f"Expected 10 night VST parameters, got {params.shape}")
        scale, noise_ratio, alignment, ceiling = params[:4]
        wb = params[4:7]
    if (not np.isfinite(params).all() or min(scale, alignment, ceiling, *wb) <= 0
            or noise_ratio < 0):
        raise ValueError("Invalid inverse-VST parameters")
    offset = (3 / 8 + noise_ratio) * wb / alignment
    return np.array([scale, ceiling, *offset])


def linear_target(target, params, scene):
    """Invert the stored VST scale to white-balanced linear camera RGB.

    The variance-stabilized signal is 2*sqrt(z + offset) / ceiling.
    z already includes white balance. Removing it here would produce a
    different color space. Tele labels retain the degradation CCM and color_ratio.
    The target retains the exposure of the export.
    """
    scale, ceiling, *offset = ivst_terms(params, scene)
    offset = np.array(offset)[:, None, None]
    signal = np.square(np.maximum(target, 0) * (ceiling / 2)) - offset
    return np.clip(signal * scale / (1 - BLACK_LEVEL), 0, 1).astype(np.float32)


def linear_from_vst(x, terms, clip):
    """Torch version of `linear_target` for a batch of predictions (B,3,H,W).

    `terms` is (B,5) from `ivst_terms`. With clip=False the [0,1] clamp is left out,
    so that a VST-domain model is scored on its raw output like a linear-output model.
    Used by E002 (DECISIONS D-012): the network learns the VST target, and its output
    is mapped to linear RGB here with each sample's known parameters.
    """
    terms = terms.to(x.device, torch.float32)
    scale, ceiling = terms[:, 0, None, None, None], terms[:, 1, None, None, None]
    offset = terms[:, 2:, None, None]
    signal = torch.square(torch.clamp(x, min=0) * (ceiling / 2)) - offset
    linear = signal * scale / (1 - BLACK_LEVEL)
    return torch.clamp(linear, 0, 1) if clip else linear


def decode_original(field, scene):
    """Read original export and return (input_channels, linear_rgb) as float32.

    Exported by the degradation pipeline. Field names differ between scenes;
    the channel selection and inverse-VST are applied here so the caller gets
    the same layout as the compact format.
    """
    target = field("target")
    raw_data = field("raw_frames" if scene == "night-raw" else "data")
    params = field(PARAM_FIELD[scene])
    stored_ch = 22 if scene == "tele" else 8
    if target.ndim != 3 or target.shape[0] != 3:
        raise ValueError(f"Expected 3-channel CHW target, got {target.shape}")
    h, w = target.shape[-2:]
    if raw_data.ndim != 3 or raw_data.shape[0] != stored_ch:
        raise ValueError(f"{scene} expects {stored_ch} stored channels, got {raw_data.shape}")
    if scene == "night-raw":
        dh, dw = raw_data.shape[1] - h, raw_data.shape[2] - w
        if min(dh, dw) < 0 or dh % 4 or dw % 4:
            raise ValueError("Physical Bayer crop must preserve the reference mosaic phase")
        raw_data = raw_data[:, dh // 2:dh // 2 + h, dw // 2:dw // 2 + w]
    if raw_data.shape[1:] != (h, w):
        raise ValueError(f"Input {raw_data.shape} and target {target.shape} do not align")
    if scene == "tele":
        data = raw_data[1:-1].reshape(5, 4, h, w)[:, :3]
        data = data.reshape(CHANNELS[scene], h, w).astype(np.float32)
    elif scene == "night-raw":
        data = ((raw_data - BLACK_LEVEL) / (1 - BLACK_LEVEL)).astype(np.float32)
    else:
        data = np.array(raw_data, dtype=np.float32)
    rgb = linear_target(target, params, scene)
    return data, rgb


def load_pair(path, scene, patch_size, training, label="lrgb", with_terms=False):
    """Crop paired inputs and labels on the same mosaic phase.

    Accepts the original export format (data/target/vst_par fields) and the compact
    training format (input/lrgb, plus target/params when written with --keep-vst).
    label="lrgb" returns (input, linear RGB), as in E001.
    label="vst" returns (input, VST target) for training and
    (input, VST target, linear RGB, ivst terms) for validation, see D-012.
    with_terms adds the ivst terms to a training pair too, and the crop's top-left corner (y, x) after them (the sRGB
    loss needs both: E012; tele's inverse has a brightness ramp that depends on the position, E014).
    """
    with open_sample(path) as field:
        try:
            data = np.array(field("input"), dtype=np.float32)
            compact = True
        except KeyError:
            compact = False
        if compact:
            # Training on the VST target never needs the linear label, so it is not decompressed.
            rgb = np.array(field("lrgb"), dtype=np.float32) if label == "lrgb" or not training else None
        else:
            data, rgb = decode_original(field, scene)
        if label == "vst":
            # A compact file written without --keep-vst has no "target" and raises KeyError here.
            vst = np.array(field("target"), dtype=np.float32)
            terms = ivst_terms(field("params" if compact else PARAM_FIELD[scene]), scene)
    labels = [vst] if label == "vst" else []
    if rgb is not None:
        labels.append(rgb)
    if data.ndim != 3 or data.shape[0] != CHANNELS[scene]:
        raise ValueError(f"{scene} expects {CHANNELS[scene]} input channels, got {data.shape}")
    for array in labels:
        if array.ndim != 3 or array.shape[0] != 3:
            raise ValueError(f"Expected a 3-channel label, got {array.shape}")
    h, w = labels[0].shape[-2:]
    if any(a.shape[1:] != (h, w) for a in [data, *labels]):
        raise ValueError(f"Input {data.shape} and labels {[a.shape for a in labels]} do not align")
    if patch_size:
        if patch_size % 8 or not 0 < patch_size <= min(h, w):
            raise ValueError(f"Invalid crop {patch_size} for {h}x{w}; use a multiple of 8")
        offsets = [(length - patch_size) // 8 for length in (h, w)]
        y, x = (8 * (torch.randint(n + 1, ()).item() if training else n // 2)
                for n in offsets)
        corner = (y, x)
        data = data[:, y:y + patch_size, x:x + patch_size]
        labels = [a[:, y:y + patch_size, x:x + patch_size] for a in labels]
    elif h % 8 or w % 8:
        raise ValueError("Full image dimensions must be multiples of 8")
    else:
        corner = (0, 0)
    if not all(np.isfinite(a).all() for a in [data, *labels]):
        raise ValueError("Non-finite RAW input or label")
    out = [torch.from_numpy(np.ascontiguousarray(a)) for a in [data, *labels]]
    if label == "vst" and (with_terms or not training):
        out.append(torch.from_numpy(terms.astype(np.float32)))
    if label == "vst" and with_terms:
        out.append(torch.tensor(corner, dtype=torch.int64))
    return tuple(out)


class BurstDataset(Dataset):
    """One item is a multi-frame tensor and its label(s); see `load_pair` for the tuple."""

    def __init__(self, paths, scene, patch_size, training, label="lrgb", photo=None):
        self.paths = paths
        self.scene = scene
        self.patch_size = patch_size
        self.training = training
        self.label = label
        self.photo = photo   # {name: inverse numbers}, photo_loss.py: items become (input, target, terms, numbers, corner)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        """Read a single sample and identify malformed exports by path."""
        path = self.paths[index]
        try:
            if self.photo is None:
                return load_pair(path, self.scene, self.patch_size, self.training, self.label)
            data, target, terms, corner = load_pair(path, self.scene, self.patch_size, self.training, self.label, with_terms=True)
            return data, target, terms, torch.from_numpy(self.photo[path.name]), corner
        except (KeyError, ValueError, OSError) as error:
            raise ValueError(f"{path}: {error}") from error
