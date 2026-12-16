"""Convert original NPZ exports to compact training format (float16).

Reads the original degradation export (22-ch tele or 8-ch night data plus
VST-encoded target), decodes to training input channels and linear RGB,
and saves as a compressed NPZ with float16 arrays.  Measured on local tele
samples: 25 MB per original sample, 3.5 MB compact.

Usage from project root (or any directory with PYTHONPATH set):
    python -m baseline_restormer.preprocess --scene tele \
        --src /path/to/original --dst /path/to/compact --delete-src
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

from .data import CHANNELS, PARAM_FIELD, decode_original, ivst_terms, open_sample


def convert_one(src, dst, scene, keep_vst=False):
    """Decode one original NPZ and publish the compact float16 version atomically.

    keep_vst also stores the VST-encoded target (float16) and the raw VST parameters
    (float64, as exported), which E002 trains on (DECISIONS D-012).
    The temporary name starts with a dot so that `sample_paths` never lists a
    half-written file if the process is killed mid-write.
    """
    with open_sample(src) as field:
        data, rgb = decode_original(field, scene)
        arrays = dict(input=data.astype(np.float16), lrgb=rgb.astype(np.float16))
        if keep_vst:
            params = np.array(field(PARAM_FIELD[scene]), dtype=np.float64)
            ivst_terms(params, scene)   # rejects parameters that cannot be inverted
            arrays.update(target=np.array(field("target")).astype(np.float16), params=params)
    tmp = dst.with_name(f".tmp_{dst.name}")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, dst)


def main():
    """Convert every sample under --src; skip finished ones and report unreadable ones."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=CHANNELS, required=True)
    parser.add_argument("--src", type=Path, required=True,
                        help="Directory with original train_data_*.npz files")
    parser.add_argument("--dst", type=Path, required=True,
                        help="Output directory for compact NPZ files")
    parser.add_argument("--delete-src", action="store_true",
                        help="Remove each original NPZ after successful conversion")
    parser.add_argument("--keep-vst", action="store_true",
                        help="Also store the VST target and its parameters (for --target vst)")
    args = parser.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    srcs = sorted(args.src.glob("train_data_*.npz"))
    if not srcs:
        print(f"No train_data_*.npz under {args.src}", file=sys.stderr)
        sys.exit(1)
    done, bad = 0, []
    for src in srcs:
        dst = args.dst / src.name
        if not dst.exists():
            # A truncated archive (e.g. the last member of a cut-off tar) is skipped, not fatal.
            try:
                convert_one(src, dst, args.scene, args.keep_vst)
            except (zipfile.BadZipFile, EOFError, OSError, ValueError, KeyError) as error:
                bad.append(src.name)
                print(f"  skipped unreadable {src.name}: {error}", file=sys.stderr, flush=True)
                continue
            if args.delete_src:
                src.unlink()
        done += 1
        if done % 100 == 0:
            print(f"  {done}/{len(srcs)} converted", flush=True)
    print(f"Done: {done} samples in {args.dst}, {len(bad)} unreadable", flush=True)


if __name__ == "__main__":
    main()
