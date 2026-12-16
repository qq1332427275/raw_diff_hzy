"""First-stage supervised regression, written for this project using PyTorch."""

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import BurstDataset, CHANNELS, linear_from_vst, sample_paths
from .model import build_model
from .photo_loss import load_numbers, photo_l1


def parse_args():
    """Read the dataset, model and optimization settings for one scene."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=CHANNELS, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, help="Independent source-image split if available")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunks", type=Path,
                        help="chunk mode (D-025), for more samples than one disk holds: CHUNKS/plan.json lists the chunks "
                             "and their sample counts; epoch e trains on chunk (e-1) mod K, read from CHUNKS/<name>/ once "
                             "CHUNKS/<name>/READY exists, and CHUNKS/USED_<e> is written after it, so a downloader "
                             "can replace chunks during training. --train-dir is not read; validation waits for "
                             "VAL_DIR/READY")
    parser.add_argument("--val-every", type=int, default=1,
                        help="validate (and choose best.pt) every N epochs and at the last; last.pt is saved every epoch")
    parser.add_argument("--resume", action="store_true", help="Continue from OUT/last.pt")
    parser.add_argument("--init", type=Path, help="Start from the weights in this checkpoint, with a new "
                        "optimizer and learning-rate curve (E007); not used with --resume")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--val-patch-size", type=int, default=0, help="0 evaluates the full sample")
    parser.add_argument("--dim", type=int, default=32, help="width of --size small")
    parser.add_argument("--size", choices=("small", "official"), default="small",
                        help="small: width --dim, blocks 2,3,3,4, 2 refinement blocks (E001-E007, 6.7M "
                             "parameters at width 32). official: Restormer's own size, width 48, blocks "
                             "4,6,6,8, 4 refinement blocks (26.1M); --dim is ignored (E009, D-020)")
    parser.add_argument("--amp", choices=("none", "bf16"), default="none",
                        help="bf16: training forward pass in bfloat16 autocast on CUDA, loss in float32 "
                             "(E009, D-020). Validation always runs in float32")
    parser.add_argument("--arch", choices=("restormer", "mosaic_residual", "demosaic_residual", "halfres_concat", "plane_residual"),
                        default="restormer",
                        help="restormer: mosaic planes in, RGB out (E001-E007). mosaic_residual: night only; "
                             "same input, output = first frame demosaiced bilinearly + correction (E009, "
                             "DECISIONS D-020). demosaic_residual: as mosaic_residual, but every frame is "
                             "demosaiced before the network (not trained yet). halfres_concat: 2x2 stride-2 "
                             "convolution first, backbone at half resolution, first features joined again "
                             "before upsampling to RGB, no residual (E010)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                        help="cosine: decay from --lr to --min-lr over all --epochs, set every step")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--target", choices=("lrgb", "vst"), default="lrgb",
                        help="lrgb: learn linear RGB directly (E001). vst: learn the VST-encoded "
                             "target and map it to linear RGB with known parameters (E002, D-012)")
    parser.add_argument("--srgb-loss", type=float, default=0.0,
                        help="weight of an extra L1 after the inverse to sRGB (photo_loss.py, E012); night, --target vst")
    parser.add_argument("--srgb-params", type=Path, help="inverse numbers of the training samples, for --srgb-loss")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--swanlab", action="store_true", help="Log to SwanLab")
    parser.add_argument("--swanlab-project", default="RAW_restormer")
    parser.add_argument("--swanlab-workspace", default="YuUuUGoD")
    parser.add_argument("--run-name", help="Experiment name shown in SwanLab")
    parser.add_argument("--swanlab-id", help="Continue this SwanLab run (its id) instead of a new one")
    parser.add_argument("--vis-every", type=int, default=5,
                        help="Save comparison grid every N epochs; 0 disables")
    parser.add_argument("--save-every", type=int, default=0,
                        help="Save epoch checkpoint every N epochs; 0 keeps only best and last")
    parser.add_argument("--log-steps", type=int, default=20,
                        help="Log training loss every N steps to SwanLab")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.dim) < 1 or args.dim % 2:
        parser.error("epochs and batch size must be positive; dim must be positive and even")
    if args.workers < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("workers must be nonnegative and lr must be finite and positive")
    if any(p < 0 or p % 8 for p in (args.patch_size, args.val_patch_size)):
        parser.error("patch sizes must be multiples of 8 or 0 for full samples")
    if args.arch == "plane_residual" and (args.scene != "tele" or args.target != "vst"):
        parser.error("--arch plane_residual needs --scene tele --target vst")
    if args.arch not in ("restormer", "plane_residual") and (args.scene != "night" or args.target != "vst"):
        parser.error(f"{args.arch} needs --scene night (Bayer frames) and --target vst "
                     "(the first frame is stored in the VST domain of the target)")
    if args.srgb_loss and (args.target != "vst" or not args.srgb_params):
        parser.error("--srgb-loss needs --target vst and --srgb-params")
    return args


def learning_rate(args, step, total_steps):
    """Learning rate for global step `step` (0-based) of `total_steps`.

    A function of the step alone, so a resumed run, or one whose --epochs was raised,
    lands on the same curve without saving scheduler state. Cosine annealing without
    restarts, as in the Restormer training configs (project-written).
    """
    if args.lr_schedule == "constant":
        return args.lr
    progress = min(step / max(total_steps, 1), 1.0)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def load_weights(model, checkpoint, config):
    """Copy a finished run's weights into `model`; the run must match in scene, model and target."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("scene", "model_args", "target"):
        if state["config"].get(key) != config[key]:
            raise ValueError(f"--init {key} is {state['config'].get(key)}, expected {config[key]}")
    model.load_state_dict(state["model"])
    print(f"weights from {checkpoint}, epoch {state['epoch']}", flush=True)


def wait_for(path):
    """Block until `path` exists (chunk mode: written by the downloader); report the wait."""
    t0 = time.time()
    if not path.exists():
        print(f"waiting for {path}", flush=True)
    while not path.exists():
        time.sleep(5)
    if time.time() - t0 > 10:
        print(f"waited {time.time() - t0:.0f}s for {path}", flush=True)


def split_samples(args):
    """Prefer explicit validation sources; otherwise hold out 10% of sample files. Chunk mode reads both later."""
    if args.chunks:
        return [], []
    train = sample_paths(args.train_dir)
    if args.val_dir:
        val = sample_paths(args.val_dir)
        if {p.resolve() for p in train}.intersection(p.resolve() for p in val):
            raise ValueError("Training and validation share files")
    else:
        if len(train) < 2:
            raise ValueError("Need two samples for a holdout or a separate --val-dir")
        random.Random(args.seed).shuffle(train)
        count = max(1, len(train) // 10)
        val, train = train[:count], train[count:]
    return train, val


def make_loader(paths, args, training):
    """Keep training crops random and validation crops deterministic."""
    patch_size = args.patch_size if training else args.val_patch_size
    photo = load_numbers(args.srgb_params) if training and args.srgb_loss else None
    if photo is not None and any(p.name not in photo for p in paths):
        raise ValueError(f"{args.srgb_params} does not cover every training sample")
    dataset = BurstDataset(paths, args.scene, patch_size, training, args.target, photo)
    return DataLoader(dataset, batch_size=args.batch_size if training else 1,
                      shuffle=training, num_workers=args.workers,
                      persistent_workers=False, pin_memory=torch.device(args.device).type == "cuda")


def linear_prediction(model, batch, device, clip):
    """Run one validation batch; return (linear prediction, linear label, VST L1 sum or None).

    A batch is (input, linear RGB) for --target lrgb and
    (input, VST target, linear RGB, ivst terms) for --target vst.
    """
    pred = model(batch[0].to(device))
    if len(batch) == 2:
        linear = torch.clamp(pred, 0, 1) if clip else pred
        return linear, batch[1].to(device), None
    _, vst, rgb, terms = batch
    vst_l1 = (pred - vst.to(device)).abs().sum().item()
    return linear_from_vst(pred, terms, clip), rgb.to(device), vst_l1


def image_psnr(pred, label):
    """PSNR of each image of a batch (B,3,H,W) with peak 1, as a list.

    The formula of pyiqa's psnr, which evaluate.py uses: the 1e-8 keeps one image at 80 dB or less.
    """
    mse = (pred.double() - label.double()).square().flatten(1).mean(1)
    return (-10 * torch.log10(mse + 1e-8)).tolist()


@torch.inference_mode()
def validate(model, loader, device):
    """L1 and PSNR on linear RGB, for the raw output and clamped to [0, 1].

    PSNR is taken image by image and then averaged, as papers do (DECISIONS D-016). Runs up to E007
    logged one PSNR of all pixels together, which the few bright images decide; not comparable.
    Both targets are scored the same way. val_l1_vst is only defined for --target vst.
    """
    model.eval()
    sums = dict(abs=0.0, abs_clip=0.0, vst=0.0)
    psnr, psnr_clip = [], []
    pixels, has_vst = 0, False
    for batch in loader:
        linear, label, vst_l1 = linear_prediction(model, batch, device, clip=False)
        residual = linear - label
        clipped = torch.clamp(linear, 0, 1) - label
        sums["abs"] += residual.abs().sum().item()
        psnr += image_psnr(linear, label)
        sums["abs_clip"] += clipped.abs().sum().item()
        psnr_clip += image_psnr(torch.clamp(linear, 0, 1), label)
        if vst_l1 is not None:
            sums["vst"] += vst_l1
            has_vst = True
        pixels += residual.numel()
    if not all(math.isfinite(v) for v in sums.values()):
        raise FloatingPointError("Non-finite validation error")
    return dict(l1=sums["abs"] / pixels, psnr=sum(psnr) / len(psnr),
                l1_clip=sums["abs_clip"] / pixels, psnr_clip=sum(psnr_clip) / len(psnr_clip),
                l1_vst=sums["vst"] / pixels if has_vst else math.nan)


def save_checkpoint(state, path):
    """Publish a complete PyTorch checkpoint using a same-directory atomic rename."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp_path = Path(temp.name)
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _srgb_gamma(x):
    """Apply sRGB OETF to linear [0, 1] values for display."""
    return np.where(x <= 0.0031308, 12.92 * x,
                    1.055 * np.power(np.maximum(x, 1e-10), 1 / 2.4) - 0.055)


@torch.inference_mode()
def make_vis_grid(model, loader, device, n=10):
    """Render a comparison grid of n validation samples: input | prediction | GT.

    The samples are spread evenly over the validation set and stay the same in every epoch.
    Prediction and GT are linear RGB clamped to [0, 1] with the sRGB curve, for both targets.
    The input column is the first frame. Tele stores it as three colour planes (RGB display).
    Night stores one mosaic plane per frame, so it is shown in grey: three night frames in
    R, G, B would turn differences between frames into false colours.
    """
    model.eval()
    rows = []
    dataset = loader.dataset
    n = min(n, len(dataset))
    for k in range(n):
        batch = loader.collate_fn([dataset[k * len(dataset) // n]])
        linear, label, _ = linear_prediction(model, batch, device, clip=True)
        pred = linear.cpu().numpy()[0]
        gt = label.cpu().numpy()[0]
        inp = batch[0].numpy()[0]
        c = 3 if dataset.scene == "tele" else 1
        inp_vis = inp[:c].copy()
        lo, hi = float(inp_vis.min()), float(inp_vis.max())
        inp_vis = (inp_vis - lo) / (hi - lo) if hi > lo else np.zeros_like(inp_vis)
        if c < 3:
            inp_vis = np.broadcast_to(inp_vis[:1], (3, *inp_vis.shape[1:])).copy()
        pred_vis = _srgb_gamma(np.clip(pred, 0, 1))
        gt_vis = _srgb_gamma(np.clip(gt, 0, 1))
        row = np.concatenate([inp_vis.transpose(1, 2, 0),
                              pred_vis.transpose(1, 2, 0),
                              gt_vis.transpose(1, 2, 0)], axis=1)
        rows.append(row)
    grid = (np.clip(np.concatenate(rows, axis=0), 0, 1) * 255).astype(np.uint8)
    from PIL import Image
    return Image.fromarray(grid)


def finish_swanlab(sw, wait=300):
    """Close the SwanLab run, but never hang the job on it (project-written).

    When SwanLab cannot be reached, sw.finish() blocked for good after the last epoch and the GPU idled
    (HANDOFF, 2026-12-08). sw.finish() must run in the main thread (it resets a signal handler), so a
    watchdog thread ends the process after `wait` seconds instead. Checkpoints and loss.csv are written
    before this point; os._exit also skips SwanLab's own exit hooks, which can block too.
    """
    import threading

    def watchdog():
        time.sleep(wait)
        print(f"WARN SwanLab did not finish in {wait} s; exiting without it (local files are complete)",
              flush=True)
        os._exit(0)

    threading.Thread(target=watchdog, daemon=True).start()
    sw.finish()


def vis_rows(grid, n):
    """Split the comparison grid into its n sample rows, one image per validation sample.

    SwanLab gets the rows as separate JPEG images: E009's 8.5 MB PNG grid failed to upload from a US
    Colab VM to SwanLab's storage for an hour (11 min timeouts), while ten 512-pixel-high JPEG rows
    (1 MB together) went up in 17 s (2026-12-11). The local PNG grid is unchanged.
    """
    h = grid.height // n
    return [grid.crop((0, i * h, grid.width, (i + 1) * h)) for i in range(n)]


def main():
    """Train one model per scene and save the best and latest epoch."""
    args = parse_args()
    train, val = split_samples(args)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if args.size == "official":   # Restormer's own settings (official options/*.yml)
        size = dict(dim=48, num_blocks=[4, 6, 6, 8], num_refinement_blocks=4)
    else:
        size = dict(dim=args.dim, num_blocks=[2, 3, 3, 4], num_refinement_blocks=2)
    if args.arch != "restormer":
        model_args = dict(arch=args.arch, frames=CHANNELS[args.scene], **size)
    else:   # no "arch" key, so the config of E001-E007 checkpoints is unchanged
        model_args = dict(inp_channels=CHANNELS[args.scene], out_channels=3, **size)
    model = build_model(model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    if args.chunks:
        plan_text = (args.chunks / "plan.json").read_bytes()
        chunks = json.loads(plan_text)["chunks"]
        train_loader = val_loader = None   # made per epoch / at the first validation
        steps_in = lambda e: math.ceil(chunks[(e - 1) % len(chunks)]["count"] / args.batch_size)
        n_train = sum(c["count"] for c in chunks)
    else:
        train_loader = make_loader(train, args, True)
        val_loader = make_loader(val, args, False)
        steps_in = lambda e: len(train_loader)
        n_train = len(train)
    args.out.mkdir(parents=True, exist_ok=True)
    vis_dir = args.out / "vis"
    vis_dir.mkdir(exist_ok=True)
    loss_csv = args.out / "loss.csv"
    last = args.out / "last.pt"
    best = args.out / "best.pt"
    split = [[str(p.resolve()) for p in part] for part in (train, val)]
    signature = hashlib.sha256(plan_text if args.chunks else repr(split).encode()).hexdigest()
    config = dict(scene=args.scene, model_args=model_args, split=signature, seed=args.seed,
                  lr=args.lr, batch_size=args.batch_size, patch_size=args.patch_size,
                  val_patch_size=args.val_patch_size, workers=args.workers, target=args.target)
    if args.amp != "none":   # only added when used, so older checkpoints still resume
        config["amp"] = args.amp
    if args.srgb_loss:
        config["srgb_loss"] = args.srgb_loss
    epoch_start, best_mae = 1, math.inf
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        # Checkpoints written before --target existed (E001) trained on linear RGB.
        if {"target": "lrgb", **state["config"]} != config:
            raise ValueError("Model, data split or training settings differ from last.pt")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch_start, best_mae = state["epoch"] + 1, state["best_val_mae"]
        del state
    elif best.exists() or last.exists():
        raise FileExistsError(f"Checkpoint exists under {args.out}; use --resume or another --out")
    elif args.init:
        load_weights(model, args.init, config)
    sw = None
    if args.swanlab:
        import swanlab
        key = os.environ.get("SWANLAB_API_KEY", "")
        if key and hasattr(swanlab, "login"):
            swanlab.login(api_key=key)
        sw = swanlab
        # A SwanLab outage falls back to local logging instead of stopping training (swanlab>=0.10).
        sw.init(project=args.swanlab_project, workspace=args.swanlab_workspace,
                name=args.run_name, on_online_error="offline",
                id=args.swanlab_id, resume="allow" if args.swanlab_id else None,
                config={**{k: v for k, v in config.items() if k != "split"}, "epochs": args.epochs,
                        "lr_schedule": args.lr_schedule, "min_lr": args.min_lr})
    if not loss_csv.exists() or epoch_start == 1:
        loss_csv.write_text(f"epoch,train_l1_{args.target},val_l1,val_psnr_per_image,val_l1_clip,"
                            "val_psnr_clip_per_image,val_l1_vst,timestamp\n")
    print(f"{args.scene} | {device} | {n_train} train{f' in {len(chunks)} chunks' if args.chunks else ''} / "
          f"{'VAL_DIR' if args.chunks else len(val)} val | "
          f"{CHANNELS[args.scene]} input channels | arch {args.arch} | size {args.size} "
          f"({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M) | amp {args.amp} | target {args.target} | "
          "metrics on white-balanced linear RGB", flush=True)
    criterion = nn.L1Loss()
    step = sum(steps_in(e) for e in range(1, epoch_start))  # keeps SwanLab steps monotonic after --resume
    total_steps = sum(steps_in(e) for e in range(1, args.epochs + 1))
    # The schedule is not part of `config`: raising --epochs or switching to cosine on resume is allowed.
    print(f"lr {args.lr_schedule}: {learning_rate(args, step, total_steps):.3g} at step {step}, "
          f"{args.epochs} epochs, {total_steps} steps", flush=True)
    total, elements, photo_total, steps_since = 0.0, 0, 0.0, 0   # since the last validation
    for epoch in range(epoch_start, args.epochs + 1):
        t0 = time.time()
        torch.manual_seed(args.seed + epoch)
        model.train()
        if args.chunks:
            folder = args.chunks / chunks[(epoch - 1) % len(chunks)]["name"]
            wait_for(folder / "READY")
            train_loader = make_loader(sample_paths(folder), args, True)
            if len(train_loader.dataset) != chunks[(epoch - 1) % len(chunks)]["count"]:
                print(f"WARN {folder.name}: {len(train_loader.dataset)} samples, plan says "
                      f"{chunks[(epoch - 1) % len(chunks)]['count']}", flush=True)
        for raw, target, *extra in train_loader:   # target is linear RGB or the VST target
            raw = raw.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            lr = learning_rate(args, step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp == "bf16"):
                pred = model(raw)
            loss = criterion(pred.float(), target)
            value = loss.item()   # logged without the sRGB term, so runs with and without it can be compared
            if extra:
                photo = photo_l1(pred.float(), target, *(t.to(device, non_blocking=True) for t in extra))
                photo_value = photo.item()
                photo_total += photo_value
                loss = loss + args.srgb_loss * photo
                if not math.isfinite(photo_value):
                    raise FloatingPointError("Non-finite sRGB loss")
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += value * target.numel()
            elements += target.numel()
            step += 1
            steps_since += 1
            if sw and step % args.log_steps == 0:
                sw.log({"train/l1_step": value, "train/lr": lr, **({"train/srgb_l1_step": photo_value} if extra else {})}, step=step)
        if args.chunks:
            (args.chunks / f"USED_{epoch}").touch()   # the downloader may now replace this chunk
            del train_loader
        train_l1 = total / elements
        validating = epoch % args.val_every == 0 or epoch == args.epochs
        if not validating:
            state = dict(epoch=epoch, config=config, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), best_val_mae=best_mae)
            save_checkpoint(state, last)
            if args.save_every and epoch % args.save_every == 0:
                save_checkpoint(state, args.out / f"epoch_{epoch:04d}.pt")
            if sw:
                sw.log({"train/l1": train_l1}, step=step)
            print(f"epoch {epoch} | train L1 ({args.target}) {train_l1:.6f} | no validation | lr {lr:.3g} | "
                  f"{time.time() - t0:.0f}s" + (f" | train sRGB L1 {photo_total / steps_since:.5f}" if args.srgb_loss else ""),
                  flush=True)
            continue
        if val_loader is None:
            wait_for(args.val_dir / "READY")
            val_loader = make_loader(sample_paths(args.val_dir), args, False)
        val = validate(model, val_loader, device)
        mae = val["l1"]   # best.pt is chosen on linear L1 for both targets
        improved = mae < best_mae
        best_mae = min(best_mae, mae)
        state = dict(epoch=epoch, config=config, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), best_val_mae=best_mae)
        if improved:
            save_checkpoint(state, best)
        save_checkpoint(state, last)
        if args.save_every and epoch % args.save_every == 0:
            save_checkpoint(state, args.out / f"epoch_{epoch:04d}.pt")
        with open(loss_csv, "a") as f:
            f.write(f"{epoch},{train_l1:.6f},{mae:.6f},{val['psnr']:.2f},{val['l1_clip']:.6f},"
                    f"{val['psnr_clip']:.2f},{val['l1_vst']:.6f},{time.time():.0f}\n")
        if sw:
            metrics = {"train/l1": train_l1, "val/l1": mae, "val/psnr_per_image": val["psnr"],
                       "val/l1_clip": val["l1_clip"], "val/psnr_clip_per_image": val["psnr_clip"]}
            if args.target == "vst":
                metrics["val/l1_vst"] = val["l1_vst"]
            sw.log(metrics, step=step)
        if args.vis_every and epoch % args.vis_every == 0:
            img = make_vis_grid(model, val_loader, device)
            img.save(vis_dir / f"epoch_{epoch:04d}.png")
            if sw:
                rows = vis_rows(img, min(10, len(val_loader.dataset)))   # n as in make_vis_grid
                sw.log({"vis/comparison": [sw.Image(r, caption=f"Epoch {epoch}, sample {i + 1}",
                                                    file_type="jpg") for i, r in enumerate(rows)]},
                       step=step)
        elapsed = time.time() - t0
        print(f"epoch {epoch} | train L1 ({args.target}) {train_l1:.6f} | val L1 {mae:.6f} | "
              f"linear PSNR {val['psnr']:.2f} dB | clamped {val['psnr_clip']:.2f} dB | "
              f"lr {lr:.3g} | {elapsed:.0f}s"
              + (f" | train sRGB L1 {photo_total / steps_since:.5f}" if args.srgb_loss else ""), flush=True)
        total, elements, photo_total, steps_since = 0.0, 0, 0.0, 0
    if sw:
        finish_swanlab(sw)


if __name__ == "__main__":
    main()
