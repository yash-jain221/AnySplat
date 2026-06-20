#!/usr/bin/env python3
"""
End-to-end AnySplat inference for SceneNN scenes.

Pipeline:
  1. Coverage/blur-aware frame selection from a raw SceneNN scene
     (or reuse a pre-built image folder).
  2. AnySplat feed-forward inference -> Gaussians + predicted poses
     (all in AnySplat's own self-consistent, drift-free frame).
  3. Save: gaussians.ply, pred_extrinsics.npy (c2w, AnySplat frame),
     pred_intrinsics.npy (normalized), frame_ids.json, gt_extrinsics.npy
     (SceneNN c2w for the SAME selected frames, for later Sim3 alignment),
     and an interpolated rgb/depth video.

Run from the AnySplat repo root (so `from src...` imports resolve):
    conda activate anysplat
    python anysplat_inference.py \
        --scene_dir /home/yash/gs-scenenn/data/scenenn/raw/016 \
        --output_dir /home/yash/gs-scenenn/output/scenenn/AnySplat/016_70 \
        --num_frames 70

Notes:
  - AnySplat takes ONLY images; poses are predicted internally. GT poses are
    saved alongside (not fed in) so a Sim3 fit (pred<->GT) can be done later.
  - VRAM caps the number of input views (~70 on 32 GB). Frame selection is
    therefore coverage/blur-aware to make those views count.
"""
import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.misc.image_io import save_interpolated_video
from src.model.ply_export import export_ply
from src.model.model.anysplat import AnySplat
from src.utils.image import process_image

# ── SceneNN intrinsics (fixed, Asus Xtion Pro) ──────────────────────────────
WIDTH, HEIGHT = 640, 480
FX = FY = 544.47
CX, CY = 320.0, 240.0


# ── Frame ID parsing / trajectory (matches scenenn_to_colmap.py) ────────────
def parse_frame_id(filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    digits = "".join(c for c in stem if c.isdigit())
    return int(digits)


def read_trajectory(path):
    """Open3D trajectory.log -> {fid: 4x4 c2w}. SceneNN images are 1-indexed,
    trajectory entries are 0-indexed, so fid = entry_index + 1."""
    poses = {}
    with open(path) as f:
        lines = [l.rstrip() for l in f]
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or len(line.split()) < 2:
            i += 1
            continue
        try:
            fid = int(line.split()[0]) + 1
            mat = np.array([list(map(float, lines[i + k].split())) for k in (1, 2, 3, 4)])
            poses[fid] = mat
        except (IndexError, ValueError):
            pass
        i += 5
    return poses


# ── Coverage / blur-aware frame selection ───────────────────────────────────
def blur_score(gray):
    """Laplacian variance: higher = sharper."""
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def select_frames_coverage_blur(images_dir, traj, num_frames,
                                blur_drop_frac=0.3, rot_weight=0.5,
                                thumb=(160, 120)):
    """
    Select `num_frames` frames that (a) are sharp and (b) maximize pose coverage.

    1. Keep only frames that have a GT pose.
    2. Drop the blurriest `blur_drop_frac` by Laplacian variance.
    3. Farthest-point sampling in pose space over survivors, seeded by the
       sharpest frame. Pose distance = ||Δcamera_center|| + rot_weight * Δangle.
    """
    import cv2

    all_files = sorted(f for f in os.listdir(images_dir) if f.endswith(".png"))
    candidates = [f for f in all_files if parse_frame_id(f) in traj]
    if not candidates:
        sys.exit(f"ERROR: no frames in {images_dir} have a trajectory pose")

    print(f"\nFrame selection (coverage/blur-aware)")
    print(f"  Frames with pose : {len(candidates)} / {len(all_files)}")
    print(f"  Target           : {num_frames}")

    # ── blur scores ──
    print(f"  Scoring sharpness ...", end="", flush=True)
    blur = {}
    for f in candidates:
        g = cv2.imread(os.path.join(images_dir, f), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, thumb, interpolation=cv2.INTER_AREA)
        blur[f] = blur_score(g)
    print(" done")

    # ── drop blurriest fraction ──
    order = sorted(candidates, key=lambda f: blur[f], reverse=True)
    keep_n = max(num_frames, int(len(order) * (1.0 - blur_drop_frac)))
    sharp = order[:keep_n]
    print(f"  Kept after blur  : {len(sharp)} (dropped blurriest {blur_drop_frac:.0%})")

    if len(sharp) <= num_frames:
        chosen = sorted(parse_frame_id(f) for f in sharp)
        print(f"  Selected         : {len(chosen)} frames")
        return chosen

    # ── camera centers + rotations for survivors ──
    fids = [parse_frame_id(f) for f in sharp]
    centers = np.stack([traj[fid][:3, 3] for fid in fids])      # (M, 3)
    rots = np.stack([traj[fid][:3, :3] for fid in fids])        # (M, 3, 3)
    # normalize translation scale so rot_weight is comparable
    span = np.linalg.norm(centers.max(0) - centers.min(0)) + 1e-9

    def angle_to(idx, sel_rots):
        # min geodesic angle (rad) from rot[idx] to any selected rotation
        rel = np.einsum("ij,kjl->kil", rots[idx], sel_rots.transpose(0, 2, 1))
        cos = np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
        return np.arccos(cos).min()

    # seed = sharpest frame
    seed = int(np.argmax([blur[sharp[i]] for i in range(len(sharp))]))
    selected = [seed]
    pos_dist = np.linalg.norm(centers - centers[seed], axis=1) / span

    print(f"  Farthest-point sampling ...", end="", flush=True)
    while len(selected) < num_frames:
        sel_rots = rots[selected]
        ang = np.array([angle_to(i, sel_rots) for i in range(len(sharp))]) / np.pi
        score = pos_dist + rot_weight * ang
        score[selected] = -1.0
        nxt = int(np.argmax(score))
        selected.append(nxt)
        pos_dist = np.minimum(pos_dist, np.linalg.norm(centers - centers[nxt], axis=1) / span)
    print(" done")

    chosen = sorted(fids[i] for i in selected)
    print(f"  Selected         : {len(chosen)} frames")
    return chosen


def select_contiguous_window(images_dir, traj, num_frames, start, stride):
    """Pick `num_frames` frames over a contiguous segment: start, start+stride, ...
    Keeps a tight, overlapping baseline (the regime AnySplat actually works in).
    Only returns frames that exist and (if traj given) have a GT pose."""
    have_img = {parse_frame_id(f) for f in os.listdir(images_dir) if f.endswith(".png")}
    ok = lambda fid: fid in have_img and (not traj or fid in traj)
    fids, fid = [], start
    while len(fids) < num_frames and fid <= max(have_img):
        if ok(fid):
            fids.append(fid)
        fid += stride
    span = (fids[-1] - fids[0]) if fids else 0
    print(f"\nFrame selection (contiguous window): {len(fids)} frames, "
          f"ids {fids[0] if fids else '-'}..{fids[-1] if fids else '-'} "
          f"(start={start}, stride={stride}, span={span})")
    if len(fids) < num_frames:
        print(f"  WARN: only {len(fids)}/{num_frames} frames available in this window")
    return fids


def list_prebuilt_frames(images_dir):
    files = sorted(f for f in os.listdir(images_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    return [parse_frame_id(f) for f in files], files


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="End-to-end AnySplat inference for SceneNN")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scene_dir", help="raw SceneNN scene dir (has image/, trajectory.log)")
    src.add_argument("--images_dir", help="pre-built folder of images to use directly")
    ap.add_argument("--trajectory", help="trajectory.log (defaults to <scene_dir>/trajectory.log)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_frames", type=int, default=70)
    ap.add_argument("--start", type=int, default=None,
                    help="if set, use a contiguous window starting at this frame id "
                         "(tight overlap) instead of coverage/blur FPS")
    ap.add_argument("--stride", type=int, default=4,
                    help="frame-id step for --start contiguous window")
    ap.add_argument("--blur_drop_frac", type=float, default=0.3)
    ap.add_argument("--rot_weight", type=float, default=0.5)
    ap.add_argument("--no_video", action="store_true", help="skip interpolated video render")
    ap.add_argument("--dc_only", action="store_true",
                    help="store only DC SH band (~5x smaller file, loses view-dependent detail)")
    ap.add_argument("--prune_opacity", type=float, default=0.0,
                    help="drop Gaussians with opacity below this (0=off; safe for AnySplat)")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── resolve image folder + selected frame ids + GT poses ──
    traj = {}
    if args.scene_dir:
        images_dir = os.path.join(args.scene_dir, "image")
        traj_path = args.trajectory or os.path.join(args.scene_dir, "trajectory.log")
        traj = read_trajectory(traj_path)
        if args.start is not None:
            fids = select_contiguous_window(images_dir, traj, args.num_frames,
                                            args.start, args.stride)
        else:
            fids = select_frames_coverage_blur(
                images_dir, traj, args.num_frames,
                blur_drop_frac=args.blur_drop_frac, rot_weight=args.rot_weight,
            )
        fname_of = {parse_frame_id(f): f for f in os.listdir(images_dir) if f.endswith(".png")}
        image_paths = [os.path.join(images_dir, fname_of[fid]) for fid in fids]
    else:
        images_dir = args.images_dir
        if args.trajectory:
            traj = read_trajectory(args.trajectory)
        fids, files = list_prebuilt_frames(images_dir)
        image_paths = [os.path.join(images_dir, f) for f in files]
        print(f"\nUsing {len(image_paths)} pre-built frames from {images_dir}")

    # ── load model ──
    print("\nLoading AnySplat ...")
    model = AnySplat.from_pretrained("lhjiang/anysplat")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    # ── preprocess + inference ──
    images = torch.stack([process_image(p) for p in image_paths], dim=0).unsqueeze(0).to(device)
    b, v, _, h, w = images.shape
    print(f"Inference on {v} views @ {h}x{w} ...")
    gaussians, pred_context_pose = model.inference((images + 1) * 0.5)

    pred_extrinsic = pred_context_pose["extrinsic"]   # (b, v, 4, 4) c2w, AnySplat frame
    pred_intrinsic = pred_context_pose["intrinsic"]   # (b, v, 3, 3) normalized

    n_gauss = gaussians.means.shape[1]
    op = gaussians.opacities[0].detach().float()
    print(f"  Gaussians: {n_gauss:,}  | opacity mean={op.mean():.3f} "
          f"min={op.min():.3f} max={op.max():.3f}")

    # ── save outputs ──
    np.save(out / "pred_extrinsics.npy", pred_extrinsic[0].detach().cpu().numpy())
    np.save(out / "pred_intrinsics.npy", pred_intrinsic[0].detach().cpu().numpy())
    with open(out / "frame_ids.json", "w") as f:
        json.dump([int(x) for x in fids], f)

    # GT poses (c2w) for the SAME selected frames — for later Sim3 alignment.
    if traj:
        gt = np.stack([traj[fid] for fid in fids]) if all(fid in traj for fid in fids) else None
        if gt is not None:
            np.save(out / "gt_extrinsics.npy", gt)
            print(f"  Saved GT poses for {len(fids)} frames -> gt_extrinsics.npy")
        else:
            print("  WARN: some selected frames lack GT poses; gt_extrinsics.npy not saved")

    # AnySplat outputs opacities already in [0,1] (post-activation) and uses the
    # full SH bands. Standard 3DGS viewers apply sigmoid() to stored opacity and
    # exp() to stored scale, so we must store opacity in LOGIT space (else every
    # Gaussian is double-activated to ~0.5-0.73 -> over-opaque smudge) and keep
    # the full SH (DC-only drops the view-dependent detail the model actually uses).
    means, scales = gaussians.means[0], gaussians.scales[0]
    rotations, harmonics = gaussians.rotations[0], gaussians.harmonics[0]
    op = gaussians.opacities[0].detach().float().clamp(1e-6, 1 - 1e-6)

    # Optional opacity prune. Safe for AnySplat (real opacity distribution, mean
    # ~0.26 — NOT DA3's 0.007 paint model), and keeps merged multi-window splat
    # counts bounded. Applied in [0,1] space before the logit conversion.
    if args.prune_opacity > 0:
        keep = op.squeeze(-1) > args.prune_opacity if op.dim() > 1 else op > args.prune_opacity
        n0 = means.shape[0]
        means, scales, rotations = means[keep], scales[keep], rotations[keep]
        harmonics, op = harmonics[keep], op[keep]
        print(f"  Opacity prune >{args.prune_opacity}: {means.shape[0]:,} / {n0:,} kept")

    op_logit = torch.log(op / (1 - op))  # viewers apply sigmoid() on load
    export_ply(means, scales, rotations, harmonics, op_logit, out / "gaussians.ply",
               save_sh_dc_only=args.dc_only)
    print(f"  Saved gaussians.ply ({means.shape[0]:,} gauss, opacity=logit, "
          f"sh={'DC-only' if args.dc_only else 'full'})")

    if not args.no_video:
        save_interpolated_video(pred_extrinsic, pred_intrinsic, b, h, w,
                                gaussians, str(out), model.decoder)
        print(f"  Saved interpolated video")

    print(f"\nDone -> {out}")


if __name__ == "__main__":
    main()
