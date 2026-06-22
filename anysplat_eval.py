#!/usr/bin/env python3
"""
AnySplat held-out NVS evaluation for SceneNN: feed-forward reconstruction of each
batch, held-out frames rendered at AnySplat's PREDICTED poses vs the cropped GT.

Protocol (mirrors AnySplat's own src/eval_nvs.py):
  1. Take a set of scene frames (the exact inference set via --frame_ids, or a
     fresh coverage/blur selection, or a prebuilt folder).
  2. Hold out every `test_every`-th frame as targets; the rest are context.
  3. Encode context -> Gaussians (in AnySplat's self-consistent frame).
  4. Run the VGGT aggregator + camera head on context+target JOINTLY -> target
     poses in the SAME frame as the Gaussians (no GT poses, no alignment).
  5. Render targets with the gsplat decoder, compare to held-out GT images.
  6. Report per-frame + mean PSNR / SSIM / LPIPS, save gt/ and pred/ renders.

Note: like eval_nvs.py, the Gaussians here are rebuilt from CONTEXT-only views,
so this measures novel-view synthesis (targets are unseen). It is therefore a
slightly different reconstruction than the saved 70-view gaussians.ply, which is
the standard, correct NVS protocol (you cannot test on training views).

Run from the AnySplat repo root:
    conda activate anysplat
    python anysplat_eval.py \
        --scene_dir /home/yash/gs-scenenn/data/scenenn/raw/016 \
        --frame_ids /home/yash/gs-scenenn/output/scenenn/AnySplat/016_70/frame_ids.json \
        --output_dir /home/yash/gs-scenenn/eval/scenenn/AnySplat/016_70 \
        --test_every 8
"""
import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from src.misc.image_io import save_image
from src.utils.image import process_image
from src.model.model.anysplat import AnySplat
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.model.ply_export import export_ply

import anysplat_inference as A  # reuse trajectory + frame selection


def resolve_frames(args):
    """Return ordered list of (frame_id, image_path)."""
    if args.images_dir:
        files = sorted(f for f in os.listdir(args.images_dir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg")))
        return [(A.parse_frame_id(f), os.path.join(args.images_dir, f)) for f in files]

    images_dir = os.path.join(args.scene_dir, "image")
    fname_of = {A.parse_frame_id(f): f for f in os.listdir(images_dir) if f.endswith(".png")}

    if args.frame_ids:
        with open(args.frame_ids) as f:
            fids = sorted(int(x) for x in json.load(f))
    else:
        traj_path = args.trajectory or os.path.join(args.scene_dir, "trajectory.log")
        traj = A.read_trajectory(traj_path)
        fids = A.select_frames_coverage_blur(images_dir, traj, args.num_frames,
                                             blur_drop_frac=args.blur_drop_frac,
                                             rot_weight=args.rot_weight)
    missing = [fid for fid in fids if fid not in fname_of]
    if missing:
        sys.exit(f"ERROR: frame ids without images: {missing[:10]}")
    return [(fid, os.path.join(images_dir, fname_of[fid])) for fid in fids]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="AnySplat held-out NVS eval for SceneNN")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scene_dir", help="raw SceneNN scene dir (has image/, trajectory.log)")
    src.add_argument("--images_dir", help="prebuilt image folder")
    ap.add_argument("--frame_ids", help="frame_ids.json from inference (eval the same set)")
    ap.add_argument("--trajectory", help="override trajectory.log path")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--test_every", type=int, default=8, help="hold out every Nth frame")
    ap.add_argument("--num_frames", type=int, default=70, help="used only if no --frame_ids")
    ap.add_argument("--blur_drop_frac", type=float, default=0.3)
    ap.add_argument("--rot_weight", type=float, default=0.5)
    ap.add_argument("--save_renders", action="store_true", default=True)
    ap.add_argument("--save_ply", action="store_true",
                    help="also save the per-batch reconstruction as gaussians.ply "
                         "(DC-only SH; same Gaussians the metric is computed from)")
    ap.add_argument("--prune_opacity", type=float, default=0.05,
                    help="drop gaussians with opacity below this from the SAVED ply "
                         "(does NOT affect metrics). AnySplat opacity median ~0.26, so "
                         "a light threshold safely removes floaters. 0 = keep all.")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    frames = resolve_frames(args)
    ctx = [(i, fp) for i, (fid, fp) in enumerate(frames) if i % args.test_every != 0]
    tgt = [(i, fp) for i, (fid, fp) in enumerate(frames) if i % args.test_every == 0]
    ctx_fids = [frames[i][0] for i, _ in ctx]
    tgt_fids = [frames[i][0] for i, _ in tgt]
    print(f"Frames: {len(frames)} total -> {len(ctx)} context / {len(tgt)} target "
          f"(test_every={args.test_every})")

    print("Loading AnySplat ...")
    model = AnySplat.from_pretrained("lhjiang/anysplat")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    ctx_images = torch.stack([process_image(fp) for _, fp in ctx], 0).unsqueeze(0).to(device)
    tgt_images = torch.stack([process_image(fp) for _, fp in tgt], 0).unsqueeze(0).to(device)
    ctx_images = (ctx_images + 1) * 0.5
    tgt_images = (tgt_images + 1) * 0.5
    b, v, _, h, w = tgt_images.shape

    # encode context -> gaussians (+ context poses in AnySplat frame)
    encoder_output = model.encoder(ctx_images, global_step=0, visualization_dump={})
    gaussians, pred_context_pose = encoder_output.gaussians, encoder_output.pred_context_pose
    num_ctx = ctx_images.shape[1]

    # Persist the reconstruction (the exact Gaussians this metric is computed from).
    # DC-only SH + light opacity prune keep the file ~10-20x smaller; neither touches
    # the metric (which renders the full in-memory gaussians via the decoder).
    # Opacity -> logit so standard 3DGS viewers (which apply sigmoid on load) match.
    if args.save_ply:
        means, scales = gaussians.means[0], gaussians.scales[0]
        rotations, harmonics = gaussians.rotations[0], gaussians.harmonics[0]
        op = gaussians.opacities[0].detach().float().clamp(1e-6, 1 - 1e-6)
        if args.prune_opacity > 0:
            keep = (op.squeeze(-1) if op.dim() > 1 else op) > args.prune_opacity
            n0 = means.shape[0]
            means, scales, rotations = means[keep], scales[keep], rotations[keep]
            harmonics, op = harmonics[keep], op[keep]
            print(f"  Opacity prune >{args.prune_opacity}: {means.shape[0]:,}/{n0:,} kept")
        export_ply(means, scales, rotations, harmonics, torch.log(op / (1 - op)),
                   out / "gaussians.ply", save_sh_dc_only=True)
        print(f"  Saved gaussians.ply (DC-only, {means.shape[0]:,} gaussians) -> {out}")
        # Dump the context poses (same frame as these Gaussians) + their frame ids so
        # register_to_gt.py can Sim3-align this batch to the GT world frame.
        np.save(out / "pred_extrinsics.npy",
                pred_context_pose["extrinsic"][0].detach().cpu().numpy())  # (num_ctx,4,4)
        with open(out / "context_frame_ids.json", "w") as f:
            json.dump([int(x) for x in ctx_fids], f)
        print(f"  Saved pred_extrinsics.npy + context_frame_ids.json ({len(ctx_fids)} ctx frames)")

    # joint pass: context+target -> all poses in the same frame
    vggt_in = torch.cat((ctx_images, tgt_images), dim=1).to(torch.bfloat16)
    with torch.cuda.amp.autocast(enabled=False, dtype=torch.bfloat16):
        tokens, _ = model.encoder.aggregator(
            vggt_in, intermediate_layer_idx=model.encoder.cfg.intermediate_layer_idx)
    with torch.cuda.amp.autocast(enabled=False):
        fp32_tokens = [t.float() for t in tokens]
        pose_enc = model.encoder.camera_head(fp32_tokens)[-1]
        all_extr, all_intr = pose_encoding_to_extri_intri(pose_enc, vggt_in.shape[-2:])

    pad = torch.tensor([0, 0, 0, 1], device=all_extr.device, dtype=all_extr.dtype)
    pad = pad.view(1, 1, 1, 4).repeat(b, vggt_in.shape[1], 1, 1)
    all_extr = torch.cat([all_extr, pad], dim=2).inverse()   # -> c2w
    all_intr[:, :, 0] /= w
    all_intr[:, :, 1] /= h

    ctx_extr, tgt_extr = all_extr[:, :num_ctx], all_extr[:, num_ctx:]
    ctx_intr, tgt_intr = all_intr[:, :num_ctx], all_intr[:, num_ctx:]

    # rescale joint-frame translations to match the encoder's context frame
    scale = pred_context_pose["extrinsic"][:, :, :3, 3].mean() / ctx_extr[:, :, :3, 3].mean()
    tgt_extr[..., :3, 3] *= scale
    print(f"scale_factor: {scale.item():.4f}")

    output = model.decoder.forward(
        gaussians, tgt_extr, tgt_intr.float(),
        torch.ones(1, v, device=device) * 0.01,
        torch.ones(1, v, device=device) * 100, (h, w),
    )

    pred = output.color[0].clamp(0, 1)   # (v, 3, h, w)
    gt = tgt_images[0]
    psnr = compute_psnr(gt, pred)
    ssim = compute_ssim(gt, pred)
    lpips = compute_lpips(gt, pred)

    per_frame = []
    for k, fid in enumerate(tgt_fids):
        per_frame.append({"frame_id": int(fid),
                          "psnr": float(psnr[k]), "ssim": float(ssim[k]),
                          "lpips": float(lpips[k])})
        if args.save_renders:
            save_image(gt[k], out / "gt" / f"{fid:06d}.png")
            save_image(pred[k], out / "pred" / f"{fid:06d}.png")

    summary = {
        "scene": args.scene_dir or args.images_dir,
        "n_context": len(ctx), "n_target": len(tgt), "test_every": args.test_every,
        "scale_factor": float(scale),
        "mean": {"psnr": float(psnr.mean()), "ssim": float(ssim.mean()),
                 "lpips": float(lpips.mean())},
        "context_frame_ids": [int(x) for x in ctx_fids],
        "target_frame_ids": [int(x) for x in tgt_fids],
        "per_frame": per_frame,
    }
    with open(out / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nMean over {len(tgt)} held-out views:")
    print(f"  PSNR  {psnr.mean():.2f} dB")
    print(f"  SSIM  {ssim.mean():.3f}")
    print(f"  LPIPS {lpips.mean():.3f}")
    print(f"\nSaved -> {out}/metrics.json" + ("  (+ gt/ pred/ renders)" if args.save_renders else ""))


if __name__ == "__main__":
    main()
