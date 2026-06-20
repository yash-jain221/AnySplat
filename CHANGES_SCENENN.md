# SceneNN fork changes — AnySplat

Fork of [OpenRobotLab/AnySplat](https://github.com/OpenRobotLab/AnySplat) used as a
feed-forward comparison arm in the gs-scenenn project. This file tracks what we changed and
why, split into **genuine upstream-bug fixes** (good PR candidates) vs **SceneNN-specific**
additions (our glue).

## 🟢 Genuine fixes (upstream-PR candidates)
| File | Change | Why |
|---|---|---|
| `src/post_opt/datasets/colmap.py` | Make `pycolmap` + `normalize` imports optional (`try/except`) and **remove the hardcoded `/cpfs01/user/jianglihan/...` author `sys.path` entries** | Those absolute paths break the import for anyone but the original author; the simple `Dataset` class doesn't need them at all. |

## 🟡 Environment / build (local; would need to be conditional upstream)
| File | Change | Why |
|---|---|---|
| `requirements.txt` | Comment out `xformers==0.0.24`, `pytorch3d` git dep, and the `gsplat` cu121 wheel pin | Conflict with our cu129 / Blackwell (sm_120) stack; installed separately. |

## 🔵 SceneNN-specific (our drivers, not upstream material)
The fork carries only the **per-batch splat creators**: `anysplat_inference.py` (windowed
feed-forward inference → per-batch Gaussian PLY) and `anysplat_eval.py` (per-batch reconstruction +
held-out NVS metrics; imports `anysplat_inference` for trajectory/frame selection). They are
*additions*, not modifications of upstream files, and are driven by `run_anysplat.sh` (feed-forward
eval) in the parent gs-scenenn repo. **Registration** of the per-batch splats is done by `gs_reg.py`
in the parent repo (FGR+ICP), not inside the fork.

> Removed as weak results / not worth carrying: the windowed Sim3-merge + 3DGS post-optimization arm
> (`align_anysplat_to_gt.py`, `merge_windows.py`, `scenenn_trainer.py`, `compare_metrics.py`) and the
> `fix_ply_opacity.py` viewer utility.
