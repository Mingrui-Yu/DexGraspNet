# BimanBODex DGN2k adapter

This experiment keeps the upstream DexGraspNet optimizer unchanged while replacing its random
`coacd/decomposed.obj` and scale choices with the exact target object's `mesh/simplified.obj` and
isotropic scale from a BimanBODex DGN2k scene config.

## Contracts

- Scene inputs are reconstructed from the union of repeatable Heur-Single `graspdata` roots, or
  supplied explicitly through a scene list. A reference path ending in `_grasp.npy` maps to the
  same relative path under `DGN_2k/scene_cfg` without `_grasp`.
- The target is `task.obj_name`. Its scene entry must be a rigid object with a positive isotropic
  scale and an exact `mesh/simplified.obj` asset. Both files are SHA256-recorded.
- `scale` is the dimensionless isotropic multiplier applied to `simplified.obj` coordinates; the
  scaled geometry is in meters. `full` keeps the DGN2k range `[0.02, 0.30]`; `official` keeps the
  inclusive DexGraspNet interval `[0.06, 0.15]`. The official bounds are the minimum and maximum
  of the upstream `utils/object_model.py` fixed scale choices; DGN2k scenes retain their exact
  configured values rather than being rounded to those choices.
- Optimization occurs in the object frame. Export composes `T_WH = T_WO @ T_OH`, uses `[xyz,
  qw, qx, qy, qz]`, maps the 22 Shadow joints to Bench `rh_*` order, and emits
  `fixed_joint_delta_v1` stages in `pregrasp, grasp, squeeze` order. Because the upstream optimizer
  uses a soft joint-limit penalty, mapped grasp joints are clipped to Bench limits; raw Dex values,
  per-value clip deltas, clip counts, and maximum clip magnitude remain in the raw/run manifests.
- Each scene artifact has `robot_pose.shape == [1, 20, 3, 29]` and the existing
  BimanBODex/Bench `scene_path` and `joint_names` fields.

## Read-only preflight

Set `BIMANBODEX_DGN2K_ASSET_ROOT` to the DGN2k asset root containing `scene_cfg`, then pass all
four Heur-Single reference roots:

```bash
python scripts/generate_bimanbodex_dgn2k.py \
  --reference-grasp-root <right-two-graspdata> \
  --reference-grasp-root <right-three-graspdata> \
  --reference-grasp-root <right-full-graspdata> \
  --reference-grasp-root <both-full-graspdata> \
  --dry-run
```

The preflight validates every selected scene and asset but writes nothing. Use `--scale-slice
official` for the official-range subset and `--start/--end` for a bounded selection.

## Write-producing run

Smoke and full synthesis remain Ask First operations. Only after the Issue records approval and
the exact output path, rerun without `--dry-run` and add both a new `--output-root` and
`--confirm-synthesis-approved`. Existing output roots are always rejected. The output contains:

```text
graspdata/<scene_id>_grasp.npy
raw/<scene_id>.npy
resolved_config.json
run_manifest.json
failure_manifest.json
```

The manifests record the DexGraspNet commit/dirty state, config, group seeds, timing, input hashes,
failures, candidate accounting, and output bytes. Before a scene pair is written, the runner checks
the raw and Bench-compatible arrays for their exact shape, floating-point dtype, finite values, and
pose/joint mapping consistency. If any candidate in a scene is invalid, that scene writes neither
`graspdata` nor `raw`; `failure_manifest.json` records the stage, the affected candidate indices, and
the full scene candidate count so failed outputs remain in the formal denominator. Valid scenes in
the same optimizer group remain usable. The checked-in 2 GiB output budget is enforced during the
run, and a failed pair write removes both partial scene files.

The run manifest keeps the invariant
`candidate_count == completed_candidate_count + failed_candidate_count`. A run is `failed` when no
scene produced a valid artifact and `completed_with_failures` when valid and failed scenes coexist.

Run the CPU-only adapter and runner/output contracts with:

```bash
conda run -n dexgraspnet python -m pytest -q \
  grasp_generation/tests/test_bimanbodex_dgn2k_adapter.py \
  grasp_generation/tests/test_bimanbodex_dgn2k_runner.py
```

## CUDA development environment

The original PyTorch 1.10/CUDA 11.3 instructions predate Ada GPUs. For RTX 4090 development, create
the isolated environment from `grasp_generation/environment_dgn2k.yml`, then install the repository
kinematics package:

```bash
conda env create -f grasp_generation/environment_dgn2k.yml
conda run -n dexgraspnet python -m pip install -e thirdparty/pytorch_kinematics
```

TorchSDF 0.1.0 needs two build-only compatibility changes for PyTorch 2: an environment-backed
version override and replacement of the removed `CHECK_EQ` CUDA macro. Apply the checked-in patch
to a clean tag-0.1.0 checkout and compile only the GPU architecture used by this workspace:

```bash
git -C thirdparty/TorchSDF apply ../../grasp_generation/thirdparty_patches/torchsdf-0.1.0-pytorch2.patch
CUDA_VISIBLE_DEVICES=0 IGNORE_TORCH_VER=1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 \
  conda run -n dexgraspnet python -m pip install --no-build-isolation -e thirdparty/TorchSDF
```

The adapter performs a real CUDA `compute_sdf` call before creating a synthesis output root, so a
CPU-only or incompatible TorchSDF build fails without leaving run artifacts.

## Mapping validation

The adapter does not import Bench at runtime. Validate the cross-repository Shadow contract against
the exact Bench MJCF with a read-only command:

```bash
python scripts/validate_bimanbodex_shadow_mapping.py \
  --bench-mjcf <BimanDexGraspBench>/assets/hand/shadow/right_hand_v2.xml
```

The check resolves MJCF defaults and compares transformed joint axes/ranges, the palm root, and
randomized FK landmarks. Its small nonzero landmark tolerances reflect known sub-millimeter thumb
and approximately 1.8 mm little-finger geometry differences between the two Shadow assets; they do
not introduce an export palm offset.
