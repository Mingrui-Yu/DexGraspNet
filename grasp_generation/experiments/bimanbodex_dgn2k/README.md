# BimanBODex DGN2k adapter

This experiment adapts DexGraspNet synthesis to the exact target object's `mesh/simplified.obj`,
scene scale, world pose, and tabletop plane from a BimanBODex DGN2k scene config. Table-aware mode
uses the initializer, table penetration energy, link exclusions, and annealing acceptance semantics
from official DexGraspNet `table@2880336dd8a6d096bef7157b06d24746d53fa36d`. DGN2k scene and
export contracts remain local to this adapter, and richer full-hand/proxy table checks are retained
only as diagnostics. The original free-space initializer remains available by setting
`table.enabled` to `false`.

## Contracts

- Scene inputs are reconstructed from the union of repeatable Heur-Single `graspdata` roots, or
  supplied explicitly through a scene list. A reference path ending in `_grasp.npy` maps to the
  same relative path under `DGN_2k/scene_cfg` without `_grasp`.
- The target is `task.obj_name`. Its scene entry must be a rigid object with a positive isotropic
  scale and an exact `mesh/simplified.obj` asset. Both files are SHA256-recorded.
- Table-aware mode requires the scene `table` entry to use `type=plane`, a finite normalized pose,
  and a nonzero local normal in `size`. Collision uses the infinite free half-space
  `n_W.dot(x_W) + d_W >= 0`; the checked-in DGN2k scenes resolve to the world plane `z=0`.
- `scale` is the dimensionless isotropic multiplier applied to `simplified.obj` coordinates; the
  scaled geometry is in meters. `full` keeps the DGN2k range `[0.02, 0.30]`; `official` keeps the
  inclusive DexGraspNet interval `[0.06, 0.15]`. The official bounds are the minimum and maximum
  of the upstream `utils/object_model.py` fixed scale choices; DGN2k scenes retain their exact
  configured values rather than being rounded to those choices.
- Optimization occurs in the object frame. The world plane is transformed with
  `n_O = R_WO^T n_W` and `d_O = n_W.dot(t_WO) + d_W`; `d_O` is never multiplied by object scale.
  Export composes `T_WH = T_WO @ T_OH`, uses `[xyz, qw, qx, qy, qz]`, maps the 22 Shadow joints to
  Bench `rh_*` order, and emits `fixed_joint_delta_v1` stages in `pregrasp, grasp, squeeze` order.
  All three stages copy the exact same wrist `[xyz, qw, qx, qy, qz]`; only mapped finger joints
  change. Mapped joints are clipped to Bench limits; raw Dex values and clip diagnostics remain in
  the raw/run manifests.
- Each scene artifact has `robot_pose.shape == [1, 20, 3, 29]` and the existing
  BimanBODex/Bench `scene_path` and `joint_names` fields.

## Table-aware synthesis

The checked-in `dexgraspnet.dgn2k.config.v4` separates two table policies. The finite
2 x 2 x 0.02 m box in the viewer is visualization-only.

`upstream_table_v1` controls synthesis. Initialization preserves the upstream inflated-convex-hull,
distance, orientation, and joint-jitter proposal distribution. A proposal is accepted only when the
angle between `normalize(hand_translation - plane_origin)` and the normalized free-half-space normal
is strictly below `pi / 4`. No anchor, approach, proxy, full-hand, pregrasp-clearance, or lift check
participates in acceptance. `max_retries` is only a fail-fast guard around the otherwise upstream
unbounded retry loop; exhaustion fails explicitly and records unresolved candidates.

During optimization, `E_tpen = relu(-cal_dis_plane(plane)).sum(-1)` uses zero margin and no
smoothing, surface sampling, or palm/forearm proxy. `cal_dis_plane()` follows the official
mesh/capsule calculation and excludes `forearm`, `wrist_child`, the four knuckle child links,
`thbase_child`, and `thhub_child`. Annealing acceptance depends only on total energy, temperature,
and the random acceptance sample; there is no table-clearance hard rejection.

`full_hand_proxy_record_only` controls diagnostics. It checks the complete collision hand plus the
palm-fixed wrist/short-forearm box proxy after optimization and across every interpolated exported
frame. This diagnostic geometry is intentionally broader than synthesis geometry and does not feed
initializer acceptance, `E_tpen`, annealing acceptance, or candidate filtering.

After export clipping and fixed-wrist stage construction, every configured interpolation frame from
pregrasp to grasp to squeeze is rebuilt with the Dex collision hand and proxy in the world frame.
Frames below `hard_clearance` are recorded as penetration diagnostics and never reject a candidate
or scene when `export_penetration_policy=record_only`. Raw v4 outputs retain synthesis and diagnostic
optimizer clearances, all diagnostic trajectory clearances, candidate/per-frame penetration flags,
stage minima, and initializer diagnostics. The run manifest aggregates penetrating scene, candidate,
and frame counts.

Raw v4 names the two geometries explicitly:

- `optimizer_synthesis_min_table_clearance` records the minimum official synthesis-link distance.
- `optimizer_diagnostic_min_table_clearance` records complete-hand/proxy clearance at the final
  optimizer pose.
- `stage_diagnostic_*` and `trajectory_diagnostic_*` record complete-hand/proxy export diagnostics.

Raw v3 outputs remain viewer-compatible as historical evidence, but their
`spatial_fixed_joint_delta_v2` export policy is not accepted for new generation or output
validation. New fixed-wrist outputs must use a new output root and must not overwrite v3 artifacts.

Because synthesis no longer applies the previous conservative initializer, margin, proxy energy, or
hard-clearance rejection, full-hand diagnostic penetration counts may increase. That is an expected
behavioral consequence of matching the official synthesis baseline, not an export filter failure.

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
trace/<scene_id>.npz  # only when trace.enabled=true
resolved_config.json
run_manifest.json
failure_manifest.json
```

The manifests record the DexGraspNet commit/dirty state, config, group seeds, timing, input hashes,
failures, candidate accounting, table/initializer and export-penetration summary statistics, and output bytes. Bench
validation is explicitly `deferred` in this DexGraspNet-only phase. Before a scene set is written,
the runner checks
the raw and Bench-compatible arrays for their exact shape, floating-point dtype, finite values, and
pose/joint mapping consistency. Recorded table penetration does not make a candidate invalid. If a
candidate is structurally invalid for another reason, that scene writes neither
`graspdata` nor `raw`; `failure_manifest.json` records the stage, the affected candidate indices, and
the full scene candidate count so failed outputs remain in the formal denominator. Valid scenes in
the same optimizer group remain usable. The checked-in 2 GiB output budget is enforced during the
run, and a failed pair write removes both partial scene files.

The run manifest keeps the invariant
`candidate_count == completed_candidate_count + failed_candidate_count`. A run is `failed` when no
scene produced a valid artifact and `completed_with_failures` when valid and failed scenes coexist.

## Accepted optimization trace

The optional `trace` config records post-accept optimizer checkpoints into
`trace/<scene_id>.npz` using schema `dexgraspnet.dgn2k.trace.v3`. It is disabled by default and does
not change `graspdata` or `raw`:

```json
"trace": {
  "enabled": false,
  "cadence": 100
}
```

Each checkpoint is copied to CPU only after `accept_step()` has restored rejected proposals and
the current energy tensors have been updated. The trace contains step 0 and `n_iter` even when
they are not cadence multiples. `accepted_count_cumulative` is per candidate; interval acceptance
shown by the viewer is the difference between adjacent saved checkpoints.

For `N` candidates and `C` contact points, the uncompressed array estimate is approximately
`K * (N * (31*4 + 8*4 + (C+1)*8) + 16)` bytes for `K` checkpoints. The additional fields include
`E_tpen` and `synthesis_min_table_clearance`; there is no hard-rejection counter. Every-step trace is
restricted to one scene; a formal multi-scene run must use a coarser cadence and remains subject to
`max_output_gib`.

## Interactive viewer

The viewer reads an existing output root and exact DGN2k assets without creating, changing, or
re-exporting any files. Three-pose mode always uses the saved Bench-compatible artifact. Trace mode
uses the optional sidecar and reports `optimization trace unavailable` when it is absent.

```bash
conda run -n dexgraspnet python \
  grasp_generation/scripts/visualize_bimanbodex_dgn2k.py \
  --output-root <SYNTHESIS_OUTPUT_ROOT> \
  --asset-root <BIMANBODEX>/src/curobo/content/assets/object/DGN_2k \
  --mode three_poses \
  --host 127.0.0.1 \
  --port 8080
```

Trace playback uses the same command with `--mode optimization_trace`. Optional initial selectors
are `--scene-id`, `--candidate-index`, and `--stage`. On a remote server, keep the viewer bound to
localhost and forward the selected port:

```bash
ssh -L 8080:127.0.0.1:8080 <USER>@<SERVER>
```

Then open `http://127.0.0.1:8080`. Exported stage colors are blue pregrasp, green grasp, and orange
squeeze. Trace colors are blue current, gray initialization ghost, and green final ghost. World,
object, and palm axes can be toggled independently. Red active-contact markers are optimizer
contact candidates, not physical contact forces.

The viewer uses the existing DexGraspNet Shadow MJCF and meshes on CPU and displays the collision
plane as a finite 2 x 2 x 0.02 m box. Trace mode labels the official synthesis-link clearance;
three-pose mode labels full-hand/proxy stage and trajectory diagnostics plus angle-only initializer
attempts. It does not claim Bench
success, simulator state, force arrows, or reconstructed three-pose data. Asset paths, host, port,
and output roots are supplied by CLI or `BIMANBODEX_DGN2K_ASSET_ROOT`; no machine-specific path is
embedded in the implementation.

Run the CPU-only adapter and runner/output contracts with:

```bash
conda run -n dexgraspnet python -m pytest -q \
  grasp_generation/tests/test_bimanbodex_dgn2k_adapter.py \
  grasp_generation/tests/test_bimanbodex_dgn2k_runner.py \
  grasp_generation/tests/test_bimanbodex_dgn2k_tabletop.py \
  grasp_generation/tests/test_bimanbodex_dgn2k_visualizer.py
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
