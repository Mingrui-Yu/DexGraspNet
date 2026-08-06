"""DexGraspNet optimizer orchestration for validated DGN2k scenes."""

from __future__ import absolute_import

import json
import os
import platform
import random
import subprocess
import time
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .contracts import (
    BENCH_SHADOW_JOINT_NAMES,
    DEX_SHADOW_JOINT_NAMES,
    compose_world_hand_pose,
    dex_to_bench_joints,
    make_bench_candidate,
    make_bimanbodex_artifact,
)
from .object_model import DGN2kSceneObjectModel
from .trace import (
    OptimizationTraceRecorder,
    TRACE_ENERGY_NAMES,
    estimate_trace_bytes,
    slice_trace,
    validate_trace,
)


ENERGY_NAMES = TRACE_ENERGY_NAMES


class SceneOutputValidationError(ValueError):
    """Report an invalid scene output without dropping denominator metadata."""

    def __init__(self, message, invalid_candidate_indices=()):
        super().__init__(message)
        self.invalid_candidate_indices = tuple(
            int(index) for index in invalid_candidate_indices
        )


def utc_now():
    """Return an ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def git_state(repo_root):
    """Return the commit and dirty state used by a run."""
    repo_root = str(repo_root)

    def command(*arguments):
        return subprocess.check_output(
            ["git"] + list(arguments), cwd=repo_root, text=True
        ).strip()

    status = command("status", "--porcelain")
    return {
        "commit": command("rev-parse", "HEAD"),
        "branch": command("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "dirty_paths": status.splitlines(),
    }


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_numpy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, value, allow_pickle=True)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_npz(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **value)
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _artifact_paths(output_root, scene_id):
    relative = Path(scene_id)
    grasp_path = output_root / "graspdata" / relative.parent / (relative.name + "_grasp.npy")
    raw_path = output_root / "raw" / relative.with_suffix(".npy")
    return grasp_path, raw_path


def _trace_path(output_root, scene_id):
    return output_root / "trace" / Path(scene_id).with_suffix(".npz")


def _output_size(output_root):
    return sum(path.stat().st_size for path in output_root.rglob("*") if path.is_file())


def _require_numeric_array(name, value, expected_shape, candidate_axis=0):
    """Validate a numeric array and identify candidates with invalid values."""
    array = np.asarray(value)
    if array.shape != tuple(expected_shape):
        raise SceneOutputValidationError(
            "{} must have shape {}, got {}".format(name, tuple(expected_shape), array.shape)
        )
    if not np.issubdtype(array.dtype, np.floating):
        raise SceneOutputValidationError(
            "{} must use a floating-point dtype, got {}".format(name, array.dtype)
        )
    finite = np.isfinite(array)
    if not np.all(finite):
        if array.ndim == 0 or candidate_axis is None:
            invalid_indices = ()
        else:
            finite_by_candidate = np.moveaxis(finite, candidate_axis, 0)
            invalid_indices = np.flatnonzero(
                ~finite_by_candidate.reshape(finite_by_candidate.shape[0], -1).all(axis=1)
            ).tolist()
        raise SceneOutputValidationError(
            "{} contains non-finite values for candidate indices {}".format(
                name, invalid_indices
            ),
            invalid_indices,
        )
    return array


def _require_allclose(name, actual, expected, candidate_axis=0, atol=1e-6):
    """Validate a numeric relationship and report mismatched candidates."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        raise SceneOutputValidationError(
            "{} shape mismatch: {} != {}".format(name, actual.shape, expected.shape)
        )
    matches = np.isclose(actual, expected, rtol=0.0, atol=atol)
    if np.all(matches):
        return
    matches_by_candidate = np.moveaxis(matches, candidate_axis, 0)
    invalid_indices = np.flatnonzero(
        ~matches_by_candidate.reshape(matches_by_candidate.shape[0], -1).all(axis=1)
    ).tolist()
    raise SceneOutputValidationError(
        "{} mismatch for candidate indices {}".format(name, invalid_indices),
        invalid_indices,
    )


def validate_scene_outputs(record, artifact, raw, candidate_count):
    """Validate the complete per-scene raw and Bench-compatible output contract."""
    if not isinstance(artifact, dict):
        raise SceneOutputValidationError("artifact must be a dictionary")
    if artifact.get("joint_names") != list(BENCH_SHADOW_JOINT_NAMES):
        raise SceneOutputValidationError("artifact joint_names do not match Bench order")
    if artifact.get("scene_path") != [record.stored_scene_path]:
        raise SceneOutputValidationError("artifact scene_path does not match the scene record")
    robot_pose = _require_numeric_array(
        "artifact.robot_pose", artifact.get("robot_pose"),
        (1, candidate_count, 3, 7 + len(BENCH_SHADOW_JOINT_NAMES)),
        candidate_axis=1,
    )
    if robot_pose.dtype != np.float32:
        raise SceneOutputValidationError("artifact.robot_pose must use float32")

    if not isinstance(raw, dict):
        raise SceneOutputValidationError("raw output must be a dictionary")
    if raw.get("schema_version") != "dexgraspnet.dgn2k.raw.v1":
        raise SceneOutputValidationError("raw output has an unsupported schema_version")
    if raw.get("scene_id") != record.scene_id:
        raise SceneOutputValidationError("raw scene_id does not match the scene record")
    raw_scale = np.asarray(raw.get("scale"))
    if raw_scale.shape != () or not np.issubdtype(raw_scale.dtype, np.floating):
        raise SceneOutputValidationError("raw scale must be a floating-point scalar")
    if not np.isfinite(raw_scale).item():
        raise SceneOutputValidationError("raw scale must be finite")
    if not np.isclose(float(raw_scale), record.scale, rtol=0.0, atol=1e-8):
        raise SceneOutputValidationError("raw scale does not match the scene record")
    if raw.get("dex_joint_names") != list(DEX_SHADOW_JOINT_NAMES):
        raise SceneOutputValidationError("raw dex_joint_names do not match Dex order")

    array_contracts = {
        "hand_pose_object_wxyz": (candidate_count, 7),
        "initial_hand_pose_object_wxyz": (candidate_count, 7),
        "dex_joint_values": (candidate_count, len(DEX_SHADOW_JOINT_NAMES)),
        "initial_dex_joint_values": (candidate_count, len(DEX_SHADOW_JOINT_NAMES)),
        "bench_grasp_joint_values": (candidate_count, len(BENCH_SHADOW_JOINT_NAMES)),
        "bench_joint_limit_clip_delta": (candidate_count, len(BENCH_SHADOW_JOINT_NAMES)),
    }
    validated_arrays = {}
    for name, shape in array_contracts.items():
        array = _require_numeric_array("raw.{}".format(name), raw.get(name), shape)
        if array.dtype != np.float32:
            raise SceneOutputValidationError("raw.{} must use float32".format(name))
        validated_arrays[name] = array

    energy_terms = raw.get("energy_terms")
    if not isinstance(energy_terms, dict) or set(energy_terms) != set(ENERGY_NAMES):
        raise SceneOutputValidationError(
            "raw energy_terms must contain exactly {}".format(ENERGY_NAMES)
        )
    for name in ENERGY_NAMES:
        array = _require_numeric_array(
            "raw.energy_terms.{}".format(name), energy_terms[name], (candidate_count,)
        )
        if array.dtype != np.float32:
            raise SceneOutputValidationError(
                "raw.energy_terms.{} must use float32".format(name)
            )

    _require_allclose(
        "artifact palm pose across stages",
        robot_pose[0, :, :, :7],
        np.repeat(robot_pose[0, :, 1:2, :7], 3, axis=1),
    )
    _require_allclose(
        "artifact grasp joints versus raw Bench joints",
        robot_pose[0, :, 1, 7:],
        validated_arrays["bench_grasp_joint_values"],
    )
    expected_world_poses = []
    expected_bench_joints = []
    expected_clip_deltas = []
    for candidate_index in range(candidate_count):
        expected_world_poses.append(
            compose_world_hand_pose(
                record.object_pose_wxyz,
                validated_arrays["hand_pose_object_wxyz"][candidate_index],
            )
        )
        expected_bench, expected_clip = dex_to_bench_joints(
            validated_arrays["dex_joint_values"][candidate_index],
            return_clip_delta=True,
        )
        expected_bench_joints.append(expected_bench)
        expected_clip_deltas.append(expected_clip)
    _require_allclose(
        "artifact grasp palm pose versus T_WH = T_WO @ T_OH",
        robot_pose[0, :, 1, :7],
        np.asarray(expected_world_poses),
    )
    _require_allclose(
        "raw Bench joints versus Dex-to-Bench mapping",
        validated_arrays["bench_grasp_joint_values"],
        np.asarray(expected_bench_joints),
    )
    _require_allclose(
        "raw clip deltas versus Dex-to-Bench mapping",
        validated_arrays["bench_joint_limit_clip_delta"],
        np.asarray(expected_clip_deltas),
    )


def _scene_failure(record, stage, error, candidate_count):
    failure = {
        "scene_id": record.scene_id,
        "stage": stage,
        "error_type": type(error).__name__,
        "message": str(error),
        "candidate_count": int(candidate_count),
    }
    invalid_indices = getattr(error, "invalid_candidate_indices", ())
    if invalid_indices:
        failure["invalid_candidate_indices"] = list(invalid_indices)
    return failure


def _append_failure(manifest, failure):
    manifest["failures"].append(failure)
    manifest["failed_candidate_count"] += failure["candidate_count"]


def _remove_scene_outputs(grasp_path, raw_path, trace_path=None):
    for path in (grasp_path, raw_path, trace_path):
        if path is not None and path.exists():
            path.unlink()


def _write_scene_outputs(
    grasp_path, raw_path, artifact, raw, trace_path=None, trace=None
):
    """Write a scene output set and remove partial files on failure."""
    try:
        _atomic_numpy(raw_path, raw)
        _atomic_numpy(grasp_path, artifact)
        if trace is not None:
            if trace_path is None:
                raise ValueError("trace_path is required when trace data is present")
            _atomic_npz(trace_path, trace)
    except Exception:
        _remove_scene_outputs(grasp_path, raw_path, trace_path)
        raise


def _config_namespace(config):
    values = {}
    for section in ("optimizer", "initialization"):
        values.update(config[section])
    values["n_contact"] = config["generation"]["n_contact"]
    return Namespace(**values)


def _validate_run_config(config):
    """Validate write-affecting config values before creating an output root."""
    generation = config.get("generation")
    output = config.get("output")
    if not isinstance(generation, dict) or not isinstance(output, dict):
        raise ValueError("config must contain generation and output dictionaries")
    candidates_per_scene = generation.get("candidates_per_scene")
    max_total_batch_size = generation.get("max_total_batch_size")
    if not isinstance(candidates_per_scene, int) or isinstance(candidates_per_scene, bool):
        raise ValueError("candidates_per_scene must be a positive integer")
    if candidates_per_scene < 1:
        raise ValueError("candidates_per_scene must be a positive integer")
    if not isinstance(max_total_batch_size, int) or isinstance(max_total_batch_size, bool):
        raise ValueError("max_total_batch_size must be a positive integer")
    if max_total_batch_size < candidates_per_scene:
        raise ValueError("max_total_batch_size must fit at least one scene")
    max_output_gib = output.get("max_output_gib")
    if not isinstance(max_output_gib, (int, float)) or isinstance(max_output_gib, bool):
        raise ValueError("max_output_gib must be a positive finite number")
    if not np.isfinite(max_output_gib) or max_output_gib <= 0.0:
        raise ValueError("max_output_gib must be a positive finite number")
    _trace_config(config)
    return candidates_per_scene, max_total_batch_size, float(max_output_gib)


def _trace_config(config):
    trace = config.get("trace", {"enabled": False, "cadence": 100})
    if not isinstance(trace, dict):
        raise ValueError("trace config must be a dictionary")
    enabled = trace.get("enabled", False)
    cadence = trace.get("cadence", 100)
    if not isinstance(enabled, bool):
        raise ValueError("trace.enabled must be a boolean")
    if not isinstance(cadence, int) or isinstance(cadence, bool) or cadence < 1:
        raise ValueError("trace.cadence must be a positive integer")
    return {"enabled": enabled, "cadence": cadence}


def _load_runtime_dependencies():
    import torch

    from utils.energy import cal_energy
    from utils.hand_model import HandModel
    from utils.initializations import initialize_convex_hull
    from utils.optimizer import Annealing
    from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d

    return torch, HandModel, initialize_convex_hull, cal_energy, Annealing, robust_compute_rotation_matrix_from_ortho6d


def validate_runtime_dependencies(device):
    """Validate imports and CUDA TorchSDF before creating an output root."""
    import pytorch3d
    import pytorch_kinematics
    import torch
    import torchsdf
    import transforms3d
    import trimesh
    from torchsdf import compute_sdf, index_vertices_by_faces

    _load_runtime_dependencies()
    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        raise ValueError("DexGraspNet synthesis requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    # Exercise the compiled extension before output-root creation. Import alone
    # cannot distinguish a CPU-only TorchSDF build from a CUDA-capable build.
    vertices = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=torch.float,
        device=torch_device,
    )
    faces = torch.tensor([[0, 1, 2]], dtype=torch.long, device=torch_device)
    points = torch.tensor([[0.1, 0.1, 0.1]], dtype=torch.float, device=torch_device)
    compute_sdf(points, index_vertices_by_faces(vertices, faces))
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "pytorch3d": getattr(pytorch3d, "__version__", None),
        "pytorch_kinematics": getattr(pytorch_kinematics, "__version__", None),
        "torchsdf": getattr(torchsdf, "__version__", None),
        "transforms3d": getattr(transforms3d, "__version__", None),
        "trimesh": getattr(trimesh, "__version__", None),
    }


def _optimize_hand_model(
    hand_model,
    object_model,
    optimizer,
    cal_energy,
    weights,
    n_iter,
    trace_config,
    torch,
):
    """Run annealing and optionally capture post-accept checkpoints."""
    energy_values = list(cal_energy(hand_model, object_model, verbose=True, **weights))
    energy_values[0].sum().backward(retain_graph=True)
    recorder = None
    accepted_count = None
    if trace_config["enabled"]:
        recorder = OptimizationTraceRecorder(n_iter, trace_config["cadence"])
        accepted_count = torch.zeros(
            hand_model.hand_pose.shape[0],
            dtype=torch.long,
            device=hand_model.hand_pose.device,
        )
        recorder.record(
            0,
            hand_model.hand_pose,
            hand_model.contact_point_indices,
            energy_values,
            optimizer.starting_temperature,
            optimizer.step_size,
            accepted_count,
        )

    for step in range(1, n_iter + 1):
        current_step_size = optimizer.try_step()
        optimizer.zero_grad()
        new_values = list(cal_energy(hand_model, object_model, verbose=True, **weights))
        new_values[0].sum().backward(retain_graph=True)
        with torch.no_grad():
            accept, temperature = optimizer.accept_step(
                energy_values[0], new_values[0]
            )
            for current, new in zip(energy_values, new_values):
                current[accept] = new[accept]
            if recorder is not None:
                accepted_count += accept.to(dtype=torch.long)
                recorder.record(
                    step,
                    hand_model.hand_pose,
                    hand_model.contact_point_indices,
                    energy_values,
                    temperature,
                    current_step_size,
                    accepted_count,
                )
    return energy_values, recorder.finalize() if recorder is not None else None


def synthesize_group(scene_records, config, device, group_seed, generation_root):
    """Run the upstream optimizer for a bounded group of scenes.

    Args:
        scene_records: Validated scene inputs in deterministic order.
        config: Resolved experiment configuration.
        device: Torch device string.
        group_seed: Random seed recorded for this optimizer group.
        generation_root: DexGraspNet grasp_generation directory.

    Returns:
        Per-scene candidate artifacts and raw optimization arrays.
    """
    dependencies = _load_runtime_dependencies()
    torch, HandModel, initialize_convex_hull, cal_energy, Annealing, rotation_from_6d = dependencies

    np.random.seed(group_seed)
    random.seed(group_seed)
    torch.manual_seed(group_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(group_seed)

    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    hand_model = HandModel(
        mjcf_path=str(generation_root / "mjcf" / "shadow_hand_wrist_free.xml"),
        mesh_path=str(generation_root / "mjcf" / "meshes"),
        contact_points_path=str(generation_root / "mjcf" / "contact_points.json"),
        penetration_points_path=str(generation_root / "mjcf" / "penetration_points.json"),
        device=torch_device,
    )
    generation = config["generation"]
    object_model = DGN2kSceneObjectModel(
        scene_records=scene_records,
        batch_size_each=generation["candidates_per_scene"],
        num_samples=generation["surface_samples"],
        device=torch_device,
    )
    object_model.initialize()
    arguments = _config_namespace(config)
    initialize_convex_hull(hand_model, object_model, arguments)
    initial_hand_pose = hand_model.hand_pose.detach().clone()

    optimizer_config = config["optimizer"]
    optimizer = Annealing(
        hand_model,
        switch_possibility=optimizer_config["switch_possibility"],
        starting_temperature=optimizer_config["starting_temperature"],
        temperature_decay=optimizer_config["temperature_decay"],
        annealing_period=optimizer_config["annealing_period"],
        step_size=optimizer_config["step_size"],
        stepsize_period=optimizer_config["stepsize_period"],
        mu=optimizer_config["mu"],
        device=torch_device,
    )
    weights = {
        "w_dis": optimizer_config["w_dis"],
        "w_pen": optimizer_config["w_pen"],
        "w_spen": optimizer_config["w_spen"],
        "w_joints": optimizer_config["w_joints"],
    }
    trace_config = _trace_config(config)
    energy_values, group_trace = _optimize_hand_model(
        hand_model,
        object_model,
        optimizer,
        cal_energy,
        weights,
        optimizer_config["n_iter"],
        trace_config,
        torch,
    )

    final_pose = hand_model.hand_pose.detach()
    final_rotation = rotation_from_6d(final_pose[:, 3:9]).detach().cpu().numpy()
    initial_rotation = rotation_from_6d(initial_hand_pose[:, 3:9]).detach().cpu().numpy()
    final_pose_numpy = final_pose.detach().cpu().numpy()
    initial_pose_numpy = initial_hand_pose.detach().cpu().numpy()
    energies_numpy = [value.detach().cpu().numpy() for value in energy_values]

    results = []
    failures = []
    batch_size = generation["candidates_per_scene"]
    for scene_index, record in enumerate(scene_records):
        start = scene_index * batch_size
        end = start + batch_size
        try:
            _require_numeric_array(
                "optimizer.final_hand_pose", final_pose_numpy[start:end],
                (batch_size, 9 + len(DEX_SHADOW_JOINT_NAMES)),
            )
            _require_numeric_array(
                "optimizer.initial_hand_pose", initial_pose_numpy[start:end],
                (batch_size, 9 + len(DEX_SHADOW_JOINT_NAMES)),
            )
            _require_numeric_array(
                "optimizer.final_rotation", final_rotation[start:end],
                (batch_size, 3, 3),
            )
            _require_numeric_array(
                "optimizer.initial_rotation", initial_rotation[start:end],
                (batch_size, 3, 3),
            )
            for name, values in zip(ENERGY_NAMES, energies_numpy):
                _require_numeric_array(
                    "optimizer.{}".format(name), values[start:end], (batch_size,)
                )

            candidates = []
            bench_grasp_joint_values = []
            bench_joint_limit_clip_delta = []
            final_object_poses = []
            initial_object_poses = []
            for candidate_index in range(start, end):
                final_object_pose = np.concatenate(
                    (
                        final_pose_numpy[candidate_index, :3],
                        _matrix_to_quaternion(final_rotation[candidate_index]),
                    )
                )
                initial_object_pose = np.concatenate(
                    (
                        initial_pose_numpy[candidate_index, :3],
                        _matrix_to_quaternion(initial_rotation[candidate_index]),
                    )
                )
                final_object_poses.append(final_object_pose)
                initial_object_poses.append(initial_object_pose)
                candidate, export_metadata = make_bench_candidate(
                    record.object_pose_wxyz,
                    final_object_pose,
                    final_pose_numpy[candidate_index, 9:],
                    delta=config["export"]["fixed_joint_delta"],
                    return_metadata=True,
                )
                candidates.append(candidate)
                bench_grasp_joint_values.append(
                    export_metadata["bench_grasp_joint_values"]
                )
                bench_joint_limit_clip_delta.append(
                    export_metadata["bench_joint_limit_clip_delta"]
                )
            raw = {
                "schema_version": "dexgraspnet.dgn2k.raw.v1",
                "scene_id": record.scene_id,
                "scale": record.scale,
                "dex_joint_names": list(DEX_SHADOW_JOINT_NAMES),
                "hand_pose_object_wxyz": np.asarray(final_object_poses, dtype=np.float32),
                "initial_hand_pose_object_wxyz": np.asarray(
                    initial_object_poses, dtype=np.float32
                ),
                "dex_joint_values": final_pose_numpy[start:end, 9:].astype(np.float32),
                "initial_dex_joint_values": initial_pose_numpy[start:end, 9:].astype(
                    np.float32
                ),
                "bench_grasp_joint_values": np.asarray(
                    bench_grasp_joint_values, dtype=np.float32
                ),
                "bench_joint_limit_clip_delta": np.asarray(
                    bench_joint_limit_clip_delta, dtype=np.float32
                ),
                "energy_terms": {
                    name: values[start:end].astype(np.float32)
                    for name, values in zip(ENERGY_NAMES, energies_numpy)
                },
            }
            artifact = make_bimanbodex_artifact(candidates, record.stored_scene_path)
            validate_scene_outputs(record, artifact, raw, batch_size)
            trace = None
            if group_trace is not None:
                trace = slice_trace(group_trace, start, end)
                validate_trace(
                    trace,
                    candidate_count=batch_size,
                    n_contact=generation["n_contact"],
                    expected_n_iter=optimizer_config["n_iter"],
                    raw=raw,
                )
            results.append((record, artifact, raw, trace))
        except Exception as error:
            failures.append(_scene_failure(record, "export", error, batch_size))
    return results, failures


def _matrix_to_quaternion(matrix):
    from .contracts import matrix_to_quaternion_wxyz

    return matrix_to_quaternion_wxyz(matrix)


def run_generation(indexed_scene_records, config, output_root, device, allow_dirty=False):
    """Generate artifacts without overwriting an existing output root."""
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise ValueError("output root already exists; refusing to overwrite: {}".format(output_root))
    candidates_per_scene, max_total_batch_size, max_output_gib = _validate_run_config(
        config
    )
    trace_config = _trace_config(config)
    if trace_config["enabled"] and trace_config["cadence"] == 1:
        if len(indexed_scene_records) != 1:
            raise ValueError("every-step trace is limited to a single scene")
    estimated_trace_bytes = 0
    if trace_config["enabled"]:
        estimated_trace_bytes = sum(
            estimate_trace_bytes(
                config["optimizer"]["n_iter"],
                trace_config["cadence"],
                candidates_per_scene,
                config["generation"]["n_contact"],
            )
            for _ in indexed_scene_records
        )
        if estimated_trace_bytes > int(max_output_gib * (1024 ** 3)):
            raise ValueError(
                "estimated trace exceeds configured max_output_gib before other outputs"
            )

    generation_root = Path(__file__).resolve().parents[2]
    repo_root = generation_root.parent
    repository = git_state(repo_root)
    if repository["dirty"] and not allow_dirty:
        raise ValueError("formal synthesis requires a clean DexGraspNet tree; use --allow-dirty for smoke only")
    environment = validate_runtime_dependencies(device)

    output_root.mkdir(parents=True)
    _atomic_json(output_root / "resolved_config.json", config)
    manifest = {
        "schema_version": "dexgraspnet.dgn2k.run.v1",
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        "repository": repository,
        "environment": environment,
        "device": device,
        "scene_count": len(indexed_scene_records),
        "selected_scenes": [record.to_manifest() for _, record in indexed_scene_records],
        "candidate_count": len(indexed_scene_records) * candidates_per_scene,
        "completed_candidate_count": 0,
        "failed_candidate_count": 0,
        "export_statistics": {
            "joint_limit_clipped_value_count": 0,
            "max_joint_limit_clip_abs_rad": 0.0,
        },
        "completed_scenes": [],
        "groups": [],
        "failures": [],
        "output_bytes": 0,
        "trace": {
            "enabled": trace_config["enabled"],
            "cadence": trace_config["cadence"],
            "estimated_uncompressed_bytes": estimated_trace_bytes,
        },
    }
    _atomic_json(output_root / "run_manifest.json", manifest)

    scenes_per_group = max_total_batch_size // candidates_per_scene
    budget_bytes = int(max_output_gib * (1024 ** 3))
    base_seed = config["generation"]["seed"]

    for group_offset in range(0, len(indexed_scene_records), scenes_per_group):
        group = indexed_scene_records[group_offset:group_offset + scenes_per_group]
        indices = [item[0] for item in group]
        records = [item[1] for item in group]
        group_seed = base_seed + indices[0]
        group_started = time.monotonic()
        group_entry = {
            "scene_indices": indices,
            "scene_ids": [record.scene_id for record in records],
            "seed": group_seed,
            "status": "running",
            "duration_seconds": None,
        }
        manifest["groups"].append(group_entry)
        _atomic_json(output_root / "run_manifest.json", manifest)
        group_completed_count = 0
        group_failure_count = 0
        try:
            results, synthesis_failures = synthesize_group(
                records, config, device, group_seed, generation_root
            )
            result_by_scene = {}
            for result in results:
                result_record = result[0]
                if result_record.scene_id in result_by_scene:
                    raise RuntimeError(
                        "synthesis returned duplicate scene output: {}".format(
                            result_record.scene_id
                        )
                    )
                result_by_scene[result_record.scene_id] = result
            failure_by_scene = {failure["scene_id"]: failure for failure in synthesis_failures}
            expected_ids = {record.scene_id for record in records}
            returned_ids = set(result_by_scene) | set(failure_by_scene)
            if returned_ids != expected_ids or set(result_by_scene) & set(failure_by_scene):
                raise RuntimeError(
                    "synthesis result scene ids do not match the requested group"
                )

            for record in records:
                if record.scene_id in failure_by_scene:
                    _append_failure(manifest, failure_by_scene[record.scene_id])
                    group_failure_count += 1
                    continue
                result = result_by_scene[record.scene_id]
                if len(result) == 3:
                    _, artifact, raw = result
                    trace = None
                else:
                    _, artifact, raw, trace = result
                if trace_config["enabled"] and trace is None:
                    raise RuntimeError(
                        "trace-enabled synthesis returned no trace for {}".format(
                            record.scene_id
                        )
                    )
                grasp_path, raw_path = _artifact_paths(output_root, record.scene_id)
                trace_path = _trace_path(output_root, record.scene_id)
                try:
                    validate_scene_outputs(
                        record, artifact, raw, candidates_per_scene
                    )
                    if trace is not None:
                        validate_trace(
                            trace,
                            candidate_count=candidates_per_scene,
                            n_contact=config["generation"]["n_contact"],
                            expected_n_iter=config["optimizer"]["n_iter"],
                            raw=raw,
                        )
                    if grasp_path.exists() or raw_path.exists() or trace_path.exists():
                        raise RuntimeError(
                            "refusing to overwrite scene output: {}".format(record.scene_id)
                        )
                    _write_scene_outputs(
                        grasp_path,
                        raw_path,
                        artifact,
                        raw,
                        trace_path=trace_path,
                        trace=trace,
                    )
                    manifest["output_bytes"] = _output_size(output_root)
                    if manifest["output_bytes"] > budget_bytes:
                        raise RuntimeError("output exceeded configured max_output_gib")
                except Exception as error:
                    _remove_scene_outputs(grasp_path, raw_path, trace_path)
                    _append_failure(
                        manifest,
                        _scene_failure(
                            record, "output_validation_or_write", error,
                            candidates_per_scene,
                        ),
                    )
                    group_failure_count += 1
                    continue

                manifest["completed_scenes"].append(record.to_manifest())
                manifest["completed_candidate_count"] += candidates_per_scene
                clip_delta = np.asarray(raw["bench_joint_limit_clip_delta"])
                manifest["export_statistics"]["joint_limit_clipped_value_count"] += int(
                    np.count_nonzero(clip_delta)
                )
                if clip_delta.size:
                    manifest["export_statistics"]["max_joint_limit_clip_abs_rad"] = max(
                        manifest["export_statistics"]["max_joint_limit_clip_abs_rad"],
                        float(np.max(np.abs(clip_delta))),
                    )
                group_completed_count += 1
        except Exception as error:
            completed_ids = {
                completed["scene_id"] for completed in manifest["completed_scenes"]
            }
            failed_ids = {failure["scene_id"] for failure in manifest["failures"]}
            for record in records:
                if record.scene_id in completed_ids or record.scene_id in failed_ids:
                    continue
                _append_failure(
                    manifest,
                    _scene_failure(record, "synthesis", error, candidates_per_scene),
                )
                group_failure_count += 1
        if group_failure_count == 0:
            group_entry["status"] = "completed"
        elif group_completed_count == 0:
            group_entry["status"] = "failed"
        else:
            group_entry["status"] = "completed_with_failures"
        group_entry["duration_seconds"] = time.monotonic() - group_started
        _atomic_json(output_root / "failure_manifest.json", _failure_manifest(manifest["failures"]))
        _atomic_json(output_root / "run_manifest.json", manifest)

    manifest["finished_at"] = utc_now()
    if not manifest["failures"]:
        manifest["status"] = "completed"
    elif manifest["completed_candidate_count"] == 0:
        manifest["status"] = "failed"
    else:
        manifest["status"] = "completed_with_failures"
    accounted_candidates = (
        manifest["completed_candidate_count"] + manifest["failed_candidate_count"]
    )
    if accounted_candidates != manifest["candidate_count"]:
        raise RuntimeError(
            "candidate accounting mismatch: expected {}, accounted {}".format(
                manifest["candidate_count"], accounted_candidates
            )
        )
    manifest["output_bytes"] = _output_size(output_root)
    _atomic_json(output_root / "failure_manifest.json", _failure_manifest(manifest["failures"]))
    _atomic_json(output_root / "run_manifest.json", manifest)
    return manifest


def _failure_manifest(failures):
    return {
        "schema_version": "dexgraspnet.dgn2k.failures.v1",
        "updated_at": utc_now(),
        "failure_count": len(failures),
        "failed_candidate_count": sum(
            failure.get("candidate_count", 0) for failure in failures
        ),
        "failures": failures,
    }
