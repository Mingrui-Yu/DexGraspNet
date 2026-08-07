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
    bench_to_dex_joints,
    compose_world_hand_pose,
    dex_to_bench_joints,
    interpolate_bench_stages,
    make_bench_candidate,
    make_bimanbodex_artifact,
    quaternion_wxyz_to_matrix,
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

    def __init__(self, message, invalid_candidate_indices=(), diagnostics=None):
        super().__init__(message)
        self.invalid_candidate_indices = tuple(
            int(index) for index in invalid_candidate_indices
        )
        self.diagnostics = diagnostics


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
    stage_wrist_poses = robot_pose[0, :, :, :7]
    if not np.array_equal(stage_wrist_poses[:, 0], stage_wrist_poses[:, 1]):
        raise SceneOutputValidationError(
            "artifact pregrasp and grasp wrist poses must be exactly identical"
        )
    if not np.array_equal(stage_wrist_poses[:, 1], stage_wrist_poses[:, 2]):
        raise SceneOutputValidationError(
            "artifact grasp and squeeze wrist poses must be exactly identical"
        )

    if not isinstance(raw, dict):
        raise SceneOutputValidationError("raw output must be a dictionary")
    if raw.get("schema_version") != "dexgraspnet.dgn2k.raw.v4":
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

    table_contract = raw.get("table_contract")
    if not isinstance(table_contract, dict) or not isinstance(
        table_contract.get("enabled"), bool
    ):
        raise SceneOutputValidationError("raw table_contract is invalid")
    deprecated_raw_fields = {
        "optimizer_min_table_clearance",
        "optimizer_exact_min_table_clearance",
        "trajectory_min_table_clearance",
        "stage_min_table_clearance",
        "trajectory_table_clearance",
        "trajectory_has_table_penetration",
        "trajectory_frame_has_table_penetration",
    }
    if deprecated_raw_fields.intersection(raw):
        raise SceneOutputValidationError(
            "raw v4 cannot contain deprecated table clearance fields"
        )
    if {
        "clearance_margin",
        "optimization_hard_clearance",
    }.intersection(table_contract):
        raise SceneOutputValidationError(
            "raw v4 table_contract cannot contain deprecated synthesis constraints"
        )
    export_contract = raw.get("export_contract")
    if not isinstance(export_contract, dict):
        raise SceneOutputValidationError("raw export_contract must be a dictionary")
    expected_export_fields = {
        "policy",
        "fixed_joint_delta",
        "trajectory_frames_per_segment",
    }
    if set(export_contract) != expected_export_fields:
        raise SceneOutputValidationError(
            "raw export_contract must contain exactly {}".format(
                sorted(expected_export_fields)
            )
        )
    if export_contract.get("policy") != "fixed_joint_delta_v1":
        raise SceneOutputValidationError(
            "raw export policy must be fixed_joint_delta_v1"
        )
    fixed_joint_delta = export_contract.get("fixed_joint_delta")
    if (
        not isinstance(fixed_joint_delta, (int, float))
        or isinstance(fixed_joint_delta, bool)
        or not np.isfinite(fixed_joint_delta)
        or fixed_joint_delta < 0.0
    ):
        raise SceneOutputValidationError(
            "raw export fixed_joint_delta must be finite and non-negative"
        )
    frames_per_segment = export_contract.get("trajectory_frames_per_segment")
    if (
        not isinstance(frames_per_segment, int)
        or isinstance(frames_per_segment, bool)
        or frames_per_segment < 2
    ):
        raise SceneOutputValidationError(
            "raw export trajectory_frames_per_segment is invalid"
        )
    trajectory_frame_count = 2 * frames_per_segment - 1

    array_contracts = {
        "hand_pose_object_wxyz": (candidate_count, 7),
        "initial_hand_pose_object_wxyz": (candidate_count, 7),
        "dex_joint_values": (candidate_count, len(DEX_SHADOW_JOINT_NAMES)),
        "initial_dex_joint_values": (candidate_count, len(DEX_SHADOW_JOINT_NAMES)),
        "bench_grasp_joint_values": (candidate_count, len(BENCH_SHADOW_JOINT_NAMES)),
        "bench_joint_limit_clip_delta": (candidate_count, len(BENCH_SHADOW_JOINT_NAMES)),
        "table_plane_world": (4,),
        "table_plane_object": (4,),
        "optimizer_synthesis_min_table_clearance": (candidate_count,),
        "optimizer_diagnostic_min_table_clearance": (candidate_count,),
        "trajectory_diagnostic_min_table_clearance": (candidate_count,),
        "stage_diagnostic_min_table_clearance": (candidate_count, 3),
        "trajectory_diagnostic_table_clearance": (
            candidate_count, trajectory_frame_count
        ),
    }
    validated_arrays = {}
    for name, shape in array_contracts.items():
        array = _require_numeric_array("raw.{}".format(name), raw.get(name), shape)
        if array.dtype != np.float32:
            raise SceneOutputValidationError("raw.{} must use float32".format(name))
        validated_arrays[name] = array

    boolean_contracts = {
        "trajectory_diagnostic_has_table_penetration": (candidate_count,),
        "trajectory_diagnostic_frame_has_table_penetration": (
            candidate_count, trajectory_frame_count
        ),
    }
    validated_booleans = {}
    for name, shape in boolean_contracts.items():
        array = np.asarray(raw.get(name))
        if array.shape != shape or array.dtype != np.bool_:
            raise SceneOutputValidationError(
                "raw.{} must use bool with shape {}".format(name, shape)
            )
        validated_booleans[name] = array

    initializer = raw.get("initializer")
    if not isinstance(initializer, dict):
        raise SceneOutputValidationError("raw initializer must be a dictionary")
    attempts = np.asarray(initializer.get("attempts"))
    if (
        attempts.shape != (candidate_count,)
        or attempts.dtype != np.int32
        or np.any(attempts < 1)
    ):
        raise SceneOutputValidationError(
            "raw initializer attempts must be positive int32"
        )
    lift_distance = _require_numeric_array(
        "raw.initializer.lift_distance",
        initializer.get("lift_distance"),
        (candidate_count,),
    )
    if lift_distance.dtype != np.float32 or np.any(lift_distance < 0.0):
        raise SceneOutputValidationError(
            "raw initializer lift_distance must be non-negative float32"
        )
    rejection_counts = initializer.get("rejection_counts")
    if not isinstance(rejection_counts, dict):
        raise SceneOutputValidationError(
            "raw initializer rejection_counts must be a dictionary"
        )
    for name, values in rejection_counts.items():
        values = np.asarray(values)
        if (
            not isinstance(name, str)
            or values.shape != (candidate_count,)
            or values.dtype != np.int32
            or np.any(values < 0)
        ):
            raise SceneOutputValidationError(
                "raw initializer rejection count arrays must be non-negative int32"
            )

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
        "artifact grasp joints versus raw Bench joints",
        robot_pose[0, :, 1, 7:],
        validated_arrays["bench_grasp_joint_values"],
    )
    expected_world_poses = []
    expected_bench_joints = []
    expected_clip_deltas = []
    expected_candidates = []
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
        expected_candidates.append(
            make_bench_candidate(
                record.object_pose_wxyz,
                validated_arrays["hand_pose_object_wxyz"][candidate_index],
                validated_arrays["dex_joint_values"][candidate_index],
                delta=float(fixed_joint_delta),
            )
        )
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
    _require_allclose(
        "artifact stages versus declared export policy",
        robot_pose[0],
        np.asarray(expected_candidates),
    )
    if table_contract["enabled"]:
        if record.table_plane_world is None or record.table_plane_object is None:
            raise SceneOutputValidationError(
                "table-enabled raw output has no scene table plane"
            )
        _require_allclose(
            "raw world table plane versus scene",
            validated_arrays["table_plane_world"],
            np.asarray(record.table_plane_world, dtype=np.float32),
            candidate_axis=0,
        )
        _require_allclose(
            "raw object table plane versus scene",
            validated_arrays["table_plane_object"],
            np.asarray(record.table_plane_object, dtype=np.float32),
            candidate_axis=0,
        )
        if table_contract.get("export_penetration_policy") != "record_only":
            raise SceneOutputValidationError(
                "raw table export penetration policy must be record_only"
            )
        if table_contract.get("synthesis_policy") != "upstream_table_v1":
            raise SceneOutputValidationError(
                "raw table synthesis policy must be upstream_table_v1"
            )
        if (
            table_contract.get("diagnostics_policy")
            != "full_hand_proxy_record_only"
        ):
            raise SceneOutputValidationError(
                "raw table diagnostics policy must be full_hand_proxy_record_only"
            )
        if np.any(lift_distance != 0.0):
            raise SceneOutputValidationError(
                "upstream_table_v1 initializer lift_distance must be zero"
            )
        if set(rejection_counts) != {"angle_above_limit"}:
            raise SceneOutputValidationError(
                "upstream_table_v1 initializer must only record angle rejections"
            )
        penetration_threshold = float(table_contract["hard_clearance"])
        _require_allclose(
            "raw trajectory minima versus per-frame clearance",
            validated_arrays["trajectory_diagnostic_min_table_clearance"],
            validated_arrays["trajectory_diagnostic_table_clearance"].min(axis=1),
        )
        stage_indices = (0, frames_per_segment - 1, trajectory_frame_count - 1)
        _require_allclose(
            "raw stage clearance versus per-frame clearance",
            validated_arrays["stage_diagnostic_min_table_clearance"],
            validated_arrays["trajectory_diagnostic_table_clearance"][:, list(stage_indices)],
        )
        expected_frame_penetration = (
            validated_arrays["trajectory_diagnostic_table_clearance"]
            < penetration_threshold
        )
        if not np.array_equal(
            validated_booleans["trajectory_diagnostic_frame_has_table_penetration"],
            expected_frame_penetration,
        ):
            raise SceneOutputValidationError(
                "raw per-frame table penetration flags do not match clearances"
            )
        if not np.array_equal(
            validated_booleans["trajectory_diagnostic_has_table_penetration"],
            expected_frame_penetration.any(axis=1),
        ):
            raise SceneOutputValidationError(
                "raw trajectory table penetration flags do not match per-frame flags"
            )
    elif (
        np.any(validated_booleans["trajectory_diagnostic_has_table_penetration"])
        or np.any(
            validated_booleans["trajectory_diagnostic_frame_has_table_penetration"]
        )
    ):
        raise SceneOutputValidationError(
            "table-disabled raw output cannot report table penetration"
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
    diagnostics = getattr(error, "diagnostics", None)
    if diagnostics is not None:
        failure["diagnostics"] = diagnostics
    unresolved_indices = getattr(error, "unresolved_indices", ())
    if unresolved_indices:
        failure["unresolved_candidate_indices"] = list(unresolved_indices)
    rejection_counts = getattr(error, "rejection_counts", None)
    if rejection_counts:
        failure["initializer_rejection_counts"] = rejection_counts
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
    if config.get("schema_version") != "dexgraspnet.dgn2k.config.v4":
        raise ValueError("config must use dexgraspnet.dgn2k.config.v4")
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
    table_config = _table_config(config)
    _export_config(config)
    if table_config["enabled"]:
        initialization = config.get("initialization")
        optimizer = config.get("optimizer")
        if not isinstance(initialization, dict) or not isinstance(optimizer, dict):
            raise ValueError(
                "table-aware config requires initialization and optimizer dictionaries"
            )
        deprecated_initialization = {
            "anchor_min_clearance",
            "max_approach_upward_cos",
            "max_lift",
            "max_translation_shift",
            "minimum_clearance",
        }.intersection(initialization)
        if deprecated_initialization:
            raise ValueError(
                "config v4 cannot contain legacy tabletop initializer fields: {}".format(
                    sorted(deprecated_initialization)
                )
            )
        max_retries = initialization.get("max_retries")
        if (
            not isinstance(max_retries, int)
            or isinstance(max_retries, bool)
            or max_retries < 1
        ):
            raise ValueError("initialization.max_retries must be a positive integer")
        angle_upper = _finite_number(
            initialization.get("angle_upper"), "initialization.angle_upper", 0.0,
            strictly=True,
        )
        if angle_upper > np.pi:
            raise ValueError("initialization.angle_upper must be at most pi")
        w_tpen = _finite_number(
            optimizer.get("w_tpen"), "optimizer.w_tpen", 0.0
        )
        if w_tpen <= 0.0:
            raise ValueError("optimizer.w_tpen must be positive in table mode")
    _trace_config(config)
    return candidates_per_scene, max_total_batch_size, float(max_output_gib)


def _finite_number(value, label, lower=None, strictly=False):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("{} must be a finite number".format(label))
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("{} must be a finite number".format(label))
    if lower is not None:
        invalid = value <= lower if strictly else value < lower
        if invalid:
            comparison = "greater than" if strictly else "at least"
            raise ValueError("{} must be {} {}".format(label, comparison, lower))
    return value


def _table_config(config):
    table = config.get("table", {"enabled": False})
    if not isinstance(table, dict):
        raise ValueError("table config must be a dictionary")
    enabled = table.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("table.enabled must be a boolean")
    if not enabled:
        return {"enabled": False}
    deprecated_table = {
        "clearance_margin",
        "energy_smoothing",
        "optimization_hard_clearance",
        "surface_samples",
        "min_surface_points_per_link",
    }.intersection(table)
    if deprecated_table:
        raise ValueError(
            "config v4 cannot contain legacy tabletop synthesis fields: {}".format(
                sorted(deprecated_table)
            )
        )
    if table.get("geometry") != "infinite_plane":
        raise ValueError("table.geometry must be infinite_plane")
    if table.get("synthesis_policy") != "upstream_table_v1":
        raise ValueError("table.synthesis_policy must be upstream_table_v1")
    if table.get("diagnostics_policy") != "full_hand_proxy_record_only":
        raise ValueError(
            "table.diagnostics_policy must be full_hand_proxy_record_only"
        )
    if table.get("export_penetration_policy") != "record_only":
        raise ValueError("table.export_penetration_policy must be record_only")
    proxy = table.get("palm_proxy")
    if not isinstance(proxy, dict) or proxy.get("type") != "box":
        raise ValueError("table.palm_proxy must be a box dictionary")
    center = np.asarray(proxy.get("center"), dtype=np.float64).reshape(-1)
    half_extents = np.asarray(proxy.get("half_extents"), dtype=np.float64).reshape(-1)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("table.palm_proxy.center must be a finite 3-vector")
    if half_extents.shape != (3,) or not np.all(np.isfinite(half_extents)) or np.any(half_extents <= 0.0):
        raise ValueError("table.palm_proxy.half_extents must be a positive finite 3-vector")
    return {
        "enabled": True,
        "geometry": "infinite_plane",
        "synthesis_policy": "upstream_table_v1",
        "diagnostics_policy": "full_hand_proxy_record_only",
        "hard_clearance": _finite_number(
            table.get("hard_clearance"), "table.hard_clearance"
        ),
        "export_penetration_policy": "record_only",
        "palm_proxy": {
            "type": "box",
            "center": center.tolist(),
            "half_extents": half_extents.tolist(),
        },
    }


def _export_config(config):
    export = config.get("export")
    if not isinstance(export, dict):
        raise ValueError("export config must be a dictionary")
    if "pregrasp_distance" in export:
        raise ValueError(
            "export.pregrasp_distance is incompatible with the fixed-wrist contract"
        )
    if export.get("policy") != "fixed_joint_delta_v1":
        raise ValueError("export.policy must be fixed_joint_delta_v1")
    fixed_joint_delta = _finite_number(
        export.get("fixed_joint_delta"), "export.fixed_joint_delta", 0.0
    )
    frames = export.get("trajectory_frames_per_segment", 11)
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 2:
        raise ValueError("export.trajectory_frames_per_segment must be at least two")
    return {
        "policy": "fixed_joint_delta_v1",
        "fixed_joint_delta": fixed_joint_delta,
        "trajectory_frames_per_segment": frames,
    }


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
    from utils.initializations import initialize_convex_hull, initialize_table_top
    from utils.optimizer import Annealing
    from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d

    return (
        torch,
        HandModel,
        initialize_convex_hull,
        initialize_table_top,
        cal_energy,
        Annealing,
        robust_compute_rotation_matrix_from_ortho6d,
    )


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
    synthesis_min_clearance = (
        hand_model.last_table_synthesis_min_clearance.detach().clone()
    )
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
            synthesis_min_clearance,
        )

    for step in range(1, n_iter + 1):
        current_step_size = optimizer.try_step()
        optimizer.zero_grad()
        new_values = list(cal_energy(hand_model, object_model, verbose=True, **weights))
        new_values[0].sum().backward(retain_graph=True)
        new_synthesis_min_clearance = (
            hand_model.last_table_synthesis_min_clearance.detach().clone()
        )
        with torch.no_grad():
            accept, temperature = optimizer.accept_step(energy_values[0], new_values[0])
            for current, new in zip(energy_values, new_values):
                current[accept] = new[accept]
            synthesis_min_clearance[accept] = new_synthesis_min_clearance[accept]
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
                    synthesis_min_clearance,
                )
    return (
        energy_values,
        synthesis_min_clearance,
        recorder.finalize() if recorder is not None else None,
    )


def _trajectory_table_clearance(
    hand_model,
    candidates,
    table_plane_world,
    frames_per_segment,
    penetration_threshold,
    torch,
):
    """Evaluate and record table penetration for every exported frame."""
    trajectories = []
    stage_indices = None
    for candidate in candidates:
        frames, current_stage_indices = interpolate_bench_stages(
            candidate, frames_per_segment=frames_per_segment
        )
        if stage_indices is None:
            stage_indices = current_stage_indices
        trajectories.append(frames)
    trajectories = np.asarray(trajectories, dtype=np.float64)
    candidate_count, frame_count, _ = trajectories.shape
    hand_poses = []
    for frame in trajectories.reshape(-1, trajectories.shape[-1]):
        rotation = quaternion_wxyz_to_matrix(frame[3:7])
        rot6d = np.concatenate((rotation[:, 0], rotation[:, 1]))
        hand_poses.append(
            np.concatenate((frame[:3], rot6d, bench_to_dex_joints(frame[7:])))
        )
    hand_pose_tensor = torch.tensor(
        np.asarray(hand_poses), dtype=torch.float, device=hand_model.device
    )
    plane_tensor = torch.tensor(
        np.repeat(
            np.asarray(table_plane_world, dtype=np.float64)[None],
            candidate_count * frame_count,
            axis=0,
        ),
        dtype=torch.float,
        device=hand_model.device,
    )
    with torch.no_grad():
        hand_model.set_parameters(hand_pose_tensor)
        clearances = hand_model.table_min_clearance(plane_tensor)
    clearances = clearances.detach().cpu().numpy().reshape(candidate_count, frame_count)
    trajectory_min = clearances.min(axis=1)
    stage_min = clearances[:, list(stage_indices)]
    frame_has_penetration = clearances < float(penetration_threshold)
    trajectory_has_penetration = frame_has_penetration.any(axis=1)
    return (
        trajectory_min,
        stage_min,
        clearances,
        trajectory_has_penetration,
        frame_has_penetration,
    )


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
    (
        torch,
        HandModel,
        initialize_convex_hull,
        initialize_table_top,
        cal_energy,
        Annealing,
        rotation_from_6d,
    ) = dependencies

    np.random.seed(group_seed)
    random.seed(group_seed)
    torch.manual_seed(group_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(group_seed)

    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    table_config = _table_config(config)
    export_config = _export_config(config)
    palm_proxy = table_config.get("palm_proxy") if table_config["enabled"] else None
    if palm_proxy is not None:
        palm_proxy = {
            "center": palm_proxy["center"],
            "half_extents": palm_proxy["half_extents"],
        }
    previous_directory = Path.cwd()
    try:
        os.chdir(str(generation_root))
        hand_model = HandModel(
            mjcf_path="mjcf/shadow_hand_wrist_free.xml",
            mesh_path="mjcf/meshes",
            contact_points_path="mjcf/contact_points.json",
            penetration_points_path="mjcf/penetration_points.json",
            n_surface_points=0,
            min_surface_points_per_link=0,
            palm_proxy=palm_proxy,
            device=torch_device,
        )
    finally:
        os.chdir(str(previous_directory))
    generation = config["generation"]
    object_model = DGN2kSceneObjectModel(
        scene_records=scene_records,
        batch_size_each=generation["candidates_per_scene"],
        num_samples=generation["surface_samples"],
        device=torch_device,
    )
    object_model.initialize()
    arguments = _config_namespace(config)
    if table_config["enabled"]:
        missing_table = [
            record.scene_id
            for record in scene_records
            if record.table_plane_object is None or record.table_plane_world is None
        ]
        if missing_table:
            raise ValueError(
                "table-aware synthesis requires a validated plane for every scene: {}".format(
                    missing_table[:5]
                )
            )
        initialization_diagnostics = initialize_table_top(
            hand_model, object_model, arguments
        )
    else:
        initialize_convex_hull(hand_model, object_model, arguments)
        total_batch_size = len(scene_records) * generation["candidates_per_scene"]
        initialization_diagnostics = {
            "attempts": torch.ones(
                total_batch_size, dtype=torch.long, device=torch_device
            ),
            "lift_distance": torch.zeros(
                total_batch_size, dtype=torch.float, device=torch_device
            ),
            "rejection_counts": {},
        }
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
        "w_tpen": optimizer_config.get("w_tpen", 0.0),
        "table_plane_parameters": (
            object_model.table_plane_object_tensor if table_config["enabled"] else None
        ),
        "include_table_term": True,
    }
    trace_config = _trace_config(config)
    energy_values, optimizer_synthesis_clearance, group_trace = _optimize_hand_model(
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
    optimizer_synthesis_clearance_numpy = (
        optimizer_synthesis_clearance.detach().cpu().numpy()
    )
    if table_config["enabled"]:
        with torch.no_grad():
            hand_model.set_parameters(final_pose)
            optimizer_diagnostic_clearance_numpy = (
                hand_model.table_min_clearance(
                    object_model.table_plane_object_tensor
                )
                .detach()
                .cpu()
                .numpy()
            )
    else:
        optimizer_diagnostic_clearance_numpy = np.zeros_like(
            optimizer_synthesis_clearance_numpy
        )
    initialization_attempts = (
        initialization_diagnostics["attempts"].detach().cpu().numpy()
    )
    initialization_lift = (
        initialization_diagnostics["lift_distance"].detach().cpu().numpy()
    )
    initialization_rejections = {
        name: values.detach().cpu().numpy()
        for name, values in initialization_diagnostics["rejection_counts"].items()
    }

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
                    delta=export_config["fixed_joint_delta"],
                    return_metadata=True,
                )
                candidates.append(candidate)
                bench_grasp_joint_values.append(
                    export_metadata["bench_grasp_joint_values"]
                )
                bench_joint_limit_clip_delta.append(
                    export_metadata["bench_joint_limit_clip_delta"]
                )
            if table_config["enabled"]:
                (
                    trajectory_min_clearance,
                    stage_min_clearance,
                    trajectory_clearance,
                    trajectory_diagnostic_has_penetration,
                    trajectory_diagnostic_frame_has_penetration,
                ) = _trajectory_table_clearance(
                    hand_model,
                    candidates,
                    record.table_plane_world,
                    export_config["trajectory_frames_per_segment"],
                    table_config["hard_clearance"],
                    torch,
                )
            else:
                frame_count = 2 * export_config["trajectory_frames_per_segment"] - 1
                trajectory_min_clearance = np.zeros(batch_size, dtype=np.float32)
                stage_min_clearance = np.zeros((batch_size, 3), dtype=np.float32)
                trajectory_clearance = np.zeros(
                    (batch_size, frame_count), dtype=np.float32
                )
                trajectory_diagnostic_has_penetration = np.zeros(
                    batch_size, dtype=np.bool_
                )
                trajectory_diagnostic_frame_has_penetration = np.zeros(
                    (batch_size, frame_count), dtype=np.bool_
                )
            raw = {
                "schema_version": "dexgraspnet.dgn2k.raw.v4",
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
                "table_contract": {
                    "enabled": table_config["enabled"],
                    "geometry": table_config.get("geometry", "disabled"),
                    "synthesis_policy": table_config.get(
                        "synthesis_policy", "disabled"
                    ),
                    "diagnostics_policy": table_config.get(
                        "diagnostics_policy", "disabled"
                    ),
                    "hard_clearance": table_config.get("hard_clearance", -1.0),
                    "export_penetration_policy": table_config.get(
                        "export_penetration_policy", "disabled"
                    ),
                    "palm_proxy": table_config.get("palm_proxy"),
                },
                "table_plane_world": np.asarray(
                    record.table_plane_world
                    if record.table_plane_world is not None
                    else np.zeros(4),
                    dtype=np.float32,
                ),
                "table_plane_object": np.asarray(
                    record.table_plane_object
                    if record.table_plane_object is not None
                    else np.zeros(4),
                    dtype=np.float32,
                ),
                "optimizer_synthesis_min_table_clearance": optimizer_synthesis_clearance_numpy[
                    start:end
                ].astype(np.float32),
                "optimizer_diagnostic_min_table_clearance": optimizer_diagnostic_clearance_numpy[
                    start:end
                ].astype(np.float32),
                "trajectory_diagnostic_min_table_clearance": np.asarray(
                    trajectory_min_clearance, dtype=np.float32
                ),
                "stage_diagnostic_min_table_clearance": np.asarray(
                    stage_min_clearance, dtype=np.float32
                ),
                "trajectory_diagnostic_table_clearance": np.asarray(
                    trajectory_clearance, dtype=np.float32
                ),
                "trajectory_diagnostic_has_table_penetration": np.asarray(
                    trajectory_diagnostic_has_penetration, dtype=np.bool_
                ),
                "trajectory_diagnostic_frame_has_table_penetration": np.asarray(
                    trajectory_diagnostic_frame_has_penetration, dtype=np.bool_
                ),
                "initializer": {
                    "attempts": initialization_attempts[start:end].astype(np.int32),
                    "lift_distance": initialization_lift[start:end].astype(np.float32),
                    "rejection_counts": {
                        name: values[start:end].astype(np.int32)
                        for name, values in initialization_rejections.items()
                    },
                },
                "export_contract": {
                    "policy": export_config["policy"],
                    "fixed_joint_delta": export_config["fixed_joint_delta"],
                    "trajectory_frames_per_segment": export_config[
                        "trajectory_frames_per_segment"
                    ],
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
        "schema_version": "dexgraspnet.dgn2k.run.v4",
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
        "table_statistics": {
            "min_optimizer_synthesis_clearance_m": None,
            "min_optimizer_diagnostic_clearance_m": None,
            "min_export_trajectory_diagnostic_clearance_m": None,
            "export_diagnostic_penetrating_scene_count": 0,
            "export_diagnostic_penetrating_candidate_count": 0,
            "export_diagnostic_penetrating_frame_count": 0,
            "export_diagnostic_checked_frame_count": 0,
            "initializer_retry_count": 0,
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
        "table": _table_config(config),
        "bench_validation": {
            "status": "deferred",
            "reason": "Producer export validation is complete; Bench simulation is a separate integration gate",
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
                table_statistics = manifest["table_statistics"]
                for field, raw_name in (
                    (
                        "min_optimizer_synthesis_clearance_m",
                        "optimizer_synthesis_min_table_clearance",
                    ),
                    (
                        "min_optimizer_diagnostic_clearance_m",
                        "optimizer_diagnostic_min_table_clearance",
                    ),
                    (
                        "min_export_trajectory_diagnostic_clearance_m",
                        "trajectory_diagnostic_min_table_clearance",
                    ),
                ):
                    values = np.asarray(raw[raw_name])
                    current = float(values.min()) if values.size else None
                    if current is not None:
                        previous = table_statistics[field]
                        table_statistics[field] = (
                            current if previous is None else min(previous, current)
                        )
                if raw["table_contract"]["enabled"]:
                    trajectory_penetration = np.asarray(
                        raw["trajectory_diagnostic_has_table_penetration"]
                    )
                    frame_penetration = np.asarray(
                        raw["trajectory_diagnostic_frame_has_table_penetration"]
                    )
                    table_statistics["export_diagnostic_penetrating_candidate_count"] += int(
                        np.count_nonzero(trajectory_penetration)
                    )
                    table_statistics["export_diagnostic_penetrating_frame_count"] += int(
                        np.count_nonzero(frame_penetration)
                    )
                    table_statistics["export_diagnostic_checked_frame_count"] += int(
                        frame_penetration.size
                    )
                    if np.any(trajectory_penetration):
                        table_statistics["export_diagnostic_penetrating_scene_count"] += 1
                initializer = raw["initializer"]
                attempts = np.asarray(initializer["attempts"])
                table_statistics["initializer_retry_count"] += int(
                    np.maximum(attempts - 1, 0).sum()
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
        "schema_version": "dexgraspnet.dgn2k.failures.v2",
        "updated_at": utc_now(),
        "failure_count": len(failures),
        "failed_candidate_count": sum(
            failure.get("candidate_count", 0) for failure in failures
        ),
        "failures": failures,
    }
