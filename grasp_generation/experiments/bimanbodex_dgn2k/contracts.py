"""Pure NumPy contracts for the BimanBODex DGN2k adapter."""

from __future__ import absolute_import

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEX_SHADOW_JOINT_NAMES = (
    "robot0:FFJ3", "robot0:FFJ2", "robot0:FFJ1", "robot0:FFJ0",
    "robot0:MFJ3", "robot0:MFJ2", "robot0:MFJ1", "robot0:MFJ0",
    "robot0:RFJ3", "robot0:RFJ2", "robot0:RFJ1", "robot0:RFJ0",
    "robot0:LFJ4", "robot0:LFJ3", "robot0:LFJ2", "robot0:LFJ1", "robot0:LFJ0",
    "robot0:THJ4", "robot0:THJ3", "robot0:THJ2", "robot0:THJ1", "robot0:THJ0",
)

BENCH_SHADOW_JOINT_NAMES = (
    "rh_THJ5", "rh_THJ4", "rh_THJ3", "rh_THJ2", "rh_THJ1",
    "rh_FFJ4", "rh_FFJ3", "rh_FFJ2", "rh_FFJ1",
    "rh_MFJ4", "rh_MFJ3", "rh_MFJ2", "rh_MFJ1",
    "rh_RFJ4", "rh_RFJ3", "rh_RFJ2", "rh_RFJ1",
    "rh_LFJ5", "rh_LFJ4", "rh_LFJ3", "rh_LFJ2", "rh_LFJ1",
)

# Each tuple is (DexGraspNet joint name, multiplier). The signs reconcile
# the joint axes in the two Shadow Hand MJCF files.
BENCH_FROM_DEX = {
    "rh_THJ5": ("robot0:THJ4", 1.0),
    "rh_THJ4": ("robot0:THJ3", 1.0),
    "rh_THJ3": ("robot0:THJ2", 1.0),
    "rh_THJ2": ("robot0:THJ1", -1.0),
    "rh_THJ1": ("robot0:THJ0", -1.0),
    "rh_FFJ4": ("robot0:FFJ3", -1.0),
    "rh_FFJ3": ("robot0:FFJ2", 1.0),
    "rh_FFJ2": ("robot0:FFJ1", 1.0),
    "rh_FFJ1": ("robot0:FFJ0", 1.0),
    "rh_MFJ4": ("robot0:MFJ3", -1.0),
    "rh_MFJ3": ("robot0:MFJ2", 1.0),
    "rh_MFJ2": ("robot0:MFJ1", 1.0),
    "rh_MFJ1": ("robot0:MFJ0", 1.0),
    "rh_RFJ4": ("robot0:RFJ3", 1.0),
    "rh_RFJ3": ("robot0:RFJ2", 1.0),
    "rh_RFJ2": ("robot0:RFJ1", 1.0),
    "rh_RFJ1": ("robot0:RFJ0", 1.0),
    "rh_LFJ5": ("robot0:LFJ4", 1.0),
    "rh_LFJ4": ("robot0:LFJ3", 1.0),
    "rh_LFJ3": ("robot0:LFJ2", 1.0),
    "rh_LFJ2": ("robot0:LFJ1", 1.0),
    "rh_LFJ1": ("robot0:LFJ0", 1.0),
}

BENCH_SHADOW_JOINT_LIMITS = {
    "rh_THJ5": (-1.0472, 1.0472),
    "rh_THJ4": (0.0, 1.22173),
    "rh_THJ3": (-0.20944, 0.20944),
    "rh_THJ2": (-0.698132, 0.698132),
    "rh_THJ1": (-0.261799, 1.5708),
    "rh_FFJ4": (-0.349066, 0.349066),
    "rh_FFJ3": (-0.261799, 1.5708),
    "rh_FFJ2": (0.0, 1.5708),
    "rh_FFJ1": (0.0, 1.5708),
    "rh_MFJ4": (-0.349066, 0.349066),
    "rh_MFJ3": (-0.261799, 1.5708),
    "rh_MFJ2": (0.0, 1.5708),
    "rh_MFJ1": (0.0, 1.5708),
    "rh_RFJ4": (-0.349066, 0.349066),
    "rh_RFJ3": (-0.261799, 1.5708),
    "rh_RFJ2": (0.0, 1.5708),
    "rh_RFJ1": (0.0, 1.5708),
    "rh_LFJ5": (0.0, 0.785398),
    "rh_LFJ4": (-0.349066, 0.349066),
    "rh_LFJ3": (-0.261799, 1.5708),
    "rh_LFJ2": (0.0, 1.5708),
    "rh_LFJ1": (0.0, 1.5708),
}

FIXED_JOINT_DELTA_V1_NAMES = (
    "rh_FFJ1", "rh_FFJ2", "rh_FFJ3",
    "rh_MFJ1", "rh_MFJ2", "rh_MFJ3",
    "rh_RFJ1", "rh_RFJ2", "rh_RFJ3",
    "rh_LFJ1", "rh_LFJ2", "rh_LFJ3",
    "rh_THJ1", "rh_THJ2", "rh_THJ5",
)


@dataclass(frozen=True)
class SceneRecord:
    """Validated DGN2k scene inputs needed by grasp synthesis."""

    scene_id: str
    scene_path: Path
    stored_scene_path: str
    object_id: str
    mesh_path: Path
    scale: float
    object_pose_wxyz: np.ndarray
    table_plane_world: np.ndarray
    table_plane_object: np.ndarray
    scene_sha256: str
    mesh_sha256: str

    def to_manifest(self):
        """Return JSON-serializable provenance for the scene."""
        return {
            "scene_id": self.scene_id,
            "stored_scene_path": self.stored_scene_path,
            "scene_sha256": self.scene_sha256,
            "object_id": self.object_id,
            "mesh_path_from_scene": os.path.relpath(str(self.mesh_path), str(self.scene_path.parent)),
            "mesh_sha256": self.mesh_sha256,
            "scale": self.scale,
            "object_pose_wxyz": self.object_pose_wxyz.tolist(),
            "table_plane_world": (
                self.table_plane_world.tolist()
                if self.table_plane_world is not None else None
            ),
            "table_plane_object": (
                self.table_plane_object.tolist()
                if self.table_plane_object is not None else None
            ),
        }


def sha256_file(path, chunk_size=1024 * 1024):
    """Calculate the SHA256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _relative_to(path, parent):
    try:
        return path.relative_to(parent)
    except ValueError:
        raise ValueError("{} is outside {}".format(path, parent))


def plane_world_to_object(plane_world, object_pose_wxyz):
    """Transform a normalized world plane into the object frame.

    Planes use ``n.dot(x) + d >= 0`` for the collision-free half-space.
    The offset is a translation contract and must not be multiplied by the
    object mesh scale.
    """
    plane_world = np.asarray(plane_world, dtype=np.float64).reshape(-1)
    if plane_world.shape != (4,) or not np.all(np.isfinite(plane_world)):
        raise ValueError("world plane must contain four finite values")
    normal_world = plane_world[:3]
    normal_norm = np.linalg.norm(normal_world)
    if not np.isclose(normal_norm, 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("world plane normal must be normalized")
    transform = pose_wxyz_to_matrix(object_pose_wxyz)
    normal_object = np.matmul(transform[:3, :3].T, normal_world)
    offset_object = float(np.dot(normal_world, transform[:3, 3]) + plane_world[3])
    return np.concatenate((normal_object, [offset_object]))


def _load_table_plane(scene_config, scene_path):
    """Load the scene table as an infinite collision plane in world space."""
    scene = scene_config.get("scene")
    table = scene.get("table") if isinstance(scene, dict) else None
    if table is None:
        return None
    if not isinstance(table, dict) or table.get("type") != "plane":
        raise ValueError("scene table must use type=plane: {}".format(scene_path))
    pose = np.asarray(table.get("pose"), dtype=np.float64).reshape(-1)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError("table pose must be finite [xyz, qw, qx, qy, qz]: {}".format(scene_path))
    quaternion_norm = np.linalg.norm(pose[3:])
    if not np.isclose(quaternion_norm, 1.0, rtol=0.0, atol=1e-5):
        raise ValueError("table quaternion is not normalized: {}".format(scene_path))
    pose = pose.copy()
    pose[3:] /= quaternion_norm
    normal_local = np.asarray(table.get("size"), dtype=np.float64).reshape(-1)
    if normal_local.shape != (3,) or not np.all(np.isfinite(normal_local)):
        raise ValueError("table plane size must contain a finite normal: {}".format(scene_path))
    normal_norm = np.linalg.norm(normal_local)
    if normal_norm <= 0.0:
        raise ValueError("table plane normal cannot be zero: {}".format(scene_path))
    normal_local = normal_local / normal_norm
    normal_world = np.matmul(quaternion_wxyz_to_matrix(pose[3:]), normal_local)
    offset_world = -float(np.dot(normal_world, pose[:3]))
    return np.concatenate((normal_world, [offset_world]))


def load_scene_record(scene_path, scene_root, stored_scene_prefix):
    """Load and validate one BimanBODex DGN2k scene config.

    Args:
        scene_path: Path to a pickled NumPy scene dictionary.
        scene_root: Authoritative DGN2k scene_cfg directory.
        stored_scene_prefix: Workspace-relative prefix stored in artifacts.

    Returns:
        A validated SceneRecord.
    """
    scene_root = Path(scene_root).resolve(strict=True)
    scene_path = Path(scene_path).resolve(strict=True)
    relative_path = _relative_to(scene_path, scene_root)
    if scene_path.suffix != ".npy" or len(relative_path.parts) < 3:
        raise ValueError("invalid scene config path: {}".format(scene_path))

    loaded = np.load(str(scene_path), allow_pickle=True)
    try:
        scene_config = loaded.item()
    except ValueError:
        raise ValueError("scene config must contain exactly one dictionary: {}".format(scene_path))
    if not isinstance(scene_config, dict):
        raise ValueError("scene config is not a dictionary: {}".format(scene_path))

    scene_id = scene_config.get("scene_id")
    expected_scene_id = relative_path.with_suffix("").as_posix()
    if scene_id != expected_scene_id:
        raise ValueError(
            "scene_id mismatch: expected {!r}, got {!r}".format(expected_scene_id, scene_id)
        )
    task = scene_config.get("task")
    object_id = task.get("obj_name") if isinstance(task, dict) else None
    if not object_id or object_id != relative_path.parts[0]:
        raise ValueError("task.obj_name does not match scene path: {}".format(scene_path))
    objects = scene_config.get("scene")
    object_config = objects.get(object_id) if isinstance(objects, dict) else None
    if not isinstance(object_config, dict) or object_config.get("type") != "rigid_object":
        raise ValueError("target object must be a rigid_object: {}".format(scene_path))

    mesh_value = object_config.get("file_path")
    if not isinstance(mesh_value, str):
        raise ValueError("target object file_path is missing: {}".format(scene_path))
    mesh_path = (scene_path.parent / mesh_value).resolve(strict=True)
    if mesh_path.name != "simplified.obj" or mesh_path.parent.name != "mesh":
        raise ValueError("target object must use exact mesh/simplified.obj: {}".format(mesh_path))

    scale = np.asarray(object_config.get("scale"), dtype=np.float64).reshape(-1)
    if scale.shape != (3,) or not np.all(np.isfinite(scale)):
        raise ValueError("object scale must contain three finite values: {}".format(scene_path))
    if scale[0] <= 0.0 or not np.allclose(scale, scale[0], rtol=0.0, atol=1e-8):
        raise ValueError("object scale must be positive and isotropic: {}".format(scene_path))

    pose = np.asarray(object_config.get("pose"), dtype=np.float64).reshape(-1)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError("object pose must be finite [xyz, qw, qx, qy, qz]: {}".format(scene_path))
    quaternion_norm = np.linalg.norm(pose[3:])
    if not np.isclose(quaternion_norm, 1.0, rtol=0.0, atol=1e-5):
        raise ValueError("object quaternion is not normalized: {}".format(scene_path))
    pose = pose.copy()
    pose[3:] /= quaternion_norm

    table_plane_world = _load_table_plane(scene_config, scene_path)
    table_plane_object = None
    if table_plane_world is not None:
        table_plane_object = plane_world_to_object(table_plane_world, pose)

    stored_scene_path = stored_scene_prefix.rstrip("/") + "/" + relative_path.as_posix()
    return SceneRecord(
        scene_id=scene_id,
        scene_path=scene_path,
        stored_scene_path=stored_scene_path,
        object_id=object_id,
        mesh_path=mesh_path,
        scale=float(scale[0]),
        object_pose_wxyz=pose,
        table_plane_world=table_plane_world,
        table_plane_object=table_plane_object,
        scene_sha256=sha256_file(scene_path),
        mesh_sha256=sha256_file(mesh_path),
    )


def discover_scene_paths(scene_root, reference_grasp_roots=(), scene_list=None):
    """Resolve the scene union from reference outputs and/or a scene list."""
    scene_root = Path(scene_root).resolve(strict=True)
    resolved = {}
    for root_value in reference_grasp_roots:
        root = Path(root_value).resolve(strict=True)
        for grasp_path in sorted(root.rglob("*_grasp.npy")):
            relative = grasp_path.relative_to(root)
            scene_name = relative.name[:-len("_grasp.npy")] + ".npy"
            scene_path = (scene_root / relative.with_name(scene_name)).resolve()
            if not scene_path.is_file():
                raise ValueError("reference output has no matching scene: {}".format(grasp_path))
            resolved[str(scene_path)] = scene_path

    if scene_list is not None:
        list_path = Path(scene_list).resolve(strict=True)
        with list_path.open("r", encoding="utf-8") as stream:
            for line_number, raw_line in enumerate(stream, 1):
                value = raw_line.split("#", 1)[0].strip()
                if not value:
                    continue
                candidate = Path(value)
                if not candidate.is_absolute():
                    candidate = scene_root / candidate
                if candidate.suffix != ".npy":
                    candidate = candidate.with_suffix(".npy")
                candidate = candidate.resolve()
                if not candidate.is_file():
                    raise ValueError(
                        "scene list line {} does not exist: {}".format(line_number, candidate)
                    )
                _relative_to(candidate, scene_root)
                resolved[str(candidate)] = candidate

    if not resolved:
        raise ValueError("no scenes found; pass --reference-grasp-root and/or --scene-list")
    return [resolved[key] for key in sorted(resolved)]


def quaternion_wxyz_to_matrix(quaternion):
    """Convert a normalized wxyz quaternion to a rotation matrix."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError("quaternion must have shape (4,)")
    if not np.all(np.isfinite(quaternion)):
        raise ValueError("quaternion must contain only finite values")
    norm = np.linalg.norm(quaternion)
    if norm == 0.0:
        raise ValueError("quaternion cannot be zero")
    w, x, y, z = quaternion / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quaternion_wxyz(matrix):
    """Convert a rotation matrix to a canonicalized wxyz quaternion."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("rotation matrix must have shape (3, 3)")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("rotation matrix must contain only finite values")
    trace = np.trace(matrix)
    if trace > 0.0:
        root = np.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [0.25 * root, (matrix[2, 1] - matrix[1, 2]) / root,
             (matrix[0, 2] - matrix[2, 0]) / root, (matrix[1, 0] - matrix[0, 1]) / root]
        )
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            root = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quaternion = np.array(
                [(matrix[2, 1] - matrix[1, 2]) / root, 0.25 * root,
                 (matrix[0, 1] + matrix[1, 0]) / root, (matrix[0, 2] + matrix[2, 0]) / root]
            )
        elif index == 1:
            root = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quaternion = np.array(
                [(matrix[0, 2] - matrix[2, 0]) / root, (matrix[0, 1] + matrix[1, 0]) / root,
                 0.25 * root, (matrix[1, 2] + matrix[2, 1]) / root]
            )
        else:
            root = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quaternion = np.array(
                [(matrix[1, 0] - matrix[0, 1]) / root, (matrix[0, 2] + matrix[2, 0]) / root,
                 (matrix[1, 2] + matrix[2, 1]) / root, 0.25 * root]
            )
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion *= -1.0
    return quaternion


def pose_wxyz_to_matrix(pose):
    """Convert [xyz, wxyz] to a homogeneous transform."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,):
        raise ValueError("pose must have shape (7,)")
    if not np.all(np.isfinite(pose)):
        raise ValueError("pose must contain only finite values")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_wxyz_to_matrix(pose[3:])
    transform[:3, 3] = pose[:3]
    return transform


def matrix_to_pose_wxyz(transform):
    """Convert a homogeneous transform to [xyz, wxyz]."""
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("transform must have shape (4, 4)")
    if not np.all(np.isfinite(transform)):
        raise ValueError("transform must contain only finite values")
    return np.concatenate((transform[:3, 3], matrix_to_quaternion_wxyz(transform[:3, :3])))


def compose_world_hand_pose(object_pose_wxyz, hand_pose_object_wxyz):
    """Apply the contract T_WH = T_WO @ T_OH."""
    world_from_object = pose_wxyz_to_matrix(object_pose_wxyz)
    object_from_hand = pose_wxyz_to_matrix(hand_pose_object_wxyz)
    return matrix_to_pose_wxyz(np.matmul(world_from_object, object_from_hand))


def dex_to_bench_joints(dex_joint_values, return_clip_delta=False):
    """Map a 22-D DexGraspNet Shadow vector to valid Bench joint limits."""
    dex_joint_values = np.asarray(dex_joint_values, dtype=np.float64)
    if dex_joint_values.shape != (len(DEX_SHADOW_JOINT_NAMES),):
        raise ValueError("Dex joint vector must have shape (22,)")
    if not np.all(np.isfinite(dex_joint_values)):
        raise ValueError("Dex joint vector must contain only finite values")
    dex_by_name = dict(zip(DEX_SHADOW_JOINT_NAMES, dex_joint_values))
    result = []
    clip_delta = []
    for bench_name in BENCH_SHADOW_JOINT_NAMES:
        dex_name, multiplier = BENCH_FROM_DEX[bench_name]
        value = multiplier * dex_by_name[dex_name]
        lower, upper = BENCH_SHADOW_JOINT_LIMITS[bench_name]
        clipped = np.clip(value, lower, upper)
        result.append(clipped)
        clip_delta.append(clipped - value)
    result = np.asarray(result, dtype=np.float64)
    if return_clip_delta:
        return result, np.asarray(clip_delta, dtype=np.float64)
    return result


def bench_to_dex_joints(bench_joint_values):
    """Map exported Bench Shadow values back to DexGraspNet joint order.

    Export clipping is intentionally not inverted. The returned values reproduce
    the exact joint configuration stored in the Bench-compatible artifact.
    """
    bench_joint_values = np.asarray(bench_joint_values, dtype=np.float64)
    if bench_joint_values.shape != (len(BENCH_SHADOW_JOINT_NAMES),):
        raise ValueError("Bench joint vector must have shape (22,)")
    if not np.all(np.isfinite(bench_joint_values)):
        raise ValueError("Bench joint vector must contain only finite values")
    bench_by_name = dict(zip(BENCH_SHADOW_JOINT_NAMES, bench_joint_values))
    dex_by_name = {}
    for bench_name, (dex_name, multiplier) in BENCH_FROM_DEX.items():
        dex_by_name[dex_name] = multiplier * bench_by_name[bench_name]
    return np.asarray(
        [dex_by_name[name] for name in DEX_SHADOW_JOINT_NAMES], dtype=np.float64
    )


def fixed_joint_delta_v1(grasp_qpos, delta=0.1):
    """Create pregrasp/grasp/squeeze poses using the fixed joint delta policy."""
    grasp_qpos = np.asarray(grasp_qpos, dtype=np.float64)
    expected = 7 + len(BENCH_SHADOW_JOINT_NAMES)
    if grasp_qpos.shape != (expected,):
        raise ValueError("grasp qpos must have shape ({},)".format(expected))
    if not np.all(np.isfinite(grasp_qpos)):
        raise ValueError("grasp qpos must contain only finite values")
    if not np.isfinite(delta) or delta < 0.0:
        raise ValueError("fixed joint delta must be finite and non-negative")
    pregrasp = grasp_qpos.copy()
    squeeze = grasp_qpos.copy()
    index_by_name = {name: 7 + index for index, name in enumerate(BENCH_SHADOW_JOINT_NAMES)}
    for name in FIXED_JOINT_DELTA_V1_NAMES:
        index = index_by_name[name]
        lower, upper = BENCH_SHADOW_JOINT_LIMITS[name]
        pregrasp[index] = np.clip(grasp_qpos[index] - delta, lower, upper)
        squeeze[index] = np.clip(grasp_qpos[index] + delta, lower, upper)
    return np.stack((pregrasp, grasp_qpos.copy(), squeeze), axis=0)


def spatial_fixed_joint_delta_v2(grasp_qpos, delta=0.1, pregrasp_distance=0.08):
    """Add a spatial approach offset while preserving the three-stage shape."""
    if not np.isfinite(pregrasp_distance) or pregrasp_distance < 0.0:
        raise ValueError("pregrasp distance must be finite and non-negative")
    stages = fixed_joint_delta_v1(grasp_qpos, delta=delta)
    rotation = quaternion_wxyz_to_matrix(stages[1, 3:7])
    approach_direction = rotation[:, 2]
    stages[0, :3] -= float(pregrasp_distance) * approach_direction
    return stages


def _slerp_wxyz(first, second, fraction):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first = first / np.linalg.norm(first)
    second = second / np.linalg.norm(second)
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = np.clip(dot, -1.0, 1.0)
    if dot > 0.9995:
        result = first + float(fraction) * (second - first)
        return result / np.linalg.norm(result)
    angle = np.arccos(dot)
    denominator = np.sin(angle)
    return (
        np.sin((1.0 - float(fraction)) * angle) / denominator * first
        + np.sin(float(fraction) * angle) / denominator * second
    )


def interpolate_bench_stages(stages, frames_per_segment=11):
    """Interpolate every pregrasp-to-grasp-to-squeeze trajectory frame.

    Returns:
        A ``[2 * frames_per_segment - 1, 29]`` array and the three stage
        indices within that array.
    """
    stages = np.asarray(stages, dtype=np.float64)
    expected = (3, 7 + len(BENCH_SHADOW_JOINT_NAMES))
    if stages.shape != expected or not np.all(np.isfinite(stages)):
        raise ValueError("stages must be a finite array with shape {}".format(expected))
    if (
        not isinstance(frames_per_segment, int)
        or isinstance(frames_per_segment, bool)
        or frames_per_segment < 2
    ):
        raise ValueError("frames_per_segment must be an integer of at least two")
    frames = []
    for segment_index in range(2):
        start = stages[segment_index]
        end = stages[segment_index + 1]
        for frame_index in range(frames_per_segment):
            if segment_index and frame_index == 0:
                continue
            fraction = frame_index / float(frames_per_segment - 1)
            frame = (1.0 - fraction) * start + fraction * end
            frame[3:7] = _slerp_wxyz(start[3:7], end[3:7], fraction)
            frames.append(frame)
    return np.asarray(frames), (0, frames_per_segment - 1, 2 * frames_per_segment - 2)


def make_bench_candidate(
    object_pose_wxyz,
    hand_pose_object_wxyz,
    dex_joint_values,
    delta=0.1,
    pregrasp_distance=0.0,
    return_metadata=False,
):
    """Build one Bench candidate with pregrasp, grasp, and squeeze stages."""
    world_hand_pose = compose_world_hand_pose(object_pose_wxyz, hand_pose_object_wxyz)
    bench_joints, clip_delta = dex_to_bench_joints(
        dex_joint_values, return_clip_delta=True
    )
    stages = spatial_fixed_joint_delta_v2(
        np.concatenate((world_hand_pose, bench_joints)),
        delta=delta,
        pregrasp_distance=pregrasp_distance,
    )
    if return_metadata:
        return stages, {
            "bench_grasp_joint_values": bench_joints,
            "bench_joint_limit_clip_delta": clip_delta,
            "pregrasp_distance": float(pregrasp_distance),
        }
    return stages


def make_bimanbodex_artifact(candidates, stored_scene_path):
    """Wrap candidates in the raw BimanBODex/Bench adapter schema."""
    candidates = np.asarray(candidates, dtype=np.float32)
    expected_tail = (3, 7 + len(BENCH_SHADOW_JOINT_NAMES))
    if candidates.ndim != 3 or candidates.shape[1:] != expected_tail:
        raise ValueError("candidates must have shape (N, 3, 29)")
    if not np.all(np.isfinite(candidates)):
        raise ValueError("candidates must contain only finite values")
    if not isinstance(stored_scene_path, str) or not stored_scene_path:
        raise ValueError("stored scene path must be a non-empty string")
    return {
        "robot_pose": candidates[np.newaxis, ...],
        "scene_path": [stored_scene_path],
        "joint_names": list(BENCH_SHADOW_JOINT_NAMES),
    }


def is_official_scale(scale, lower=0.06, upper=0.15):
    """Return whether the multiplicative mesh scale is in DexGraspNet's range."""
    return lower <= float(scale) <= upper
