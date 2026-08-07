"""Read-only DGN2k three-pose and optimization-trace visualization support."""

from __future__ import absolute_import

import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .contracts import (
    BENCH_SHADOW_JOINT_NAMES,
    DEX_SHADOW_JOINT_NAMES,
    bench_to_dex_joints,
    compose_world_hand_pose,
    load_scene_record,
    matrix_to_quaternion_wxyz,
    quaternion_wxyz_to_matrix,
)
from .runner import validate_scene_outputs
from .trace import load_trace, rot6d_to_matrix


STAGE_NAMES = ("pregrasp", "grasp", "squeeze")
STAGE_COLORS = {
    "pregrasp": (64, 170, 255),
    "grasp": (80, 210, 120),
    "squeeze": (255, 170, 60),
}
TRACE_COLORS = {
    "current": (85, 180, 255),
    "initial": (180, 180, 180),
    "final": (90, 220, 130),
}


class VisualizerContractError(ValueError):
    """Report an invalid or incomplete viewer input contract."""


class TraceUnavailableError(VisualizerContractError):
    """Report that a valid run has no optional trace sidecar."""


@dataclass(frozen=True)
class OutputScene:
    """Indexed paths and exact asset metadata for one output scene."""

    scene_id: str
    scale: float
    grasp_path: Path
    raw_path: Path
    trace_path: Path
    record: object


@dataclass(frozen=True)
class LoadedScene:
    """Validated arrays used by GUI-independent scene construction."""

    entry: OutputScene
    artifact: dict
    raw: dict
    trace: object

    @property
    def candidate_count(self):
        return int(self.artifact["robot_pose"].shape[1])


@dataclass(frozen=True)
class MeshGeometry:
    """One mesh payload ready for Viser."""

    vertices: np.ndarray
    faces: np.ndarray


@dataclass(frozen=True)
class HandGeometry:
    """One labeled hand mesh and its display material."""

    name: str
    mesh: MeshGeometry
    color: tuple
    opacity: float


@dataclass(frozen=True)
class SceneGeometry:
    """GUI-independent world geometry and diagnostics for one selection."""

    object_mesh: MeshGeometry
    table_mesh: object
    hands: tuple
    contact_points: np.ndarray
    object_pose_wxyz: np.ndarray
    palm_pose_wxyz: np.ndarray
    diagnostics: dict


def _load_pickled_dict(path, label):
    try:
        loaded = np.load(str(path), allow_pickle=True)
        value = loaded.item()
    except Exception as error:
        raise VisualizerContractError(
            "unable to load {} {}: {}".format(label, path, error)
        )
    if not isinstance(value, dict):
        raise VisualizerContractError("{} must contain one dictionary: {}".format(label, path))
    return value


def _validate_artifact(artifact, scene_id):
    if artifact.get("joint_names") != list(BENCH_SHADOW_JOINT_NAMES):
        raise VisualizerContractError(
            "{} artifact joint_names do not match Bench Shadow order".format(scene_id)
        )
    robot_pose = np.asarray(artifact.get("robot_pose"))
    expected_tail = (3, 7 + len(BENCH_SHADOW_JOINT_NAMES))
    if robot_pose.ndim != 4 or robot_pose.shape[0] != 1 or robot_pose.shape[2:] != expected_tail:
        raise VisualizerContractError(
            "{} artifact robot_pose must have shape [1, N, 3, 29]".format(scene_id)
        )
    if robot_pose.shape[1] < 1 or robot_pose.dtype != np.float32:
        raise VisualizerContractError(
            "{} artifact robot_pose must contain float32 candidates".format(scene_id)
        )
    if not np.all(np.isfinite(robot_pose)):
        raise VisualizerContractError(
            "{} artifact robot_pose contains non-finite values".format(scene_id)
        )
    return robot_pose


def _validate_legacy_raw_v3_for_viewer(record, artifact, raw, candidate_count):
    """Validate the raw v3 fields needed for read-only historical viewing."""
    if raw.get("schema_version") != "dexgraspnet.dgn2k.raw.v3":
        raise VisualizerContractError("legacy viewer input must use raw v3")
    if raw.get("scene_id") != record.scene_id:
        raise VisualizerContractError("legacy raw scene_id does not match the scene")
    if artifact.get("scene_path") != [record.stored_scene_path]:
        raise VisualizerContractError("legacy artifact scene_path does not match the scene")
    scale = np.asarray(raw.get("scale"))
    if (
        scale.shape != ()
        or not np.issubdtype(scale.dtype, np.number)
        or not np.isfinite(scale).item()
        or not np.isclose(float(scale), record.scale, rtol=0.0, atol=1e-8)
    ):
        raise VisualizerContractError("legacy raw scale does not match the scene")
    numeric_fields = {
        "stage_diagnostic_min_table_clearance": (candidate_count, 3),
        "trajectory_diagnostic_min_table_clearance": (candidate_count,),
    }
    for name, shape in numeric_fields.items():
        value = np.asarray(raw.get(name))
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise VisualizerContractError(
                "legacy raw {} must be finite with shape {}".format(name, shape)
            )
    penetration = np.asarray(
        raw.get("trajectory_diagnostic_has_table_penetration")
    )
    if penetration.shape != (candidate_count,) or penetration.dtype != np.bool_:
        raise VisualizerContractError(
            "legacy raw trajectory penetration flags are invalid"
        )
    initializer = raw.get("initializer")
    attempts = np.asarray(
        initializer.get("attempts") if isinstance(initializer, dict) else None
    )
    if attempts.shape != (candidate_count,) or np.any(attempts < 1):
        raise VisualizerContractError("legacy raw initializer attempts are invalid")


class DGN2kOutputIndex:
    """Read-only index over ``graspdata/raw/trace`` and exact DGN2k assets."""

    def __init__(self, output_root, asset_root):
        self.output_root = Path(output_root).resolve(strict=True)
        supplied_asset_root = Path(asset_root).resolve(strict=True)
        if supplied_asset_root.name == "scene_cfg":
            self.scene_root = supplied_asset_root
            self.asset_root = supplied_asset_root.parent
        else:
            self.asset_root = supplied_asset_root
            self.scene_root = self.asset_root / "scene_cfg"
        if not self.scene_root.is_dir():
            raise VisualizerContractError(
                "DGN2k asset root has no scene_cfg directory: {}".format(
                    self.asset_root
                )
            )
        grasp_root = self.output_root / "graspdata"
        if not grasp_root.is_dir():
            raise VisualizerContractError(
                "output root has no graspdata directory: {}".format(self.output_root)
            )
        entries = []
        for grasp_path in sorted(grasp_root.rglob("*_grasp.npy")):
            relative = grasp_path.relative_to(grasp_root).as_posix()
            scene_id = relative[: -len("_grasp.npy")]
            scene_path = self.scene_root / (scene_id + ".npy")
            if not scene_path.is_file():
                raise VisualizerContractError(
                    "output scene has no exact scene config: {}".format(scene_id)
                )
            record = load_scene_record(
                scene_path,
                self.scene_root,
                "src/curobo/content/assets/object/DGN_2k/scene_cfg",
            )
            entries.append(
                OutputScene(
                    scene_id=scene_id,
                    scale=record.scale,
                    grasp_path=grasp_path,
                    raw_path=self.output_root / "raw" / (scene_id + ".npy"),
                    trace_path=self.output_root / "trace" / (scene_id + ".npz"),
                    record=record,
                )
            )
        if not entries:
            raise VisualizerContractError(
                "output root contains no *_grasp.npy artifacts: {}".format(grasp_root)
            )
        self.entries = tuple(entries)
        self.by_scene_id = {entry.scene_id: entry for entry in entries}

    @property
    def scene_ids(self):
        return tuple(entry.scene_id for entry in self.entries)

    @property
    def scale_labels(self):
        return tuple(sorted({"{:.6g}".format(entry.scale) for entry in self.entries}, key=float))

    def scene_ids_for_scale(self, scale_label):
        if scale_label == "all":
            return self.scene_ids
        return tuple(
            entry.scene_id
            for entry in self.entries
            if "{:.6g}".format(entry.scale) == str(scale_label)
        )

    @lru_cache(maxsize=16)
    def load(self, scene_id):
        """Load and validate a scene without writing the input tree."""
        if scene_id not in self.by_scene_id:
            raise VisualizerContractError("unknown scene_id: {}".format(scene_id))
        entry = self.by_scene_id[scene_id]
        if not entry.raw_path.is_file():
            raise VisualizerContractError(
                "scene is missing its raw artifact: {}".format(entry.raw_path)
            )
        artifact = _load_pickled_dict(entry.grasp_path, "grasp artifact")
        robot_pose = _validate_artifact(artifact, scene_id)
        raw = _load_pickled_dict(entry.raw_path, "raw artifact")
        if raw.get("schema_version") == "dexgraspnet.dgn2k.raw.v3":
            _validate_legacy_raw_v3_for_viewer(
                entry.record, artifact, raw, robot_pose.shape[1]
            )
        else:
            validate_scene_outputs(entry.record, artifact, raw, robot_pose.shape[1])
        trace = None
        if entry.trace_path.is_file():
            trace = load_trace(
                entry.trace_path,
                candidate_count=robot_pose.shape[1],
                raw=raw,
            )
        return LoadedScene(entry=entry, artifact=artifact, raw=raw, trace=trace)


@contextmanager
def _temporary_working_directory(path):
    previous = Path.cwd()
    os.chdir(str(path))
    try:
        yield
    finally:
        os.chdir(str(previous))


class ShadowHandMeshBuilder:
    """Build exact DexGraspNet Shadow meshes on CPU."""

    def __init__(self, generation_root=None):
        generation_root = (
            Path(generation_root)
            if generation_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self.generation_root = generation_root.resolve(strict=True)
        from utils.hand_model import HandModel

        with _temporary_working_directory(self.generation_root):
            self.hand_model = HandModel(
                mjcf_path="mjcf/shadow_hand_wrist_free.xml",
                mesh_path="mjcf/meshes",
                contact_points_path="mjcf/contact_points.json",
                penetration_points_path="mjcf/penetration_points.json",
                device="cpu",
            )
        self._lock = threading.Lock()

    def build(self, hand_pose_world_wxyz, dex_joint_values, contact_point_indices=None):
        """Return a world-frame hand mesh and optional active contact points."""
        import torch

        hand_pose_world_wxyz = np.asarray(hand_pose_world_wxyz, dtype=np.float64)
        dex_joint_values = np.asarray(dex_joint_values, dtype=np.float64)
        if hand_pose_world_wxyz.shape != (7,) or not np.all(
            np.isfinite(hand_pose_world_wxyz)
        ):
            raise VisualizerContractError("hand pose must be finite [xyz, qw, qx, qy, qz]")
        if dex_joint_values.shape != (len(DEX_SHADOW_JOINT_NAMES),) or not np.all(
            np.isfinite(dex_joint_values)
        ):
            raise VisualizerContractError("Dex joint values must be a finite 22-vector")
        rotation = quaternion_wxyz_to_matrix(hand_pose_world_wxyz[3:])
        rot6d = np.concatenate((rotation[:, 0], rotation[:, 1]))
        pose = torch.tensor(
            np.concatenate((hand_pose_world_wxyz[:3], rot6d, dex_joint_values))[None],
            dtype=torch.float32,
        )
        contacts = None
        if contact_point_indices is not None:
            contacts = torch.tensor(
                np.asarray(contact_point_indices, dtype=np.int64)[None], dtype=torch.long
            )
        with self._lock, torch.no_grad():
            self.hand_model.set_parameters(pose, contacts)
            vertices = []
            faces = []
            vertex_offset = 0
            for link_name, mesh in self.hand_model.mesh.items():
                link_vertices = self.hand_model.current_status[link_name].transform_points(
                    mesh["vertices"]
                )
                if link_vertices.ndim == 3:
                    link_vertices = link_vertices[0]
                link_vertices = (
                    link_vertices @ self.hand_model.global_rotation[0].T
                    + self.hand_model.global_translation[0]
                )
                link_vertices = link_vertices.detach().cpu().numpy().astype(np.float32)
                link_faces = mesh["faces"].detach().cpu().numpy().astype(np.int32)
                vertices.append(link_vertices)
                faces.append(link_faces + vertex_offset)
                vertex_offset += link_vertices.shape[0]
            contact_points = np.empty((0, 3), dtype=np.float32)
            if contacts is not None:
                contact_points = (
                    self.hand_model.contact_points[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
        return MeshGeometry(np.concatenate(vertices), np.concatenate(faces)), contact_points


def build_object_mesh(record):
    """Load the exact simplified.obj and apply its scene scale/world pose."""
    import trimesh

    mesh = trimesh.load(str(record.mesh_path), force="mesh", process=False)
    if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
        raise VisualizerContractError("object mesh is empty: {}".format(record.mesh_path))
    rotation = quaternion_wxyz_to_matrix(record.object_pose_wxyz[3:])
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * record.scale
    vertices = vertices @ rotation.T + record.object_pose_wxyz[:3]
    return MeshGeometry(
        vertices.astype(np.float32), np.asarray(mesh.faces, dtype=np.int32)
    )


def build_table_mesh(record, side_length=2.0, thickness=0.02):
    """Build a finite visualization box whose top is the collision plane."""
    if record.table_plane_world is None:
        return None
    plane = np.asarray(record.table_plane_world, dtype=np.float64)
    normal = plane[:3]
    origin = -plane[3] * normal
    reference = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(reference, normal)) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    tangent = np.cross(normal, reference)
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)
    half = float(side_length) / 2.0
    top = np.asarray(
        [
            origin - half * tangent - half * bitangent,
            origin + half * tangent - half * bitangent,
            origin + half * tangent + half * bitangent,
            origin - half * tangent + half * bitangent,
        ]
    )
    vertices = np.concatenate((top, top - float(thickness) * normal), axis=0)
    faces = np.asarray(
        [
            [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
        ],
        dtype=np.int32,
    )
    return MeshGeometry(vertices.astype(np.float32), faces)


def _candidate_index(loaded, candidate_index):
    candidate_index = int(candidate_index)
    if not 0 <= candidate_index < loaded.candidate_count:
        raise VisualizerContractError(
            "candidate index {} is outside [0, {})".format(
                candidate_index, loaded.candidate_count
            )
        )
    return candidate_index


def prepare_three_pose_scene(
    loaded, hand_builder, candidate_index, stage="grasp", overlay=False, show_current=True
):
    """Build exact exported stage geometry without starting Viser."""
    candidate_index = _candidate_index(loaded, candidate_index)
    if stage not in STAGE_NAMES:
        raise VisualizerContractError("unknown three-pose stage: {}".format(stage))
    robot_pose = np.asarray(loaded.artifact["robot_pose"])[0, candidate_index]
    selected_names = STAGE_NAMES if overlay else (stage,)
    hands = []
    if show_current:
        for stage_name in selected_names:
            stage_index = STAGE_NAMES.index(stage_name)
            pose = robot_pose[stage_index]
            dex_joints = bench_to_dex_joints(pose[7:])
            mesh, _ = hand_builder.build(pose[:7], dex_joints)
            hands.append(
                HandGeometry(
                    name=stage_name,
                    mesh=mesh,
                    color=STAGE_COLORS[stage_name],
                    opacity=0.42 if overlay else 0.9,
                )
            )
    active_index = STAGE_NAMES.index(stage)
    diagnostics = {
        "mode": "three_poses",
        "scene_id": loaded.entry.scene_id,
        "scale": loaded.entry.scale,
        "candidate_index": candidate_index,
        "stage": stage,
        "overlay": bool(overlay),
    }
    if loaded.raw.get("schema_version") in {
        "dexgraspnet.dgn2k.raw.v3",
        "dexgraspnet.dgn2k.raw.v4",
    }:
        diagnostics.update(
            {
                "stage_diagnostic_min_table_clearance": float(
                    loaded.raw["stage_diagnostic_min_table_clearance"][
                        candidate_index, active_index
                    ]
                ),
                "trajectory_diagnostic_min_table_clearance": float(
                    loaded.raw["trajectory_diagnostic_min_table_clearance"][
                        candidate_index
                    ]
                ),
                "trajectory_diagnostic_has_table_penetration": bool(
                    loaded.raw["trajectory_diagnostic_has_table_penetration"][
                        candidate_index
                    ]
                ),
                "initializer_attempts": int(
                    loaded.raw["initializer"]["attempts"][candidate_index]
                ),
            }
        )
    return SceneGeometry(
        object_mesh=build_object_mesh(loaded.entry.record),
        table_mesh=build_table_mesh(loaded.entry.record),
        hands=tuple(hands),
        contact_points=np.empty((0, 3), dtype=np.float32),
        object_pose_wxyz=loaded.entry.record.object_pose_wxyz.copy(),
        palm_pose_wxyz=robot_pose[active_index, :7].astype(np.float64),
        diagnostics=diagnostics,
    )


def _trace_world_pose(record, hand_pose_rot6d):
    rotation = rot6d_to_matrix(np.asarray(hand_pose_rot6d)[3:9])
    object_hand = np.concatenate(
        (
            np.asarray(hand_pose_rot6d)[:3],
            matrix_to_quaternion_wxyz(rotation),
        )
    )
    return compose_world_hand_pose(record.object_pose_wxyz, object_hand)


def prepare_trace_scene(
    loaded,
    hand_builder,
    candidate_index,
    checkpoint_index,
    show_current=True,
    show_initial=False,
    show_final=False,
    show_contacts=True,
):
    """Build one accepted optimization checkpoint without starting Viser."""
    if loaded.trace is None:
        raise TraceUnavailableError(
            "optimization trace unavailable for scene {}".format(loaded.entry.scene_id)
        )
    candidate_index = _candidate_index(loaded, candidate_index)
    steps = np.asarray(loaded.trace["steps"])
    checkpoint_index = int(checkpoint_index)
    if not 0 <= checkpoint_index < steps.size:
        raise VisualizerContractError(
            "checkpoint index {} is outside [0, {})".format(
                checkpoint_index, steps.size
            )
        )
    hands = []
    contact_points = np.empty((0, 3), dtype=np.float32)
    checkpoint_specs = []
    if show_current:
        checkpoint_specs.append(("current", checkpoint_index, 0.92))
    if show_initial and checkpoint_index != 0:
        checkpoint_specs.append(("initial", 0, 0.23))
    if show_final and checkpoint_index != steps.size - 1:
        checkpoint_specs.append(("final", steps.size - 1, 0.23))
    palm_pose = _trace_world_pose(
        loaded.entry.record,
        loaded.trace["hand_pose_object_rot6d"][checkpoint_index, candidate_index],
    )
    for name, trace_index, opacity in checkpoint_specs:
        hand_pose = loaded.trace["hand_pose_object_rot6d"][
            trace_index, candidate_index
        ]
        world_pose = _trace_world_pose(loaded.entry.record, hand_pose)
        contacts = None
        if name == "current":
            contacts = loaded.trace["contact_point_indices"][
                trace_index, candidate_index
            ]
        mesh, active_points = hand_builder.build(
            world_pose, hand_pose[9:], contact_point_indices=contacts
        )
        hands.append(
            HandGeometry(
                name=name,
                mesh=mesh,
                color=TRACE_COLORS[name],
                opacity=opacity,
            )
        )
        if name == "current" and show_contacts:
            contact_points = active_points
    accepted = int(
        loaded.trace["accepted_count_cumulative"][checkpoint_index, candidate_index]
    )
    previous_accepted = 0
    if checkpoint_index > 0:
        previous_accepted = int(
            loaded.trace["accepted_count_cumulative"][
                checkpoint_index - 1, candidate_index
            ]
        )
    diagnostics = {
        "mode": "optimization_trace",
        "scene_id": loaded.entry.scene_id,
        "scale": loaded.entry.scale,
        "candidate_index": candidate_index,
        "checkpoint_index": checkpoint_index,
        "step": int(steps[checkpoint_index]),
        "temperature": float(loaded.trace["temperature"][checkpoint_index]),
        "step_size": float(loaded.trace["step_size"][checkpoint_index]),
        "accepted_count_cumulative": accepted,
        "accepted_since_previous_checkpoint": accepted - previous_accepted,
    }
    for name in ("energy", "E_fc", "E_dis", "E_pen", "E_spen", "E_joints", "E_tpen"):
        diagnostics[name] = float(
            loaded.trace[name][checkpoint_index, candidate_index]
        )
    diagnostics["synthesis_min_table_clearance"] = float(
        loaded.trace["synthesis_min_table_clearance"][
            checkpoint_index, candidate_index
        ]
    )
    return SceneGeometry(
        object_mesh=build_object_mesh(loaded.entry.record),
        table_mesh=build_table_mesh(loaded.entry.record),
        hands=tuple(hands),
        contact_points=contact_points,
        object_pose_wxyz=loaded.entry.record.object_pose_wxyz.copy(),
        palm_pose_wxyz=palm_pose,
        diagnostics=diagnostics,
    )


class DGN2kViserApp:
    """Interactive Viser application over validated DGN2k output artifacts."""

    def __init__(
        self,
        output_root,
        asset_root,
        host="127.0.0.1",
        port=8080,
        initial_mode="three_poses",
        initial_scene_id=None,
        initial_candidate=0,
        initial_stage="grasp",
    ):
        import viser

        self.viser = viser
        self.index = DGN2kOutputIndex(output_root, asset_root)
        self.hand_builder = ShadowHandMeshBuilder()
        self.host = str(host)
        self.port = int(port)
        self.mode = str(initial_mode)
        if self.mode not in ("three_poses", "optimization_trace"):
            raise VisualizerContractError("unsupported initial mode: {}".format(self.mode))
        self.scene_id = initial_scene_id or self.index.scene_ids[0]
        if self.scene_id not in self.index.by_scene_id:
            raise VisualizerContractError("unknown initial scene: {}".format(self.scene_id))
        self.candidate_index = int(initial_candidate)
        self.stage = str(initial_stage)
        if self.stage not in STAGE_NAMES:
            raise VisualizerContractError("unknown initial stage: {}".format(self.stage))
        self.handles = []
        self._rendering = False
        self._playing = False
        self._stop_playback = threading.Event()

    def _clear_scene(self):
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.handles = []

    def _add_frame(self, server, name, pose, visible):
        return server.scene.add_frame(
            name,
            position=np.asarray(pose[:3]),
            wxyz=np.asarray(pose[3:]),
            axes_length=0.05,
            axes_radius=0.0015,
            origin_radius=0.003,
            visible=bool(visible),
        )

    def _diagnostics_markdown(self, geometry):
        values = geometry.diagnostics
        lines = [
            "### Selection",
            "- Scene: `{}`".format(values["scene_id"]),
            "- Scale: `{:.6g}`".format(values["scale"]),
            "- Candidate: `{}`".format(values["candidate_index"]),
        ]
        if values["mode"] == "three_poses":
            lines.extend(
                [
                    "- Mode: `three_poses`",
                    "- Stage: `{}`".format(values["stage"]),
                    "- Overlay: `{}`".format(values["overlay"]),
                    "",
                    "Legend: pregrasp **blue**, grasp **green**, squeeze **orange**.",
                ]
            )
            if "stage_diagnostic_min_table_clearance" in values:
                lines.extend(
                    [
                        "- Full-hand diagnostic stage / trajectory clearance: `{:.7g}` / `{:.7g}` m".format(
                            values["stage_diagnostic_min_table_clearance"],
                            values["trajectory_diagnostic_min_table_clearance"],
                        ),
                        "- Full-hand diagnostic trajectory penetration: `{}`".format(
                            "yes"
                            if values[
                                "trajectory_diagnostic_has_table_penetration"
                            ]
                            else "no"
                        ),
                        "- Upstream angle-only initializer attempts: `{}`".format(
                            values["initializer_attempts"]
                        ),
                    ]
                )
        else:
            lines.extend(
                [
                    "- Mode: `optimization_trace`",
                    "- Checkpoint/step: `{}` / `{}`".format(
                        values["checkpoint_index"], values["step"]
                    ),
                    "- Temperature / step size: `{:.6g}` / `{:.6g}`".format(
                        values["temperature"], values["step_size"]
                    ),
                    "- Accepted cumulative / interval: `{}` / `{}`".format(
                        values["accepted_count_cumulative"],
                        values["accepted_since_previous_checkpoint"],
                    ),
                    "",
                    "| term | value |",
                    "| --- | ---: |",
                ]
            )
            for name in ("energy", "E_fc", "E_dis", "E_pen", "E_spen", "E_joints", "E_tpen"):
                lines.append("| `{}` | `{:.7g}` |".format(name, values[name]))
            lines.extend(
                [
                    "",
                    "- Upstream synthesis table clearance: `{:.7g}` m".format(
                        values["synthesis_min_table_clearance"]
                    ),
                    "",
                    "Legend: current **blue**, initial ghost **gray**, final ghost **green**.",
                    "Active contact markers are optimizer contact candidates, not forces.",
                ]
            )
        return "\n".join(lines)

    def start(self):
        """Start the server and block until interrupted."""
        server = self.viser.ViserServer(
            host=self.host, port=self.port, label="DexGraspNet DGN2k Visualizer"
        )
        server.scene.world_axes.axes_length = 0.05
        server.scene.world_axes.axes_radius = 0.0015
        mode = server.gui.add_dropdown(
            "Mode", ("three_poses", "optimization_trace"), initial_value=self.mode
        )
        scale = server.gui.add_dropdown(
            "Object scale", ("all",) + self.index.scale_labels, initial_value="all"
        )
        scene = server.gui.add_dropdown(
            "Scene ID", self.index.scene_ids, initial_value=self.scene_id
        )
        loaded = self.index.load(self.scene_id)
        candidate = server.gui.add_slider(
            "Candidate index",
            min=0,
            max=max(0, loaded.candidate_count - 1),
            step=1,
            initial_value=min(max(0, self.candidate_index), loaded.candidate_count - 1),
        )
        stage = server.gui.add_dropdown(
            "Exported stage", STAGE_NAMES, initial_value=self.stage
        )
        overlay = server.gui.add_checkbox("Overlay three stages", False)
        checkpoint_count = loaded.trace["steps"].size if loaded.trace is not None else 1
        trace_step = server.gui.add_slider(
            "Trace checkpoint index",
            min=0,
            max=max(0, checkpoint_count - 1),
            step=1,
            initial_value=0,
        )
        play_pause = server.gui.add_button("Play / Pause")
        previous_step = server.gui.add_button("Previous checkpoint")
        next_step = server.gui.add_button("Next checkpoint")
        loop = server.gui.add_checkbox("Loop playback", True)
        speed = server.gui.add_dropdown(
            "Playback speed", ("0.5x", "1x", "2x", "5x"), initial_value="1x"
        )
        show_world_axes = server.gui.add_checkbox("World axes", True)
        show_object_axes = server.gui.add_checkbox("Object axes", True)
        show_palm_axes = server.gui.add_checkbox("Palm axes", True)
        show_current = server.gui.add_checkbox("Current hand", True)
        show_initial = server.gui.add_checkbox("Initial hand ghost", False)
        show_final = server.gui.add_checkbox("Final hand ghost", False)
        show_contacts = server.gui.add_checkbox("Active contact points", True)
        status = server.gui.add_markdown("")

        def sync_scene_options():
            options = self.index.scene_ids_for_scale(str(scale.value))
            if not options:
                raise VisualizerContractError(
                    "no scenes available for scale {}".format(scale.value)
                )
            scene.options = options
            if str(scene.value) not in options:
                scene.value = options[0]

        def render():
            if self._rendering:
                return
            self._rendering = True
            try:
                self._clear_scene()
                self.mode = str(mode.value)
                self.scene_id = str(scene.value)
                self.stage = str(stage.value)
                selected = self.index.load(self.scene_id)
                candidate.max = max(0, selected.candidate_count - 1)
                if int(candidate.value) > candidate.max:
                    candidate.value = candidate.max
                self.candidate_index = int(candidate.value)
                has_trace = selected.trace is not None
                trace_count = selected.trace["steps"].size if has_trace else 1
                trace_step.max = max(0, trace_count - 1)
                if int(trace_step.value) > trace_step.max:
                    trace_step.value = trace_step.max

                three_pose_mode = self.mode == "three_poses"
                stage.visible = three_pose_mode
                overlay.visible = three_pose_mode
                trace_step.visible = not three_pose_mode
                play_pause.visible = not three_pose_mode
                previous_step.visible = not three_pose_mode
                next_step.visible = not three_pose_mode
                loop.visible = not three_pose_mode
                speed.visible = not three_pose_mode
                show_initial.visible = not three_pose_mode
                show_final.visible = not three_pose_mode
                show_contacts.visible = not three_pose_mode

                if three_pose_mode:
                    geometry = prepare_three_pose_scene(
                        selected,
                        self.hand_builder,
                        self.candidate_index,
                        stage=self.stage,
                        overlay=bool(overlay.value),
                        show_current=bool(show_current.value),
                    )
                else:
                    geometry = prepare_trace_scene(
                        selected,
                        self.hand_builder,
                        self.candidate_index,
                        int(trace_step.value),
                        show_current=bool(show_current.value),
                        show_initial=bool(show_initial.value),
                        show_final=bool(show_final.value),
                        show_contacts=bool(show_contacts.value),
                    )
                self.handles.append(
                    server.scene.add_mesh_simple(
                        "/scene/object",
                        vertices=geometry.object_mesh.vertices,
                        faces=geometry.object_mesh.faces,
                        color=(205, 205, 205),
                        opacity=0.75,
                        side="double",
                    )
                )
                if geometry.table_mesh is not None:
                    self.handles.append(
                        server.scene.add_mesh_simple(
                            "/scene/table",
                            vertices=geometry.table_mesh.vertices,
                            faces=geometry.table_mesh.faces,
                            color=(95, 105, 115),
                            opacity=0.55,
                            side="double",
                        )
                    )
                for index, hand in enumerate(geometry.hands):
                    self.handles.append(
                        server.scene.add_mesh_simple(
                            "/scene/hands/{:02d}_{}".format(index, hand.name),
                            vertices=hand.mesh.vertices,
                            faces=hand.mesh.faces,
                            color=hand.color,
                            opacity=hand.opacity,
                            side="double",
                        )
                    )
                if geometry.contact_points.size:
                    self.handles.append(
                        server.scene.add_point_cloud(
                            "/scene/active_contacts",
                            points=geometry.contact_points,
                            colors=(255, 70, 70),
                            point_size=0.006,
                            point_shape="circle",
                        )
                    )
                server.scene.world_axes.visible = bool(show_world_axes.value)
                self.handles.append(
                    self._add_frame(
                        server,
                        "/scene/object_axes",
                        geometry.object_pose_wxyz,
                        show_object_axes.value,
                    )
                )
                self.handles.append(
                    self._add_frame(
                        server,
                        "/scene/palm_axes",
                        geometry.palm_pose_wxyz,
                        show_palm_axes.value,
                    )
                )
                status.content = self._diagnostics_markdown(geometry)
            except Exception as error:
                status.content = "### Viewer error\n\n`{}: {}`".format(
                    type(error).__name__, error
                )
                self._playing = False
            finally:
                self._rendering = False

        def update_and_render(_event=None):
            render()

        @scale.on_update
        def _(_event):
            sync_scene_options()
            render()

        for control in (
            mode,
            scene,
            candidate,
            stage,
            overlay,
            trace_step,
            show_world_axes,
            show_object_axes,
            show_palm_axes,
            show_current,
            show_initial,
            show_final,
            show_contacts,
        ):
            control.on_update(update_and_render)

        @play_pause.on_click
        def _(_event):
            self._playing = not self._playing

        @previous_step.on_click
        def _(_event):
            trace_step.value = max(0, int(trace_step.value) - 1)
            render()

        @next_step.on_click
        def _(_event):
            if int(trace_step.value) < int(trace_step.max):
                trace_step.value = int(trace_step.value) + 1
            elif bool(loop.value):
                trace_step.value = 0
            render()

        def playback_loop():
            speed_values = {"0.5x": 0.5, "1x": 1.0, "2x": 2.0, "5x": 5.0}
            while not self._stop_playback.wait(0.05):
                if not self._playing or self.mode != "optimization_trace":
                    continue
                playback_speed = speed_values[str(speed.value)]
                time.sleep(max(0.01, 0.5 / playback_speed))
                if not self._playing:
                    continue
                if int(trace_step.value) < int(trace_step.max):
                    trace_step.value = int(trace_step.value) + 1
                elif bool(loop.value):
                    trace_step.value = 0
                else:
                    self._playing = False
                render()

        playback_thread = threading.Thread(target=playback_loop, daemon=True)
        playback_thread.start()
        render()
        browser_host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        print("Viser web UI is running at http://{}:{}".format(browser_host, self.port))
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            self._stop_playback.set()
            return 0
