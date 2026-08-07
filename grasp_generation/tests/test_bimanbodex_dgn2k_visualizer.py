"""CPU-only viewer, trace, and GUI-independent scene construction tests."""

from __future__ import absolute_import

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


GENERATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATION_ROOT))

from experiments.bimanbodex_dgn2k.contracts import (  # noqa: E402
    BENCH_SHADOW_JOINT_NAMES,
    DEX_SHADOW_JOINT_NAMES,
    load_scene_record,
    make_bench_candidate,
    make_bimanbodex_artifact,
)
from experiments.bimanbodex_dgn2k.runner import ENERGY_NAMES  # noqa: E402
from experiments.bimanbodex_dgn2k.trace import (  # noqa: E402
    TRACE_SCHEMA_VERSION,
    TraceValidationError,
    validate_trace,
)
from experiments.bimanbodex_dgn2k.visualizer import (  # noqa: E402
    DGN2kOutputIndex,
    MeshGeometry,
    ShadowHandMeshBuilder,
    TraceUnavailableError,
    VisualizerContractError,
    prepare_three_pose_scene,
    prepare_trace_scene,
)


class FakeHandBuilder:
    def __init__(self):
        self.calls = []

    def build(self, pose, joints, contact_point_indices=None):
        pose = np.asarray(pose)
        joints = np.asarray(joints)
        self.calls.append((pose.copy(), joints.copy(), contact_point_indices))
        vertices = np.array(
            [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]],
            dtype=np.float32,
        ) + pose[:3]
        mesh = MeshGeometry(vertices, np.array([[0, 1, 2]], dtype=np.int32))
        contacts = np.empty((0, 3), dtype=np.float32)
        if contact_point_indices is not None:
            contacts = np.repeat(pose[None, :3], len(contact_point_indices), axis=0).astype(
                np.float32
            )
        return mesh, contacts


class DGN2kVisualizerTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.asset_root = self.root / "DGN_2k"
        self.output_root = self.root / "output"
        self.scene_id = "object_001/floating/scale050"
        self.scene_path = self.asset_root / "scene_cfg" / (self.scene_id + ".npy")
        self.mesh_path = (
            self.asset_root
            / "processed_data"
            / "object_001"
            / "mesh"
            / "simplified.obj"
        )
        self.scene_path.parent.mkdir(parents=True)
        self.mesh_path.parent.mkdir(parents=True)
        self.mesh_path.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8"
        )
        scene = {
            "scene_id": self.scene_id,
            "task": {"obj_name": "object_001"},
            "scene": {
                "object_001": {
                    "type": "rigid_object",
                    "file_path": "../../../processed_data/object_001/mesh/simplified.obj",
                    "scale": np.array([0.5, 0.5, 0.5]),
                    "pose": np.array([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]),
                },
                "table": {
                    "type": "plane",
                    "pose": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                    "size": np.array([0.0, 0.0, 1.0]),
                },
            },
        }
        np.save(str(self.scene_path), scene, allow_pickle=True)
        self.record = load_scene_record(
            self.scene_path,
            self.asset_root / "scene_cfg",
            "src/curobo/content/assets/object/DGN_2k/scene_cfg",
        )
        self._write_output(with_trace=True)

    def tearDown(self):
        self.temporary.cleanup()

    def _write_output(self, with_trace):
        candidate_count = 2
        final_object_poses = []
        initial_object_poses = []
        dex_joints = []
        bench_joints = []
        clip_deltas = []
        candidates = []
        for index in range(candidate_count):
            final_pose = np.array(
                [0.2 + 0.1 * index, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            )
            initial_pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
            joints = np.zeros(len(DEX_SHADOW_JOINT_NAMES), dtype=np.float64)
            stages, metadata = make_bench_candidate(
                self.record.object_pose_wxyz, final_pose, joints, return_metadata=True
            )
            final_object_poses.append(final_pose)
            initial_object_poses.append(initial_pose)
            dex_joints.append(joints)
            bench_joints.append(metadata["bench_grasp_joint_values"])
            clip_deltas.append(metadata["bench_joint_limit_clip_delta"])
            candidates.append(stages)
        artifact = make_bimanbodex_artifact(candidates, self.record.stored_scene_path)
        energies = {
            name: np.array([10.0 + offset, 20.0 + offset], dtype=np.float32)
            for offset, name in enumerate(ENERGY_NAMES)
        }
        raw = {
            "schema_version": "dexgraspnet.dgn2k.raw.v4",
            "scene_id": self.scene_id,
            "scale": self.record.scale,
            "dex_joint_names": list(DEX_SHADOW_JOINT_NAMES),
            "hand_pose_object_wxyz": np.asarray(final_object_poses, dtype=np.float32),
            "initial_hand_pose_object_wxyz": np.asarray(
                initial_object_poses, dtype=np.float32
            ),
            "dex_joint_values": np.asarray(dex_joints, dtype=np.float32),
            "initial_dex_joint_values": np.asarray(dex_joints, dtype=np.float32),
            "bench_grasp_joint_values": np.asarray(bench_joints, dtype=np.float32),
            "bench_joint_limit_clip_delta": np.asarray(clip_deltas, dtype=np.float32),
            "energy_terms": energies,
            "table_contract": {
                "enabled": True,
                "geometry": "infinite_plane",
                "synthesis_policy": "upstream_table_v1",
                "diagnostics_policy": "full_hand_proxy_record_only",
                "hard_clearance": 0.0,
                "export_penetration_policy": "record_only",
                "palm_proxy": {
                    "type": "box",
                    "center": [0.0, 0.0, -0.07],
                    "half_extents": [0.045, 0.035, 0.08],
                },
            },
            "table_plane_world": self.record.table_plane_world.astype(np.float32),
            "table_plane_object": self.record.table_plane_object.astype(np.float32),
            "optimizer_synthesis_min_table_clearance": np.array(
                [0.02, 0.03], dtype=np.float32
            ),
            "optimizer_diagnostic_min_table_clearance": np.array(
                [0.018, 0.028], dtype=np.float32
            ),
            "trajectory_diagnostic_min_table_clearance": np.array(
                [0.01, 0.02], dtype=np.float32
            ),
            "stage_diagnostic_min_table_clearance": np.array(
                [[0.01, 0.012, 0.015], [0.02, 0.022, 0.025]], dtype=np.float32
            ),
            "trajectory_diagnostic_table_clearance": np.array(
                [[0.01, 0.012, 0.015], [0.02, 0.022, 0.025]], dtype=np.float32
            ),
            "trajectory_diagnostic_has_table_penetration": np.array(
                [False, False], dtype=np.bool_
            ),
            "trajectory_diagnostic_frame_has_table_penetration": np.zeros(
                (2, 3), dtype=np.bool_
            ),
            "initializer": {
                "attempts": np.array([1, 2], dtype=np.int32),
                "lift_distance": np.zeros(2, dtype=np.float32),
                "rejection_counts": {
                    "angle_above_limit": np.array([0, 1], dtype=np.int32)
                },
            },
            "export_contract": {
                "policy": "fixed_joint_delta_v1",
                "fixed_joint_delta": 0.1,
                "trajectory_frames_per_segment": 2,
            },
        }
        grasp_path = self.output_root / "graspdata" / (self.scene_id + "_grasp.npy")
        raw_path = self.output_root / "raw" / (self.scene_id + ".npy")
        grasp_path.parent.mkdir(parents=True)
        raw_path.parent.mkdir(parents=True)
        np.save(str(grasp_path), artifact, allow_pickle=True)
        np.save(str(raw_path), raw, allow_pickle=True)
        if not with_trace:
            return
        steps = np.array([0, 1, 2], dtype=np.int64)
        pose = np.zeros((3, candidate_count, 31), dtype=np.float32)
        pose[:, :, 3] = 1.0
        pose[:, :, 7] = 1.0
        pose[1, :, 0] = [0.1, 0.2]
        pose[2, :, 0] = [0.2, 0.3]
        trace = {
            "schema_version": np.asarray(TRACE_SCHEMA_VERSION),
            "steps": steps,
            "hand_pose_object_rot6d": pose,
            "contact_point_indices": np.zeros((3, candidate_count, 4), dtype=np.int64),
            "temperature": np.array([3.0, 2.0, 1.0], dtype=np.float32),
            "step_size": np.array([0.2, 0.1, 0.05], dtype=np.float32),
            "accepted_count_cumulative": np.array(
                [[0, 0], [1, 0], [2, 1]], dtype=np.int64
            ),
            "synthesis_min_table_clearance": np.array(
                [[0.04, 0.05], [0.03, 0.04], [0.02, 0.03]], dtype=np.float32
            ),
        }
        for offset, name in enumerate(ENERGY_NAMES):
            values = np.zeros((3, candidate_count), dtype=np.float32)
            values[-1] = energies[name]
            values[1] = energies[name] + 1.0
            values[0] = energies[name] + 2.0
            trace[name] = values
        validate_trace(trace, candidate_count=candidate_count, n_contact=4, raw=raw)
        trace_path = self.output_root / "trace" / (self.scene_id + ".npz")
        trace_path.parent.mkdir(parents=True)
        np.savez_compressed(str(trace_path), **trace)

    def _snapshot(self):
        snapshot = {}
        for path in self.root.rglob("*"):
            if path.is_file():
                snapshot[str(path)] = (
                    path.stat().st_size,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
        return snapshot

    def test_index_load_and_scene_preparation_are_read_only(self):
        before = self._snapshot()
        index = DGN2kOutputIndex(self.output_root, self.asset_root)
        loaded = index.load(self.scene_id)
        builder = FakeHandBuilder()
        three_pose = prepare_three_pose_scene(
            loaded, builder, 0, stage="grasp", overlay=True
        )
        trace = prepare_trace_scene(
            loaded, builder, 0, 1, show_initial=True, show_final=True
        )
        after = self._snapshot()
        self.assertEqual(before, after)
        self.assertEqual(len(three_pose.hands), 3)
        self.assertEqual(len(trace.hands), 3)
        self.assertEqual(trace.contact_points.shape, (4, 3))
        self.assertIsNotNone(three_pose.table_mesh)
        self.assertAlmostEqual(
            float(three_pose.table_mesh.vertices[:4, 2].max()), 0.0
        )

    def test_exact_object_mesh_scale_pose_and_world_hand_transform(self):
        loaded = DGN2kOutputIndex(self.output_root, self.asset_root).load(self.scene_id)
        builder = FakeHandBuilder()
        geometry = prepare_trace_scene(loaded, builder, 0, 2)
        np.testing.assert_allclose(
            geometry.object_mesh.vertices,
            [[1.0, 2.0, 3.0], [1.5, 2.0, 3.0], [1.0, 2.5, 3.0]],
            atol=1e-7,
        )
        np.testing.assert_allclose(geometry.palm_pose_wxyz[:3], [1.2, 2.0, 3.0])
        self.assertEqual(geometry.diagnostics["accepted_count_cumulative"], 2)
        self.assertEqual(geometry.diagnostics["accepted_since_previous_checkpoint"], 1)
        self.assertAlmostEqual(
            geometry.diagnostics["synthesis_min_table_clearance"], 0.02
        )

    def test_three_pose_diagnostics_are_explicitly_full_hand_record_only(self):
        loaded = DGN2kOutputIndex(self.output_root, self.asset_root).load(self.scene_id)
        geometry = prepare_three_pose_scene(
            loaded, FakeHandBuilder(), 0, stage="grasp"
        )
        self.assertAlmostEqual(
            geometry.diagnostics["stage_diagnostic_min_table_clearance"], 0.012
        )
        self.assertAlmostEqual(
            geometry.diagnostics["trajectory_diagnostic_min_table_clearance"],
            0.01,
        )
        self.assertFalse(
            geometry.diagnostics[
                "trajectory_diagnostic_has_table_penetration"
            ]
        )
        self.assertEqual(geometry.diagnostics["initializer_attempts"], 1)

    def test_three_pose_viewer_keeps_raw_v3_outputs_read_only_compatible(self):
        grasp_path = self.output_root / "graspdata" / (self.scene_id + "_grasp.npy")
        raw_path = self.output_root / "raw" / (self.scene_id + ".npy")
        artifact = np.load(str(grasp_path), allow_pickle=True).item()
        artifact["robot_pose"][0, :, 0, 2] -= np.float32(0.08)
        np.save(str(grasp_path), artifact, allow_pickle=True)
        raw = np.load(str(raw_path), allow_pickle=True).item()
        raw["schema_version"] = "dexgraspnet.dgn2k.raw.v3"
        raw["export_contract"] = {
            "policy": "spatial_fixed_joint_delta_v2",
            "fixed_joint_delta": 0.1,
            "pregrasp_distance": 0.08,
            "trajectory_frames_per_segment": 2,
        }
        np.save(str(raw_path), raw, allow_pickle=True)

        loaded = DGN2kOutputIndex(self.output_root, self.asset_root).load(self.scene_id)
        geometry = prepare_three_pose_scene(
            loaded, FakeHandBuilder(), 0, stage="pregrasp"
        )
        self.assertAlmostEqual(
            geometry.diagnostics["trajectory_diagnostic_min_table_clearance"],
            0.01,
        )

    def test_trace_unavailable_is_explicit_and_three_pose_still_loads(self):
        trace_path = self.output_root / "trace" / (self.scene_id + ".npz")
        trace_path.unlink()
        loaded = DGN2kOutputIndex(self.output_root, self.asset_root).load(self.scene_id)
        self.assertIsNone(loaded.trace)
        prepare_three_pose_scene(loaded, FakeHandBuilder(), 0)
        with self.assertRaisesRegex(TraceUnavailableError, "unavailable"):
            prepare_trace_scene(loaded, FakeHandBuilder(), 0, 0)

    def test_trace_schema_requires_step_zero_final_and_finite_arrays(self):
        loaded = DGN2kOutputIndex(self.output_root, self.asset_root).load(self.scene_id)
        invalid_steps = dict(loaded.trace)
        invalid_steps["steps"] = np.array([1, 2, 3], dtype=np.int64)
        with self.assertRaisesRegex(TraceValidationError, "start at 0"):
            validate_trace(invalid_steps, candidate_count=2, n_contact=4)
        invalid_finite = dict(loaded.trace)
        invalid_finite["energy"] = invalid_finite["energy"].copy()
        invalid_finite["energy"][1, 0] = np.inf
        with self.assertRaisesRegex(TraceValidationError, "non-finite"):
            validate_trace(invalid_finite, candidate_count=2, n_contact=4)
        deprecated = dict(loaded.trace)
        deprecated["table_rejected_count_cumulative"] = np.zeros(
            (3, 2), dtype=np.int64
        )
        with self.assertRaisesRegex(TraceValidationError, "deprecated"):
            validate_trace(deprecated, candidate_count=2, n_contact=4)

    def test_missing_raw_artifact_reports_clear_error(self):
        raw_path = self.output_root / "raw" / (self.scene_id + ".npy")
        raw_path.unlink()
        index = DGN2kOutputIndex(self.output_root, self.asset_root)
        with self.assertRaisesRegex(VisualizerContractError, "missing its raw"):
            index.load(self.scene_id)

    def test_cpu_shadow_builder_uses_existing_dex_model(self):
        builder = ShadowHandMeshBuilder(GENERATION_ROOT)
        mesh, contacts = builder.build(
            np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            np.zeros(len(DEX_SHADOW_JOINT_NAMES)),
        )
        self.assertGreater(mesh.vertices.shape[0], 30000)
        self.assertGreater(mesh.faces.shape[0], 0)
        self.assertEqual(contacts.shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
