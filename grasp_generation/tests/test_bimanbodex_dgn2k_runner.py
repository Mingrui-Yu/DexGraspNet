"""CPU-only runner and output contract tests for the DGN2k adapter."""

from __future__ import absolute_import

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


GENERATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATION_ROOT))

from experiments.bimanbodex_dgn2k.contracts import (  # noqa: E402
    BENCH_SHADOW_JOINT_NAMES,
    DEX_SHADOW_JOINT_NAMES,
    SceneRecord,
    make_bench_candidate,
    make_bimanbodex_artifact,
)
from experiments.bimanbodex_dgn2k import runner  # noqa: E402
from experiments.bimanbodex_dgn2k.trace import (  # noqa: E402
    OptimizationTraceRecorder,
    TRACE_SCHEMA_VERSION,
    validate_trace,
)


class BimanBODexDGN2kRunnerTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.candidate_count = 2
        self.config = {
            "schema_version": "dexgraspnet.dgn2k.config.v4",
            "generation": {
                "candidates_per_scene": self.candidate_count,
                "max_total_batch_size": 4,
                "seed": 7,
            },
            "output": {"max_output_gib": 1.0},
            "export": {
                "policy": "fixed_joint_delta_v1",
                "fixed_joint_delta": 0.1,
                "trajectory_frames_per_segment": 3,
            },
        }

    def tearDown(self):
        self.temporary.cleanup()

    def make_record(self, index):
        object_id = "object_{:03d}".format(index)
        scene_id = object_id + "/tabletop_ur10e/scale006_pose000_0"
        return SceneRecord(
            scene_id=scene_id,
            scene_path=self.root / "scene_cfg" / (scene_id + ".npy"),
            stored_scene_path="src/curobo/content/assets/object/DGN_2k/scene_cfg/" + scene_id + ".npy",
            object_id=object_id,
            mesh_path=self.root / "processed_data" / object_id / "mesh" / "simplified.obj",
            scale=0.06,
            object_pose_wxyz=np.array(
                [0.25, -0.5, 0.75, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
            ),
            table_plane_world=np.array([0.0, 0.0, 1.0, 0.0]),
            table_plane_object=np.array([0.0, 0.0, 1.0, 0.75]),
            scene_sha256="1" * 64,
            mesh_sha256="2" * 64,
        )

    def make_outputs(self, record):
        candidates = []
        hand_poses = []
        bench_joints = []
        clip_deltas = []
        dex_joints = []
        for candidate_index in range(self.candidate_count):
            hand_pose = np.array(
                [0.01 * candidate_index, 0.02, 0.03, 1.0, 0.0, 0.0, 0.0],
                dtype=np.float64,
            )
            joints = np.zeros(len(DEX_SHADOW_JOINT_NAMES), dtype=np.float64)
            stages, metadata = make_bench_candidate(
                record.object_pose_wxyz,
                hand_pose,
                joints,
                return_metadata=True,
            )
            candidates.append(stages)
            hand_poses.append(hand_pose)
            dex_joints.append(joints)
            bench_joints.append(metadata["bench_grasp_joint_values"])
            clip_deltas.append(metadata["bench_joint_limit_clip_delta"])

        artifact = make_bimanbodex_artifact(candidates, record.stored_scene_path)
        raw = {
            "schema_version": "dexgraspnet.dgn2k.raw.v4",
            "scene_id": record.scene_id,
            "scale": record.scale,
            "dex_joint_names": list(DEX_SHADOW_JOINT_NAMES),
            "hand_pose_object_wxyz": np.asarray(hand_poses, dtype=np.float32),
            "initial_hand_pose_object_wxyz": np.asarray(hand_poses, dtype=np.float32),
            "dex_joint_values": np.asarray(dex_joints, dtype=np.float32),
            "initial_dex_joint_values": np.asarray(dex_joints, dtype=np.float32),
            "bench_grasp_joint_values": np.asarray(bench_joints, dtype=np.float32),
            "bench_joint_limit_clip_delta": np.asarray(clip_deltas, dtype=np.float32),
            "energy_terms": {
                name: np.arange(self.candidate_count, dtype=np.float32)
                for name in runner.ENERGY_NAMES
            },
            "table_contract": {
                "enabled": False,
                "geometry": "disabled",
                "synthesis_policy": "disabled",
                "diagnostics_policy": "disabled",
                "hard_clearance": -1.0,
                "export_penetration_policy": "disabled",
                "palm_proxy": None,
            },
            "table_plane_world": record.table_plane_world.astype(np.float32),
            "table_plane_object": record.table_plane_object.astype(np.float32),
            "optimizer_synthesis_min_table_clearance": np.zeros(
                self.candidate_count, dtype=np.float32
            ),
            "optimizer_diagnostic_min_table_clearance": np.zeros(
                self.candidate_count, dtype=np.float32
            ),
            "trajectory_diagnostic_min_table_clearance": np.zeros(
                self.candidate_count, dtype=np.float32
            ),
            "stage_diagnostic_min_table_clearance": np.zeros(
                (self.candidate_count, 3), dtype=np.float32
            ),
            "trajectory_diagnostic_table_clearance": np.zeros(
                (self.candidate_count, 5), dtype=np.float32
            ),
            "trajectory_diagnostic_has_table_penetration": np.zeros(
                self.candidate_count, dtype=np.bool_
            ),
            "trajectory_diagnostic_frame_has_table_penetration": np.zeros(
                (self.candidate_count, 5), dtype=np.bool_
            ),
            "initializer": {
                "attempts": np.ones(self.candidate_count, dtype=np.int32),
                "lift_distance": np.zeros(self.candidate_count, dtype=np.float32),
                "rejection_counts": {},
            },
            "export_contract": {
                "policy": "fixed_joint_delta_v1",
                "fixed_joint_delta": 0.1,
                "trajectory_frames_per_segment": 3,
            },
        }
        return artifact, raw

    def run_with_results(self, indexed_records, results, failures=(), config=None):
        output_root = self.root / "run"
        repository = {
            "commit": "a" * 40,
            "branch": "benchmark/bimanbodex-dgn2k",
            "dirty": False,
            "dirty_paths": [],
        }
        with mock.patch.object(runner, "git_state", return_value=repository), mock.patch.object(
            runner, "validate_runtime_dependencies", return_value={"python": "test"}
        ), mock.patch.object(
            runner, "synthesize_group", return_value=(results, list(failures))
        ):
            manifest = runner.run_generation(
                indexed_records, config or self.config, output_root, "cuda:0"
            )
        return output_root, manifest

    def test_validate_scene_outputs_accepts_complete_finite_contract(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        runner.validate_scene_outputs(
            record, artifact, raw, self.candidate_count
        )

    def test_validate_scene_outputs_reports_nonfinite_candidate_index(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        raw["energy_terms"]["E_pen"][1] = np.inf
        with self.assertRaises(runner.SceneOutputValidationError) as context:
            runner.validate_scene_outputs(
                record, artifact, raw, self.candidate_count
            )
        self.assertEqual(context.exception.invalid_candidate_indices, (1,))
        self.assertIn("raw.energy_terms.E_pen", str(context.exception))

    def test_validate_scene_outputs_uses_artifact_candidate_axis(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        artifact["robot_pose"][0, 1, 1, 0] = np.nan
        with self.assertRaises(runner.SceneOutputValidationError) as context:
            runner.validate_scene_outputs(
                record, artifact, raw, self.candidate_count
            )
        self.assertEqual(context.exception.invalid_candidate_indices, (1,))

    def test_validate_scene_outputs_rejects_pregrasp_wrist_motion(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        artifact["robot_pose"][0, 1, 0, 0] += np.float32(0.08)
        with self.assertRaisesRegex(
            runner.SceneOutputValidationError,
            "pregrasp and grasp wrist poses must be exactly identical",
        ):
            runner.validate_scene_outputs(
                record, artifact, raw, self.candidate_count
            )

    def test_validate_scene_outputs_rejects_squeeze_wrist_motion(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        artifact["robot_pose"][0, 0, 2, 3] *= np.float32(-1.0)
        with self.assertRaisesRegex(
            runner.SceneOutputValidationError,
            "grasp and squeeze wrist poses must be exactly identical",
        ):
            runner.validate_scene_outputs(
                record, artifact, raw, self.candidate_count
            )

    def test_run_generation_isolates_invalid_scene_and_preserves_denominator(self):
        valid_record = self.make_record(1)
        invalid_record = self.make_record(2)
        valid_artifact, valid_raw = self.make_outputs(valid_record)
        invalid_artifact, invalid_raw = self.make_outputs(invalid_record)
        invalid_raw["energy_terms"]["energy"][1] = np.nan

        output_root, manifest = self.run_with_results(
            [(0, valid_record), (1, invalid_record)],
            [
                (valid_record, valid_artifact, valid_raw),
                (invalid_record, invalid_artifact, invalid_raw),
            ],
        )

        self.assertEqual(manifest["status"], "completed_with_failures")
        self.assertEqual(manifest["candidate_count"], 4)
        self.assertEqual(manifest["completed_candidate_count"], 2)
        self.assertEqual(manifest["failed_candidate_count"], 2)
        self.assertEqual(len(manifest["completed_scenes"]), 1)
        self.assertEqual(len(manifest["failures"]), 1)
        failure = manifest["failures"][0]
        self.assertEqual(failure["scene_id"], invalid_record.scene_id)
        self.assertEqual(failure["stage"], "output_validation_or_write")
        self.assertEqual(failure["candidate_count"], 2)
        self.assertEqual(failure["invalid_candidate_indices"], [1])

        valid_grasp, valid_raw_path = runner._artifact_paths(
            output_root, valid_record.scene_id
        )
        invalid_grasp, invalid_raw_path = runner._artifact_paths(
            output_root, invalid_record.scene_id
        )
        self.assertTrue(valid_grasp.is_file())
        self.assertTrue(valid_raw_path.is_file())
        self.assertFalse(invalid_grasp.exists())
        self.assertFalse(invalid_raw_path.exists())
        self.assertEqual(list(output_root.rglob("*.tmp")), [])

        stored_manifest = json.loads(
            (output_root / "run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(stored_manifest["candidate_count"], 4)
        failure_manifest = json.loads(
            (output_root / "failure_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(failure_manifest["failure_count"], 1)
        self.assertEqual(failure_manifest["failed_candidate_count"], 2)

    def test_run_generation_aggregates_recorded_table_penetration(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        raw["table_contract"].update(
            {
                "enabled": True,
                "geometry": "infinite_plane",
                "synthesis_policy": "upstream_table_v1",
                "diagnostics_policy": "full_hand_proxy_record_only",
                "hard_clearance": 0.0,
                "export_penetration_policy": "record_only",
            }
        )
        raw["initializer"]["rejection_counts"] = {
            "angle_above_limit": np.zeros(self.candidate_count, dtype=np.int32)
        }
        raw["trajectory_diagnostic_table_clearance"][0, 2] = -0.01
        raw["trajectory_diagnostic_min_table_clearance"][0] = -0.01
        raw["stage_diagnostic_min_table_clearance"][0, 1] = -0.01
        raw["trajectory_diagnostic_frame_has_table_penetration"][0, 2] = True
        raw["trajectory_diagnostic_has_table_penetration"][0] = True
        config_path = GENERATION_ROOT / "configs" / "bimanbodex_dgn2k_default.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["generation"]["candidates_per_scene"] = self.candidate_count
        config["generation"]["max_total_batch_size"] = self.candidate_count
        config["output"]["max_output_gib"] = 1.0

        _, manifest = self.run_with_results(
            [(0, record)], [(record, artifact, raw)], config=config
        )

        self.assertEqual(manifest["status"], "completed")
        statistics = manifest["table_statistics"]
        self.assertEqual(statistics["export_diagnostic_penetrating_scene_count"], 1)
        self.assertEqual(
            statistics["export_diagnostic_penetrating_candidate_count"], 1
        )
        self.assertEqual(statistics["export_diagnostic_penetrating_frame_count"], 1)
        self.assertEqual(statistics["export_diagnostic_checked_frame_count"], 10)

    def test_run_generation_records_group_failure_for_every_requested_scene(self):
        records = [self.make_record(1), self.make_record(2)]
        output_root = self.root / "run"
        repository = {
            "commit": "a" * 40,
            "branch": "benchmark/bimanbodex-dgn2k",
            "dirty": False,
            "dirty_paths": [],
        }
        with mock.patch.object(runner, "git_state", return_value=repository), mock.patch.object(
            runner, "validate_runtime_dependencies", return_value={"python": "test"}
        ), mock.patch.object(
            runner, "synthesize_group", side_effect=RuntimeError("optimizer failed")
        ):
            manifest = runner.run_generation(
                list(enumerate(records)), self.config, output_root, "cuda:0"
            )

        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["candidate_count"], 4)
        self.assertEqual(manifest["completed_candidate_count"], 0)
        self.assertEqual(manifest["failed_candidate_count"], 4)
        self.assertEqual([failure["stage"] for failure in manifest["failures"]], [
            "synthesis", "synthesis"
        ])

    def test_scene_pair_write_removes_partial_outputs_on_error(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        grasp_path, raw_path = runner._artifact_paths(self.root / "run", record.scene_id)

        def failing_write(path, value):
            del value
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"partial")
            if path == grasp_path:
                raise OSError("simulated write failure")

        with mock.patch.object(runner, "_atomic_numpy", side_effect=failing_write):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                runner._write_scene_outputs(grasp_path, raw_path, artifact, raw)
        self.assertFalse(grasp_path.exists())
        self.assertFalse(raw_path.exists())

    def test_scene_trace_write_removes_all_partial_outputs_on_error(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        grasp_path, raw_path = runner._artifact_paths(self.root / "run", record.scene_id)
        trace_path = runner._trace_path(self.root / "run", record.scene_id)
        trace = {"schema_version": np.asarray(TRACE_SCHEMA_VERSION)}

        def failing_trace_write(path, value):
            del value
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"partial")
            raise OSError("simulated trace write failure")

        with mock.patch.object(runner, "_atomic_npz", side_effect=failing_trace_write):
            with self.assertRaisesRegex(OSError, "simulated trace write failure"):
                runner._write_scene_outputs(
                    grasp_path,
                    raw_path,
                    artifact,
                    raw,
                    trace_path=trace_path,
                    trace=trace,
                )
        self.assertFalse(grasp_path.exists())
        self.assertFalse(raw_path.exists())
        self.assertFalse(trace_path.exists())

    def test_trace_recorder_captures_post_accept_rollback_state(self):
        import torch

        class FakeHandModel:
            def __init__(self):
                pose = torch.zeros((2, 31), dtype=torch.float32)
                pose[:, 3] = 1.0
                pose[:, 7] = 1.0
                self.hand_pose = pose.requires_grad_(True)
                self.contact_point_indices = torch.zeros((2, 4), dtype=torch.long)
                self.last_table_synthesis_min_clearance = torch.zeros(2)

        class FakeOptimizer:
            def __init__(self, hand_model):
                self.hand_model = hand_model
                self.starting_temperature = torch.tensor(3.0)
                self.step_size = torch.tensor(0.25)
                self.old_pose = None
                self.old_contacts = None

            def try_step(self):
                self.old_pose = self.hand_model.hand_pose.detach().clone()
                self.old_contacts = self.hand_model.contact_point_indices.clone()
                proposal = self.old_pose.clone()
                proposal[:, 0] += 1.0
                self.hand_model.hand_pose = proposal.requires_grad_(True)
                self.hand_model.contact_point_indices = self.old_contacts + 1
                return self.step_size

            def zero_grad(self):
                if self.hand_model.hand_pose.grad is not None:
                    self.hand_model.hand_pose.grad.zero_()

            def accept_step(self, energy, new_energy):
                del energy, new_energy
                accept = torch.tensor([True, False])
                reject = ~accept
                self.hand_model.hand_pose[reject] = self.old_pose[reject]
                self.hand_model.contact_point_indices[reject] = self.old_contacts[reject]
                return accept, torch.tensor(2.0)

        def fake_energy(hand_model, object_model, verbose=True, **weights):
            del object_model, verbose, weights
            total = hand_model.hand_pose[:, 0].square()
            hand_model.last_table_synthesis_min_clearance = (
                hand_model.hand_pose[:, 0].detach().clone()
            )
            return (total,) + tuple(total * float(index) for index in range(1, 7))

        hand_model = FakeHandModel()
        optimizer = FakeOptimizer(hand_model)
        energies, synthesis_clearance, trace = runner._optimize_hand_model(
            hand_model,
            object(),
            optimizer,
            fake_energy,
            {},
            1,
            {"enabled": True, "cadence": 1},
            torch,
        )
        validate_trace(trace, candidate_count=2, n_contact=4, expected_n_iter=1)
        np.testing.assert_array_equal(trace["steps"], [0, 1])
        np.testing.assert_allclose(trace["hand_pose_object_rot6d"][-1, :, 0], [1.0, 0.0])
        np.testing.assert_array_equal(
            trace["contact_point_indices"][-1, :, 0], [1, 0]
        )
        np.testing.assert_array_equal(
            trace["accepted_count_cumulative"][-1], [1, 0]
        )
        np.testing.assert_allclose(energies[0].detach().cpu().numpy(), [1.0, 0.0])
        np.testing.assert_allclose(
            synthesis_clearance.detach().cpu().numpy(), [1.0, 0.0]
        )
        np.testing.assert_allclose(
            trace["synthesis_min_table_clearance"][-1], [1.0, 0.0]
        )

    def test_trace_config_rejects_every_step_for_multiple_scenes(self):
        config = copy.deepcopy(self.config)
        config["optimizer"] = {"n_iter": 2}
        config["generation"]["n_contact"] = 4
        config["trace"] = {"enabled": True, "cadence": 1}
        output_root = self.root / "trace_run"
        with self.assertRaisesRegex(ValueError, "single scene"):
            runner.run_generation(
                [(0, self.make_record(1)), (1, self.make_record(2))],
                config,
                output_root,
                "cuda:0",
            )
        self.assertFalse(output_root.exists())

    def test_run_generation_rejects_existing_output_root_before_runtime_checks(self):
        output_root = self.root / "existing"
        output_root.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            runner.run_generation([], self.config, output_root, "cuda:0")

    def test_run_generation_rejects_invalid_config_without_creating_output_root(self):
        output_root = self.root / "invalid_config"
        invalid_config = copy.deepcopy(self.config)
        invalid_config["generation"]["max_total_batch_size"] = 1
        with mock.patch.object(runner, "git_state") as git_state:
            with self.assertRaisesRegex(ValueError, "fit at least one scene"):
                runner.run_generation([], invalid_config, output_root, "cuda:0")
        git_state.assert_not_called()
        self.assertFalse(output_root.exists())

    def test_export_config_rejects_spatial_pregrasp_policy_and_distance(self):
        spatial_policy = copy.deepcopy(self.config)
        spatial_policy["export"]["policy"] = "spatial_fixed_joint_delta_v2"
        with self.assertRaisesRegex(ValueError, "fixed_joint_delta_v1"):
            runner._validate_run_config(spatial_policy)

        spatial_distance = copy.deepcopy(self.config)
        spatial_distance["export"]["pregrasp_distance"] = 0.08
        with self.assertRaisesRegex(ValueError, "fixed-wrist contract"):
            runner._validate_run_config(spatial_distance)

    def test_validate_scene_outputs_accepts_recorded_table_penetration(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        raw["table_contract"].update(
            {
                "enabled": True,
                "geometry": "infinite_plane",
                "synthesis_policy": "upstream_table_v1",
                "diagnostics_policy": "full_hand_proxy_record_only",
                "hard_clearance": 0.0,
                "export_penetration_policy": "record_only",
            }
        )
        raw["initializer"]["rejection_counts"] = {
            "angle_above_limit": np.zeros(self.candidate_count, dtype=np.int32)
        }
        raw["trajectory_diagnostic_table_clearance"][0, 2] = -0.01
        raw["trajectory_diagnostic_min_table_clearance"][0] = -0.01
        raw["stage_diagnostic_min_table_clearance"][0, 1] = -0.01
        raw["trajectory_diagnostic_frame_has_table_penetration"][0, 2] = True
        raw["trajectory_diagnostic_has_table_penetration"][0] = True
        runner.validate_scene_outputs(record, artifact, raw, self.candidate_count)

    def test_validate_scene_outputs_rejects_inconsistent_penetration_flags(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        raw["table_contract"].update(
            {
                "enabled": True,
                "geometry": "infinite_plane",
                "synthesis_policy": "upstream_table_v1",
                "diagnostics_policy": "full_hand_proxy_record_only",
                "hard_clearance": 0.0,
                "export_penetration_policy": "record_only",
            }
        )
        raw["initializer"]["rejection_counts"] = {
            "angle_above_limit": np.zeros(self.candidate_count, dtype=np.int32)
        }
        raw["trajectory_diagnostic_has_table_penetration"][0] = True
        with self.assertRaisesRegex(
            runner.SceneOutputValidationError, "penetration flags"
        ):
            runner.validate_scene_outputs(record, artifact, raw, self.candidate_count)

    def test_table_config_requires_record_only_export_policy(self):
        config_path = GENERATION_ROOT / "configs" / "bimanbodex_dgn2k_default.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["table"]["export_penetration_policy"] = "reject"
        with self.assertRaisesRegex(ValueError, "must be record_only"):
            runner._validate_run_config(config)

    def test_table_config_requires_versioned_synthesis_and_diagnostic_policies(self):
        config_path = GENERATION_ROOT / "configs" / "bimanbodex_dgn2k_default.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        invalid_synthesis = copy.deepcopy(config)
        invalid_synthesis["table"]["synthesis_policy"] = "sampled_margin_v2"
        with self.assertRaisesRegex(ValueError, "must be upstream_table_v1"):
            runner._validate_run_config(invalid_synthesis)
        invalid_diagnostics = copy.deepcopy(config)
        invalid_diagnostics["table"]["diagnostics_policy"] = "reject"
        with self.assertRaisesRegex(
            ValueError, "must be full_hand_proxy_record_only"
        ):
            runner._validate_run_config(invalid_diagnostics)

    def test_table_config_requires_upstream_angle_and_positive_retry_guard(self):
        config_path = GENERATION_ROOT / "configs" / "bimanbodex_dgn2k_default.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        invalid_angle = copy.deepcopy(config)
        invalid_angle["initialization"]["angle_upper"] = 0.0
        with self.assertRaisesRegex(ValueError, "greater than 0.0"):
            runner._validate_run_config(invalid_angle)
        invalid_retries = copy.deepcopy(config)
        invalid_retries["initialization"]["max_retries"] = 0
        with self.assertRaisesRegex(ValueError, "positive integer"):
            runner._validate_run_config(invalid_retries)

    def test_config_v4_rejects_legacy_tabletop_synthesis_knobs(self):
        config_path = GENERATION_ROOT / "configs" / "bimanbodex_dgn2k_default.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        legacy_initializer = copy.deepcopy(config)
        legacy_initializer["initialization"]["minimum_clearance"] = 0.01
        with self.assertRaisesRegex(ValueError, "legacy tabletop initializer"):
            runner._validate_run_config(legacy_initializer)
        legacy_table = copy.deepcopy(config)
        legacy_table["table"]["clearance_margin"] = 0.005
        with self.assertRaisesRegex(ValueError, "legacy tabletop synthesis"):
            runner._validate_run_config(legacy_table)

    def test_raw_v4_rejects_nonzero_initializer_lift(self):
        record = self.make_record(1)
        artifact, raw = self.make_outputs(record)
        raw["table_contract"].update(
            {
                "enabled": True,
                "geometry": "infinite_plane",
                "synthesis_policy": "upstream_table_v1",
                "diagnostics_policy": "full_hand_proxy_record_only",
                "hard_clearance": 0.0,
                "export_penetration_policy": "record_only",
            }
        )
        raw["initializer"]["rejection_counts"] = {
            "angle_above_limit": np.zeros(self.candidate_count, dtype=np.int32)
        }
        raw["initializer"]["lift_distance"][0] = 0.01
        with self.assertRaisesRegex(
            runner.SceneOutputValidationError, "lift_distance must be zero"
        ):
            runner.validate_scene_outputs(record, artifact, raw, self.candidate_count)


if __name__ == "__main__":
    unittest.main()
