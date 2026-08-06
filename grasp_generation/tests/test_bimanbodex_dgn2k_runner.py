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


class BimanBODexDGN2kRunnerTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.candidate_count = 2
        self.config = {
            "generation": {
                "candidates_per_scene": self.candidate_count,
                "max_total_batch_size": 4,
                "seed": 7,
            },
            "output": {"max_output_gib": 1.0},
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
            "schema_version": "dexgraspnet.dgn2k.raw.v1",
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
        }
        return artifact, raw

    def run_with_results(self, indexed_records, results, failures=()):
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
                indexed_records, self.config, output_root, "cuda:0"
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


if __name__ == "__main__":
    unittest.main()
