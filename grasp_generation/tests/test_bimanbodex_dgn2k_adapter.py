"""CPU-only contract tests for the BimanBODex DGN2k adapter."""

from __future__ import absolute_import

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


GENERATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATION_ROOT))

from experiments.bimanbodex_dgn2k.contracts import (  # noqa: E402
    BENCH_SHADOW_JOINT_NAMES,
    BENCH_SHADOW_JOINT_LIMITS,
    DEX_SHADOW_JOINT_NAMES,
    bench_to_dex_joints,
    compose_world_hand_pose,
    dex_to_bench_joints,
    discover_scene_paths,
    fixed_joint_delta_v1,
    interpolate_bench_stages,
    is_official_scale,
    load_scene_record,
    make_bimanbodex_artifact,
    matrix_to_quaternion_wxyz,
    plane_world_to_object,
    quaternion_wxyz_to_matrix,
)
from scripts.generate_bimanbodex_dgn2k import load_config  # noqa: E402


class BimanBODexDGN2kContractTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.asset_root = self.root / "DGN_2k"
        self.scene_root = self.asset_root / "scene_cfg"
        self.object_id = "object_001"
        self.scene_id = self.object_id + "/tabletop_ur10e/scale003_pose000_0"
        self.scene_path = self.scene_root / (self.scene_id + ".npy")
        self.mesh_path = self.asset_root / "processed_data" / self.object_id / "mesh" / "simplified.obj"
        self.scene_path.parent.mkdir(parents=True)
        self.mesh_path.parent.mkdir(parents=True)
        self.mesh_path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
        config = {
            "scene_id": self.scene_id,
            "task": {"obj_name": self.object_id},
            "scene": {
                self.object_id: {
                    "type": "rigid_object",
                    "file_path": "../../../processed_data/{}/mesh/simplified.obj".format(self.object_id),
                    "scale": np.array([0.06, 0.06, 0.06]),
                    "pose": np.array([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]),
                },
                "table": {
                    "type": "plane",
                    "pose": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                    "size": np.array([0.0, 0.0, 1.0]),
                },
            },
        }
        np.save(str(self.scene_path), config, allow_pickle=True)

    def tearDown(self):
        self.temporary.cleanup()

    def test_scene_loader_preserves_exact_asset_contract(self):
        record = load_scene_record(self.scene_path, self.scene_root, "stored/scene_cfg")
        self.assertEqual(record.scene_id, self.scene_id)
        self.assertEqual(record.mesh_path, self.mesh_path.resolve())
        self.assertEqual(record.scale, 0.06)
        self.assertEqual(record.stored_scene_path, "stored/scene_cfg/" + self.scene_id + ".npy")
        self.assertEqual(len(record.mesh_sha256), 64)
        self.assertEqual(len(record.scene_sha256), 64)
        self.assertNotIn(str(self.root), json.dumps(record.to_manifest()))
        np.testing.assert_allclose(record.table_plane_world, [0.0, 0.0, 1.0, 0.0])
        np.testing.assert_allclose(record.table_plane_object, [0.0, 0.0, 1.0, 3.0])

    def test_scene_loader_rejects_anisotropic_scale(self):
        config = np.load(str(self.scene_path), allow_pickle=True).item()
        config["scene"][self.object_id]["scale"] = np.array([0.06, 0.07, 0.06])
        np.save(str(self.scene_path), config, allow_pickle=True)
        with self.assertRaisesRegex(ValueError, "isotropic"):
            load_scene_record(self.scene_path, self.scene_root, "stored/scene_cfg")

    def test_scene_loader_rejects_non_plane_table_geometry(self):
        config = np.load(str(self.scene_path), allow_pickle=True).item()
        config["scene"]["table"]["type"] = "cuboid"
        np.save(str(self.scene_path), config, allow_pickle=True)
        with self.assertRaisesRegex(ValueError, "type=plane"):
            load_scene_record(self.scene_path, self.scene_root, "stored/scene_cfg")

    def test_reference_union_maps_grasp_names_to_scenes(self):
        roots = [self.root / "right_two", self.root / "right_full"]
        relative_grasp = Path(self.object_id) / "tabletop_ur10e" / "scale003_pose000_0_grasp.npy"
        for root in roots:
            path = root / relative_grasp
            path.parent.mkdir(parents=True)
            np.save(str(path), {"reference": True}, allow_pickle=True)
        discovered = discover_scene_paths(self.scene_root, roots)
        self.assertEqual(discovered, [self.scene_path.resolve()])

    def test_shadow_mapping_applies_declared_signs_and_order(self):
        dex_values = np.zeros(len(DEX_SHADOW_JOINT_NAMES), dtype=np.float64)
        dex_values[DEX_SHADOW_JOINT_NAMES.index("robot0:THJ0")] = -0.4
        dex_values[DEX_SHADOW_JOINT_NAMES.index("robot0:FFJ3")] = 0.2
        dex_values[DEX_SHADOW_JOINT_NAMES.index("robot0:RFJ3")] = 0.15
        mapped = dex_to_bench_joints(dex_values)
        by_name = dict(zip(BENCH_SHADOW_JOINT_NAMES, mapped))
        self.assertAlmostEqual(by_name["rh_THJ1"], 0.4)
        self.assertAlmostEqual(by_name["rh_FFJ4"], -0.2)
        self.assertAlmostEqual(by_name["rh_RFJ4"], 0.15)

    def test_shadow_mapping_clips_soft_optimizer_limit_violations(self):
        dex_values = np.zeros(len(DEX_SHADOW_JOINT_NAMES), dtype=np.float64)
        dex_values[DEX_SHADOW_JOINT_NAMES.index("robot0:MFJ0")] = -0.0025
        mapped, clip_delta = dex_to_bench_joints(
            dex_values, return_clip_delta=True
        )
        index = BENCH_SHADOW_JOINT_NAMES.index("rh_MFJ1")
        self.assertEqual(mapped[index], 0.0)
        self.assertAlmostEqual(clip_delta[index], 0.0025)

    def test_shadow_mapping_round_trip_for_unclipped_values(self):
        bench_values = np.asarray(
            [
                0.5 * sum(BENCH_SHADOW_JOINT_LIMITS[name])
                for name in BENCH_SHADOW_JOINT_NAMES
            ]
        )
        dex_values = bench_to_dex_joints(bench_values)
        np.testing.assert_allclose(
            dex_to_bench_joints(dex_values), bench_values, rtol=0.0, atol=1e-8
        )

    def test_shadow_reverse_mapping_preserves_exported_clipped_values(self):
        dex_values = np.zeros(len(DEX_SHADOW_JOINT_NAMES), dtype=np.float64)
        dex_values[DEX_SHADOW_JOINT_NAMES.index("robot0:MFJ0")] = -0.01
        bench_values = dex_to_bench_joints(dex_values)
        recovered = bench_to_dex_joints(bench_values)
        round_trip = dex_to_bench_joints(recovered)
        np.testing.assert_array_equal(round_trip, bench_values)

    def test_world_hand_pose_uses_world_object_times_object_hand(self):
        half_angle = np.pi / 4.0
        object_pose = np.array([1.0, 0.0, 0.0, np.cos(half_angle), 0.0, 0.0, np.sin(half_angle)])
        object_hand = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        world_hand = compose_world_hand_pose(object_pose, object_hand)
        np.testing.assert_allclose(world_hand[:3], [1.0, 1.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(
            quaternion_wxyz_to_matrix(world_hand[3:]),
            quaternion_wxyz_to_matrix(object_pose[3:]),
            atol=1e-7,
        )

    def test_quaternion_matrix_round_trip(self):
        quaternion = np.array([0.5, -0.5, 0.5, -0.5])
        actual = matrix_to_quaternion_wxyz(quaternion_wxyz_to_matrix(quaternion))
        np.testing.assert_allclose(actual, quaternion, atol=1e-7)

    def test_fixed_joint_delta_only_changes_declared_joints_and_clamps(self):
        grasp = np.zeros(7 + len(BENCH_SHADOW_JOINT_NAMES), dtype=np.float64)
        grasp[:7] = [0.12, -0.34, 0.56, 0.5, -0.5, 0.5, -0.5]
        f_index = 7 + BENCH_SHADOW_JOINT_NAMES.index("rh_FFJ1")
        unchanged_index = 7 + BENCH_SHADOW_JOINT_NAMES.index("rh_FFJ4")
        stages = fixed_joint_delta_v1(grasp)
        self.assertEqual(stages.shape, (3, 29))
        self.assertEqual(stages[0, f_index], 0.0)
        self.assertAlmostEqual(stages[2, f_index], 0.1)
        np.testing.assert_array_equal(stages[:, unchanged_index], 0.0)
        np.testing.assert_array_equal(stages[:, :7], np.tile(grasp[:7], (3, 1)))

    def test_interpolation_preserves_fixed_wrist_at_every_frame(self):
        grasp = np.zeros(7 + len(BENCH_SHADOW_JOINT_NAMES), dtype=np.float64)
        grasp[:7] = [0.12, -0.34, 0.56, 0.5, -0.5, 0.5, -0.5]
        stages = fixed_joint_delta_v1(grasp)
        frames, stage_indices = interpolate_bench_stages(stages, frames_per_segment=3)
        self.assertEqual(frames.shape, (5, 29))
        self.assertEqual(stage_indices, (0, 2, 4))
        np.testing.assert_array_equal(frames[list(stage_indices)], stages)
        np.testing.assert_array_equal(
            frames[:, :7], np.tile(grasp[:7], (len(frames), 1))
        )

    def test_world_plane_transform_does_not_apply_object_scale(self):
        half_angle = np.pi / 4.0
        object_pose = np.array(
            [1.0, 2.0, 3.0, np.cos(half_angle), 0.0, np.sin(half_angle), 0.0]
        )
        plane_object = plane_world_to_object(
            [0.0, 0.0, 1.0, 0.0], object_pose
        )
        np.testing.assert_allclose(plane_object, [-1.0, 0.0, 0.0, 3.0], atol=1e-7)

    def test_artifact_shape_and_joint_contract(self):
        candidates = np.zeros((20, 3, 29), dtype=np.float32)
        artifact = make_bimanbodex_artifact(candidates, "stored/scene.npy")
        self.assertEqual(artifact["robot_pose"].shape, (1, 20, 3, 29))
        self.assertEqual(artifact["robot_pose"].dtype, np.float32)
        self.assertEqual(artifact["joint_names"], list(BENCH_SHADOW_JOINT_NAMES))
        self.assertEqual(artifact["scene_path"], ["stored/scene.npy"])

    def test_artifact_rejects_nonfinite_candidate(self):
        candidates = np.zeros((20, 3, 29), dtype=np.float32)
        candidates[3, 1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            make_bimanbodex_artifact(candidates, "stored/scene.npy")

    def test_pose_transform_rejects_nonfinite_input(self):
        object_pose = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        hand_pose = np.array([np.inf, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            compose_world_hand_pose(object_pose, hand_pose)

    def test_official_scale_slice_is_inclusive(self):
        self.assertFalse(is_official_scale(0.059))
        self.assertTrue(is_official_scale(0.06))
        self.assertTrue(is_official_scale(0.15))
        self.assertFalse(is_official_scale(0.151))

    def test_checked_in_config_matches_upstream_defaults(self):
        config_path = GENERATION_ROOT / "configs" / "bimanbodex_dgn2k_default.json"
        config = load_config(config_path)
        self.assertEqual(config["generation"]["candidates_per_scene"], 20)
        self.assertEqual(config["generation"]["n_contact"], 4)
        self.assertEqual(config["generation"]["seed"], 1)
        self.assertEqual(config["optimizer"]["n_iter"], 6000)
        self.assertEqual(config["optimizer"]["switch_possibility"], 0.5)
        self.assertEqual(config["optimizer"]["mu"], 0.98)
        self.assertEqual(config["optimizer"]["step_size"], 0.005)
        self.assertEqual(config["optimizer"]["w_dis"], 100.0)
        self.assertEqual(config["optimizer"]["w_pen"], 100.0)
        self.assertEqual(config["optimizer"]["w_spen"], 10.0)
        self.assertEqual(config["optimizer"]["w_joints"], 1.0)
        self.assertEqual(config["optimizer"]["w_tpen"], 40.0)
        self.assertEqual(config["schema_version"], "dexgraspnet.dgn2k.config.v4")
        self.assertEqual(config["initialization"]["angle_upper"], np.pi / 4.0)
        self.assertEqual(config["initialization"]["max_retries"], 1024)
        self.assertEqual(config["table"]["geometry"], "infinite_plane")
        self.assertTrue(config["table"]["enabled"])
        self.assertEqual(config["table"]["synthesis_policy"], "upstream_table_v1")
        self.assertEqual(
            config["table"]["diagnostics_policy"],
            "full_hand_proxy_record_only",
        )
        self.assertNotIn("clearance_margin", config["table"])
        self.assertNotIn("optimization_hard_clearance", config["table"])
        self.assertNotIn("surface_samples", config["table"])
        self.assertEqual(config["export"]["policy"], "fixed_joint_delta_v1")
        self.assertNotIn("pregrasp_distance", config["export"])
        self.assertEqual(config["trace"], {"enabled": False, "cadence": 100})

    def test_cli_config_loader_rejects_fixed_wrist_predecessor_schema(self):
        config_path = self.root / "legacy_config.json"
        config_path.write_text(
            json.dumps({"schema_version": "dexgraspnet.dgn2k.config.v3"}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "unsupported config schema_version"):
            load_config(config_path)


if __name__ == "__main__":
    unittest.main()
