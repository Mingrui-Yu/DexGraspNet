"""CPU-only upstream table parity and record-only diagnostic tests."""

from __future__ import absolute_import

import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
import torch


GENERATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATION_ROOT))

from experiments.bimanbodex_dgn2k import runner  # noqa: E402
from experiments.bimanbodex_dgn2k.contracts import (  # noqa: E402
    BENCH_SHADOW_JOINT_NAMES,
    spatial_fixed_joint_delta_v2,
)
from utils import initializations  # noqa: E402
from utils.hand_model import (  # noqa: E402
    HandModel,
    UPSTREAM_TABLE_EXCLUDED_LINKS,
)
from utils.initializations import (  # noqa: E402
    TableInitializationError,
    initialize_table_top,
    table_top_angle_acceptance,
)
from utils.optimizer import Annealing  # noqa: E402


class _IdentityTransform:
    def transform_points(self, points):
        return points


class _FakeNearest:
    def on_surface(self, points):
        closest = np.asarray(points).copy()
        closest[:, 2] += 1.0
        return closest, None, None


class _FakeMesh:
    def __init__(self, vertices=None, faces=None):
        self.vertices = np.asarray(
            vertices
            if vertices is not None
            else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.faces = np.asarray(
            faces if faces is not None else [[0, 1, 2]], dtype=np.int64
        )
        self.nearest = _FakeNearest()

    @property
    def convex_hull(self):
        return self

    def remove_degenerate_faces(self):
        return np.arange(self.faces.shape[0])


class _FakeTrajectoryHand:
    device = torch.device("cpu")

    def set_parameters(self, hand_pose, contact_point_indices=None):
        del contact_point_indices
        self.hand_pose = hand_pose

    def table_min_clearance(self, plane_parameters):
        return (
            self.hand_pose[:, :3] * plane_parameters[:, :3]
        ).sum(dim=1) + plane_parameters[:, 3]


class _FakeChain:
    def forward_kinematics(self, joint_values):
        del joint_values
        return {}


class TabletopContractTest(unittest.TestCase):
    def test_upstream_table_link_exclusion_list_is_exact(self):
        self.assertEqual(
            UPSTREAM_TABLE_EXCLUDED_LINKS,
            frozenset(
                {
                    "robot0:forearm",
                    "robot0:wrist_child",
                    "robot0:ffknuckle_child",
                    "robot0:mfknuckle_child",
                    "robot0:rfknuckle_child",
                    "robot0:lfknuckle_child",
                    "robot0:thbase_child",
                    "robot0:thhub_child",
                }
            ),
        )

    def test_initializer_acceptance_is_strict_upstream_root_angle_only(self):
        translations = torch.tensor(
            [
                [0.0, 0.0, 2.0],
                [0.5, 0.0, 2.0],
                [1.0, 0.0, 2.0],
                [2.0, 0.0, 2.0],
            ],
            dtype=torch.float64,
        )
        planes = torch.tensor(
            [[0.0, 0.0, 1.0, -1.0]] * 4, dtype=torch.float64
        )
        accepted, angles = table_top_angle_acceptance(
            translations, planes, np.pi / 4.0
        )
        np.testing.assert_array_equal(
            accepted.numpy(), [True, True, False, False]
        )
        np.testing.assert_allclose(
            angles.numpy(),
            [0.0, np.arctan(0.5), np.pi / 4.0, np.arctan(2.0)],
            rtol=0.0,
            atol=1e-7,
        )

    def test_initializer_retry_exhaustion_is_bounded_and_explicit(self):
        class FakeHand:
            device = torch.device("cpu")
            n_dofs = 22
            n_contact_candidates = 4
            joints_lower = -torch.ones(22)
            joints_upper = torch.ones(22)

            def set_parameters(self, hand_pose, contact_point_indices=None):
                raise AssertionError("unresolved initialization must not set the hand")

        object_model = Namespace(
            table_plane_object_tensor=torch.tensor(
                [[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32
            ),
            object_mesh_list=[_FakeMesh()],
            object_scale_tensor=torch.ones((1, 1), dtype=torch.float32),
            batch_size_each=1,
        )
        args = Namespace(
            max_retries=2,
            angle_upper=np.pi / 4.0,
            jitter_strength=0.1,
            distance_lower=0.2,
            distance_upper=0.3,
            theta_lower=-np.pi / 6.0,
            theta_upper=np.pi / 6.0,
            n_contact=4,
        )
        dense = torch.tensor(
            [[[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]], dtype=torch.float32
        )
        def rejected(translation, planes, angle):
            del planes, angle
            return (
                torch.zeros(translation.shape[0], dtype=torch.bool),
                torch.full((translation.shape[0],), np.pi / 2.0),
            )
        with mock.patch.object(initializations.tm, "Trimesh", _FakeMesh), mock.patch.object(
            initializations.pytorch3d.structures, "Meshes", return_value=object()
        ), mock.patch.object(
            initializations.pytorch3d.ops,
            "sample_points_from_meshes",
            return_value=dense,
        ), mock.patch.object(
            initializations.pytorch3d.ops,
            "sample_farthest_points",
            side_effect=lambda cloud, K, **kwargs: (cloud[:, :K], None),
        ), mock.patch.object(
            initializations, "table_top_angle_acceptance", side_effect=rejected
        ):
            with self.assertRaises(TableInitializationError) as context:
                initialize_table_top(FakeHand(), object_model, args)
        self.assertEqual(context.exception.unresolved_indices, (0,))
        self.assertEqual(
            context.exception.rejection_counts, {"angle_above_limit": 2}
        )

    def test_upstream_l1_energy_matches_reference_links_and_gradient(self):
        hand = HandModel.__new__(HandModel)
        hand.device = torch.device("cpu")
        hand.global_translation = torch.tensor(
            [[0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True
        )
        hand.global_rotation = torch.eye(3, dtype=torch.float32).unsqueeze(0)
        penetrating_vertices = torch.tensor(
            [[0.0, 0.0, -0.02], [0.0, 0.0, 0.03]], dtype=torch.float32
        )
        above_vertices = torch.tensor(
            [[0.0, 0.0, 0.04], [0.0, 0.0, 0.06]], dtype=torch.float32
        )
        hand.mesh = {
            "penetrating_mesh": {
                "vertices": penetrating_vertices,
                "table_capsules": [],
            },
            "capsule": {
                "vertices": torch.tensor([[0.0, 0.0, 0.0]]),
                "geom_param": (0.01, 0.05),
                "table_capsules": [
                    {
                        "endpoints": torch.tensor(
                            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]]
                        ),
                        "radius": 0.01,
                    }
                ],
            },
            "above_mesh": {
                "vertices": above_vertices,
                "table_capsules": [],
            },
        }
        hand.mesh.update(
            {
                link_name: {
                    "vertices": torch.tensor([[0.0, 0.0, -0.4]]),
                    "table_capsules": [],
                }
                for link_name in UPSTREAM_TABLE_EXCLUDED_LINKS
            }
        )
        hand.current_status = {
            link_name: _IdentityTransform() for link_name in hand.mesh
        }
        hand.palm_proxy_surface_points = torch.tensor(
            [[0.0, 0.0, -0.5], [0.0, 0.0, 0.1]], dtype=torch.float32
        )
        plane = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
        distances = hand.cal_dis_plane(plane)
        energy, synthesis_min = hand.upstream_table_penetration_energy(plane)
        energy.sum().backward()
        np.testing.assert_allclose(
            distances.detach().numpy(), [[-0.02, -0.01, 0.04]], atol=1e-7
        )
        self.assertAlmostEqual(float(energy[0]), 0.03, places=7)
        self.assertAlmostEqual(float(synthesis_min[0]), -0.02, places=7)
        self.assertAlmostEqual(
            float(hand.last_table_synthesis_min_clearance[0]), -0.02, places=7
        )
        self.assertAlmostEqual(
            float(hand.global_translation.grad[0, 2]), -2.0, places=7
        )
        diagnostic_min = hand.table_min_clearance(plane)
        self.assertAlmostEqual(float(diagnostic_min[0]), -0.5, places=7)

    def test_trajectory_diagnostics_record_interpolated_pregrasp_frames(self):
        grasp = np.zeros(7 + len(BENCH_SHADOW_JOINT_NAMES), dtype=np.float64)
        grasp[2] = 0.05
        grasp[3] = 1.0
        bad = spatial_fixed_joint_delta_v2(grasp, pregrasp_distance=0.08)
        (
            trajectory_min,
            stage_min,
            per_frame,
            trajectory_has_penetration,
            frame_has_penetration,
        ) = runner._trajectory_table_clearance(
            _FakeTrajectoryHand(),
            [bad],
            np.array([0.0, 0.0, 1.0, 0.0]),
            frames_per_segment=5,
            penetration_threshold=0.0,
            torch=torch,
        )
        self.assertEqual(per_frame.shape, (1, 9))
        self.assertEqual(stage_min.shape, (1, 3))
        self.assertLess(float(trajectory_min[0]), 0.0)
        self.assertTrue(bool(trajectory_has_penetration[0]))
        self.assertTrue(bool(frame_has_penetration[0].any()))

        grasp[2] = 0.10
        good = spatial_fixed_joint_delta_v2(grasp, pregrasp_distance=0.08)
        (
            trajectory_min,
            stage_min,
            per_frame,
            trajectory_has_penetration,
            frame_has_penetration,
        ) = runner._trajectory_table_clearance(
            _FakeTrajectoryHand(),
            [good],
            np.array([0.0, 0.0, 1.0, 0.0]),
            frames_per_segment=5,
            penetration_threshold=0.0,
            torch=torch,
        )
        self.assertEqual(per_frame.shape, (1, 9))
        self.assertEqual(stage_min.shape, (1, 3))
        self.assertAlmostEqual(float(trajectory_min[0]), 0.02, places=6)
        self.assertFalse(bool(trajectory_has_penetration[0]))
        self.assertFalse(bool(frame_has_penetration[0].any()))

    def test_annealing_acceptance_uses_energy_only(self):
        class FakeHand:
            n_dofs = 0
            n_contact_candidates = 1
            chain = _FakeChain()

        hand = FakeHand()
        hand.hand_pose = torch.ones((1, 9), dtype=torch.float32, requires_grad=True)
        hand.hand_pose.grad = torch.ones_like(hand.hand_pose)
        hand.contact_point_indices = torch.ones((1, 1), dtype=torch.long)
        hand.global_translation = hand.hand_pose[:, :3]
        hand.global_rotation = torch.eye(3).unsqueeze(0)
        hand.current_status = {}
        hand.contact_points = torch.ones((1, 1, 3), dtype=torch.float32)
        optimizer = Annealing(hand, device="cpu")
        optimizer.old_hand_pose = torch.zeros_like(hand.hand_pose)
        optimizer.old_contact_point_indices = torch.zeros_like(
            hand.contact_point_indices
        )
        optimizer.old_global_transformation = torch.zeros_like(
            hand.global_translation
        )
        optimizer.old_global_rotation = torch.eye(3).unsqueeze(0)
        optimizer.old_current_status = {}
        optimizer.old_contact_points = torch.zeros_like(hand.contact_points)
        optimizer.old_grad_hand_pose = torch.zeros_like(hand.hand_pose)
        with mock.patch("torch.rand", return_value=torch.zeros(1)):
            accept, _ = optimizer.accept_step(torch.zeros(1), torch.zeros(1))
        self.assertTrue(bool(accept[0]))
        np.testing.assert_allclose(hand.hand_pose.detach().numpy(), 1.0)
        np.testing.assert_array_equal(hand.contact_point_indices.numpy(), 1)


if __name__ == "__main__":
    unittest.main()
