"""CPU-only table energy, trajectory diagnostics, and rollback tests."""

from __future__ import absolute_import

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


GENERATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATION_ROOT))

from experiments.bimanbodex_dgn2k import runner  # noqa: E402
from experiments.bimanbodex_dgn2k.contracts import (  # noqa: E402
    BENCH_SHADOW_JOINT_NAMES,
    spatial_fixed_joint_delta_v2,
)
from utils.hand_model import HandModel, allocate_surface_samples  # noqa: E402
from utils.optimizer import Annealing  # noqa: E402


class _IdentityTransform:
    def transform_points(self, points):
        return points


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
    def test_surface_sample_allocation_is_exact_and_covers_every_link(self):
        areas = {"palm": 4.0, "finger": 1.0, "thumb": 1.0}
        first = allocate_surface_samples(areas, 20, minimum_per_link=3)
        second = allocate_surface_samples(areas, 20, minimum_per_link=3)
        self.assertEqual(first, second)
        self.assertEqual(sum(first.values()), 20)
        self.assertTrue(all(value >= 3 for value in first.values()))
        with self.assertRaisesRegex(ValueError, "coverage"):
            allocate_surface_samples(areas, 8, minimum_per_link=3)

    def test_smooth_table_energy_has_lift_gradient_and_hard_clearance(self):
        hand = HandModel.__new__(HandModel)
        hand.device = torch.device("cpu")
        hand.global_translation = torch.tensor(
            [[0.0, 0.0, -0.01]], dtype=torch.float32, requires_grad=True
        )
        hand.global_rotation = torch.eye(3, dtype=torch.float32).unsqueeze(0)
        points = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]], dtype=torch.float32
        )
        hand.mesh = {
            "link": {
                "surface_points": points,
                "vertices": points,
                "table_capsules": [],
            }
        }
        hand.current_status = {"link": _IdentityTransform()}
        hand.palm_proxy_surface_points = torch.tensor(
            [[-0.01, -0.01, -0.02], [0.01, 0.01, 0.02]], dtype=torch.float32
        )
        plane = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
        energy, sampled_min = hand.table_penetration_energy(
            plane, margin=0.005, smoothing=0.002
        )
        energy.sum().backward()
        self.assertLess(float(hand.global_translation.grad[0, 2]), 0.0)
        self.assertAlmostEqual(float(sampled_min[0]), -0.03, places=6)
        hard_min = hand.table_min_clearance(plane)
        self.assertAlmostEqual(float(hard_min[0]), -0.03, places=6)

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

    def test_annealing_force_reject_restores_proposal(self):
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
        accept, _ = optimizer.accept_step(
            torch.zeros(1), torch.zeros(1), force_reject=torch.tensor([True])
        )
        self.assertFalse(bool(accept[0]))
        np.testing.assert_allclose(hand.hand_pose.detach().numpy(), 0.0)
        np.testing.assert_array_equal(hand.contact_point_indices.numpy(), 0)


if __name__ == "__main__":
    unittest.main()
