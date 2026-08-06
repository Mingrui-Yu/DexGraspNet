"""
Last modified date: 2023.02.23
Author: Jialiang Zhang, Ruicheng Wang
Description: initializations
"""

import torch
import transforms3d
import math
import pytorch3d.structures
import pytorch3d.ops
import trimesh as tm
import numpy as np
import torch.nn.functional


class TableInitializationError(RuntimeError):
    """Report bounded table-aware initialization exhaustion."""

    def __init__(self, message, unresolved_indices=(), rejection_counts=None):
        super().__init__(message)
        self.unresolved_indices = tuple(int(index) for index in unresolved_indices)
        self.rejection_counts = rejection_counts or {}


def initialize_convex_hull(hand_model, object_model, args):
    """
    Initialize grasp translation, rotation, joint angles, and contact point indices
    
    Parameters
    ----------
    hand_model: hand_model.HandModel
    object_model: object_model.ObjectModel
    args: Namespace
    """

    device = hand_model.device
    n_objects = len(object_model.object_mesh_list)
    batch_size_each = object_model.batch_size_each
    total_batch_size = n_objects * batch_size_each

    # initialize translation and rotation

    translation = torch.zeros([total_batch_size, 3], dtype=torch.float, device=device)
    rotation = torch.zeros([total_batch_size, 3, 3], dtype=torch.float, device=device)

    for i in range(n_objects):
        
        # get inflated convex hull

        mesh_origin = object_model.object_mesh_list[i].convex_hull
        vertices = mesh_origin.vertices.copy()
        faces = mesh_origin.faces
        vertices *= object_model.object_scale_tensor[i].max().item()
        mesh_origin = tm.Trimesh(vertices, faces)
        mesh_origin.faces = mesh_origin.faces[mesh_origin.remove_degenerate_faces()]
        vertices += 0.2 * vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
        mesh = tm.Trimesh(vertices=vertices, faces=faces).convex_hull
        vertices = torch.tensor(mesh.vertices, dtype=torch.float, device=device)
        faces = torch.tensor(mesh.faces, dtype=torch.float, device=device)
        mesh_pytorch3d = pytorch3d.structures.Meshes(vertices.unsqueeze(0), faces.unsqueeze(0))

        # sample points

        dense_point_cloud = pytorch3d.ops.sample_points_from_meshes(mesh_pytorch3d, num_samples=100 * batch_size_each)
        p = pytorch3d.ops.sample_farthest_points(dense_point_cloud, K=batch_size_each)[0][0]
        closest_points, _, _ = mesh_origin.nearest.on_surface(p.detach().cpu().numpy())
        closest_points = torch.tensor(closest_points, dtype=torch.float, device=device)
        n = (closest_points - p) / (closest_points - p).norm(dim=1).unsqueeze(1)

        # sample parameters

        distance = args.distance_lower + (args.distance_upper - args.distance_lower) * torch.rand([batch_size_each], dtype=torch.float, device=device)
        deviate_theta = args.theta_lower + (args.theta_upper - args.theta_lower) * torch.rand([batch_size_each], dtype=torch.float, device=device)
        process_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)
        rotate_theta = 2 * math.pi * torch.rand([batch_size_each], dtype=torch.float, device=device)

        # solve transformation
        # rotation_hand: rotate the hand to align its grasping direction with the +z axis
        # rotation_local: jitter the hand's orientation in a cone
        # rotation_global and translation: transform the hand to a position corresponding to point p sampled from the inflated convex hull

        rotation_local = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
        rotation_global = torch.zeros([batch_size_each, 3, 3], dtype=torch.float, device=device)
        for j in range(batch_size_each):
            rotation_local[j] = torch.tensor(transforms3d.euler.euler2mat(process_theta[j], deviate_theta[j], rotate_theta[j], axes='rzxz'), dtype=torch.float, device=device)
            rotation_global[j] = torch.tensor(transforms3d.euler.euler2mat(math.atan2(n[j, 1], n[j, 0]) - math.pi / 2, -math.acos(n[j, 2]), 0, axes='rzxz'), dtype=torch.float, device=device)
        translation[i * batch_size_each: (i + 1) * batch_size_each] = p - distance.unsqueeze(1) * (rotation_global @ rotation_local @ torch.tensor([0, 0, 1], dtype=torch.float, device=device).reshape(1, -1, 1)).squeeze(2)
        rotation_hand = torch.tensor(transforms3d.euler.euler2mat(0, -np.pi / 3, 0, axes='rzxz'), dtype=torch.float, device=device)
        rotation[i * batch_size_each: (i + 1) * batch_size_each] = rotation_global @ rotation_local @ rotation_hand
    
    # initialize joint angles
    # joint_angles_mu: hand-crafted canonicalized hand articulation
    # use truncated normal distribution to jitter the joint angles

    joint_angles_mu = torch.tensor([0.1, 0, 0.6, 0, 0, 0, 0.6, 0, -0.1, 0, 0.6, 0, 0, -0.2, 0, 0.6, 0, 0, 1.2, 0, -0.2, 0], dtype=torch.float, device=device)
    joint_angles_sigma = args.jitter_strength * (hand_model.joints_upper - hand_model.joints_lower)
    joint_angles = torch.zeros([total_batch_size, hand_model.n_dofs], dtype=torch.float, device=device)
    for i in range(hand_model.n_dofs):
        torch.nn.init.trunc_normal_(joint_angles[:, i], joint_angles_mu[i], joint_angles_sigma[i], hand_model.joints_lower[i] - 1e-6, hand_model.joints_upper[i] + 1e-6)

    hand_pose = torch.cat([
        translation,
        rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
        joint_angles
    ], dim=1)
    hand_pose.requires_grad_()

    # initialize contact point indices

    contact_point_indices = torch.randint(hand_model.n_contact_candidates, size=[total_batch_size, args.n_contact], device=device)

    hand_model.set_parameters(hand_pose, contact_point_indices)


def initialize_table_top(hand_model, object_model, args):
    """Initialize a bounded batch above scene-provided infinite planes.

    Sampling retains the upstream convex-hull proposal distribution, then
    applies safe-hemisphere rejection, a palm-proxy approach prefilter, a
    complete hand collision check, and a bounded normal-direction lift.

    Returns:
        Per-candidate attempts, lift distances, and rejection counts.
    """
    device = hand_model.device
    if object_model.table_plane_object_tensor is None:
        raise ValueError("table-aware initialization requires one plane per scene")
    n_objects = len(object_model.object_mesh_list)
    batch_size_each = object_model.batch_size_each
    total_batch_size = n_objects * batch_size_each
    plane_parameters = object_model.table_plane_object_tensor

    max_retries = int(args.max_retries)
    if max_retries < 1:
        raise ValueError("max_retries must be positive")
    clearance = float(args.minimum_clearance)
    pregrasp_distance = float(args.pregrasp_distance)
    max_lift = min(float(args.max_lift), float(args.max_translation_shift))
    anchor_min_clearance = float(args.anchor_min_clearance)
    max_approach_upward_cos = float(args.max_approach_upward_cos)

    joint_angles_mu = torch.tensor(
        [0.1, 0, 0.6, 0, 0, 0, 0.6, 0, -0.1, 0, 0.6, 0,
         0, -0.2, 0, 0.6, 0, 0, 1.2, 0, -0.2, 0],
        dtype=torch.float,
        device=device,
    )
    joint_angles_sigma = args.jitter_strength * (
        hand_model.joints_upper - hand_model.joints_lower
    )
    joint_angles = torch.zeros(
        [total_batch_size, hand_model.n_dofs], dtype=torch.float, device=device
    )
    for joint_index in range(hand_model.n_dofs):
        torch.nn.init.trunc_normal_(
            joint_angles[:, joint_index],
            joint_angles_mu[joint_index],
            joint_angles_sigma[joint_index],
            hand_model.joints_lower[joint_index] - 1e-6,
            hand_model.joints_upper[joint_index] + 1e-6,
        )

    translation = torch.zeros(
        [total_batch_size, 3], dtype=torch.float, device=device
    )
    rotation = torch.zeros(
        [total_batch_size, 3, 3], dtype=torch.float, device=device
    )
    solved = torch.zeros(total_batch_size, dtype=torch.bool, device=device)
    attempts = torch.zeros(total_batch_size, dtype=torch.long, device=device)
    lift_distance = torch.zeros(total_batch_size, dtype=torch.float, device=device)
    rejection_names = (
        "anchor_below_plane",
        "approach_points_upward",
        "proxy_lift_exceeded",
        "full_hand_lift_exceeded",
        "post_lift_clearance",
    )
    rejection_counts = {
        name: torch.zeros(total_batch_size, dtype=torch.long, device=device)
        for name in rejection_names
    }
    z_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float, device=device)
    rotation_hand = torch.tensor(
        transforms3d.euler.euler2mat(0, -np.pi / 3, 0, axes='rzxz'),
        dtype=torch.float,
        device=device,
    )

    dense_clouds = []
    mesh_origins = []
    for object_index in range(n_objects):
        mesh_origin = object_model.object_mesh_list[object_index].convex_hull
        vertices = mesh_origin.vertices.copy()
        faces = mesh_origin.faces
        vertices *= object_model.object_scale_tensor[object_index].max().item()
        mesh_origin = tm.Trimesh(vertices, faces)
        mesh_origin.faces = mesh_origin.faces[mesh_origin.remove_degenerate_faces()]
        norms = np.linalg.norm(vertices, axis=1, keepdims=True)
        vertices = vertices + 0.2 * vertices / np.maximum(norms, 1e-8)
        inflated = tm.Trimesh(vertices=vertices, faces=faces).convex_hull
        inflated_vertices = torch.tensor(
            inflated.vertices, dtype=torch.float, device=device
        )
        inflated_faces = torch.tensor(
            inflated.faces, dtype=torch.long, device=device
        )
        mesh_pytorch3d = pytorch3d.structures.Meshes(
            inflated_vertices.unsqueeze(0), inflated_faces.unsqueeze(0)
        )
        dense_clouds.append(
            pytorch3d.ops.sample_points_from_meshes(
                mesh_pytorch3d, num_samples=100 * batch_size_each
            )
        )
        mesh_origins.append(mesh_origin)

    for attempt in range(1, max_retries + 1):
        if solved.all():
            break
        for object_index in range(n_objects):
            object_start = object_index * batch_size_each
            object_end = object_start + batch_size_each
            local_unsolved = (~solved[object_start:object_end]).nonzero().reshape(-1)
            if local_unsolved.numel() == 0:
                continue
            indices = local_unsolved + object_start
            count = indices.numel()
            attempts[indices] = attempt
            sampled = pytorch3d.ops.sample_farthest_points(
                dense_clouds[object_index],
                K=count,
                random_start_point=True,
            )[0][0]
            closest, _, _ = mesh_origins[object_index].nearest.on_surface(
                sampled.detach().cpu().numpy()
            )
            closest = torch.tensor(closest, dtype=torch.float, device=device)
            normals = torch.nn.functional.normalize(closest - sampled, dim=1)

            distance = args.distance_lower + (
                args.distance_upper - args.distance_lower
            ) * torch.rand([count], dtype=torch.float, device=device)
            deviate_theta = args.theta_lower + (
                args.theta_upper - args.theta_lower
            ) * torch.rand([count], dtype=torch.float, device=device)
            process_theta = 2 * math.pi * torch.rand(
                [count], dtype=torch.float, device=device
            )
            rotate_theta = 2 * math.pi * torch.rand(
                [count], dtype=torch.float, device=device
            )
            rotation_local = torch.zeros(
                [count, 3, 3], dtype=torch.float, device=device
            )
            rotation_global = torch.zeros_like(rotation_local)
            for sample_index in range(count):
                rotation_local[sample_index] = torch.tensor(
                    transforms3d.euler.euler2mat(
                        float(process_theta[sample_index].item()),
                        float(deviate_theta[sample_index].item()),
                        float(rotate_theta[sample_index].item()),
                        axes='rzxz',
                    ),
                    dtype=torch.float,
                    device=device,
                )
                normal = normals[sample_index]
                rotation_global[sample_index] = torch.tensor(
                    transforms3d.euler.euler2mat(
                        math.atan2(float(normal[1].item()), float(normal[0].item()))
                        - math.pi / 2,
                        -math.acos(float(torch.clamp(normal[2], -1.0, 1.0).item())),
                        0,
                        axes='rzxz',
                    ),
                    dtype=torch.float,
                    device=device,
                )
            candidate_rotation = rotation_global @ rotation_local @ rotation_hand
            approach_direction = candidate_rotation @ z_axis
            candidate_translation = sampled - distance.unsqueeze(1) * (
                rotation_global @ rotation_local @ z_axis.reshape(1, 3, 1)
            ).squeeze(2)
            candidate_planes = plane_parameters[indices]

            anchor_clearance = (
                sampled * candidate_planes[:, :3]
            ).sum(dim=1) + candidate_planes[:, 3]
            anchor_ok = anchor_clearance >= anchor_min_clearance
            rejection_counts["anchor_below_plane"][indices[~anchor_ok]] += 1
            approach_upward = (
                approach_direction * candidate_planes[:, :3]
            ).sum(dim=1)
            approach_ok = approach_upward <= max_approach_upward_cos
            rejection_counts["approach_points_upward"][indices[~approach_ok]] += 1
            eligible = anchor_ok & approach_ok
            if not eligible.any():
                continue

            selected = indices[eligible]
            selected_planes = plane_parameters[selected]
            selected_rotation = candidate_rotation[eligible]
            selected_translation = candidate_translation[eligible]
            selected_pose = torch.cat(
                [
                    selected_translation,
                    selected_rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
                    joint_angles[selected],
                ],
                dim=1,
            )
            hand_model.set_parameters(selected_pose)
            proxy_grasp = hand_model.table_proxy_min_clearance(selected_planes)
            full_grasp = hand_model.table_min_clearance(selected_planes)
            pregrasp_pose = selected_pose.clone()
            pregrasp_pose[:, :3] -= pregrasp_distance * selected_rotation[:, :, 2]
            hand_model.set_parameters(pregrasp_pose)
            proxy_pregrasp = hand_model.table_proxy_min_clearance(selected_planes)
            full_pregrasp = hand_model.table_min_clearance(selected_planes)
            proxy_required = torch.clamp(
                clearance - torch.minimum(proxy_grasp, proxy_pregrasp), min=0.0
            )
            full_required = torch.clamp(
                clearance - torch.minimum(full_grasp, full_pregrasp), min=0.0
            )
            proxy_ok = proxy_required <= max_lift
            full_ok = full_required <= max_lift
            rejection_counts["proxy_lift_exceeded"][selected[~proxy_ok]] += 1
            rejection_counts["full_hand_lift_exceeded"][selected[~full_ok]] += 1
            lift_ok = proxy_ok & full_ok
            if not lift_ok.any():
                continue

            accepted_indices = selected[lift_ok]
            accepted_planes = selected_planes[lift_ok]
            accepted_rotation = selected_rotation[lift_ok]
            accepted_translation = selected_translation[lift_ok]
            accepted_lift = torch.maximum(proxy_required, full_required)[lift_ok]
            accepted_translation = accepted_translation + (
                accepted_lift.unsqueeze(1) * accepted_planes[:, :3]
            )
            verified_pose = torch.cat(
                [
                    accepted_translation,
                    accepted_rotation.transpose(1, 2)[:, :2].reshape(-1, 6),
                    joint_angles[accepted_indices],
                ],
                dim=1,
            )
            hand_model.set_parameters(verified_pose)
            verified_grasp = hand_model.table_min_clearance(accepted_planes)
            verified_pregrasp_pose = verified_pose.clone()
            verified_pregrasp_pose[:, :3] -= (
                pregrasp_distance * accepted_rotation[:, :, 2]
            )
            hand_model.set_parameters(verified_pregrasp_pose)
            verified_pregrasp = hand_model.table_min_clearance(accepted_planes)
            verified = torch.minimum(verified_grasp, verified_pregrasp) >= (
                clearance - 1e-6
            )
            rejection_counts["post_lift_clearance"][accepted_indices[~verified]] += 1
            accepted_indices = accepted_indices[verified]
            if accepted_indices.numel():
                translation[accepted_indices] = accepted_translation[verified]
                rotation[accepted_indices] = accepted_rotation[verified]
                lift_distance[accepted_indices] = accepted_lift[verified]
                solved[accepted_indices] = True

    if not solved.all():
        unresolved = (~solved).nonzero().reshape(-1).detach().cpu().tolist()
        totals = {
            name: int(values[~solved].sum().item())
            for name, values in rejection_counts.items()
        }
        raise TableInitializationError(
            "table-aware initialization exhausted {} retries for candidate indices {}; "
            "rejections={}".format(max_retries, unresolved, totals),
            unresolved_indices=unresolved,
            rejection_counts=totals,
        )

    hand_pose = torch.cat(
        [translation, rotation.transpose(1, 2)[:, :2].reshape(-1, 6), joint_angles],
        dim=1,
    )
    hand_pose.requires_grad_()
    contact_point_indices = torch.randint(
        hand_model.n_contact_candidates,
        size=[total_batch_size, args.n_contact],
        device=device,
    )
    hand_model.set_parameters(hand_pose, contact_point_indices)
    return {
        "attempts": attempts,
        "lift_distance": lift_distance,
        "rejection_counts": rejection_counts,
    }
