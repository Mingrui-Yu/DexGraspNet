"""Object model that preserves exact DGN2k meshes and scene scales."""

from __future__ import absolute_import


class DGN2kSceneObjectModel(object):
    """DexGraspNet ObjectModel-compatible adapter for validated scenes."""

    def __init__(self, scene_records, batch_size_each, num_samples=2000, device="cuda"):
        """Initialize the adapter without loading meshes.

        Args:
            scene_records: Validated SceneRecord instances, one per scene.
            batch_size_each: Number of candidates synthesized per scene.
            num_samples: Surface samples retained by the energy function.
            device: Torch device.
        """
        self.scene_records = list(scene_records)
        self.device = device
        self.batch_size_each = batch_size_each
        self.num_samples = num_samples
        self.object_code_list = [record.scene_id for record in self.scene_records]
        self.object_scale_tensor = None
        self.object_mesh_list = []
        self.object_face_verts_list = []
        self.surface_points_tensor = None
        self.table_plane_object_tensor = None

    def initialize(self):
        """Load each exact simplified.obj and replicate its scene scale."""
        import torch
        import trimesh as tm
        import pytorch3d.ops
        import pytorch3d.structures
        from torchsdf import index_vertices_by_faces

        scales = []
        surface_points = []
        table_planes = []
        for record in self.scene_records:
            scales.append(
                torch.full(
                    (self.batch_size_each,),
                    record.scale,
                    dtype=torch.float,
                    device=self.device,
                )
            )
            if record.table_plane_object is not None:
                table_planes.append(
                    torch.tensor(
                        record.table_plane_object,
                        dtype=torch.float,
                        device=self.device,
                    ).repeat(self.batch_size_each, 1)
                )
            mesh = tm.load(str(record.mesh_path), force="mesh", process=False)
            if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
                raise ValueError("mesh is empty: {}".format(record.mesh_path))
            self.object_mesh_list.append(mesh)
            vertices = torch.tensor(mesh.vertices, dtype=torch.float, device=self.device)
            faces = torch.tensor(mesh.faces, dtype=torch.long, device=self.device)
            self.object_face_verts_list.append(index_vertices_by_faces(vertices, faces))
            if self.num_samples:
                meshes = pytorch3d.structures.Meshes(vertices.unsqueeze(0), faces.unsqueeze(0))
                dense = pytorch3d.ops.sample_points_from_meshes(
                    meshes, num_samples=100 * self.num_samples
                )
                sampled = pytorch3d.ops.sample_farthest_points(dense, K=self.num_samples)[0][0]
                surface_points.append(sampled)
        self.object_scale_tensor = torch.stack(scales, dim=0)
        if self.num_samples:
            self.surface_points_tensor = torch.stack(surface_points, dim=0).repeat_interleave(
                self.batch_size_each, dim=0
            )
        if table_planes:
            if len(table_planes) != len(self.scene_records):
                raise ValueError("table plane must be present for every scene or none")
            self.table_plane_object_tensor = torch.cat(table_planes, dim=0)

    def cal_distance(self, x, with_closest_points=False):
        """Calculate signed distances using the upstream ObjectModel contract."""
        import torch
        from torchsdf import compute_sdf

        _, n_points, _ = x.shape
        x = x.reshape(-1, self.batch_size_each * n_points, 3)
        scale = self.object_scale_tensor.repeat_interleave(n_points, dim=1)
        x = x / scale.unsqueeze(2)
        distances = []
        normals = []
        closest_points = []
        for index, face_vertices in enumerate(self.object_face_verts_list):
            distance_squared, signs, normal, _ = compute_sdf(x[index], face_vertices)
            if with_closest_points:
                closest_points.append(x[index] - distance_squared.sqrt().unsqueeze(1) * normal)
            distance = torch.sqrt(distance_squared + 1e-8) * (-signs)
            distances.append(distance)
            normals.append(normal * signs.unsqueeze(1))
        distance = torch.stack(distances) * scale
        normal = torch.stack(normals)
        distance = distance.reshape(-1, n_points)
        normal = normal.reshape(-1, n_points, 3)
        if with_closest_points:
            closest = (torch.stack(closest_points) * scale.unsqueeze(2)).reshape(-1, n_points, 3)
            return distance, normal, closest
        return distance, normal

    def get_plotly_data(self, index, color="lightgreen", opacity=0.5, pose=None):
        """Return Plotly mesh data for compatibility with upstream tools."""
        import numpy as np
        import plotly.graph_objects as go

        model_index = index // self.batch_size_each
        model_scale = self.object_scale_tensor[
            model_index, index % self.batch_size_each
        ].detach().cpu().numpy()
        mesh = self.object_mesh_list[model_index]
        vertices = mesh.vertices * model_scale
        if pose is not None:
            pose = np.asarray(pose, dtype=np.float32)
            vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
        return [
            go.Mesh3d(
                x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                i=mesh.faces[:, 0], j=mesh.faces[:, 1], k=mesh.faces[:, 2],
                color=color, opacity=opacity,
            )
        ]
