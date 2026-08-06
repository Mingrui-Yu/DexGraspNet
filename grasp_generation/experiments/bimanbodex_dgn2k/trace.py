"""Internal optimization trace contract for the DGN2k experiment adapter."""

from __future__ import absolute_import

from dataclasses import dataclass, field

import numpy as np

from .contracts import DEX_SHADOW_JOINT_NAMES, matrix_to_quaternion_wxyz


TRACE_SCHEMA_VERSION = "dexgraspnet.dgn2k.trace.v2"
TRACE_ENERGY_NAMES = (
    "energy", "E_fc", "E_dis", "E_pen", "E_spen", "E_joints", "E_tpen"
)


class TraceValidationError(ValueError):
    """Report an invalid internal optimization trace."""


def checkpoint_steps(n_iter, cadence):
    """Return strictly increasing checkpoint steps including initialization/final."""
    if not isinstance(n_iter, int) or isinstance(n_iter, bool) or n_iter < 0:
        raise ValueError("n_iter must be a non-negative integer")
    if not isinstance(cadence, int) or isinstance(cadence, bool) or cadence < 1:
        raise ValueError("trace cadence must be a positive integer")
    steps = [0]
    steps.extend(range(cadence, n_iter + 1, cadence))
    if steps[-1] != n_iter:
        steps.append(n_iter)
    return tuple(steps)


def estimate_trace_bytes(n_iter, cadence, candidate_count, n_contact):
    """Estimate uncompressed array bytes for one trace sidecar."""
    if candidate_count < 1 or n_contact < 1:
        raise ValueError("candidate_count and n_contact must be positive")
    count = len(checkpoint_steps(n_iter, cadence))
    per_candidate = (32 + len(TRACE_ENERGY_NAMES)) * np.dtype(np.float32).itemsize
    per_candidate += (n_contact + 2) * np.dtype(np.int64).itemsize
    per_checkpoint = candidate_count * per_candidate
    per_checkpoint += np.dtype(np.int64).itemsize + 2 * np.dtype(np.float32).itemsize
    return count * per_checkpoint


def _as_numpy(value, dtype):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


@dataclass
class OptimizationTraceRecorder:
    """Copy configured accepted checkpoints from optimizer tensors to CPU arrays."""

    n_iter: int
    cadence: int
    _steps: list = field(default_factory=list)
    _hand_pose: list = field(default_factory=list)
    _contact_indices: list = field(default_factory=list)
    _energies: dict = field(
        default_factory=lambda: {name: [] for name in TRACE_ENERGY_NAMES}
    )
    _temperature: list = field(default_factory=list)
    _step_size: list = field(default_factory=list)
    _accepted_count: list = field(default_factory=list)
    _table_min_clearance: list = field(default_factory=list)
    _table_rejected_count: list = field(default_factory=list)

    def __post_init__(self):
        self._checkpoint_steps = set(checkpoint_steps(self.n_iter, self.cadence))

    def should_record(self, step):
        """Return whether a step belongs to the configured trace schedule."""
        return int(step) in self._checkpoint_steps

    def record(
        self,
        step,
        hand_pose,
        contact_point_indices,
        energy_values,
        temperature,
        step_size,
        accepted_count_cumulative,
        table_min_clearance,
        table_rejected_count_cumulative,
    ):
        """Record one post-accept checkpoint."""
        step = int(step)
        if not self.should_record(step):
            return
        if self._steps and step <= self._steps[-1]:
            raise ValueError("trace steps must be recorded in strictly increasing order")
        if len(energy_values) != len(TRACE_ENERGY_NAMES):
            raise ValueError("trace energy_values do not match the energy contract")
        self._steps.append(step)
        self._hand_pose.append(_as_numpy(hand_pose, np.float32).copy())
        self._contact_indices.append(
            _as_numpy(contact_point_indices, np.int64).copy()
        )
        for name, value in zip(TRACE_ENERGY_NAMES, energy_values):
            self._energies[name].append(_as_numpy(value, np.float32).copy())
        self._temperature.append(float(_as_numpy(temperature, np.float32).reshape(())))
        self._step_size.append(float(_as_numpy(step_size, np.float32).reshape(())))
        self._accepted_count.append(
            _as_numpy(accepted_count_cumulative, np.int64).copy()
        )
        self._table_min_clearance.append(
            _as_numpy(table_min_clearance, np.float32).copy()
        )
        self._table_rejected_count.append(
            _as_numpy(table_rejected_count_cumulative, np.int64).copy()
        )

    def finalize(self):
        """Return a validated dictionary ready for ``np.savez``."""
        trace = {
            "schema_version": np.asarray(TRACE_SCHEMA_VERSION),
            "steps": np.asarray(self._steps, dtype=np.int64),
            "hand_pose_object_rot6d": np.asarray(self._hand_pose, dtype=np.float32),
            "contact_point_indices": np.asarray(
                self._contact_indices, dtype=np.int64
            ),
            "temperature": np.asarray(self._temperature, dtype=np.float32),
            "step_size": np.asarray(self._step_size, dtype=np.float32),
            "accepted_count_cumulative": np.asarray(
                self._accepted_count, dtype=np.int64
            ),
            "table_min_clearance": np.asarray(
                self._table_min_clearance, dtype=np.float32
            ),
            "table_rejected_count_cumulative": np.asarray(
                self._table_rejected_count, dtype=np.int64
            ),
        }
        for name in TRACE_ENERGY_NAMES:
            trace[name] = np.asarray(self._energies[name], dtype=np.float32)
        validate_trace(trace, expected_n_iter=self.n_iter)
        return trace


def slice_trace(trace, start, end):
    """Slice the candidate dimension of a group trace into one scene trace."""
    sliced = {
        "schema_version": np.asarray(TRACE_SCHEMA_VERSION),
        "steps": np.asarray(trace["steps"]).copy(),
        "temperature": np.asarray(trace["temperature"]).copy(),
        "step_size": np.asarray(trace["step_size"]).copy(),
    }
    candidate_fields = (
        "hand_pose_object_rot6d",
        "contact_point_indices",
        "accepted_count_cumulative",
        "table_min_clearance",
        "table_rejected_count_cumulative",
    ) + TRACE_ENERGY_NAMES
    for name in candidate_fields:
        sliced[name] = np.asarray(trace[name])[:, start:end].copy()
    return sliced


def rot6d_to_matrix(rot6d):
    """Match DexGraspNet's robust rot6d conversion with NumPy arrays."""
    rot6d = np.asarray(rot6d, dtype=np.float64)
    if rot6d.shape[-1] != 6:
        raise ValueError("rot6d values must have a final dimension of 6")

    def normalize(value):
        norm = np.linalg.norm(value, axis=-1, keepdims=True)
        return value / np.maximum(norm, 1e-8)

    x = normalize(rot6d[..., :3])
    y = normalize(rot6d[..., 3:6])
    middle = normalize(x + y)
    orthogonal_middle = normalize(x - y)
    x = normalize(middle + orthogonal_middle)
    y = normalize(middle - orthogonal_middle)
    z = normalize(np.cross(x, y))
    return np.stack((x, y, z), axis=-1)


def _require_array(trace, name, shape, dtype_kind):
    value = np.asarray(trace.get(name))
    if value.shape != tuple(shape):
        raise TraceValidationError(
            "trace.{} must have shape {}, got {}".format(name, tuple(shape), value.shape)
        )
    if value.dtype.kind not in dtype_kind:
        raise TraceValidationError(
            "trace.{} has invalid dtype {}".format(name, value.dtype)
        )
    if value.dtype.kind == "f" and not np.all(np.isfinite(value)):
        raise TraceValidationError("trace.{} contains non-finite values".format(name))
    return value


def validate_trace(trace, candidate_count=None, n_contact=None, expected_n_iter=None, raw=None):
    """Validate trace schema, accepted-state arrays, and optional raw equality."""
    if not isinstance(trace, dict):
        raise TraceValidationError("trace must be a dictionary")
    schema = np.asarray(trace.get("schema_version"))
    if schema.shape != () or str(schema.item()) != TRACE_SCHEMA_VERSION:
        raise TraceValidationError("trace has an unsupported schema_version")

    steps = np.asarray(trace.get("steps"))
    if steps.ndim != 1 or steps.size < 1 or steps.dtype.kind not in "iu":
        raise TraceValidationError("trace.steps must be a non-empty integer vector")
    if steps[0] != 0 or np.any(np.diff(steps) <= 0):
        raise TraceValidationError("trace.steps must start at 0 and be strictly increasing")
    if expected_n_iter is not None and int(steps[-1]) != int(expected_n_iter):
        raise TraceValidationError("trace.steps must end at n_iter")

    hand_pose = np.asarray(trace.get("hand_pose_object_rot6d"))
    if hand_pose.ndim != 3 or hand_pose.shape[2] != 9 + len(DEX_SHADOW_JOINT_NAMES):
        raise TraceValidationError("trace.hand_pose_object_rot6d must have shape [K, N, 31]")
    checkpoint_count, inferred_candidates, _ = hand_pose.shape
    if candidate_count is not None and inferred_candidates != int(candidate_count):
        raise TraceValidationError("trace candidate count does not match the scene")
    if hand_pose.dtype != np.float32 or not np.all(np.isfinite(hand_pose)):
        raise TraceValidationError("trace.hand_pose_object_rot6d must be finite float32")

    contact_indices = np.asarray(trace.get("contact_point_indices"))
    if contact_indices.ndim != 3 or contact_indices.shape[:2] != (
        checkpoint_count,
        inferred_candidates,
    ):
        raise TraceValidationError("trace.contact_point_indices must have shape [K, N, n_contact]")
    if n_contact is not None and contact_indices.shape[2] != int(n_contact):
        raise TraceValidationError("trace contact count does not match the config")
    if contact_indices.dtype != np.int64 or np.any(contact_indices < 0):
        raise TraceValidationError("trace.contact_point_indices must be non-negative int64")

    steps = _require_array(trace, "steps", (checkpoint_count,), "iu")
    if steps.dtype != np.int64:
        raise TraceValidationError("trace.steps must use int64")
    temperature = _require_array(trace, "temperature", (checkpoint_count,), "f")
    step_size = _require_array(trace, "step_size", (checkpoint_count,), "f")
    if temperature.dtype != np.float32 or step_size.dtype != np.float32:
        raise TraceValidationError("trace.temperature and trace.step_size must use float32")
    accepted = _require_array(
        trace,
        "accepted_count_cumulative",
        (checkpoint_count, inferred_candidates),
        "iu",
    )
    if (
        accepted.dtype != np.int64
        or np.any(accepted < 0)
        or np.any(accepted[0] != 0)
        or np.any(np.diff(accepted, axis=0) < 0)
    ):
        raise TraceValidationError(
            "trace.accepted_count_cumulative must be non-decreasing int64"
        )
    table_clearance = _require_array(
        trace,
        "table_min_clearance",
        (checkpoint_count, inferred_candidates),
        "f",
    )
    if table_clearance.dtype != np.float32:
        raise TraceValidationError("trace.table_min_clearance must use float32")
    table_rejected = _require_array(
        trace,
        "table_rejected_count_cumulative",
        (checkpoint_count, inferred_candidates),
        "iu",
    )
    if (
        table_rejected.dtype != np.int64
        or np.any(table_rejected < 0)
        or np.any(table_rejected[0] != 0)
        or np.any(np.diff(table_rejected, axis=0) < 0)
    ):
        raise TraceValidationError(
            "trace.table_rejected_count_cumulative must be non-decreasing int64"
        )
    for name in TRACE_ENERGY_NAMES:
        value = _require_array(
            trace, name, (checkpoint_count, inferred_candidates), "f"
        )
        if value.dtype != np.float32:
            raise TraceValidationError("trace.{} must use float32".format(name))

    if raw is not None:
        final_pose = hand_pose[-1]
        raw_translation = np.asarray(raw["hand_pose_object_wxyz"], dtype=np.float32)[:, :3]
        raw_joints = np.asarray(raw["dex_joint_values"], dtype=np.float32)
        try:
            np.testing.assert_allclose(
                final_pose[:, :3], raw_translation, rtol=0.0, atol=1e-6
            )
            np.testing.assert_allclose(
                final_pose[:, 9:], raw_joints, rtol=0.0, atol=1e-6
            )
        except AssertionError as error:
            raise TraceValidationError(
                "final trace pose does not match raw final pose: {}".format(error)
            )
        final_rotation = rot6d_to_matrix(final_pose[:, 3:9])
        final_quaternion = np.asarray(
            [matrix_to_quaternion_wxyz(matrix) for matrix in final_rotation],
            dtype=np.float32,
        )
        raw_quaternion = np.asarray(raw["hand_pose_object_wxyz"], dtype=np.float32)[:, 3:]
        quaternion_dot = np.abs(np.sum(final_quaternion * raw_quaternion, axis=1))
        if not np.allclose(quaternion_dot, 1.0, rtol=0.0, atol=1e-5):
            raise TraceValidationError("final trace rotation does not match raw final pose")
        for name in TRACE_ENERGY_NAMES:
            if not np.allclose(
                np.asarray(trace[name])[-1],
                np.asarray(raw["energy_terms"][name]),
                rtol=0.0,
                atol=1e-6,
            ):
                raise TraceValidationError(
                    "final trace {} does not match raw final energy".format(name)
                )
        if not np.allclose(
            np.asarray(trace["table_min_clearance"])[-1],
            np.asarray(raw["optimizer_min_table_clearance"]),
            rtol=0.0,
            atol=1e-6,
        ):
            raise TraceValidationError(
                "final trace table_min_clearance does not match raw output"
            )
    return trace


def load_trace(path, **validation_kwargs):
    """Load and validate a trace sidecar without enabling pickle."""
    with np.load(str(path), allow_pickle=False) as archive:
        trace = {name: archive[name] for name in archive.files}
    return validate_trace(trace, **validation_kwargs)
