#!/usr/bin/env python3
"""Numerically validate the DexGraspNet-to-Bench Shadow joint mapping."""

from __future__ import absolute_import, print_function

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


GENERATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATION_ROOT))

from experiments.bimanbodex_dgn2k.contracts import BENCH_FROM_DEX  # noqa: E402


BODY_PAIRS = {
    "rh_palm": "robot0:palm",
    "rh_ffknuckle": "robot0:ffknuckle",
    "rh_ffproximal": "robot0:ffproximal",
    "rh_ffmiddle": "robot0:ffmiddle",
    "rh_ffdistal": "robot0:ffdistal",
    "rh_mfknuckle": "robot0:mfknuckle",
    "rh_mfproximal": "robot0:mfproximal",
    "rh_mfmiddle": "robot0:mfmiddle",
    "rh_mfdistal": "robot0:mfdistal",
    "rh_rfknuckle": "robot0:rfknuckle",
    "rh_rfproximal": "robot0:rfproximal",
    "rh_rfmiddle": "robot0:rfmiddle",
    "rh_rfdistal": "robot0:rfdistal",
    "rh_lfknuckle": "robot0:lfknuckle",
    "rh_lfproximal": "robot0:lfproximal",
    "rh_lfmiddle": "robot0:lfmiddle",
    "rh_lfdistal": "robot0:lfdistal",
    "rh_thbase": "robot0:thbase",
    "rh_thproximal": "robot0:thproximal",
    "rh_thhub": "robot0:thhub",
    "rh_thmiddle": "robot0:thmiddle",
    "rh_thdistal": "robot0:thdistal",
}

# The Bench thumb distal has an additional visual-frame quaternion. Its origin
# still validates the kinematic chain, but its body-frame rotation is not a
# like-for-like landmark.
ROTATION_BODY_PAIRS = {
    bench: dex for bench, dex in BODY_PAIRS.items() if bench != "rh_thdistal"
}


def _vector(value, default):
    if value is None:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(item) for item in value.split()], dtype=np.float64)


def _quaternion_matrix(quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _axis_matrix(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    cosine = np.cos(angle)
    sine = np.sin(angle)
    one_minus = 1.0 - cosine
    return np.asarray(
        [
            [cosine + x * x * one_minus, x * y * one_minus - z * sine, x * z * one_minus + y * sine],
            [y * x * one_minus + z * sine, cosine + y * y * one_minus, y * z * one_minus - x * sine],
            [z * x * one_minus - y * sine, z * y * one_minus + x * sine, cosine + z * z * one_minus],
        ],
        dtype=np.float64,
    )


def _translation(vector):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = vector
    return transform


def _rotation(matrix):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = matrix
    return transform


def _default_joint_attributes(root):
    classes = {}

    def visit(element, inherited):
        current = dict(inherited)
        joint = element.find("joint")
        if joint is not None:
            current.update(joint.attrib)
        class_name = element.get("class")
        if class_name:
            classes[class_name] = dict(current)
        for child in element.findall("default"):
            visit(child, current)

    for default in root.findall("./default"):
        visit(default, {})
    return classes


class MJCFKinematics(object):
    """Minimal hinge-only MJCF parser used for cross-model contract checks."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self.root = ET.parse(str(self.path)).getroot()
        self.defaults = _default_joint_attributes(self.root)
        self.joint_limits = self._collect_joint_limits()

    def _joint_attributes(self, joint):
        attributes = {}
        class_name = joint.get("class")
        if class_name:
            attributes.update(self.defaults.get(class_name, {}))
        attributes.update(joint.attrib)
        return attributes

    def _collect_joint_limits(self):
        limits = {}
        for joint in self.root.findall(".//joint"):
            name = joint.get("name")
            if not name or joint.get("type") == "free":
                continue
            attributes = self._joint_attributes(joint)
            range_value = _vector(attributes.get("range"), [])
            if range_value.shape != (2,):
                raise ValueError("joint {} has no two-value range in {}".format(name, self.path))
            limits[name] = (float(range_value[0]), float(range_value[1]))
        return limits

    def forward(self, qpos):
        """Return body transforms plus joint axes/origins in the palm frame."""
        bodies = {}
        axes = {}
        origins = {}

        def visit(body, parent_transform):
            local = _translation(_vector(body.get("pos"), [0, 0, 0]))
            local = local @ _rotation(_quaternion_matrix(_vector(body.get("quat"), [1, 0, 0, 0])))
            transform = parent_transform @ local
            for joint in body.findall("joint"):
                name = joint.get("name")
                if not name or joint.get("type") == "free":
                    continue
                attributes = self._joint_attributes(joint)
                axis = _vector(attributes.get("axis"), [0, 0, 1])
                position = _vector(attributes.get("pos"), [0, 0, 0])
                axes[name] = transform[:3, :3] @ (axis / np.linalg.norm(axis))
                origins[name] = transform[:3, :3] @ position + transform[:3, 3]
                motion = _translation(position)
                motion = motion @ _rotation(_axis_matrix(axis, qpos.get(name, 0.0)))
                motion = motion @ _translation(-position)
                transform = transform @ motion
            bodies[body.get("name")] = transform
            for child in body.findall("body"):
                visit(child, transform)

        for body in self.root.findall("./worldbody/body"):
            visit(body, np.eye(4, dtype=np.float64))
        return bodies, axes, origins


def _rotation_error(left, right):
    relative = left.T @ right
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cosine))


def validate_mapping(dex_path, bench_path, samples=16, seed=22):
    """Validate axes, ranges, palm frame, and randomized FK landmarks."""
    dex = MJCFKinematics(dex_path)
    bench = MJCFKinematics(bench_path)
    dex_zero_bodies, dex_axes, dex_origins = dex.forward({})
    bench_zero_bodies, bench_axes, bench_origins = bench.forward({})

    axis_errors = {}
    origin_errors = {}
    range_errors = {}
    for bench_name, (dex_name, multiplier) in BENCH_FROM_DEX.items():
        axis_errors[bench_name] = float(
            np.linalg.norm(multiplier * bench_axes[bench_name] - dex_axes[dex_name])
        )
        origin_errors[bench_name] = float(
            np.linalg.norm(bench_origins[bench_name] - dex_origins[dex_name])
        )
        dex_lower, dex_upper = dex.joint_limits[dex_name]
        mapped_limits = sorted((multiplier * dex_lower, multiplier * dex_upper))
        bench_lower, bench_upper = bench.joint_limits[bench_name]
        range_errors[bench_name] = max(
            bench_lower - mapped_limits[0], mapped_limits[1] - bench_upper, 0.0
        )

    palm_position_error = float(
        np.linalg.norm(bench_zero_bodies["rh_palm"][:3, 3] - dex_zero_bodies["robot0:palm"][:3, 3])
    )
    palm_rotation_error = _rotation_error(
        bench_zero_bodies["rh_palm"][:3, :3], dex_zero_bodies["robot0:palm"][:3, :3]
    )

    rng = np.random.RandomState(seed)
    max_landmark_position_error = 0.0
    max_landmark_rotation_error = 0.0
    for _ in range(samples):
        dex_qpos = {
            name: float(rng.uniform(lower, upper))
            for name, (lower, upper) in dex.joint_limits.items()
            if name in {value[0] for value in BENCH_FROM_DEX.values()}
        }
        bench_qpos = {
            bench_name: multiplier * dex_qpos[dex_name]
            for bench_name, (dex_name, multiplier) in BENCH_FROM_DEX.items()
        }
        dex_bodies, _, _ = dex.forward(dex_qpos)
        bench_bodies, _, _ = bench.forward(bench_qpos)
        for bench_body, dex_body in BODY_PAIRS.items():
            error = np.linalg.norm(
                bench_bodies[bench_body][:3, 3] - dex_bodies[dex_body][:3, 3]
            )
            max_landmark_position_error = max(max_landmark_position_error, float(error))
        for bench_body, dex_body in ROTATION_BODY_PAIRS.items():
            error = _rotation_error(
                bench_bodies[bench_body][:3, :3], dex_bodies[dex_body][:3, :3]
            )
            max_landmark_rotation_error = max(max_landmark_rotation_error, error)

    return {
        "dex_mjcf": str(Path(dex_path)),
        "bench_mjcf": str(Path(bench_path)),
        "sample_count": samples,
        "seed": seed,
        "max_effective_axis_error": max(axis_errors.values()),
        "max_joint_origin_error_m": max(origin_errors.values()),
        "max_range_excess_rad": max(range_errors.values()),
        "palm_position_error_m": palm_position_error,
        "palm_rotation_error_rad": palm_rotation_error,
        "max_landmark_position_error_m": max_landmark_position_error,
        "max_landmark_rotation_error_rad": max_landmark_rotation_error,
        "axis_errors": axis_errors,
        "joint_origin_errors_m": origin_errors,
        "range_excess_rad": range_errors,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dex-mjcf",
        default=str(GENERATION_ROOT / "mjcf" / "shadow_hand_wrist_free.xml"),
    )
    parser.add_argument("--bench-mjcf", required=True)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--axis-tolerance", type=float, default=0.004)
    parser.add_argument("--range-tolerance", type=float, default=0.0005)
    parser.add_argument("--palm-tolerance", type=float, default=1e-8)
    parser.add_argument("--landmark-position-tolerance", type=float, default=0.0021)
    parser.add_argument("--landmark-rotation-tolerance", type=float, default=0.004)
    return parser.parse_args()


def main():
    args = parse_args()
    report = validate_mapping(args.dex_mjcf, args.bench_mjcf, args.samples, args.seed)
    failures = []
    checks = (
        ("max_effective_axis_error", args.axis_tolerance),
        ("max_range_excess_rad", args.range_tolerance),
        ("palm_position_error_m", args.palm_tolerance),
        ("palm_rotation_error_rad", args.palm_tolerance),
        ("max_landmark_position_error_m", args.landmark_position_tolerance),
        ("max_landmark_rotation_error_rad", args.landmark_rotation_tolerance),
    )
    for field, tolerance in checks:
        if report[field] > tolerance:
            failures.append("{}={} > {}".format(field, report[field], tolerance))
    report["status"] = "passed" if not failures else "failed"
    report["failures"] = failures
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
