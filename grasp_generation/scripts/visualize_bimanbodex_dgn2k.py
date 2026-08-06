#!/usr/bin/env python3
"""Visualize exported DGN2k stages and accepted optimizer checkpoints."""

from __future__ import absolute_import, print_function

import argparse
import os
import sys
from pathlib import Path


GENERATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATION_ROOT))

from experiments.bimanbodex_dgn2k.visualizer import DGN2kViserApp  # noqa: E402


def parse_args():
    """Parse viewer options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, help="Existing #22 synthesis output root.")
    parser.add_argument(
        "--asset-root",
        default=os.environ.get("BIMANBODEX_DGN2K_ASSET_ROOT"),
        help="DGN_2k root containing scene_cfg, or BIMANBODEX_DGN2K_ASSET_ROOT.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--mode",
        choices=("three_poses", "optimization_trace"),
        default="three_poses",
    )
    parser.add_argument("--scene-id")
    parser.add_argument("--candidate-index", type=int, default=0)
    parser.add_argument("--stage", choices=("pregrasp", "grasp", "squeeze"), default="grasp")
    return parser.parse_args()


def main():
    """Launch the read-only Viser application."""
    args = parse_args()
    if not args.asset_root:
        raise SystemExit("--asset-root or BIMANBODEX_DGN2K_ASSET_ROOT is required")
    app = DGN2kViserApp(
        output_root=args.output_root,
        asset_root=args.asset_root,
        host=args.host,
        port=args.port,
        initial_mode=args.mode,
        initial_scene_id=args.scene_id,
        initial_candidate=args.candidate_index,
        initial_stage=args.stage,
    )
    return app.start()


if __name__ == "__main__":
    sys.exit(main())
