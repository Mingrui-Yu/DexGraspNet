#!/usr/bin/env python3
"""Generate DGN2k Shadow grasps through the DexGraspNet optimizer."""

from __future__ import absolute_import, print_function

import argparse
import copy
import json
import os
import sys
from pathlib import Path


GENERATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GENERATION_ROOT))

from experiments.bimanbodex_dgn2k.contracts import (  # noqa: E402
    discover_scene_paths,
    is_official_scale,
    load_scene_record,
)
from experiments.bimanbodex_dgn2k.runner import (  # noqa: E402
    _validate_run_config,
    run_generation,
)


DEFAULT_CONFIG = GENERATION_ROOT / "configs" / "bimanbodex_dgn2k_default.json"
DEFAULT_STORED_PREFIX = "src/curobo/content/assets/object/DGN_2k/scene_cfg"


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset-root",
        default=os.environ.get("BIMANBODEX_DGN2K_ASSET_ROOT"),
        help="DGN_2k asset directory containing scene_cfg (or BIMANBODEX_DGN2K_ASSET_ROOT).",
    )
    parser.add_argument(
        "--reference-grasp-root",
        action="append",
        default=[],
        help="Repeatable Heur-Single reference graspdata root used to reconstruct the scene union.",
    )
    parser.add_argument("--scene-list", help="Optional newline-delimited scene ids or paths.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--scale-slice", choices=("full", "official"), default="full")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--output-root", help="New output root; existing paths are rejected.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true", help="Validate and summarize inputs without writing.")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow a dirty tree for explicitly approved smoke runs.")
    parser.add_argument(
        "--confirm-synthesis-approved",
        action="store_true",
        help="Confirm the Issue records approval and the exact output root for this write-producing run.",
    )
    return parser.parse_args()


def load_config(path):
    """Load the checked-in JSON configuration."""
    with Path(path).open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("schema_version") != "dexgraspnet.dgn2k.config.v3":
        raise ValueError("unsupported config schema_version")
    return config


def main():
    """Validate inputs and optionally launch synthesis."""
    args = parse_args()
    if not args.asset_root:
        raise SystemExit("--asset-root or BIMANBODEX_DGN2K_ASSET_ROOT is required")
    asset_root = Path(args.asset_root).resolve(strict=True)
    scene_root = asset_root / "scene_cfg"
    scene_paths = discover_scene_paths(
        scene_root,
        reference_grasp_roots=args.reference_grasp_root,
        scene_list=args.scene_list,
    )
    records = [
        load_scene_record(path, scene_root, DEFAULT_STORED_PREFIX)
        for path in scene_paths
    ]
    config = copy.deepcopy(load_config(args.config))
    _validate_run_config(config)
    full_lower, full_upper = config["scale_contract"]["full_range"]
    outside_full_range = [
        record.scene_id for record in records
        if not full_lower <= record.scale <= full_upper
    ]
    if outside_full_range:
        raise ValueError(
            "selected scenes contain scales outside the configured full range: {}".format(
                outside_full_range[:5]
            )
        )
    official_lower, official_upper = config["scale_contract"]["official_range"]
    if args.scale_slice == "official":
        records = [
            record for record in records
            if is_official_scale(record.scale, official_lower, official_upper)
        ]
    if args.start < 0 or (args.end is not None and args.end < args.start):
        raise SystemExit("invalid --start/--end range")
    indexed_records = list(enumerate(records))
    indexed_records = indexed_records[args.start:args.end]
    if not indexed_records:
        raise SystemExit("selected scene range is empty")
    config["selection"] = {
        "scale_slice": args.scale_slice,
        "start": args.start,
        "end": args.end,
        "selected_scene_count": len(indexed_records),
        "stored_scene_prefix": DEFAULT_STORED_PREFIX,
    }

    summary = {
        "asset_root": str(asset_root),
        "scale_slice": args.scale_slice,
        "scene_count": len(indexed_records),
        "first_scene": indexed_records[0][1].scene_id,
        "last_scene": indexed_records[-1][1].scene_id,
        "scale_min": min(record.scale for _, record in indexed_records),
        "scale_max": max(record.scale for _, record in indexed_records),
        "candidates_per_scene": config["generation"]["candidates_per_scene"],
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if not args.output_root:
        raise SystemExit("--output-root is required unless --dry-run is used")
    if not args.confirm_synthesis_approved:
        raise SystemExit(
            "write-producing synthesis remains Ask First; pass --confirm-synthesis-approved only after the Issue records approval and output path"
        )
    manifest = run_generation(
        indexed_records,
        config,
        args.output_root,
        args.device,
        allow_dirty=args.allow_dirty,
    )
    print(json.dumps({"status": manifest["status"], "output_root": args.output_root}, indent=2))
    return 0 if not manifest["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
