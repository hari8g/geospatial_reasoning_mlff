#!/usr/bin/env python3
"""
scripts/build_bev_map.py

One-time BEV map generation for MLFF gantries.
Run this after civil survey data is entered into gantry_<ID>.yaml.

Usage:
    python scripts/build_bev_map.py --gantry config/gantry_G001.yaml
    python scripts/build_bev_map.py --all
    python scripts/build_bev_map.py --gantry config/gantry_G001.yaml --visualise
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def build_one(config_path: str, visualise: bool = False):
    from core.bev.map_builder import BEVMapBuilder
    import numpy as np

    builder = BEVMapBuilder(config_path)
    bev = builder.build()
    builder.save(bev)

    eigvals = np.linalg.eigvalsh(bev.k_view)
    print(f"\n{'─'*55}")
    print(f"  Gantry:    {bev.gantry_id}")
    print(f"  Sensors:   {len(bev.sensor_poses)}")
    print(f"  BEV image: {bev.bev_image.shape}")
    print(f"  K_view:    {bev.k_view.shape}  PSD=True  min_eig={eigvals.min():.4f}")
    print(f"  Coverage:  {100*bev.coverage_mask.mean():.1f}% of BEV plane")
    print(f"  Saved to:  {builder.bev_cfg['output_path']}")
    print(f"{'─'*55}")

    if visualise:
        try:
            import cv2
            cv2.imshow(f"BEV Map — {bev.gantry_id}", bev.bev_image)
            print("Press any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except ImportError:
            print("  (cv2 not available for visualisation)")

    return bev


def main():
    parser = argparse.ArgumentParser(description="Build MLFF-Vision BEV maps")
    parser.add_argument("--gantry", help="Path to gantry config YAML")
    parser.add_argument("--all", action="store_true", help="Build all gantries in config/")
    parser.add_argument("--visualise", action="store_true", help="Show BEV image after build")
    args = parser.parse_args()

    if args.all:
        configs = sorted(Path("config").glob("gantry_*.yaml"))
        if not configs:
            print("No gantry configs found in config/")
            return
        for cfg in configs:
            build_one(str(cfg), args.visualise)
    elif args.gantry:
        build_one(args.gantry, args.visualise)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
