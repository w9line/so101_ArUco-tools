from __future__ import annotations

import argparse
from pathlib import Path

from robovlm.aruco_board import load_board_config, save_board_png, save_board_svg


def main() -> int:
    parser = argparse.ArgumentParser(description="Render configured ArUco PNG and exact-size SVG assets.")
    parser.add_argument("--config", type=Path, help="JSON board definition (defaults to config/aruco_board.json)")
    parser.add_argument("--output-dir", type=Path, default=Path("aruco_board_assets"))
    parser.add_argument("--dpi", type=int, default=300, help="render resolution in pixels per inch")
    args = parser.parse_args()

    config = load_board_config(args.config)
    png_path = save_board_png(config, args.output_dir / "board_texture.png", dpi=args.dpi)
    svg_path = save_board_svg(config, args.output_dir / "board_print.svg", dpi=args.dpi)
    width_mm, height_mm = (dimension * 1000 for dimension in config.board_size_m)
    print(f"Rendered {config.dictionary} IDs {list(config.marker_ids)}")
    print(f"Physical size: {width_mm:g} mm x {height_mm:g} mm at {args.dpi} DPI")
    print(f"Texture PNG: {png_path}")
    print(f"Printable SVG: {svg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
