from __future__ import annotations
from dataclasses import dataclass
import json, math
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class GridBoardConfig:
    dictionary: str
    columns: int
    rows: int
    marker_size_mm: float
    marker_gap_mm: float
    margin_mm: float
    ids: tuple[int, ...]
    @property
    def width_mm(self): return self.columns*self.marker_size_mm+(self.columns-1)*self.marker_gap_mm+2*self.margin_mm
    @property
    def height_mm(self): return self.rows*self.marker_size_mm+(self.rows-1)*self.marker_gap_mm+2*self.margin_mm

def load_config(path: str | Path | None = None) -> GridBoardConfig:
    config_path = _DEFAULT_CONFIG if path is None else Path(path)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid GridBoard configuration: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("GridBoard configuration must be a JSON object")
    try:
        dictionary = raw["dictionary"]
        if not isinstance(dictionary, str) or not dictionary.startswith("DICT_"):
            raise ValueError("dictionary must name an OpenCV DICT_* dictionary")
        if "grid_size" in raw:
            grid = raw["grid_size"]
            if not isinstance(grid, list) or len(grid) != 2:
                raise ValueError("grid_size must be [columns, rows]")
            columns, rows = grid
            marker_size = float(raw["marker_size_m"]) * 1000.0
            marker_gap = float(raw["marker_gap_m"]) * 1000.0
            margin = float(raw["print_margin_m"]) * 1000.0
            ids_value = raw["marker_ids"]
        else:
            columns, rows = raw["columns"], raw["rows"]
            marker_size = float(raw["marker_size_mm"])
            marker_gap = float(raw["marker_gap_mm"])
            margin = float(raw["margin_mm"])
            ids_value = raw["ids"]
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (columns, rows)):
            raise ValueError("columns and rows must be positive integers")
        if not isinstance(ids_value, (list, tuple)) or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in ids_value
        ):
            raise ValueError("marker IDs must be non-negative integers")
        ids = tuple(ids_value)
        if len(ids) != columns * rows or len(set(ids)) != len(ids):
            raise ValueError("marker IDs must be unique and match columns * rows")
        dimensions = (marker_size, marker_gap, margin)
        if not all(math.isfinite(v) for v in dimensions) or marker_size <= 0 or marker_gap < 0 or margin < 0:
            raise ValueError("invalid physical marker dimensions")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid GridBoard configuration: {exc}") from exc
    return GridBoardConfig(dictionary, columns, rows, marker_size, marker_gap, margin, ids)

def _opencv(config):
    try:
        import cv2
        import numpy as np
        aruco=cv2.aruco
    except (ImportError,AttributeError) as exc: raise RuntimeError("OpenCV contrib with cv2.aruco is required") from exc
    dict_id=getattr(aruco,config.dictionary,None)
    if dict_id is None or not config.dictionary.startswith("DICT_"): raise ValueError(f"unknown dictionary: {config.dictionary}")
    dictionary=aruco.getPredefinedDictionary(dict_id)
    board=aruco.GridBoard((config.columns,config.rows),config.marker_size_mm,config.marker_gap_mm,dictionary,np.asarray(config.ids,dtype=np.int32))
    return cv2,aruco,dictionary,board

def _modules(aruco,dictionary,marker_id):
    side=120; image=aruco.generateImageMarker(dictionary,marker_id,side,borderBits=1); n=int(dictionary.markerSize)+2
    return [[int(image[int((r+.5)*side/n),int((c+.5)*side/n)])<128 for c in range(n)] for r in range(n)]

def generate_svg(config: GridBoardConfig, output: str | Path) -> Path:
    _,aruco,dictionary,_=_opencv(config); m,gap,margin=config.marker_size_mm,config.marker_gap_mm,config.margin_mm
    width,height=config.width_mm,config.height_mm
    parts=[f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width:g}mm\" height=\"{height:g}mm\" viewBox=\"0 0 {width:g} {height:g}\">",f"<rect width=\"{width:g}\" height=\"{height:g}\" fill=\"white\"/>"]
    for i,marker_id in enumerate(config.ids):
        col,row=i%config.columns,i//config.columns; x,y=margin+col*(m+gap),margin+row*(m+gap)
        parts.append(f"<g data-marker-id=\"{marker_id}\" data-dictionary=\"{config.dictionary}\">"); grid=_modules(aruco,dictionary,marker_id); n=len(grid)
        for r in range(n):
            for c in range(n):
                if grid[r][c]:
                    x0,x1=x+c*m/n,x+(c+1)*m/n; y0,y1=y+r*m/n,y+(r+1)*m/n
                    parts.append(f"<rect x=\"{x0:.6f}\" y=\"{y0:.6f}\" width=\"{x1-x0:.6f}\" height=\"{y1-y0:.6f}\" fill=\"black\"/>")
        parts.append("</g>")
    parts.append("</svg>"); target=Path(output); target.parent.mkdir(parents=True,exist_ok=True); target.write_text(chr(10).join(parts),encoding="utf-8"); return target

def generate_png(config: GridBoardConfig, output: str | Path, dpi: int=300) -> Path:
    if dpi<72 or dpi>2400: raise ValueError("dpi must be between 72 and 2400")
    cv2,_,_,board=_opencv(config); scale=dpi/25.4
    size=(round(config.width_mm*scale),round(config.height_mm*scale)); margin=round(config.margin_mm*scale)
    image=board.generateImage(size,marginSize=margin,borderBits=1); target=Path(output); target.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(target),image): raise OSError(f"could not write image: {target}")
    return target
