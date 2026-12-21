"""config/default.yaml okuma ve modül yapılandırmalarına dönüştürme."""

from __future__ import annotations

from pathlib import Path

import yaml

from vse.speed.estimator import SpeedConfig
from vse.violations.engine import ViolationConfig

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "config" / "default.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def speed_config(sp: dict) -> SpeedConfig:
    ls = sp.get("lane_scale")
    lane_scale = dict(zip((1, 2, 3), ls)) if isinstance(ls, list) else ls
    return SpeedConfig(method=sp.get("method", "regression"), zone=sp.get("zone", "all"),
                       window_s=sp.get("window_s", 1.0), min_points=sp.get("min_points", 8),
                       border_margin_px=sp.get("border_margin_px", 8.0), scale=sp.get("scale", 1.0),
                       lane_scale=lane_scale)


def violation_config(vc: dict, limit: float | None = None, tolerance: float | None = None) -> ViolationConfig:
    return ViolationConfig(
        limit_kmh=limit if limit is not None else vc.get("limit_kmh", 60.0),
        tolerance_kmh=tolerance if tolerance is not None else vc.get("tolerance_kmh", 0.0),
        tolerance_pct=vc.get("tolerance_pct", 0.0),
        confirm_frames=vc.get("confirm_frames", 5),
    )
