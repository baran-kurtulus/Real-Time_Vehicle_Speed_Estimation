"""İhlal olaylarının kalıcı kaydı (SQLite) ve kanıt görüntüleri.

Kanıt görüntüsü aracın kırpılmış karesidir ve plaka içerir (kişisel veri, KVKK). Rapor/sunum için
`anonymize=True` ile kırpıntının alt yarısı (plaka bölgesi) bulanıklaştırılır.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from vse.violations.engine import Violation

SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    lane INTEGER NOT NULL,
    speed_kmh REAL NOT NULL,
    limit_kmh REAL NOT NULL,
    threshold_kmh REAL NOT NULL,
    excess_kmh REAL NOT NULL,
    t_s REAL NOT NULL,
    frame INTEGER NOT NULL,
    evidence TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def anonymize_crop(crop: np.ndarray) -> np.ndarray:
    out = crop.copy()
    h = out.shape[0]
    lower = out[h // 2 :]
    k = max(15, (min(lower.shape[:2]) // 4) | 1)
    out[h // 2 :] = cv2.GaussianBlur(lower, (k, k), 0)
    return out


class EventStore:
    def __init__(self, db_path: str | Path, source: str, evidence_dir: str | Path | None = None,
                 anonymize: bool = False):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.db_path)
        self.con.executescript(SCHEMA)
        self.source = source
        self.evidence_dir = Path(evidence_dir) if evidence_dir else None
        if self.evidence_dir:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.anonymize = anonymize

    def add(self, v: Violation, crop: np.ndarray | None = None) -> int:
        evidence = None
        if crop is not None and self.evidence_dir is not None and crop.size:
            img = anonymize_crop(crop) if self.anonymize else crop
            name = f"{self.source}_f{v.frame}_id{v.track_id}_{v.speed_kmh:.0f}kmh.jpg"
            cv2.imwrite(str(self.evidence_dir / name), img)
            evidence = name
        cur = self.con.execute(
            "INSERT INTO violations (source, track_id, lane, speed_kmh, limit_kmh, threshold_kmh, excess_kmh,"
            " t_s, frame, evidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (self.source, v.track_id, v.lane, round(v.speed_kmh, 2), v.limit_kmh, v.threshold_kmh,
             round(v.excess_kmh, 2), round(v.t, 3), v.frame, evidence),
        )
        self.con.commit()
        return int(cur.lastrowid)

    def all(self) -> list[dict]:
        self.con.row_factory = sqlite3.Row
        rows = [dict(r) for r in self.con.execute("SELECT * FROM violations ORDER BY id")]
        self.con.row_factory = None
        return rows

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
