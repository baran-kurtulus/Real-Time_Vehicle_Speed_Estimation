"""vehicle-dsm reposundaki kalibrasyonu (matrix.txt + lanes.xml) proje YAML biçimine çevirir.

Kaynak: https://github.com/dluvizon/vehicle-dsm (MIT, (c) 2018 Diogo Luvizon)
Kullanım:
    .venv\\Scripts\\python.exe tools\\import_luvizon_calib.py MATRIX_TXT LANES_XML [-o config\\cameras\\utfpr.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from vse.calibration.homography import CameraCalibration

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix_txt", type=Path)
    ap.add_argument("lanes_xml", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=ROOT / "config" / "cameras" / "utfpr.yaml")
    args = ap.parse_args()

    cal = CameraCalibration.from_luvizon(args.matrix_txt, args.lanes_xml)
    cal.save(args.out)
    print(f"{args.out} yazıldı ({len(cal.lanes)} şerit)")
    for ln in cal.lanes:
        tl, tr, br, bl = ln.to_world(ln.roi)
        print(f"  şerit {ln.id}: genişlik üst {np.linalg.norm(tr - tl):.2f} m, alt {np.linalg.norm(br - bl):.2f} m, "
              f"boy {np.linalg.norm(bl - tl):.2f} m")


if __name__ == "__main__":
    main()
