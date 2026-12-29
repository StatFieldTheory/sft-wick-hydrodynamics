"""Read only the black theory strokes from the two author PNGs (arXiv v1).

Run with the path to a local arXiv source archive. No archive extraction to disk.
Coordinates are pixel centers, with the top left pixel numbered (0,0).
"""

import csv
from hashlib import sha256
import io
from pathlib import Path
import sys
import tarfile

import numpy as np
from PIL import Image

FILES = {
    2: (
        "smooth_g3_m1_mean0.05_extrapolated.png",
        "6259d00b755804e8f56410c19f6eb89f6371650694ae26076d6aa44638a14c9f",
    ),
    3: (
        "smooth_g3_m2_mean0.05.png",
        "c87f6bb3f2a5260314799554914d9145cc55f7e117b605025457de28783b8d93",
    ),
}
# Estimated affine tick maps. Last two columns exclude other panels/legends.
AXES = {
    "2a": (290.5, 1295.0, 778.85, 30600.0, 188, 395),
    "2b": (290.5, 1295.0, 1205.9, 66200.0, 1025, 1300),
    "3": (291.5, 1293.0, 117.6, 4365.0, 182, 300),
}


def read_center(image, panel, col):
    low, high = AXES[panel][-2:]
    if panel == "3" and col < 800:
        low = 233  # inset legend
    rgb = image[low:high, col, :3].astype(float)
    rows = np.arange(low, high)
    # Black has low green intensity, even under the edge of the mint line.
    ink = (rgb.max(axis=1) < 165) & (rgb[:, 1] < 165)
    if panel == "2b":
        ink &= rows != 1206  # horizontal zero line
    ys = rows[ink]
    if not len(ys) or np.ptp(ys) > 11:
        return np.nan
    # A mint overplot can obscure one side of the ~7 px black stroke.
    if np.ptp(ys) < 5:
        mint = (rgb[:, 1] - rgb[:, 0] > 52) & (rgb[:, 1] > 165)
        mid = np.mean(ys)
        nearby = rows[mint & (abs(rows - mid) < 7)]
        if not len(nearby):
            return np.nan
        return ys[0] + 3 if np.mean(nearby) > mid else ys[-1] - 3
    return (ys[0] + ys[-1]) / 2


def extract(path):
    with tarfile.open(path, "r:*") as tar:
        for fig, (filename, digest) in FILES.items():
            raw = tar.extractfile(filename).read(2_000_000)
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Use arXiv:2612.39659v1 sources for {filename}")
            image = np.asarray(Image.open(io.BytesIO(raw)))
            for key, (x0, dx, y0, dy, *_) in AXES.items():
                if key[0] != str(fig):
                    continue
                # Sample interior polyline nodes, skipping the two steep ends.
                for j in range(1, 40):
                    r = 0.01 + 0.0245 * j
                    x = round(x0 + dx * r)
                    y = np.nanmedian([read_center(image, key, i) for i in range(x - 1, x + 2)])
                    if not np.isfinite(y):
                        raise ValueError(f"Unresolved stroke at {key}, {r}")
                    yield key, f"{r:.4f}", f"{(y0 - y) / dy:.9g}"


if __name__ == "__main__":
    points = list(extract(sys.argv[1]))
    with Path("data/black_lines.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["panel", "ratio", "ordinate"])
        writer.writerows(points)
