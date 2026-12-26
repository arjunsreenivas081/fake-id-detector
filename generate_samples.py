"""Generate synthetic genuine + forged ID card images with ground-truth labels.

    python generate_samples.py --n 3 --out samples
"""
import argparse
import csv
import os

import numpy as np

from idcheck import forgery

# kind -> expected verdict
KINDS = {
    "genuine": "Genuine",
    "genuine_expired": "Suspicious",
    "genuine_blurry": "Suspicious",
    "photo_swap": "Fake",
    "text_edit_name": "Fake",
    "text_edit_roll": "Fake",
    "text_edit_valid": "Fake",
    "forged_qr": "Fake",
    "no_qr": "Fake",
    "photocopy": "Fake",
    "fake_template": "Fake",
    "recapture": "Suspicious",
}


def build(out, n, seed=7, kinds=None):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for kind in (kinds or KINDS):
        for i in range(n):
            st = forgery.make_student(rng, expired=(kind in ("genuine_expired", "text_edit_valid")))
            card = forgery.forge(kind, st, rng)
            for mode in ("scan", "photo"):
                data = forgery.capture(card, rng, mode, forged=kind not in ("recapture",) and not kind.startswith("genuine"))
                fn = f"{kind}_{i:02d}_{mode}.jpg"
                with open(os.path.join(out, fn), "wb") as f:
                    f.write(data)
                rows.append([fn, kind, KINDS[kind], mode])
    with open(os.path.join(out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "kind", "expected", "mode"]); w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="cards per kind (each saved as scan + photo)")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rows = build(a.out, a.n, a.seed)
    print(f"wrote {len(rows)} images + labels.csv to {a.out}/")
