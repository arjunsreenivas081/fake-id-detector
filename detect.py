"""CLI: python detect.py card.jpg [more.jpg ...] [--json]"""
import argparse
import json
import sys

from idcheck.pipeline import analyze

ICON = {"Genuine": "[ GENUINE ]", "Suspicious": "[SUSPICIOUS]", "Fake": "[   FAKE   ]"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save", help="directory to save annotated images")
    a = ap.parse_args()
    for p in a.images:
        r = analyze(open(p, "rb").read())
        if a.save:
            import os, cv2
            os.makedirs(a.save, exist_ok=True)
            b = os.path.splitext(os.path.basename(p))[0]
            cv2.imwrite(os.path.join(a.save, b + "_card.png"), r["images"]["card"])
        if a.json:
            r.pop("images"); print(json.dumps(r, indent=2, default=str)); continue
        print(f"\n{p}\n  {ICON[r['verdict']]}  risk={r['risk']:.2f}  ({r['seconds']}s)")
        for x in r["reasons"]:
            print(f"   - [{x['severity'].upper()}] {x['title']}: {x['text']}")
