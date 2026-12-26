"""Evaluate the detector on synthetic samples.

    python evaluate.py --n 8              # generate fresh samples (different seed) and evaluate
    python evaluate.py --dir samples      # evaluate an existing labelled folder (needs labels.csv)
"""
import argparse
import csv
import os
import tempfile
from collections import Counter, defaultdict

import numpy as np

import generate_samples
from idcheck.pipeline import analyze

V = ["Genuine", "Suspicious", "Fake"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--dir")
    ap.add_argument("--metrics", action="store_true", help="print per-check metric medians by kind")
    ap.add_argument("--errors", action="store_true", help="print every wrong prediction with reasons")
    a = ap.parse_args()
    d = a.dir or tempfile.mkdtemp(prefix="idsamples_")
    if not a.dir:
        generate_samples.build(d, a.n, a.seed)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"))))
    cm = defaultdict(Counter)           # kind -> predicted counter
    per_mode = defaultdict(Counter)
    met = defaultdict(lambda: defaultdict(list))
    errs, tsum = [], 0.0
    for r in rows:
        res = analyze(open(os.path.join(d, r["file"]), "rb").read())
        tsum += res["seconds"]
        cm[r["kind"]][res["verdict"]] += 1
        ok = res["verdict"] == r["expected"]
        per_mode[r["mode"]]["ok" if ok else "bad"] += 1
        for c in res["checks"]:
            for k, v in c["data"].items():
                if isinstance(v, (int, float)):
                    met[r["kind"]][f"{c['id']}.{k}"].append(v)
            met[r["kind"]][f"{c['id']}.RISK"].append(c["risk"])
        if not ok:
            errs.append((r, res))
    print(f"\n{'kind':18s} {'expected':11s} " + " ".join(f"{v:>10s}" for v in V))
    exp = {r["kind"]: r["expected"] for r in rows}
    tot_ok = tot = 0
    for kind, e in exp.items():
        c = cm[kind]
        n = sum(c.values()); tot += n; tot_ok += c[e]
        print(f"{kind:18s} {e:11s} " + " ".join(f"{c[v]:10d}" for v in V) + f"   {100*c[e]/n:5.0f}% exact")
    gen = cm["genuine"]
    forged = [k for k, e in exp.items() if e != "Genuine"]
    flagged = sum(cm[k][v] for k in forged for v in ("Suspicious", "Fake"))
    nforged = sum(sum(cm[k].values()) for k in forged)
    print(f"\nexact-verdict accuracy : {100*tot_ok/tot:.1f}%  ({tot_ok}/{tot})")
    print(f"genuine accepted       : {100*gen['Genuine']/sum(gen.values()):.1f}%   (false alarms {gen['Suspicious']+gen['Fake']})")
    print(f"forgeries flagged      : {100*flagged/nforged:.1f}%   (missed {nforged-flagged})")
    print(f"forgeries passed as Genuine: {sum(cm[k]['Genuine'] for k in forged)}")
    print(f"mean time / image      : {tsum/len(rows):.2f}s")
    if a.metrics:
        for kind in exp:
            print(f"\n== {kind}")
            for k, v in sorted(met[kind].items()):
                print(f"   {k:28s} med={np.median(v):8.2f} min={min(v):8.2f} max={max(v):8.2f}")
    if a.errors:
        for r, res in errs:
            print(f"\nX {r['file']} expected {r['expected']} got {res['verdict']} risk={res['risk']}")
            for x in res["reasons"][:4]:
                print(f"     [{x['severity']}] {x['title']}: {x['text'][:140]}")
