"""One table over data sets and detectors from the files of defects.py. usage: defsum2.py DATA=FILE.json [...]"""
import json
import sys

import numpy as np

KEYS = ["class", "class + iou order", "class + false alarms last", "class + box", "box", "background", "missed"]
rows = []
for arg in sys.argv[1:]:
    data, f = arg.split("=", 1)
    for name, r in json.load(open(f, encoding="utf-8")).items():
        rows.append((data, name, r))

print("1. mAP and the gain in mAP when one kind of error is corrected (class + X: X after the class correction)")
print(f"{'':20s}{'mAP':>6s}{'AP50':>6s}{'AP75':>6s} | {'class':>6s}{'+IoU order':>11s}{'+FA last':>9s}{'+box':>7s} | {'box':>6s}{'backgr.':>8s}{'missed':>7s}")
for data, name, r in rows:
    L = r["ladder"]
    b = L["as it is"]["mAP"]
    c = L["class"]["mAP"]
    print(f"{data + ' ' + name:20s}{b:6.1f}{L['as it is']['AP50']:6.1f}{L['as it is']['AP75']:6.1f} | {c - b:6.1f}{L['class + iou order']['mAP'] - c:11.1f}"
          f"{L['class + false alarms last']['mAP'] - c:9.1f}{L['class + box']['mAP'] - c:7.1f} | {L['box']['mAP'] - b:6.1f}{L['background']['mAP'] - b:8.1f}{L['missed']['mAP'] - b:7.1f}")

print("\n2. found objects (1 false alarm per frame), right class, boxes, time, scores")
print(f"{'':20s}{'found':>6s}{'right':>6s}{'IoU':>6s}{'>=.85':>6s} | {'centre err':>10s}{'lag':>6s} | {'flicker':>8s}{'lost':>6s}{'wrong stays':>12s} | {'score~IoU':>10s}{'AUC':>6s}")
for data, name, r in rows:
    g = {x["group"]: x for x in r["when"]["groups"]}["all"]
    B, T, S = r["boxes"], r["time"], r["scores"]
    lag = B["median offset along the motion (pixels, - = behind)"]
    print(f"{data + ' ' + name:20s}{g['found']:6.1f}{g['right class']:6.1f}{B['mean IoU']:6.1f}{B['IoU >= 0.85']:6.1f} | {B['median centre error (pixels)']:10.2f}"
          f"{(lag if lag is not None else np.nan):6.2f} | {T.get('predicted class changes between two frames (%)', np.nan):8.1f}"
          f"{T.get('found objects that are lost in the next frame (%)', np.nan):6.1f}{T.get('wrong class stays wrong (%)', np.nan):12.1f} | "
          f"{S.get('Spearman correlation of score and IoU (right detections)', np.nan):10.2f}{S.get('right detection scores higher than a wrong one (AUC)', np.nan):6.2f}")

print("\n3. found / right class in thirds (low | high) and the regression on the right class (* = 95% interval without 0)")
for data, name, r in rows:
    G = {x["group"].split(" (")[0]: x for x in r["when"]["groups"]}
    out = []
    for c in ("size", "speed", "age", "candidate cells", "contrast", "events around per 1000 px"):
        lo, hi = G.get(f"{c}: low"), G.get(f"{c}: high")
        if lo and hi:
            out.append(f"{c}: {lo['found']:.0f}/{lo['right class']:.0f} | {hi['found']:.0f}/{hi['right class']:.0f}")
    print(f"{data + ' ' + name:20s}" + "; ".join(out))
    reg = r["when"]["regression"]
    print(f"{'':20s}" + "; ".join(f"{k} {v[0]:+.2f}" + ("*" if v[1] * v[2] > 0 else "") for k, v in reg.items()))
