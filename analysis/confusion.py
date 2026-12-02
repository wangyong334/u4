"""Which classes are taken for which? Confusion of the found objects (as in defects.py), in % of each true class,
and the share of all class errors that fall on the three most frequent pairs. usage: confusion.py ANN GAP NAME=DET [...]"""
import json
import sys

sys.dont_write_bytecode = True
import numpy as np

import defects as D

ann, gap = sys.argv[1], float(sys.argv[2])
obj = D.Objects(json.load(open(ann, encoding="utf-8")), gap)
nc = len(obj.cats)
short = [n[:7] for n in obj.names]
for arg in sys.argv[3:]:
    name, f = arg.split("=", 1)
    dets = json.load(open(f, encoding="utf-8"))
    det = D.Detections(dets, obj)
    del dets
    best = D.found_objects(det, obj)
    ok = best >= 0
    m = np.zeros((nc, nc))
    np.add.at(m, (obj.cls[ok], det.cls[best[ok]]), 1)
    print(f"\n{ann} {name}: rows = true class (number of found objects), columns = predicted class, % of the row")
    print(f"{'':16s}" + "".join(f"{s:>8s}" for s in short))
    for k in range(nc):
        if m[k].sum():
            print(f"{short[k]:>8s} ({int(m[k].sum()):5d})" + "".join(f"{100 * v / m[k].sum():8.0f}" for v in m[k]))
    off = m.copy()
    np.fill_diagonal(off, 0)
    top = np.argsort(off.ravel())[::-1][:3]
    print("   most frequent errors: " + "; ".join(f"{obj.names[i // nc]} -> {obj.names[i % nc]} {100 * off.ravel()[i] / off.sum():.0f}% of all errors" for i in top))
    # are the errors of an object the same over its track?
    if obj.track is not None:
        same = []
        for t in np.unique(obj.track[ok]):
            k = ok & (obj.track == t)
            wrong = det.cls[best[k]][det.cls[best[k]] != obj.cls[k]]
            if len(wrong) >= 4:
                same.append(np.bincount(wrong).max() / len(wrong))
        print(f"   tracks with at least 4 wrong frames: {len(same)}; share of their wrong frames that name the same wrong class: {100 * np.mean(same):.0f}% (median {100 * np.median(same):.0f}%)")
