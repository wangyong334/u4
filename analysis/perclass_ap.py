"""AP of every class (official pycocotools), next to the share of the class in the training boxes, and the AP after the
class correction of defects.py. Shows whether rare classes lose more. usage: perclass_ap.py DATA GAP NAME=DET [...]"""
import json
import os
import sys

sys.dont_write_bytecode = True
import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import defects as D

root, gap = sys.argv[1], float(sys.argv[2])
obj = D.Objects(json.load(open(os.path.join(root, "annotations", "test.json"), encoding="utf-8")), gap)
train = json.load(open(os.path.join(root, "annotations", "train.json"), encoding="utf-8"))
share = np.bincount([obj.cats.index(a["category_id"]) for a in train["annotations"]], minlength=len(obj.cats)) / len(train["annotations"])
val = np.bincount(obj.cls, minlength=len(obj.cats))


def per_class(image, cls, box, score, keep):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dict(obj.data)
        coco.createIndex()
        idx = np.flatnonzero(keep)
        res = np.column_stack((image[idx].astype(float), box[idx], score[idx], np.array(obj.cats)[cls[idx]].astype(float)))
        e = COCOeval(coco, coco.loadRes(res), "bbox")
        e.evaluate()
        e.accumulate()
    p = e.eval["precision"][:, :, :, 0, 2]  # IoU, recall, class
    out = []
    for k in range(len(obj.cats)):
        v = p[:, :, k]
        out.append((100 * v[v > -1].mean() if (v > -1).any() else np.nan, 100 * v[0][v[0] > -1].mean() if (v[0] > -1).any() else np.nan))
    return out


print(f"{root}: class, share of the training boxes, objects in the validation part")
print("   " + "; ".join(f"{n} {100 * s:.1f}% ({v})" for n, s, v in zip(obj.names, share, val)))
for arg in sys.argv[3:]:
    name, f = arg.split("=", 1)
    dets = json.load(open(f, encoding="utf-8"))
    det = D.Detections(dets, obj)
    del dets
    a = per_class(det.image, det.cls, det.box, det.score, det.used)
    image, cls, box, score, keep, _ = D.corrected(det, obj, ("class",))
    b = per_class(image, cls, box, score, keep)
    best = D.found_objects(det, obj)
    f_ = best >= 0
    right = [100 * (det.cls[best[f_ & (obj.cls == k)]] == k).mean() if (f_ & (obj.cls == k)).any() else np.nan for k in range(len(obj.cats))]
    print(f"  {name}: class: mAP / AP50 as it is | after the class correction | right class of the found objects")
    for k, n in enumerate(obj.names):
        if val[k]:
            print(f"     {n:11s} share {100 * share[k]:5.1f}%   {a[k][0]:5.1f} / {a[k][1]:5.1f}  |  {b[k][0]:5.1f} / {b[k][1]:5.1f}  |  {right[k]:5.1f}")
    m = val > 0
    r = np.corrcoef(np.log(share[m]), np.array([x[1] for x in a])[m])[0, 1]
    print(f"     correlation of log(share) and AP50 over the classes: {r:+.2f}")
