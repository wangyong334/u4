"""Where does a detector lose its score? Error analysis of a detection file, after TIDE (Bolya et al., ECCV 2020).

  python analyze_errors.py --ann ../prepared_coco/real/annotations/test.json --res run/fddnet_real/detections.json
  (several files can be compared: --res NAME=FILE NAME=FILE ...)

Needs no GPU and no PyTorch. The file format and its checks are those of eval_coco.py, and the AP50 computed here is
compared with the official COCO code. This is only for understanding a result; the scores to report come from
eval_coco.py.

Every wrong detection has exactly one kind of error (same order of tests as TIDE). "lost to" is the gain in AP50 if all
errors of this kind are corrected:
  class       IoU >= 0.5 with an object of another class: the class is corrected
  box         IoU 0.1-0.5 with an object of the same class: the box is corrected
              (class, box: a detection of an object that is already found is deleted instead)
  both        wrong class and poor box: deleted
  double      the object is already found: deleted
  background  IoU < 0.1 with every object: deleted
  missed      objects that no detection, also after a correction, can match: taken out of the number of objects
Without classes: AP50 if only finding the objects counts. At one false alarm per frame on average: the share of the
objects that are found (recall), how many of these have the right class, and the mean IoU of their boxes.
"""
import argparse
import contextlib
import io
import json
import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402

from esod.coco_eval import annotation_name, coco_evaluate, read_detections  # noqa: E402

KINDS = ("class", "box", "both", "double", "background", "missed")
RECALLS = np.linspace(0, 1, 101)


def iou_matrix(a, b):
    """IoU of all pairs of [x, y, w, h] boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    end = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = (end - np.maximum(a[:, None, :2], b[None, :, :2])).clip(0).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter)


def average_precision(scores, hits, n_objects):
    """COCO average precision (101 recall values) at one IoU threshold."""
    if len(scores) == 0:
        return 0.0
    tp = np.cumsum(np.asarray(hits)[np.argsort(-np.asarray(scores), kind="stable")])
    precision = np.maximum.accumulate((tp / np.arange(1, len(tp) + 1))[::-1])[::-1]
    return float(np.append(precision, 0)[np.searchsorted(tp / n_objects, RECALLS)].mean())


def mean_ap(items, n_objects):
    """items: {class: [(score, hit)]}; n_objects: {class: number of objects}. Classes without objects do not count."""
    return 100 * float(np.mean([average_precision(*zip(*items[c]), n) if c in items else 0.0
                                for c, n in n_objects.items() if n > 0]))


def best_per_class(detections, limit=100):
    """The `limit` best detections of each class, best score first, as in COCO."""
    count, out = {}, []
    for d in sorted(detections, key=lambda d: -d["score"]):
        count[d["category_id"]] = count.get(d["category_id"], 0) + 1
        if count[d["category_id"]] <= limit:
            out.append(d)
    return out


def analyse(coco_gt, detections):
    objects = {i: [] for i in coco_gt.getImgIds()}
    for a in coco_gt.dataset["annotations"]:
        objects[a["image_id"]].append(a)
    found = {i: [] for i in objects}
    for d in detections:
        found[d["image_id"]].append(d)
    classes = coco_gt.getCatIds()
    n_objects = {c: sum(a["category_id"] == c for a in coco_gt.dataset["annotations"]) for c in classes}
    rows, missed, finding = [], dict.fromkeys(classes, 0), []
    for image in sorted(objects):
        objs, dets = objects[image], best_per_class(found[image])
        overlap = iou_matrix(np.array([d["bbox"] for d in dets], float).reshape(-1, 4),
                             np.array([a["bbox"] for a in objs], float).reshape(-1, 4))
        obj_class = np.array([a["category_id"] for a in objs], int)
        used, hit = np.zeros(len(objs), bool), np.zeros(len(dets), bool)
        for i, d in enumerate(dets):  # matching as in COCO: the free object of this class with the largest IoU
            value = np.where((obj_class == d["category_id"]) & ~used, overlap[i], -1)
            if len(objs) and value.max() >= 0.5:
                used[len(objs) - 1 - value[::-1].argmax()], hit[i] = True, True
        reachable = np.zeros(len(objs), bool)
        for i, d in enumerate(dets):
            kind, target = "", -1
            if not hit[i]:
                kind = "background"
                if len(objs):
                    same = np.where(obj_class == d["category_id"], overlap[i], -1)
                    other = np.where(obj_class != d["category_id"], overlap[i], -1)
                    if 0.1 <= same.max() < 0.5:
                        kind, target = "box", int(same.argmax())
                    elif other.max() >= 0.5:
                        kind, target = "class", int(other.argmax())
                    elif same.max() >= 0.5:
                        kind = "double"
                    elif overlap[i].max() >= 0.1:
                        kind = "both"
            if target >= 0:
                reachable[target] = True
            free = target >= 0 and not used[target]
            rows.append((d["score"], d["category_id"], bool(hit[i]), kind, (image, target) if free else None,
                         int(obj_class[target]) if free else 0))
        for j in np.flatnonzero(~used & ~reachable):
            missed[int(obj_class[j])] += 1
        taken = np.zeros(len(objs), bool)
        for i, d in enumerate(dets):  # finding objects, without classes
            value = np.where(taken, -1, overlap[i])
            j = int(value.argmax()) if len(objs) and value.max() >= 0.5 else -1
            if j >= 0:
                taken[j] = True
                finding.append((d["score"], True, d["category_id"] == obj_class[j], overlap[i, j]))
            elif not len(objs) or overlap[i].max() < 0.5:  # another box on a found object is not a false alarm here
                finding.append((d["score"], False, False, 0.0))
    rows.sort(key=lambda r: -r[0])

    def score(kind=None, objects_per_class=None):
        """AP50 after the errors of this kind are corrected."""
        items, taken = {}, set()
        for s, c, ok, k, target, target_class in rows:
            if kind is None or k != kind:
                items.setdefault(c, []).append((s, ok))
            elif kind in ("class", "box") and target is not None and target not in taken:
                taken.add(target)
                items.setdefault(target_class, []).append((s, True))
        return mean_ap(items, objects_per_class or n_objects)

    ap50 = score()
    out = {"AP50": ap50}
    for kind in KINDS[:-1]:
        out["lost to: " + kind] = score(kind) - ap50
    out["lost to: missed"] = score(None, {c: n_objects[c] - missed[c] for c in classes}) - ap50
    finding.sort(key=lambda r: -r[0])
    s, h, right, quality = (np.array(v) for v in zip(*finding)) if finding else (np.zeros(0),) * 4
    total = sum(n_objects.values())
    out["AP50 without classes"] = 100 * average_precision(s, h.astype(bool), total)
    n = int(np.searchsorted(np.cumsum(~h.astype(bool)), len(objects), side="right"))
    top = h[:n].astype(bool)
    out["found (1 false alarm/frame)"] = 100 * top.sum() / total
    out["right class of the found"] = 100 * right[:n][top].mean() if top.any() else 0.0
    out["mean IoU of the found"] = 100 * quality[:n][top].mean() if top.any() else 0.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="registered COCO annotation json")
    ap.add_argument("--res", required=True, nargs="+", help="detection result json, or NAME=FILE")
    ap.add_argument("--out", help="also save the numbers to this json file")
    args = ap.parse_args()
    try:
        name = annotation_name(args.ann)
        results = {}
        for k, arg in enumerate(args.res):
            title, _, path = arg.rpartition("=")
            with contextlib.redirect_stdout(io.StringIO()):
                coco_gt = COCO(args.ann)
                detections = read_detections(path, coco_gt, check_scale=False)
                official = 100 * coco_evaluate(args.ann, path, check_scale=False)["AP50"]
            result = analyse(coco_gt, detections)
            if abs(result["AP50"] - official) > 1e-6:
                sys.exit(f"AP50 {result['AP50']} differs from the official COCO code ({official}): do not use this result")
            results[title or f"file {k + 1}"] = result
    except ValueError as e:
        sys.exit(f"NOT ANALYSED: {e}")
    print(f"{name}; AP50 is the same as in the official COCO code")
    print(f"{'%':30s}" + "".join(f"{title[:13]:>15s}" for title in results))
    for key in next(iter(results.values())):
        print(f"{key:30s}" + "".join(f"{r[key]:15.1f}" for r in results.values()))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
