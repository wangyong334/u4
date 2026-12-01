"""Self-test of the evaluation (esod/coco_eval.py). The last line must be EVAL OK. Takes about a minute, no GPU.

  python check_eval.py --ann ../prepared_coco/real/annotations/test.json

1. The annotations used as detections must score 1.
2. The scores must be the same as those of a second implementation, written from the COCO definition without pycocotools
   (simulated detections: shifted boxes, wrong classes, duplicates, missed objects, background boxes, equal scores).
3. Detection files with typical mistakes must be rejected, each for the right reason.
4. The annotation file must be a registered one; a changed copy must be rejected.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

from esod.coco_eval import annotation_name, coco_evaluate  # noqa: E402


def evaluate(coco, detections, check_scale=False):
    """coco_evaluate() on data in memory, without its output."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = [os.path.join(tmp, name) for name in ("annotations.json", "detections.json")]
        for path, content in zip(paths, (coco, detections)):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(content, f)
        with contextlib.redirect_stdout(io.StringIO()):
            return coco_evaluate(*paths, check_scale=check_scale)


def iou(a, b):
    """IoU of all pairs of [x, y, w, h] boxes."""
    a, b = np.array(a, np.float64).reshape(-1, 1, 4), np.array(b, np.float64).reshape(1, -1, 4)
    overlap = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    inter = overlap.clip(0).prod(-1)
    return inter / (a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - inter)


def reference(coco, detections):
    """AP, AP50 and AP75 from the COCO definition: for each class and IoU threshold 0.5, 0.55, ..., 0.95, the 100 best
    detections of each image take, from the highest score down, the free object with the largest IoU; precision is
    made monotonic and averaged over the recall values 0, 0.01, ..., 1; then the mean over classes and thresholds."""
    thresholds = np.linspace(0.5, 0.95, 10)
    objects, found = {}, {}
    for items, table in ((coco["annotations"], objects), (detections, found)):
        for item in items:
            table.setdefault((item["image_id"], item["category_id"]), []).append(item)
    table = []
    for category in (c["id"] for c in coco["categories"]):
        n_objects = sum(len(v) for (_, c), v in objects.items() if c == category)
        if n_objects == 0:
            continue
        scores, hits = [], []
        for image in sorted(i["id"] for i in coco["images"]):
            dets = sorted(found.get((image, category), []), key=lambda d: -d["score"])[:100]
            gts = objects.get((image, category), [])
            hit = np.zeros((len(thresholds), len(dets)), bool)
            overlaps = iou([d["bbox"] for d in dets], [g["bbox"] for g in gts])
            for t, threshold in enumerate(thresholds):
                free = np.ones(len(gts), bool)
                for d in range(len(dets) if gts else 0):
                    best = max(range(len(gts)), key=lambda g: (overlaps[d, g] if free[g] else -1, g))
                    if free[best] and overlaps[d, best] >= threshold:
                        hit[t, d], free[best] = True, False
            scores += [d["score"] for d in dets]
            hits.append(hit)
        hits = np.concatenate(hits, 1)[:, np.argsort(-np.array(scores), kind="stable")]
        for t in range(len(thresholds)):
            tp = np.cumsum(hits[t])
            precision = np.maximum.accumulate((tp / np.arange(1, len(tp) + 1))[::-1])[::-1]
            first = np.searchsorted(tp / n_objects, np.linspace(0, 1, 101))  # first detection that reaches the recall
            table.append((t, np.append(precision, 0)[first].mean()))
    t, ap = np.array(table).T
    return {"AP": ap.mean(), "AP50": ap[t == 0].mean(), "AP75": ap[t == 5].mean()}


def simulate(coco, seed):
    """Detections of an imaginary detector."""
    rng = np.random.default_rng(seed)
    size = {i["id"]: (i["width"], i["height"]) for i in coco["images"]}
    classes = [c["id"] for c in coco["categories"]]
    detections = []

    def add(image, category, x, y, w, h, score):
        x1, x2 = np.clip([x, x + w], 0, size[image][0])
        y1, y2 = np.clip([y, y + h], 0, size[image][1])
        detections.append({"image_id": image, "category_id": int(category),
                           "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(score)})

    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        for _ in range(rng.integers(0, 4)):
            (dx, dy), (sx, sy) = rng.normal(0, 0.06, 2), np.exp(rng.normal(0, 0.08, 2))
            category = a["category_id"] if rng.random() < 0.75 else rng.choice(classes)
            score = rng.beta(4, 2) if category == a["category_id"] else rng.beta(2, 3)
            add(a["image_id"], category, x + dx * w, y + dy * h, w * sx, h * sy, round(score, 2))
    for image, (width, height) in size.items():
        for _ in range(rng.integers(0, 160)):  # some images get more than 100 detections of a class
            category = classes[0] if image % 3 == 0 else rng.choice(classes)
            add(image, category, rng.uniform(0, width), rng.uniform(0, height), *rng.uniform(10, 90, 2),
                round(rng.beta(1, 8), 3))
    rng.shuffle(detections)
    return detections


def mistakes(good, width, height):
    """Wrong versions of a good detection file, with the expected part of the error message."""
    def change(**new):
        return [{**d, **new} for d in good]

    def scale(sx, sy):
        return [{**d, "bbox": [x * sx, y * sy, w * sx, h * sy]} for d in good for x, y, w, h in [d["bbox"]]]

    x, y, w, h = good[0]["bbox"]
    order = {image: i for i, image in enumerate(sorted({d["image_id"] for d in good}))}
    first = min(order)
    yield "class numbers start at 0", "category_id must be", [{**d, "category_id": d["category_id"] - 1} for d in good]
    for shift in (-1, 1):  # without the first image: shifted numbers must be noticed even then
        yield f"image numbers shifted by {shift}", "image_id is not in", [
            {**d, "image_id": d["image_id"] + shift} for d in good if d["image_id"] != first]
    for start in (0, 1):
        yield f"images counted from {start}", "image_id is not in", [
            {**d, "image_id": order[d["image_id"]] + start} for d in good if d["image_id"] != first]
    yield "image_id as text", "must be integers", [{**d, "image_id": str(d["image_id"])} for d in good]
    yield "score as text", "must be numbers", change(score="0.9")
    yield "bbox as text", "must be numbers", change(bbox=[str(v) for v in good[0]["bbox"]])
    yield "[x1, y1, x2, y2] boxes", "inside the original image", [
        {**d, "bbox": [a, b, a + c, b + e]} for d in good for a, b, c, e in [d["bbox"]]]
    yield "box not clipped to the image", "inside the original image", change(bbox=[-5, y, w, h])
    yield "negative box size", "inside the original image", change(bbox=[x, y, -w, h])
    yield "nan in a box", "not a finite number", change(bbox=[float("nan"), y, w, h])
    yield "score in percent", "score must be", change(score=87.5)
    yield "bbox with 5 numbers", "bbox must be [x, y, w, h]", change(bbox=[x, y, w, h, 0])
    yield "no score", "every detection needs", [{k: v for k, v in d.items() if k != "score"} for d in good]
    yield "not a list", "must contain a list", {"detections": good}
    yield "boxes in 640 x 640 pixels", "must be in original pixels", scale(640 / width, 640 / height)
    yield "box values between 0 and 1", "must be in original pixels", scale(1 / width, 1 / height)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="COCO annotation json")
    ap.add_argument("--images", type=int, default=600, help="images used for the comparison in step 2")
    args = ap.parse_args()
    with open(args.ann, encoding="utf-8") as f:
        coco = json.load(f)
    perfect = [{"image_id": a["image_id"], "category_id": a["category_id"],
                "bbox": np.clip(a["bbox"], 0, None).tolist(), "score": 1.0} for a in coco["annotations"]]

    result = evaluate(coco, perfect, check_scale=True)
    assert all(abs(result[k] - 1) < 1e-9 for k in ("AP", "AP50", "AP75")), result
    print(f"1. annotations as detections ({len(perfect)} boxes): AP = AP50 = AP75 = 1", flush=True)

    keep = {i["id"] for i in coco["images"][::max(1, len(coco["images"]) // args.images)][:args.images]}
    keep |= set({a["category_id"]: a["image_id"] for a in coco["annotations"]}.values())  # an image with each class
    images = [i for i in coco["images"] if i["id"] in keep]
    small = {**coco, "images": images, "annotations": [a for a in coco["annotations"] if a["image_id"] in keep]}
    for seed in range(3):
        detections = simulate(small, seed)
        official, own = evaluate(small, detections), reference(small, detections)
        difference = max(abs(official[k] - own[k]) for k in own)
        print(f"2. {len(images)} images, {len(detections)} simulated detections: official "
              + " / ".join(f"{100 * official[k]:.4f}" for k in own) + ", second implementation "
              + " / ".join(f"{100 * own[k]:.4f}" for k in own) + f", difference {difference:.0e}", flush=True)
        assert difference < 1e-9

    for name, message, wrong in mistakes(perfect, coco["images"][0]["width"], coco["images"][0]["height"]):
        try:
            evaluate(coco, wrong, check_scale=True)
        except ValueError as e:
            assert message in str(e), f"{name}: rejected for another reason: {e}"
            print(f"3. rejected: {name} -> {str(e)[:100]}", flush=True)
        else:
            raise AssertionError(f"not rejected: {name}")
    sizes = [a["area"] for a in coco["annotations"]]
    has_objects = {"APs": min(sizes) < 32 ** 2, "APm": any(32 ** 2 <= s <= 96 ** 2 for s in sizes),
                   "APl": max(sizes) > 96 ** 2}
    empty = evaluate(coco, [])
    assert empty["AP"] == 0 and all(empty[k] == (0 if found else -1) for k, found in has_objects.items()), empty
    print("3. no detections at all: AP = 0")

    assert annotation_name(args.ann)
    with tempfile.TemporaryDirectory() as tmp:
        changed = os.path.join(tmp, "test.json")
        with open(changed, "w", encoding="utf-8") as f:
            json.dump({**coco, "annotations": coco["annotations"][1:]}, f)
        try:
            annotation_name(changed)
        except ValueError:
            print(f"4. the annotation file is registered as {annotation_name(args.ann)}, "
                  "a copy without one of its boxes is rejected")
        else:
            raise AssertionError("a changed annotation file was accepted")
    print("EVAL OK")


if __name__ == "__main__":
    main()
