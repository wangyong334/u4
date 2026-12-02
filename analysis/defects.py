"""Where does a detector lose its score? Five views on one or more detection files (COCO format, no GPU, no PyTorch).

  python defects.py --ann ANNOTATIONS --res NAME=DETECTIONS [NAME=DETECTIONS ...] [--gap G] [--extra FILE.json] [--out FILE.json]

Needs only COCO annotations. The views over time need the fields "video" and "frame" of the images. Two frames of a video
follow each other if their frame numbers differ by one; with --gap they also have to be at most G apart in time (last
part of "file_name", e.g. 6000 for ESOD-real, 7 for ESOD-syn and 1 for EV-Flying). --extra: further conditions of the
objects for view 2, {annotation id: {condition: value}}; "events in the box" is divided into fixed groups. The AP values
follow the rules of the official pycocotools; the result of every file "as it is" is compared with pycocotools itself,
and the program stops if they differ.

1. LADDER   What mAP would the same detections reach if one kind of error were corrected?
            class      in the order of the scores, a detection takes the free object of its own class that it covers
                       best (IoU >= 0.5), otherwise the free object of another class, and then gets its class. The other
                       classes on these objects are deleted, and boxes of the right class that NMS (0.7) would remove
            box        the same with the objects of its own class (IoU >= 0.5, then IoU >= 0.1), and the detection gets the
                       box of the object. Further poor boxes (IoU 0.1-0.5) on these objects are deleted
            ranking    the scores are replaced by the best possible order: for every object the most accurate box of
                       its class comes first (higher IoU = earlier), all other detections come last
            background detections that touch no object (IoU < 0.1) are deleted
            missed     objects that no detection covers (IoU >= 0.5, any class) do not count
            Each is applied alone, then combined with the class correction:
            class + ranking            all of the above order at once
            class + IoU order          only the scores of the right detections (IoU >= 0.5) are exchanged among them, so
                                       that a more accurate box gets a higher score; AP50 does not change
            class + false alarms last  all other detections are put below the right ones, their order is kept
            class + box                the rest is then due to background, missed objects and their order
            The corrections overlap, so their gains cannot be added up. Also: AP at every IoU threshold, which shows how
            strict boxes cost mAP.
2. WHEN     Found objects (as in analyze_errors.py: in the order of the scores every box takes the free object that it
            covers best with IoU >= 0.5, the class does not count; at most one false alarm per frame on average), how
            many of these have the right class, and the IoU, for thirds of the objects ordered by size, speed, how
            long the object has been visible, distance to the nearest object, and for objects cut by the image border.
            A logistic regression on all conditions shows which condition matters when the others are the same
            (change of the log-odds per standard deviation, 95% interval from resampled tracks).
3. BOXES    Errors of the boxes in pixels of the annotation: centre (median), along the motion (negative = the box lags
            behind), width and height; for thirds of size and speed. And the mean IoU that the same errors in pixels
            would give on objects of 0.5, 1 and 2 times the size (tolerance of small boxes).
4. TIME     Objects linked over time by the overlap of the annotated boxes (the class is not used). How often does the
            class change from one frame to the next, how often is a found object lost, how long do class errors last,
            and the class accuracy at the age of 1, 2-3, 4-8, 9-32 and more frames.
5. SCORES   Does the score say how good a detection is? Spearman correlation of score and IoU for right detections,
            the chance that a right detection of an object scores higher than a wrong one (AUC), and the mean score of
            best boxes with the right and with the wrong class.
"""
import argparse
import contextlib
import io
import json
import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402

LADDER = ("class", "box", "ranking", "background", "missed")


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    end = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = (end - np.maximum(a[:, None, :2], b[None, :, :2])).clip(0).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter)


def pair_iou(a, b):
    """IoU of matching rows of [x, y, w, h] boxes."""
    end = np.minimum(a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:])
    inter = (end - np.maximum(a[:, :2], b[:, :2])).clip(0).prod(-1)
    return inter / (a[:, 2:].prod(-1) + b[:, 2:].prod(-1) - inter)


class Objects:
    """All annotated objects as arrays, with tracks (linked by the boxes, not by the class)."""

    def __init__(self, data, gap=None):
        self.data = data
        self.images = {im["id"]: im for im in data["images"]}
        self.cats = sorted(c["id"] for c in data["categories"])
        self.names = [c["name"] for c in sorted(data["categories"], key=lambda c: c["id"])]
        a = data["annotations"]
        self.n = len(a)
        self.image = np.array([x["image_id"] for x in a])
        self.cls = np.array([self.cats.index(x["category_id"]) for x in a])
        self.box = np.array([x["bbox"] for x in a], float).reshape(-1, 4)
        self.of_image = {i: [] for i in self.images}
        for k, i in enumerate(self.image):
            self.of_image[i].append(k)
        self.size = np.sqrt(self.box[:, 2] * self.box[:, 3])
        self.centre = self.box[:, :2] + self.box[:, 2:] / 2
        self.track = self.age = self.speed = self.motion = None
        self.extra = {}  # further conditions: {name: value of every object, nan = missing}
        first = data["images"][0]
        if "video" in first and "frame" in first:
            self._link(gap)

    def _time(self, im):
        try:
            return float(im["file_name"].replace("\\", "/").split("/")[-1].split(".")[0])
        except (KeyError, ValueError):
            return None

    def _link(self, gap):
        videos = {}
        for im in self.images.values():
            videos.setdefault(im["video"], []).append(im)
        self.track, self.age = np.full(self.n, -1), np.zeros(self.n, int)
        self.previous, self.next = np.full(self.n, -1), np.full(self.n, -1)
        new = 0
        for ims in videos.values():
            ims.sort(key=lambda im: im["frame"])
            before = None
            for im in ims:
                now = self.of_image[im["id"]]
                linked = False
                if before is not None and im["frame"] == before["frame"] + 1:
                    t0, t1 = self._time(before), self._time(im)
                    linked = gap is None or t0 is None or t1 is None or t1 - t0 <= gap
                old = self.of_image[before["id"]] if linked else []
                pairs = []
                if now and old:
                    m = iou_matrix(self.box[now], self.box[old])
                    d = np.linalg.norm(self.centre[now][:, None] - self.centre[old][None], axis=-1)
                    near = d / np.maximum(self.size[now][:, None], self.size[old][None])
                    # fast small objects may not overlap any more: the distance counts as well
                    quality = np.where((m > 0.05) | (near < 1.0), m - 0.5 * near, -np.inf)
                    while np.isfinite(quality).any():
                        i, j = np.unravel_index(quality.argmax(), quality.shape)
                        pairs.append((now[i], old[j]))
                        quality[i], quality[:, j] = -np.inf, -np.inf
                for k, p in pairs:
                    self.track[k], self.age[k] = self.track[p], self.age[p] + 1
                    self.previous[k], self.next[p] = p, k
                for k in now:
                    if self.track[k] < 0:
                        self.track[k], self.age[k], new = new, 1, new + 1
                before = im
        self.speed = np.full(self.n, np.nan)
        self.motion = np.full((self.n, 2), np.nan)
        k = np.flatnonzero(self.previous >= 0)
        self.motion[k] = self.centre[k] - self.centre[self.previous[k]]
        k = np.flatnonzero((self.previous < 0) & (self.next >= 0))
        self.motion[k] = self.centre[self.next[k]] - self.centre[k]
        self.speed = np.linalg.norm(self.motion, axis=1)

    def conditions(self):
        """Conditions of every object. Missing values are nan."""
        c = {"size": self.size}
        if self.speed is not None:
            c["speed"], c["age"] = self.speed, self.age.astype(float)
        near = np.full(self.n, np.inf)
        for ks in self.of_image.values():
            for k in ks:
                for j in ks:
                    if j != k:
                        near[k] = min(near[k], np.linalg.norm(self.centre[k] - self.centre[j]) / max(self.size[k], self.size[j]))
        c["distance to next object"] = near
        size = {i: (im.get("width", np.inf), im.get("height", np.inf)) for i, im in self.images.items()}
        border = np.array([min(b[0], b[1], size[i][0] - b[0] - b[2], size[i][1] - b[1] - b[3]) for b, i in zip(self.box, self.image)])
        c["cut by the border"] = (border <= 2).astype(float)
        c.update(self.extra)
        return c


class Detections:
    def __init__(self, dets, obj):
        dets = [d for d in dets if d["image_id"] in obj.images]
        self.obj = obj
        self.image = np.array([d["image_id"] for d in dets])
        self.cls = np.array([obj.cats.index(d["category_id"]) for d in dets], int)
        self.box = np.array([d["bbox"] for d in dets], float).reshape(-1, 4)
        self.score = np.array([d["score"] for d in dets], float)
        n = len(dets)
        self.used = np.zeros(n, bool)  # the 100 best detections of every class and image, as in COCO
        self.any_iou, self.same_iou, self.right_of = np.zeros(n), np.zeros(n), np.full(n, -1)
        self.covered = np.zeros(obj.n, bool)
        self.near = []  # detections that touch objects
        found_d, found_g = [np.zeros(0, int)], [np.zeros(0, int)]  # search for found objects: detection, object (-1: false alarm)
        groups = {}
        order = np.argsort(self.image, kind="stable")
        for idx in (np.split(order, np.flatnonzero(np.diff(self.image[order])) + 1) if n else []):
            groups[self.image[idx[0]]] = idx
        for image in obj.images:
            idx, ks = groups.get(image, np.zeros(0, int)), np.array(obj.of_image[image], int)
            idx = idx[np.argsort(-self.score[idx], kind="stable")]
            if len(idx) > 100:
                rank = np.zeros(len(idx), int)
                for c in np.unique(self.cls[idx]):
                    m = self.cls[idx] == c
                    rank[m] = np.arange(m.sum())
                idx = idx[rank < 100]
            self.used[idx] = True
            if not len(idx):
                continue
            if not len(ks):
                found_d.append(idx)
                found_g.append(np.full(len(idx), -1))
                continue
            m = iou_matrix(self.box[idx], obj.box[ks])
            same = np.where(obj.cls[ks][None] == self.cls[idx][:, None], m, -1.0)
            self.any_iou[idx], self.same_iou[idx] = m.max(1), np.maximum(same.max(1), 0)
            self.covered[ks] = (m >= 0.5).any(0)
            close = m.max(1) >= 0.1
            if close.any():
                self.near.append((idx[close], ks, m[close], same[close]))
            # found objects without classes, in the same way as errors.py: further boxes on an object do not count (-2)
            g, taken = np.where(m.max(1) < 0.5, -1, -2), np.zeros(len(ks), bool)
            for j in np.flatnonzero(g == -2):
                v = np.where(taken, -1.0, m[j])
                if v.max() >= 0.5:
                    taken[v.argmax()], g[j] = True, ks[v.argmax()]
            found_d.append(idx[g > -2])
            found_g.append(g[g > -2])
            free = np.ones(len(ks), bool)  # right detections of COCO at IoU 0.5
            for j in np.flatnonzero(same.max(1) >= 0.5):
                v = np.where(free, same[j], -1.0)
                if v.max() >= 0.5:
                    free[v.argmax()] = False
                    self.right_of[idx[j]] = ks[v.argmax()]
        self.found_rows = np.concatenate(found_d), np.concatenate(found_g)

    def take(self, classes, boxes):
        """Greedy one-to-one assignment for the corrections. Returns the object of every detection (-1: none) and the mask
        of the detections that the correction deletes."""
        owner, drop = np.full(len(self.score), -1), np.zeros(len(self.score), bool)
        for idx, ks, m, same in self.near:
            free, holder = np.ones(len(ks), bool), {}
            first = [(same, 0.5)] + ([(m, 0.5)] if classes else [])
            steps = [first] + ([[(m if classes else same, 0.1)]] if boxes else [])
            for step in steps:  # poor boxes (IoU < 0.5) may only take objects that no good box takes
                for k, i in enumerate(idx):
                    if owner[i] >= 0:
                        continue
                    for v, low in step:
                        w = np.where(free, v[k], -1.0)
                        if w.max() >= low:
                            j = int(w.argmax())
                            free[j], holder[j], owner[i] = False, i, ks[j]
                            break
            for k, i in enumerate(idx):
                if owner[i] >= 0:
                    continue
                if classes and boxes:
                    drop[i] = m[k].max() >= 0.1
                elif classes:
                    if same[k].max() >= 0.5:  # a further box of the right class: NMS would remove it if it is close
                        j = int(same[k].argmax())
                        drop[i] = j in holder and pair_iou(self.box[[i]], self.box[[holder[j]]])[0] >= 0.7
                    else:
                        drop[i] = m[k].max() >= 0.5
                else:
                    drop[i] = 0.1 <= same[k].max() < 0.5
        return owner, drop


def coco_scores(obj, image, cls, box, score, keep=None, drop_objects=None):
    data = obj.data
    if drop_objects is not None and drop_objects.any():
        data = dict(data, annotations=[a for a, d in zip(data["annotations"], drop_objects) if not d])
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {k: v for k, v in data.items()}
        coco.dataset["annotations"] = [dict(a) for a in data["annotations"]]
        coco.createIndex()
        idx = np.arange(len(score)) if keep is None else np.flatnonzero(keep)
        if not len(idx):
            return {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "per IoU": [0.0] * 10}
        res = np.column_stack((image[idx].astype(float), box[idx], score[idx], np.array(obj.cats)[cls[idx]].astype(float)))
        # loadRes turns the numbers into detections; the image ids are exact as long as they are below 2**53
        e = COCOeval(coco, coco.loadRes(res), "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
    per = []
    for t in range(10):
        p = e.eval["precision"][t, :, :, 0, 2]
        per.append(100 * float(p[p > -1].mean()) if (p > -1).any() else 0.0)
    return {"mAP": 100 * float(e.stats[0]), "AP50": 100 * float(e.stats[1]), "AP75": 100 * float(e.stats[2]), "per IoU": per}


def corrected(det, obj, kinds):
    """Detections (image, cls, box, score, keep) and the mask of objects that no longer count after the corrections."""
    image, cls, box, score = det.image, det.cls.copy(), det.box.copy(), det.score.copy()
    keep, drop = det.used.copy(), None
    if "class" in kinds or "box" in kinds:
        owner, delete = det.take("class" in kinds, "box" in kinds)
        keep &= ~delete
        t = owner >= 0
        if "class" in kinds:
            cls[t] = obj.cls[owner[t]]
        if "box" in kinds:
            box[t] = obj.box[owner[t]]
    if "iou order" in kinds or "false alarms last" in kinds:
        assert "class" in kinds and "box" not in kinds
        tp = (owner >= 0) & keep  # right detections at IoU 0.5 after the class correction
        idx = np.flatnonzero(tp)
        if "iou order" in kinds and len(idx):
            iou = pair_iou(box[idx], obj.box[owner[idx]])
            score[idx[np.argsort(iou, kind="stable")]] = np.sort(score[idx])
        if "false alarms last" in kinds:
            score = np.where(tp, 1.0 + score, score)
    if "background" in kinds:
        keep &= det.any_iou >= 0.1
    if "missed" in kinds:
        drop = ~det.covered
    if "ranking" in kinds:
        score = score / max(score.max() if len(score) else 1.0, 1e-9) * 0.01
        for idx, ks, m, _ in det.near:  # with the corrected classes, only the detections that are kept
            v = np.where((obj.cls[ks][None] == cls[idx][:, None]) & keep[idx][:, None], m, -1.0)
            while v.size and v.max() >= 0.5:
                i, j = np.unravel_index(v.argmax(), v.shape)
                score[idx[i]] = v[i, j]
                v[i], v[:, j] = -1, -1
    return image, cls, box, score, keep, drop


def fast_scores(det, obj, cls, box, score, keep, drop=None):
    """The numbers of coco_scores (the official evaluation), computed faster: a detection that touches no object of its
    class is always wrong, so only the others have to be assigned. Same rules: 100 best detections per image and class,
    greedy assignment in the order of the scores, 101 recall values, ties in the order of the file."""
    thr, rec = np.linspace(0.5, 0.95, 10), np.linspace(0.0, 1.0, 101)
    idx = np.flatnonzero(keep)
    order = idx[np.lexsort((idx, -score[idx], cls[idx], det.image[idx]))]
    if len(order):
        new = np.r_[True, (det.image[order][1:] != det.image[order][:-1]) | (cls[order][1:] != cls[order][:-1])]
        start = np.flatnonzero(new)
        rank = np.arange(len(order)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
        order, rank = order[rank < 100], rank[rank < 100]
    valid, position = np.zeros(len(score), bool), np.zeros(len(score), int)
    if len(order):
        valid[order], position[order] = True, rank
    tp = np.zeros((10, len(score)), bool)
    for near, ks, _, _ in det.near:
        near = near[valid[near]]
        if drop is not None:
            ks = ks[~drop[ks]]
        if not len(near) or not len(ks):
            continue
        for c in np.unique(cls[near]):
            g = ks[obj.cls[ks] == c]
            d = near[cls[near] == c]
            if not len(g):
                continue
            d = d[np.argsort(position[d], kind="stable")]
            m = iou_matrix(box[d], obj.box[g])
            use = m.max(1) >= 0.5
            d, m = d[use], m[use].tolist()
            for k, t in enumerate(thr):
                low, free = min(t, 1 - 1e-10), [True] * len(g)
                for i, row in zip(d, m):
                    best, value = -1, low
                    for j, v in enumerate(row):
                        if free[j] and v >= value:
                            best, value = j, v
                    if best >= 0:
                        free[best] = False
                        tp[k, i] = True
    count = np.bincount(obj.cls if drop is None else obj.cls[~drop], minlength=len(obj.cats))
    ap = []
    for c in np.flatnonzero(count):
        d = np.flatnonzero(valid & (cls == c))
        if not len(d):
            ap.append(np.zeros(10))
            continue
        d = d[np.lexsort((position[d], det.image[d], -score[d]))]
        hit = np.cumsum(tp[:, d], 1).astype(float)
        precision = hit / (np.arange(1, len(d) + 1) + np.spacing(1))
        precision = np.maximum.accumulate(precision[:, ::-1], 1)[:, ::-1]
        recall = hit / count[c]
        row = []
        for k in range(10):
            at = np.searchsorted(recall[k], rec, side="left")
            row.append(np.where(at < len(d), precision[k][np.minimum(at, len(d) - 1)], 0.0).mean())
        ap.append(np.array(row))
    per = 100 * np.mean(ap, 0) if ap else np.zeros(10)
    return {"mAP": float(per.mean()), "AP50": float(per[0]), "AP75": float(per[5]), "per IoU": [float(v) for v in per]}


def ladder(det, obj):
    official = coco_scores(obj, det.image, det.cls, det.box, det.score, det.used)
    out = {"as it is": fast_scores(det, obj, det.cls, det.box, det.score, det.used)}
    diff = np.abs(np.array(official["per IoU"]) - out["as it is"]["per IoU"]).max()
    if diff > 1e-6:
        sys.exit(f"The fast AP differs from the official pycocotools by {diff}: {official} / {out['as it is']}")
    for kinds in [(k,) for k in LADDER] + [("class", "ranking"), ("class", "iou order"), ("class", "false alarms last"), ("class", "box")]:
        image, cls, box, score, keep, drop = corrected(det, obj, kinds)
        out[" + ".join(kinds)] = fast_scores(det, obj, cls, box, score, keep, drop)
    return out


def found_objects(det, obj):
    """The detection that found an object (-1: not found): the same search as in errors.py and analyze_errors.py, in the
    order of the scores, until there is more than one false alarm per frame on average."""
    out, (d, g) = np.full(obj.n, -1), det.found_rows
    order = np.argsort(-det.score[d], kind="stable")
    stop = np.searchsorted(np.cumsum(g[order] < 0), len(obj.images), side="right")
    sel = order[:stop]
    sel = sel[g[sel] >= 0]
    out[g[sel]] = d[sel]
    return out


def bootstrap(values, groups, rng, n=1000):
    """95% interval of the mean of `values` (nan = missing); whole groups (tracks) are resampled."""
    m = ~np.isnan(values)
    if not m.any():
        return np.nan, np.nan
    s, k = np.bincount(groups[m], values[m], minlength=groups.max() + 1), np.bincount(groups[m], minlength=groups.max() + 1)
    use = k > 0
    s, k = s[use], k[use]
    pick = rng.integers(0, len(s), (n, len(s)))
    v = s[pick].sum(1) / k[pick].sum(1)
    return tuple(np.percentile(v, [2.5, 97.5]))


def logistic(x, y, l2=1.0, steps=30):
    """Logistic regression (Newton), x with a column of ones in front."""
    w = np.zeros(x.shape[1])
    reg = np.eye(x.shape[1]) * l2
    reg[0, 0] = 0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        h = (x * (p * (1 - p))[:, None]).T @ x + reg
        step = np.linalg.solve(h, x.T @ (p - y) + reg @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def when(det, obj, best, rng):
    """Thirds of every condition and the regression over all conditions."""
    cond = obj.conditions()
    found = best >= 0
    right = np.where(found, (det.cls[best] == obj.cls).astype(float), np.nan)
    iou = np.where(found, det.any_iou[best], np.nan)
    groups = obj.track if obj.track is not None else np.arange(obj.n)
    rows = []

    def row(label, mask):
        mask = mask & np.isfinite(np.where(np.isnan(iou), 0, 1))
        f = found[mask]
        rows.append({"group": label, "objects": int(mask.sum()), "found": 100 * float(f.mean()) if len(f) else np.nan,
                     "right class": 100 * float(np.nanmean(right[mask])) if f.any() else np.nan,
                     "right class interval": [100 * v for v in bootstrap(np.where(mask, right, np.nan), groups, rng, 300)],
                     "mean IoU": 100 * float(np.nanmean(iou[mask])) if f.any() else np.nan,
                     "share of all class errors": 100 * float(np.nansum(right[mask] == 0) / max(1, np.nansum(right == 0)))})

    row("all", np.ones(obj.n, bool))
    for name, v in cond.items():
        if name == "cut by the border":
            row("not cut by the border", v == 0)
            row("cut by the border", v == 1)
            continue
        if len(np.unique(v[np.isfinite(v)])) == 2:
            for value in np.unique(v[np.isfinite(v)]):
                row(f"{name}: {value:g}", v == value)
            continue
        if name == "distance to next object":
            row("alone in the frame", np.isinf(v))
        if name == "events in the box":
            for lo, hi in ((0, 0), (1, 5), (6, 20), (21, 100), (101, 500), (501, np.inf)):
                m = (v >= lo) & (v <= hi)
                if m.any():
                    row(f"{name}: {lo}" + ("" if hi == lo else f"-{hi:.0f}" if np.isfinite(hi) else " and more"), m)
            continue
        ok = np.isfinite(v)
        if ok.sum() < 30 or len(np.unique(v[ok])) < 3:
            continue
        q = np.quantile(v[ok], [1 / 3, 2 / 3])
        for lo, hi, lab in ((-np.inf, q[0], "low"), (q[0], q[1], "middle"), (q[1], np.inf, "high")):
            row(f"{name}: {lab} ({np.min(v[ok & (v > lo) & (v <= hi)]) if (ok & (v > lo) & (v <= hi)).any() else np.nan:.1f}-"
                f"{np.max(v[ok & (v > lo) & (v <= hi)]) if (ok & (v > lo) & (v <= hi)).any() else np.nan:.1f})", ok & (v > lo) & (v <= hi))

    reg = {}
    use = [n for n in ("size", "speed", "age", "distance to next object", "cut by the border", *obj.extra) if n in cond]
    x = np.column_stack([np.where(np.isfinite(cond[n]), cond[n], np.nan) for n in use])
    x = np.column_stack([c if n == "cut by the border" else np.log1p(np.abs(c)) for n, c in zip(use, x.T)])
    med = np.nanmedian(np.where(np.isinf(x), np.nan, x), 0)
    x = np.where(np.isfinite(x), x, med)
    ok = found & ~np.isnan(right)
    if ok.sum() > 100:
        z = (x[ok] - x[ok].mean(0)) / (x[ok].std(0) + 1e-9)
        z = np.column_stack((np.ones(len(z)), z))
        y, g = right[ok], groups[ok]
        w = logistic(z, y)
        uniq, inv = np.unique(g, return_inverse=True)
        members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
        boot = []
        for _ in range(200):
            pick = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
            boot.append(logistic(z[pick], y[pick], steps=12))
        lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
        reg = {n: [float(w[k + 1]), float(lo[k + 1]), float(hi[k + 1])] for k, n in enumerate(use)}
    return {"groups": rows, "regression": reg}


def boxes(det, obj, best):
    """Errors of the found boxes in pixels and what they would mean for objects of another size."""
    ok = np.flatnonzero(best >= 0)
    b, g = det.box[best[ok]], obj.box[ok]
    cb, cg = b[:, :2] + b[:, 2:] / 2, g[:, :2] + g[:, 2:] / 2
    err = cb - cg
    iou = pair_iou(b, g)
    rel = (b[:, 2:] - g[:, 2:])
    size = obj.size[ok]
    along = np.full(len(ok), np.nan)
    if obj.motion is not None:
        v = obj.motion[ok]
        n = np.linalg.norm(v, axis=1)
        m = n > 1.0
        along[m] = (err[m] * v[m]).sum(1) / n[m]

    def scaled(k):
        """IoU if the object and the box without the error had k times the size and the errors in pixels stayed the same."""
        gk = np.column_stack((cg - g[:, 2:] * k / 2, g[:, 2:] * k))
        wk = np.maximum(g[:, 2:] * k + rel, 1e-3)
        return float(np.nanmean(pair_iou(np.column_stack((cg + err - wk / 2, wk)), gk)))

    out = {"objects": len(ok), "median centre error (pixels)": float(np.median(np.linalg.norm(err, axis=1))),
           "median |width error| (pixels)": float(np.median(np.abs(rel[:, 0]))), "median |height error| (pixels)": float(np.median(np.abs(rel[:, 1]))),
           "mean width error (pixels)": float(rel[:, 0].mean()), "mean height error (pixels)": float(rel[:, 1].mean()),
           "mean IoU": 100 * float(iou.mean()), "IoU >= 0.75": 100 * float((iou >= 0.75).mean()), "IoU >= 0.85": 100 * float((iou >= 0.85).mean()),
           "IoU >= 0.95": 100 * float((iou >= 0.95).mean()),
           "mean IoU with the same errors on objects of 0.5 / 1 / 2 x the size": [100 * scaled(0.5), 100 * scaled(1.0), 100 * scaled(2.0)],
           "median offset along the motion (pixels, - = behind)": float(np.nanmedian(along)) if np.isfinite(along).any() else None}
    groups = []
    for name, v in (("size", size), ("speed", None if obj.speed is None else obj.speed[ok])):
        if v is None or not np.isfinite(v).any():
            continue
        q = np.nanquantile(v, [1 / 3, 2 / 3])
        for lo, hi, lab in ((-np.inf, q[0], "low"), (q[0], q[1], "middle"), (q[1], np.inf, "high")):
            m = (v > lo) & (v <= hi)
            groups.append({"group": f"{name} {lab}", "objects": int(m.sum()), "median centre error": float(np.median(np.linalg.norm(err[m], axis=1))),
                           "centre error / size": float(np.median(np.linalg.norm(err[m], axis=1) / size[m])),
                           "mean IoU": 100 * float(iou[m].mean()), "IoU >= 0.85": 100 * float((iou[m] >= 0.85).mean()),
                           "offset along the motion": float(np.nanmedian(along[m])) if np.isfinite(along[m]).any() else None})
    out["groups"] = groups
    return out


def over_time(det, obj, best):
    if obj.track is None:
        return {}
    found = best >= 0
    right = np.where(found, det.cls[best] == obj.cls, False)
    k = np.flatnonzero(obj.previous >= 0)
    p = obj.previous[k]
    both = found[k] & found[p]
    same_label = obj.cls[k] == obj.cls[p]
    flips = det.cls[best[k]] != det.cls[best[p]]
    out = {"tracks": int(obj.track.max() + 1), "pairs of frames": int(len(k)),
           "found objects that are lost in the next frame (%)": 100 * float((~found[k][found[p]]).mean()),
           "predicted class changes between two frames (%)": 100 * float(flips[both].mean()),
           "annotated class changes between two frames (%)": 100 * float((~same_label).mean()),
           "right class stays right (%)": 100 * float(right[k][both & right[p]].mean()) if (both & right[p]).any() else None,
           "wrong class stays wrong (%)": 100 * float((~right[k][both & ~right[p]]).mean()) if (both & ~right[p]).any() else None}
    # length of runs with a wrong class: share of the wrong frames in runs of at least 8 frames
    total = long = 0
    for start in np.flatnonzero(obj.previous < 0):
        run, j = 0, start
        while True:
            bad = j >= 0 and found[j] and not right[j]
            if bad:
                run += 1
            else:
                total += run
                long += run if run >= 8 else 0
                run = 0
            if j < 0:
                break
            j = obj.next[j]
    out["class errors inside runs of at least 8 frames (%)"] = 100 * long / max(1, total)
    out["right class by age (frames visible)"] = {
        lab: 100 * float(right[found & (obj.age >= lo) & (obj.age <= hi)].mean()) if (found & (obj.age >= lo) & (obj.age <= hi)).any() else None
        for lab, lo, hi in (("1", 1, 1), ("2-3", 2, 3), ("4-8", 4, 8), ("9-32", 9, 32), (">32", 33, 10 ** 9))}
    out["found by age (frames visible)"] = {
        lab: 100 * float(found[(obj.age >= lo) & (obj.age <= hi)].mean()) if ((obj.age >= lo) & (obj.age <= hi)).any() else None
        for lab, lo, hi in (("1", 1, 1), ("2-3", 2, 3), ("4-8", 4, 8), ("9-32", 9, 32), (">32", 33, 10 ** 9))}
    return out


def scores(det, obj, best):
    out, hit = {}, det.right_of >= 0
    if hit.sum() > 10:
        a, b = det.score[hit], det.same_iou[hit]
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        out["Spearman correlation of score and IoU (right detections)"] = float(np.corrcoef(ra, rb)[0, 1])
    pos, neg = np.sort(det.score[hit]), np.sort(det.score[det.used & ~hit])
    if len(pos) and len(neg):
        r = np.searchsorted(neg, pos, side="left") + np.searchsorted(neg, pos, side="right")
        out["right detection scores higher than a wrong one (AUC)"] = float(r.mean() / 2 / len(neg))
    f = np.flatnonzero(best >= 0)
    right = det.cls[best[f]] == obj.cls[f]
    if right.any() and (~right).any():
        out["mean score of the best box, right / wrong class"] = [float(det.score[best[f[right]]].mean()), float(det.score[best[f[~right]]].mean())]
    return out


def show(name, r):
    print(f"\n=== {name} " + "=" * max(0, 100 - len(name)))
    base = r["ladder"]["as it is"]
    print(f"1. LADDER  as it is: mAP {base['mAP']:.1f}, AP50 {base['AP50']:.1f}, AP75 {base['AP75']:.1f}")
    for k, v in r["ladder"].items():
        if k != "as it is":
            print(f"   correct {k:42s} mAP {v['mAP']:5.1f} ({v['mAP'] - base['mAP']:+5.1f})   AP50 {v['AP50']:5.1f} ({v['AP50'] - base['AP50']:+5.1f})   AP75 {v['AP75']:5.1f} ({v['AP75'] - base['AP75']:+5.1f})")
    print("   AP at IoU       " + " ".join(f"{t:5.2f}" for t in np.arange(0.5, 0.96, 0.05)))
    for k in ("as it is", "class", "box"):
        print(f"   {k:15s} " + " ".join(f"{v:5.1f}" for v in r["ladder"][k]["per IoU"]))
    print("2. WHEN                                         objects   found  right class [95% interval]   mean IoU   share of all class errors")
    for g in r["when"]["groups"]:
        lo, hi = g["right class interval"]
        print(f"   {g['group']:42s} {g['objects']:8d}  {g['found']:5.1f}        {g['right class']:5.1f} [{lo:5.1f}, {hi:5.1f}]      {g['mean IoU']:5.1f}       {g['share of all class errors']:5.1f}%")
    if r["when"]["regression"]:
        print("   regression on the right class (found objects), change of the log-odds per standard deviation:")
        for n, (w, lo, hi) in r["when"]["regression"].items():
            print(f"     {n:28s} {w:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("   *" if lo * hi > 0 else ""))
    print("3. BOXES")
    for k, v in r["boxes"].items():
        if k != "groups":
            print(f"   {k}: " + (", ".join(f"{x:.1f}" for x in v) if isinstance(v, list) else (str(v) if v is None or isinstance(v, int) else f"{v:.2f}")))
    for g in r["boxes"]["groups"]:
        along = "" if g["offset along the motion"] is None else f", offset along the motion {g['offset along the motion']:+.2f}"
        print(f"   {g['group']:14s} {g['objects']:7d} objects: centre error {g['median centre error']:.2f} pixels ({100 * g['centre error / size']:.1f}% of the size), "
              f"mean IoU {g['mean IoU']:.1f}, IoU >= 0.85 {g['IoU >= 0.85']:.1f}%{along}")
    print("4. TIME")
    for k, v in r["time"].items():
        print(f"   {k}: " + (", ".join(f"{a}: {'-' if b is None else f'{b:.1f}'}" for a, b in v.items()) if isinstance(v, dict) else (f"{v:.1f}" if isinstance(v, float) else str(v))))
    print("5. SCORES")
    for k, v in r["scores"].items():
        print(f"   {k}: " + (", ".join(f"{x:.3f}" for x in v) if isinstance(v, list) else f"{v:.3f}"))


def analyse(obj, dets, rng):
    det = Detections(dets, obj)
    best = found_objects(det, obj)
    return {"ladder": ladder(det, obj), "when": when(det, obj, best, rng), "boxes": boxes(det, obj, best),
            "time": over_time(det, obj, best), "scores": scores(det, obj, best)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--res", nargs="+", required=True, help="NAME=FILE or FILE")
    ap.add_argument("--gap", type=float, default=None)
    ap.add_argument("--extra")
    ap.add_argument("--out")
    cfg = ap.parse_args()
    with open(cfg.ann, encoding="utf-8") as f:
        obj = Objects(json.load(f), cfg.gap)
    if cfg.extra:
        with open(cfg.extra, encoding="utf-8") as f:
            extra = {int(k): v for k, v in json.load(f).items()}
        for name in sorted({n for v in extra.values() for n in v}):
            obj.extra[name] = np.array([extra.get(a["id"], {}).get(name, np.nan) for a in obj.data["annotations"]], float)
    print(f"{cfg.ann}: {len(obj.images)} images, {obj.n} objects, {len(obj.cats)} classes"
          + ("" if obj.track is None else f", {obj.track.max() + 1} tracks") + f"; size (square root of the area): "
          + ", ".join(f"{q}% {np.percentile(obj.size, q):.0f}" for q in (5, 25, 50, 75, 95)) + " pixels")
    results = {}
    for arg in cfg.res:
        name, path = arg.split("=", 1) if "=" in arg else (arg, arg)
        with open(path, encoding="utf-8") as f:
            dets = json.load(f)
        results[name] = analyse(obj, dets, np.random.default_rng(0))
        del dets
        show(name, results[name])
    if cfg.out:
        with open(cfg.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
