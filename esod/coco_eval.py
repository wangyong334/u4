"""The evaluation standard: the official COCO API (pycocotools) with its default settings, used as in its own
pycocoEvalDemo.ipynb. Every method is scored by coco_evaluate() with the same annotation files.

The API accepts some wrong files without any message and then returns wrong scores. annotation_name() and
read_detections() stop on such mistakes. They never change a detection.
"""
import hashlib
import importlib.metadata
import json
import os

import numpy as np
import pycocotools.coco
import pycocotools.cocoeval
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

METRICS = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")  # COCOeval.stats

# SHA-256 (Unix line endings) of https://github.com/ppwwyyxx/cocoapi, the source of the pycocotools package
OFFICIAL_SHA256 = {
    "cocoeval.py": "988485f79624cd42ceed9335d284df4cdcdf7b3d583e052fcbed2dd6bccf0267",
    "coco.py": "4a234fc502c6e622f044747312d6a696652545f527e766c98bedf5aa4ca77f41",
}

# name -> SHA-256 of the annotation files that may be used, for example "ESOD-real test"
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "meta",
                       "annotations_sha256.json"), encoding="utf-8") as _f:
    ANNOTATION_SHA256 = json.load(_f)


def sha256(path):
    """SHA-256 of a text file with Unix line endings."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def api_info():
    """Version of the installed pycocotools and whether its code is the same as the official code."""
    same = {name: sha256(module.__file__) == OFFICIAL_SHA256[name]
            for name, module in (("cocoeval.py", pycocotools.cocoeval), ("coco.py", pycocotools.coco))}
    return {"pycocotools": importlib.metadata.version("pycocotools"), "official_code": same}


def annotation_name(ann_file):
    """Name of an annotation file. Stops if it is not exactly one of the registered files."""
    digest = sha256(ann_file)
    for name, known in ANNOTATION_SHA256.items():
        if digest == known:
            return name
    raise ValueError(f"{ann_file} is not a registered annotation file (see meta/annotations_sha256.json)")


def read_detections(res_file, coco_gt, check_scale):
    """Load a COCO result file: a list of {"image_id", "category_id", "bbox": [x, y, w, h], "score"}, with the ids of
    the annotation file and boxes in pixels of the original image, clipped to the image. Stops on mistakes.
    check_scale: also stop if the boxes seem to be in other coordinates (640 x 640 pixels or 0-1). Such boxes lie inside
    the image but never reach its right and lower part, where there are annotated objects."""
    with open(res_file, encoding="utf-8") as f:
        detections = json.load(f)
    if not isinstance(detections, list):
        raise ValueError(f"{res_file} must contain a list of detections")
    if not detections:
        return detections
    try:
        image_id, category_id, box, score = (np.array([d[k] for d in detections])
                                             for k in ("image_id", "category_id", "bbox", "score"))
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"every detection needs image_id, category_id, bbox (4 numbers) and score: {e!r}") from e
    if image_id.dtype.kind != "i" or category_id.dtype.kind != "i":
        raise ValueError("image_id and category_id must be integers")
    if box.dtype.kind not in "if" or score.dtype.kind not in "if":
        raise ValueError("bbox and score must be numbers")
    if box.ndim != 2 or box.shape[1] != 4:
        raise ValueError("bbox must be [x, y, w, h]")

    def stop_if(wrong, message):
        if np.any(wrong):
            i = int(np.argmax(wrong))
            raise ValueError(f"{message} ({int(np.sum(wrong))} detections, the first one: {detections[i]})")

    images = {i["id"]: (i["width"], i["height"]) for i in coco_gt.dataset["images"]}
    categories = coco_gt.getCatIds()
    stop_if(~np.isin(image_id, list(images)), "image_id is not in the annotation file")
    stop_if(~np.isin(category_id, categories), f"category_id must be one of {categories}")
    stop_if(~np.isfinite(np.column_stack((box, score))).all(1), "bbox or score is not a finite number")
    stop_if((score < 0) | (score > 1), "score must be between 0 and 1")
    size = np.array([images[i] for i in image_id.tolist()])
    outside = (box < 0).any(1) | (box[:, :2] + box[:, 2:] > size + 0.01).any(1)  # 0.01: rounding in the json file
    stop_if(outside, "bbox must be [x, y, w, h] inside the original image (pixels, clipped to the image)")
    if check_scale:
        objects = np.array([a["bbox"] for a in coco_gt.dataset["annotations"]], np.float64)
        reach, needed = (box[:, :2] + box[:, 2:]).max(0), 0.9 * (objects[:, :2] + objects[:, 2:]).max(0)
        if (reach < needed).any():
            raise ValueError(f"boxes must be in original pixels: they only reach x = {reach[0]:.1f}, y = "
                             f"{reach[1]:.1f}, but the annotated objects reach x = {needed[0] / 0.9:.0f}, y = "
                             f"{needed[1] / 0.9:.0f}")
    print(f"{len(detections)} detections in {len(np.unique(image_id))} of {len(images)} images")
    return detections


def coco_evaluate(ann_file, res_file, img_ids=None, check_scale=True):
    """ann_file: COCO annotation json. res_file: COCO result json. Prints the 12 standard COCO numbers and returns
    them by name (0-1; -1 if there are no such objects). img_ids: only for short trial runs on some of the images.
    check_scale: see read_detections()."""
    coco_gt = COCO(ann_file)
    detections = read_detections(res_file, coco_gt, check_scale)
    if detections:
        coco_dt = coco_gt.loadRes(detections)
    else:  # loadRes() cannot read an empty list
        print("WARNING: there are no detections")
        coco_dt = COCO()
        coco_dt.dataset = {**coco_gt.dataset, "annotations": []}
        coco_dt.createIndex()
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    if img_ids is not None:
        coco_eval.params.imgIds = img_ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return dict(zip(METRICS, map(float, coco_eval.stats)))
