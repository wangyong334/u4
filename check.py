"""Checks before training. The last line must be CHECK OK.

  python check.py                                # environment and official code, needs no data and no GPU
  python check.py --data ../prepared_coco/real   # also the data and the annotation files
"""
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402

from esod.coco_eval import ANNOTATION_SHA256, api_info, sha256  # noqa: E402
from esod.data import Split  # noqa: E402
from esod.model import is_official  # noqa: E402


def check(ok, text):
    print(("ok    " if ok else "WRONG ") + text, flush=True)
    if not ok:
        sys.exit("CHECK FAILED")


def same_frames(root, split):
    """Number of events if every video has exactly the frames of the annotation file and all their events, or None."""
    total = 0
    for video, image_ids in split.image_ids.items():
        try:
            events = np.load(os.path.join(root, "events", video + ".npy"), mmap_mode="r")
            with np.load(os.path.join(root, "index", video + ".npz")) as z:
                offsets = z["offsets"]
        except (OSError, ValueError) as e:  # missing or incomplete file
            print(f"{video}: {e}")
            return None
        if len(offsets) != len(image_ids) + 1 or offsets[0] != 0 or offsets[-1] != len(events):
            print(f"{video}: the events do not match the {len(image_ids)} frames")
            return None
        total += len(events)
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    args = ap.parse_args()
    api = api_info()
    print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, pycocotools {api['pycocotools']}, "
          f"its coco.py (file reading) is the official file: {api['official_code']['coco.py']}")
    check(api["official_code"]["cocoeval.py"], "cocoeval.py (COCO scoring) is the official file")
    check(is_official(), "model/*.py are the official files")
    if args.data:
        for name in ("train", "test"):
            split = Split(args.data, name)
            frames, events = sum(map(len, split.image_ids.values())), same_frames(args.data, split)
            check(events and frames == len(split.boxes),
                  f"{name}: {len(split.image_ids)} videos, {frames} frames, all have boxes and events "
                  f"({events} events)")
            with open(split.ann_file, encoding="utf-8") as f:
                title = json.load(f)["info"]["description"]
            check(sha256(split.ann_file) == ANNOTATION_SHA256[title],
                  f"{title}: this is the registered annotation file")
    print("CHECK OK")


if __name__ == "__main__":
    main()
