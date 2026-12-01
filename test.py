"""Test a trained FDDNet with the standard COCO evaluation.

  python test.py --data ../prepared_coco/real --weights run/fddnet_real/last.pt --out run/fddnet_real/final
  python test.py --data ../prepared_coco/real --weights run/fddnet_syn/last.pt --out run/syn2real      # syn2real
Writes detections.json (COCO result format) and result.json to --out.
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True

import torch  # noqa: E402

from esod.coco_eval import annotation_name, api_info, sha256  # noqa: E402
from esod.data import Split  # noqa: E402
from esod.files import save_json  # noqa: E402
from esod.inference import summary, test  # noqa: E402
from esod.model import FDDNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--max-frames", type=int, default=0, help="frames per video, for short trial runs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    split = Split(args.data, args.split)
    name, digest = annotation_name(split.ann_file), sha256(split.ann_file)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    if ckpt["classes"] == split.classes and ckpt["annotations"][args.split] != digest:
        sys.exit("the model was trained with another train/test split, so this test would not be valid")
    model = FDDNet(num_class=len(ckpt["classes"])).to("cuda:0")
    model.load_state_dict(ckpt["model"])
    result = test(model, split, ckpt["classes"], os.path.join(args.out, "detections.json"), args.max_frames)
    result.update(weights=args.weights, epoch=ckpt["epoch"], annotations=name, annotations_sha256=digest, **api_info())
    save_json(result, os.path.join(args.out, "result.json"), indent=1)
    print(f"RESULT {name}, epoch {ckpt['epoch']}: {summary(result)}")


if __name__ == "__main__":
    main()
