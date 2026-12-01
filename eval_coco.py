"""Standard COCO evaluation of a detection file. Use it for every method, so that all results are comparable.

  python eval_coco.py --ann ../prepared_coco/real/annotations/test.json --res run/fddnet_real/detections.json

Only the registered annotation files can be used (meta/annotations_sha256.json). The detection file uses the COCO
result format, a list with one entry per detection:
  {"image_id": 300001, "category_id": 1, "bbox": [x, y, width, height], "score": 0.9}
  image_id     the "id" of the frame in the annotation file. Look it up there with its "video" and "frame" (counted
               from 0). Never count the images yourself.
  category_id  the "id" of the class in the annotation file; it starts at 1
  bbox         pixels of the original 1280 x 720 image, clipped to the image
  score        between 0 and 1
Frames without detections need no entry. Keep detections with a low score (for example down to 0.001): a higher
threshold lowers the score of the method.
"""
import argparse
import sys

sys.dont_write_bytecode = True

from esod.coco_eval import annotation_name, api_info, coco_evaluate, sha256  # noqa: E402
from esod.files import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="COCO annotation json")
    ap.add_argument("--res", required=True, help="COCO detection result json")
    ap.add_argument("--out", help="also save the numbers to this json file")
    ap.add_argument("--no-scale-check", action="store_true",
                    help="only if the boxes are in original pixels, but the method finds nothing near the right or "
                         "lower border, where there are annotated objects")
    args = ap.parse_args()
    try:
        name = annotation_name(args.ann)
        result = coco_evaluate(args.ann, args.res, check_scale=not args.no_scale_check)
    except ValueError as e:
        sys.exit(f"NOT EVALUATED: {e}")
    result.update(annotations=name, annotations_sha256=sha256(args.ann), detections=args.res, **api_info())
    print(f"annotations: {name}; pycocotools {result['pycocotools']}, same as the official code: "
          f"{result['official_code']}")
    print("RESULT mAP %.1f  mAP50 %.1f  mAP75 %.1f" % tuple(100 * result[k] for k in ("AP", "AP50", "AP75")))
    if args.out:
        save_json(result, args.out, indent=1)


if __name__ == "__main__":
    main()
