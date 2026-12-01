"""Streaming inference on whole videos (paper Sec. 3.4), followed by the standard COCO evaluation."""
import contextlib
import os
import time

import torch

from .coco_eval import coco_evaluate
from .data import IN_SIZE, SENSOR_H, SENSOR_W, tecm
from .yolo11 import YOLO11PostProcess

CHUNK = 16  # frames whose input is built together; the network itself runs frame by frame
SAME_CLASS = {"pingpong": "ball"}  # ESOD-real name -> ESOD-syn name


def class_outputs(model_classes, data_classes):
    """None if the model was trained on the classes of the data. Otherwise (synthetic model, real data) the class
    outputs to use, in the order of the data classes."""
    if model_classes == data_classes:
        return None
    return [model_classes.index(SAME_CLASS.get(c, c)) for c in data_classes]


@contextlib.contextmanager
def reproducible():
    """True float32 and fixed algorithms for the convolutions, so the same weights always give the same detections.
    (During training, faster algorithms with small rounding differences are allowed.)"""
    cudnn = torch.backends.cudnn
    old = cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32
    cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32 = False, True, False
    try:
        yield
    finally:
        cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32 = old


@torch.no_grad()
def detect(model, split, model_classes, res_file, max_frames=0):
    """Run each video from its first to its last labelled frame, passing the hidden state on, and write the detections
    as a COCO result file (1280 x 720 pixels). The hidden state starts empty for every video. Runs in float32.
    Returns the ids of the processed images. max_frames: frames per video (short trial runs)."""
    device = next(model.parameters()).device
    post = YOLO11PostProcess(len(model_classes), device)
    classes = class_outputs(model_classes, split.classes)
    scale = torch.tensor([SENSOR_W / IN_SIZE, SENSOR_H / IN_SIZE] * 2, device=device)
    limit = torch.tensor([SENSOR_W, SENSOR_H] * 2, device=device)
    done, separator = [], "\n"
    was_training = model.training
    model.eval()
    with open(res_file + ".tmp", "w", encoding="utf-8") as f, reproducible():
        f.write("[")
        for video, image_ids in split.image_ids.items():
            state = None
            n = min(len(image_ids), max_frames or len(image_ids))
            for start in range(0, n, CHUNK):
                stop = min(start + CHUNK, n)
                events, frame = (torch.from_numpy(a).to(device).long() for a in split.events(video, start, stop))
                inputs = tecm(events, frame, stop - start, split.interval_us)
                for k, image_id in enumerate(image_ids[start:stop]):
                    preds, state = model(inputs[k:k + 1], state)
                    det = post(preds, classes)[0]
                    box = torch.minimum((det[:, :4] * scale).clamp(min=0), limit)
                    rows = torch.cat((box[:, :2], box[:, 2:] - box[:, :2], det[:, 4:]), 1).tolist()
                    for x, y, w, h, score, c in rows:
                        f.write(f'{separator}{{"image_id":{image_id},"category_id":{int(c) + 1},'
                                f'"bbox":[{x:.3f},{y:.3f},{w:.3f},{h:.3f}],"score":{score:.7g}}}')
                        separator = ",\n"
                    done.append(image_id)
        f.write("\n]\n")
    os.replace(res_file + ".tmp", res_file)
    model.train(was_training)
    return done


def test(model, split, model_classes, res_file, max_frames=0):
    """Inference and standard COCO evaluation. Returns the COCO numbers (0-1), the number of frames, whether these were
    all frames of the split, and the time in s."""
    start = time.time()
    image_ids = detect(model, split, model_classes, res_file, max_frames)
    inference = time.time() - start
    # detect() has already scaled the boxes; a poor model in an early epoch may find nothing in some part of the images
    result = coco_evaluate(split.ann_file, res_file, image_ids if max_frames else None, check_scale=False)
    result.update(frames=len(image_ids), all_frames=len(image_ids) == sum(map(len, split.image_ids.values())),
                  inference_s=round(inference), total_s=round(time.time() - start))
    return result


def summary(result):
    """One line with the three numbers of the paper. A short trial run is marked clearly."""
    return "%smAP %.1f  mAP50 %.1f  mAP75 %.1f (%d frames, %d s)" % (
        "" if result["all_frames"] else "TRIAL ONLY, NOT ALL FRAMES: ",
        *(100 * result[k] for k in ("AP", "AP50", "AP75")), result["frames"], result["total_s"])
