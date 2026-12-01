"""Prepared ESOD data (written by prepare_data.py) and the network input of the paper.

  <root>/annotations/train.json, test.json  COCO annotations, 1280 x 720 pixels; one image = one labelled 5 ms frame
  <root>/events/<video>.npy                 events of all frames of a video, frame after frame
  <root>/index/<video>.npz                  offsets: the events of frame i are events[offsets[i]:offsets[i + 1]]
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

SENSOR_W, SENSOR_H = 1280, 720
IN_SIZE = 640  # supplement 1.2: event frames are resized to 640 x 640
NUM_BINS = 5   # T in paper Sec. 3.2; the official model takes 2 x 5 = 10 channels
EVENT_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("dt", "<u4")])  # dt: us since the first event


class Split:
    """The videos of one split with their frames in time order, events and boxes."""

    def __init__(self, root, name):
        self.root = root
        self.ann_file = os.path.join(root, "annotations", name + ".json")
        with open(self.ann_file, encoding="utf-8") as f:
            coco = json.load(f)
        self.interval_us = coco["info"]["interval_us"]  # recording time of one frame
        assert [c["id"] for c in coco["categories"]] == list(range(1, len(coco["categories"]) + 1))
        self.classes = [c["name"] for c in coco["categories"]]
        self.image_ids = {}  # video -> image ids in time order
        for im in coco["images"]:
            ids = self.image_ids.setdefault(im["video"], [])
            assert im["frame"] == len(ids)
            ids.append(im["id"])
        boxes = {}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            boxes.setdefault(a["image_id"], []).append([a["category_id"] - 1, (x + w / 2) / SENSOR_W,
                                                        (y + h / 2) / SENSOR_H, w / SENSOR_W, h / SENSOR_H])
        self.boxes = {i: np.array(b, np.float32) for i, b in boxes.items()}  # [class, xc, yc, w, h], box values 0-1
        self._files = {}

    def __getstate__(self):  # open files are not sent to the data-loader workers
        return {**self.__dict__, "_files": {}}

    def events(self, video, start, stop):
        """Events of frames start ... stop - 1: (n, 4) int32 [x, y, p, dt] and their frame number, counted from 0."""
        if video not in self._files:
            with np.load(os.path.join(self.root, "index", video + ".npz")) as z:
                offsets = z["offsets"]
            assert len(offsets) == len(self.image_ids[video]) + 1
            self._files[video] = np.load(os.path.join(self.root, "events", video + ".npy"), mmap_mode="r"), offsets
        events, offsets = self._files[video]
        e = np.asarray(events[offsets[start]:offsets[stop]])
        frame = np.repeat(np.arange(stop - start, dtype=np.int32), np.diff(offsets[start:stop + 1]))
        return np.stack([e["x"], e["y"], e["p"], e["dt"]], 1).astype(np.int32), frame


class Sequences(torch.utils.data.Dataset):
    """Training sequences: every L consecutive frames of a video, without overlap (paper Sec. 3.4).

    The official scripts delete the frames without labels, so two neighbours in the frame list can be more than 5 ms
    apart. The list is used as it is, here and at test time.
    """

    def __init__(self, split, length):
        self.split, self.length = split, length
        self.items = [(video, start) for video, ids in split.image_ids.items()
                      for start in range(0, len(ids) - length + 1, length)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        """Events, their frame number, and boxes (m, 6) [frame, class, xc, yc, w, h]."""
        video, start = self.items[i]
        events, frame = self.split.events(video, start, start + self.length)
        boxes = [np.zeros((0, 6), np.float32)]
        for k, image_id in enumerate(self.split.image_ids[video][start:start + self.length]):
            b = self.split.boxes.get(image_id, np.zeros((0, 5), np.float32))
            boxes.append(np.insert(b, 0, k, axis=1))
        return events, frame, np.concatenate(boxes)


def collate(batch, length):
    """Joins sequences. Frame number = sequence * length + frame; boxes: [sequence, frame, class, xc, yc, w, h]."""
    events = np.concatenate([e for e, _, _ in batch])
    frame = np.concatenate([f + i * length for i, (_, f, _) in enumerate(batch)])
    boxes = np.concatenate([np.insert(b, 0, i, axis=1) for i, (_, _, b) in enumerate(batch)])
    return torch.from_numpy(events), torch.from_numpy(frame), torch.from_numpy(boxes)


def tecm(events, frame, n_frames, interval_us):
    """Network input (n_frames, 10, 640, 640) from int64 events (n, 4) [x, y, p, dt] and their frame numbers (n,).

    TECM (paper Sec. 3.2): event counts per pixel for each polarity (Eq. 1), and each polarity divided into T equal
    time bins of the fixed interval. The 1280 x 720 count maps are then resized to 640 x 640 (bilinear).
    """
    x, y, p, dt = events.unbind(1)
    time_bin = (dt * NUM_BINS // interval_us).clamp(max=NUM_BINS - 1)
    channel = (1 - p) * NUM_BINS + time_bin  # positive events first, as in the official scripts
    index = ((frame * 2 * NUM_BINS + channel) * SENSOR_H + y) * SENSOR_W + x
    counts = torch.zeros(n_frames * 2 * NUM_BINS * SENSOR_H * SENSOR_W, device=events.device)
    counts.index_add_(0, index, torch.ones_like(index, dtype=counts.dtype))
    counts = counts.view(n_frames, 2 * NUM_BINS, SENSOR_H, SENSOR_W)
    return F.interpolate(counts, size=(IN_SIZE, IN_SIZE), mode="bilinear", align_corners=False)
