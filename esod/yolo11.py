"""Connects FDDNet to the unchanged official YOLO11 code (paper Sec. 3.4: YOLO11 grid prediction and losses).

FDDNet returns (B, 8400, 64 + nc): the tokens of the 80x80, 40x40 and 20x20 grids, each with 4 x 16 DFL bins and nc
class logits. This is the output of a YOLO11 Detect head, so only a reshape is needed.
"""
from types import SimpleNamespace

import torch

from .yolo11_official import DFL, dist2bbox, make_anchors, non_max_suppression, v8DetectionLoss

IN_SIZE = 640
STRIDES = (8, 16, 32)
REG_MAX = 16
GAINS = {"box": 7.5, "cls": 0.5, "dfl": 1.5}  # ultralytics v8.3.0 default.yaml (the paper gives no values)


def to_feature_maps(preds):
    """(B, 8400, no) tokens -> [(B, no, 80, 80), (B, no, 40, 40), (B, no, 20, 20)]."""
    maps, start = [], 0
    for s in STRIDES:
        n = IN_SIZE // s
        maps.append(preds[:, start:start + n * n].transpose(1, 2).reshape(preds.shape[0], -1, n, n))
        start += n * n
    return maps


class YOLO11Loss:
    """Official v8DetectionLoss, the detection loss of YOLO11. The few model attributes it reads are passed in here."""

    def __init__(self, nc, device):
        stride = torch.tensor(STRIDES, dtype=torch.float, device=device)
        head = SimpleNamespace(stride=stride, nc=nc, reg_max=REG_MAX)
        self.loss = v8DetectionLoss(SimpleNamespace(parameters=lambda: iter([stride]), args=SimpleNamespace(**GAINS),
                                                    model=[head]))

    def __call__(self, preds, targets):
        """targets: (n, 6) [image in batch, class, xc, yc, w, h], box values divided by the image size.
        Returns the loss (sum of the three parts x batch size) and the three parts [box, cls, dfl]."""
        batch = {"batch_idx": targets[:, 0], "cls": targets[:, 1], "bboxes": targets[:, 2:]}
        return self.loss(to_feature_maps(preds.float()), batch)


class YOLO11PostProcess:
    """Decoding of the official Detect head, then the official NMS with the YOLO11 validation settings."""

    def __init__(self, nc, device, conf=0.001, iou=0.7, max_det=300):
        self.nc, self.conf, self.iou, self.max_det = nc, conf, iou, max_det
        self.stride = torch.tensor(STRIDES, dtype=torch.float, device=device)
        self.dfl = DFL(REG_MAX).to(device)

    @torch.no_grad()
    def __call__(self, preds, classes=None):
        """Returns one (k, 6) tensor per image: x1, y1, x2, y2 (pixels of the 640 x 640 input), score, class.
        classes: use only these class outputs, in this order (synthetic-to-real test)."""
        maps = to_feature_maps(preds.float())
        x_cat = torch.cat([m.flatten(2) for m in maps], 2)
        anchors, strides = (a.transpose(0, 1) for a in make_anchors(maps, self.stride, 0.5))
        box, cls = x_cat.split((REG_MAX * 4, self.nc), 1)
        dbox = dist2bbox(self.dfl(box), anchors.unsqueeze(0), xywh=True, dim=1) * strides
        cls = cls.sigmoid()
        if classes is not None:
            cls = cls[:, classes]
        return non_max_suppression(torch.cat((dbox, cls), 1), self.conf, self.iou, multi_label=True,
                                   max_det=self.max_det)
