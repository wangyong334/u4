"""Train FDDNet (official model code) on ESOD with the settings of the paper, and test it with the COCO evaluation.

From the paper (Sec. 3.2-4.1, supplement 1.2): TECM input resized to 640 x 640; training on sequences of L = 8
consecutive frames; YOLO11 box, DFL and class losses summed over the frames (Eq. 18-19); batch 2; AdamW, initial
learning rate 1e-3, weight decay 1e-4; warm-up in the first 10 of 100 epochs; train : test = 7 : 3; whole videos are
processed continuously at test time.
"Consecutive" refers to the released frame list. The official scripts delete the frames without labels, so a sequence
can skip some time (real data: 19 % of the sequences, mostly about 15 ms).
Not in the paper, taken from YOLO11 (ultralytics v8.3.0), whose head and losses the paper uses: loss gains, linear
warm-up and linear decay of the learning rate to 1 %, gradient norm clipped to 10, mixed precision (bf16 here), NMS.
No augmentation and no weight averaging. The result is the model after the last epoch. The tests in between only show
the progress; their weights are kept.

  python train.py --data ../prepared_coco/real --out run/fddnet_real            # start, the folder must be new
  python train.py --data ../prepared_coco/real --out run/fddnet_real --resume   # continue after the last saved epoch
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from functools import partial

sys.dont_write_bytecode = True

import torch  # noqa: E402

from esod.coco_eval import annotation_name, api_info, sha256  # noqa: E402
from esod.data import Sequences, Split, collate, tecm  # noqa: E402
from esod.files import add_to_log, lock_folder, read_log, save_checkpoint  # noqa: E402
from esod.inference import summary, test  # noqa: E402
from esod.model import FDDNet  # noqa: E402
from esod.yolo11 import YOLO11Loss  # noqa: E402

FINAL_LR = 0.01   # last / initial learning rate (YOLO11 lrf)
MAX_NORM = 10.0   # gradient clipping (YOLO11)
MAX_SKIPPED = 10  # training stops if more steps of one epoch have a gradient that is not finite
# these settings must not change on resume
SETTINGS = ("epochs", "batch", "length", "lr", "wd", "warmup", "seed", "max_sequences", "max_frames")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder written by prepare_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt, which must exist")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--length", type=int, default=8, help="frames per training sequence (L)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10, help="warm-up epochs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-every", type=int, default=10, help="epochs between two tests")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-sequences", type=int, default=0, help="sequences per epoch, for short trial runs")
    ap.add_argument("--max-frames", type=int, default=0, help="test frames per video, for short trial runs")
    return ap.parse_args()


def learning_rate(args, epoch, step, steps_per_epoch):
    """YOLO11 schedule: linear decay over the epochs; during the warm-up also a linear rise from 0 over the steps."""
    lr = args.lr * ((1 - epoch / args.epochs) * (1 - FINAL_LR) + FINAL_LR)
    warmup_steps = args.warmup * steps_per_epoch
    return lr * step / warmup_steps if step < warmup_steps else lr


def main():
    args = parse_args()
    lock = lock_folder(args.out)  # noqa: F841  (kept until the process ends)
    path = partial(os.path.join, args.out)
    if args.resume and not os.path.exists(path("last.pt")):
        sys.exit(f"--resume: {path('last.pt')} does not exist, nothing was started")
    if not args.resume and (glob.glob(path("*.pt")) or glob.glob(path("*.jsonl"))):
        sys.exit(f"{args.out} already holds a run: use --resume to continue it, or choose another folder")

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")
    train_split, test_split = Split(args.data, "train"), Split(args.data, "test")
    annotations = {"train": sha256(train_split.ann_file), "test": sha256(test_split.ann_file)}
    classes = train_split.classes
    data = Sequences(train_split, args.length)
    if args.max_sequences:
        data.items = data.items[::max(1, len(data.items) // args.max_sequences)][:args.max_sequences]
    steps_per_epoch = len(data) // args.batch

    model = FDDNet(num_class=len(classes)).to(device)
    loss_fn = YOLO11Loss(len(classes), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    first_epoch = 0
    if args.resume:
        ckpt = torch.load(path("last.pt"), map_location="cpu", weights_only=False)
        changed = {k: (ckpt["args"][k], getattr(args, k)) for k in SETTINGS if ckpt["args"][k] != getattr(args, k)}
        if ckpt["annotations"] != annotations:
            changed["annotation files"] = (ckpt["annotations"], annotations)
        if changed:
            sys.exit(f"cannot continue {args.out}, these settings differ (old, new): {changed}")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        first_epoch = ckpt["epoch"]
        add_to_log(path("train_log.jsonl"), ckpt["log"])  # missing if the run was stopped right after saving last.pt
    print("[args]", json.dumps(vars(args)))
    print("[eval]", json.dumps({"annotations": [annotation_name(s.ann_file) for s in (train_split, test_split)],
                                "annotations_sha256": annotations, **api_info()}))
    print(f"[data] {len(train_split.image_ids)} train videos, {len(data)} sequences of {args.length} frames, "
          f"{steps_per_epoch} steps per epoch; {len(test_split.image_ids)} test videos, "
          f"{sum(map(len, test_split.image_ids.values()))} frames; classes {classes}")
    print(f"[start] {first_epoch} of {args.epochs} epochs are done", flush=True)

    def run_test(epoch):
        """Test after this epoch if it is due and not done yet (a run may have been stopped during a test)."""
        if epoch == 0 or (epoch % args.test_every and epoch != args.epochs):
            return
        if any(record["epoch"] == epoch for record in read_log(path("test_log.jsonl"))):
            return
        save_checkpoint({"model": model.state_dict(), "classes": classes, "annotations": annotations, "epoch": epoch},
                        path(f"epoch{epoch:03d}.pt"))
        print(f"[test] after epoch {epoch}", flush=True)
        result = test(model, test_split, classes, path("detections.json"), args.max_frames)
        add_to_log(path("test_log.jsonl"), {"epoch": epoch, **result})
        print(f"[result] epoch {epoch}: {summary(result)}", flush=True)

    run_test(first_epoch)
    for epoch in range(first_epoch, args.epochs):
        order = torch.Generator().manual_seed(args.seed * 100000 + epoch)  # same order after a restart
        loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=True, generator=order,
                                             drop_last=True, num_workers=args.workers, pin_memory=True,
                                             collate_fn=partial(collate, length=args.length))
        model.train()
        start, total, recent, skipped = time.time(), torch.zeros(3), torch.zeros(3), 0
        for i, (events, frame, boxes) in enumerate(loader):
            step = epoch * steps_per_epoch + i
            lr = learning_rate(args, epoch, step, steps_per_epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            events, frame, boxes = (t.to(device, non_blocking=True) for t in (events, frame, boxes))
            inputs = tecm(events.long(), frame.long(), args.batch * args.length, train_split.interval_us)
            inputs = inputs.view(args.batch, args.length, *inputs.shape[1:])
            state, loss, parts = None, 0.0, 0.0
            for k in range(args.length):  # the hidden state passes through the sequence, the losses are added (Eq. 18)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    preds, state = model(inputs[:, k], state)
                now = boxes[boxes[:, 1] == k]
                frame_loss, frame_parts = loss_fn(preds, torch.cat((now[:, :1], now[:, 2:]), 1))
                loss = loss + frame_loss
                parts = parts + frame_parts / args.length
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM))
            parts = parts.cpu()
            if not torch.isfinite(parts).all():  # stop before the weights change; last.pt stays usable
                sys.exit(f"the loss is not finite in epoch {epoch + 1}, step {i + 1}: {parts.tolist()}")
            if math.isfinite(norm):
                optimizer.step()
            else:  # the mixed-precision training of YOLO11 also skips such a step
                skipped += 1
                print(f"[train] epoch {epoch + 1} step {i + 1} skipped: the gradient is not finite", flush=True)
                if skipped > MAX_SKIPPED:
                    sys.exit(f"more than {MAX_SKIPPED} steps of epoch {epoch + 1} were skipped")
            total, recent = total + parts, recent + parts
            if (i + 1) % args.log_every == 0:
                frames = (i + 1) * args.batch * args.length
                box, cls, dfl = (recent / args.log_every).tolist()
                print(f"[train] epoch {epoch + 1}/{args.epochs} step {i + 1}/{steps_per_epoch} | box {box:.3f} "
                      f"cls {cls:.3f} dfl {dfl:.3f} | lr {lr:.2e} | grad norm {norm:.1f} | "
                      f"{frames / (time.time() - start):.1f} frames/s | "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
                recent = torch.zeros(3)
        box, cls, dfl = (total / steps_per_epoch).tolist()
        seconds = time.time() - start
        record = {"epoch": epoch + 1, "box": box, "cls": cls, "dfl": dfl, "lr": lr, "skipped_steps": skipped,
                  "seconds": round(seconds)}
        save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1,
                         "classes": classes, "annotations": annotations, "args": vars(args), "log": record},
                        path("last.pt"))
        add_to_log(path("train_log.jsonl"), record)
        print(f"[epoch {epoch + 1}] box {box:.3f} cls {cls:.3f} dfl {dfl:.3f} | {seconds:.0f} s, about "
              f"{(args.epochs - epoch - 1) * seconds / 3600:.1f} h of training left", flush=True)
        run_test(epoch + 1)
    print("TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
