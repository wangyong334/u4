"""Convert the released ESOD archives into events per labelled frame and standard COCO annotation files.

Frames are cut exactly as in the official ESOD_real_pt.py / ESOD_syn_pt.py and only labelled frames are kept (official
README and ESOD_real_filter.py). The raw events are stored, so the input of the paper is built during training. The
archives are read as a stream; nothing large is unpacked.

  python prepare_data.py --dataset real --zip ../dataset/ESOD_real.zip --out ../prepared_coco/real
  python prepare_data.py --dataset syn  --zip ../dataset/ESOD_syn.zip  --out ../prepared_coco/syn

meta/real_labels.json holds the released real labels (all_labels.rar, YOLO format) without changes: a RAR5 archive
cannot be read by the Python standard library.
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile
import time
import zipfile

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

from esod.data import EVENT_DTYPE, SENSOR_H, SENSOR_W  # noqa: E402
from esod.files import lock_folder, save_json  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
CLASSES = {  # released class numbers, see the README files in the archives
    "real": ["human", "airplane", "bird", "insect", "car", "pingpong"],
    "syn": ["airplane", "ball", "bike", "boat", "bird", "car", "human", "insect", "motorcycle", "rocket", "UAV"],
}
INNER = {"real": "ESOD_real/real_npz.tar", "syn": "ESOD_syn/Syn_data_npz.tar"}
INTERVAL_US = {"real": 5000, "syn": 70000}  # a 5 ms frame; the synthetic videos were played 14 x slower


def is_test(dataset, video):
    """The paper splits each dataset 7:3 and gives no list. Here: 6 of the 20 real videos (3, 6, ..., 18), and 24 of the
    80 synthetic base videos. The 4 versions of a base video share background and objects, so they stay together."""
    if dataset == "real":
        return int(video[len("video"):]) % 3 == 0
    return int(video.split("_")[0]) % 10 in (2, 5, 8)


def read_files(zip_path, inner):
    """Yield (video, file name, events (n, 4) int64 [x, y, p, t in us]) from the tar.gz archive inside the zip file."""
    with zipfile.ZipFile(zip_path) as zf, zf.open(inner) as raw:
        for member in (tar := tarfile.open(fileobj=raw, mode="r|gz")):
            if member.isfile() and member.name.endswith(".npz"):
                folder, _, name = member.name.rpartition("/")
                with np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False) as z:
                    yield folder.rsplit("/", 1)[-1], name, z["arr_0"]


def real_labels():
    """{video: {frame name: [[class, x1, y1, x2, y2] in pixels]}} from the normalised YOLO labels."""
    with open(os.path.join(ROOT, "meta", "real_labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    return {"video" + v: {int(t): [[c, (x - w / 2) * SENSOR_W, (y - h / 2) * SENSOR_H, (x + w / 2) * SENSOR_W,
                                    (y + h / 2) * SENSOR_H] for c, x, y, w, h in rows] for t, rows in frames.items()}
            for v, frames in labels.items()}


def syn_labels(zip_path):
    """{video: {frame name: [[class, x1, y1, x2, y2] in pixels]}}; pt_index.txt and pt_labels.txt match line by line."""
    with zipfile.ZipFile(zip_path) as zf:
        index, rows = ([line.strip() for line in zf.read(f"ESOD_syn/{name}.txt").decode().splitlines() if line.strip()]
                       for name in ("pt_index", "pt_labels"))
    assert len(index) == len(rows)
    labels = {}
    for path, row in zip(index, rows):
        video, name = path.split("/")[-2:]
        assert row.split()[0] == name, (path, row)
        boxes = [[float(v) for v in b.split()] for b in re.findall(r"\[([^\]]*)\]", row)]
        labels.setdefault(video, {})[int(name[:-3])] = [[int(b[0]), *b[1:]] for b in boxes]
    return labels


def real_frames(files, labels):
    """ESOD_real_pt.py: each 10 ms file is cut in two at the middle of its event times; the two frames are named after
    the middle and the end of the file."""
    for name, ev in files:
        first, second = (int(v) for v in name[:-4].split("_"))
        t = ev[:, 3]
        later = np.flatnonzero(t > (t[0] + t[-1]) / 2) if len(t) else []
        cut = int(later[0]) if len(later) else 0
        for frame, part in ((int((first + second) / 2), ev[:cut]), (second, ev[cut:])):
            if frame in labels:
                yield frame, part


def syn_frames(files, labels):
    """ESOD_syn_pt.py: 7 files of 10 ms form one frame, named after the number of the last file."""
    for count in range(0, len(files) - 6, 7):
        if count + 6 in labels:
            yield count + 6, np.vstack([ev for _, ev in files[count:count + 7]])


def write_video(out, video, frames):
    """Store the events of the frames (in time order); returns the frame names and the number of events."""
    offsets = np.cumsum([0] + [len(ev) for _, ev in frames])
    events = np.empty(offsets[-1], EVENT_DTYPE)
    for (_, ev), start in zip(frames, offsets):
        part = events[start:start + len(ev)]
        part["x"], part["y"], part["p"] = ev[:, 0], ev[:, 1], ev[:, 2]
        part["dt"] = ev[:, 3] - ev[0, 3] if len(ev) else 0
    np.save(os.path.join(out, "events", video + ".npy"), events)
    names = [name for name, _ in frames]
    np.savez(os.path.join(out, "index", video + ".npz"), offsets=offsets, frame_name=np.array(names, np.int64))
    return names, len(events)


def image_id(dataset, video, frame):
    """Video number x 100000 + frame x 10 + 1. The ids are unique over both datasets and all splits, and the next
    smaller or larger number is never an id. So the evaluation notices a wrong annotation file, image numbers that are
    shifted by one, and images that were simply counted."""
    if dataset == "real":
        number = int(video[len("video"):])  # 1-20
    else:
        base, version = map(int, video.split("_"))
        number = 100 + 4 * base + version  # 100-419
    return number * 100000 + frame * 10 + 1


def write_coco(path, dataset, split, names, labels):
    """Standard COCO detection annotations (instances json). The annotation ids must start at 1, because the COCO API
    takes an object with the id 0 for "no match"."""
    images, annotations = [], []
    for video, frames in names.items():
        for i, frame in enumerate(frames):
            images.append({"id": image_id(dataset, video, i), "file_name": f"{video}/{frame}", "width": SENSOR_W,
                           "height": SENSOR_H, "video": video, "frame": i})
            for c, x1, y1, x2, y2 in labels[video][frame]:
                w, h = x2 - x1, y2 - y1
                annotations.append({"id": len(annotations) + 1, "image_id": images[-1]["id"], "category_id": c + 1,
                                    "bbox": [x1, y1, w, h], "area": w * h, "iscrowd": 0})
    coco = {"info": {"description": f"ESOD-{dataset} {split}", "interval_us": INTERVAL_US[dataset]},
            "images": images, "annotations": annotations,
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES[dataset])]}
    save_json(coco, path)
    print(f"{split}: {len(names)} videos, {len(images)} frames, {len(annotations)} boxes", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["real", "syn"], required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    start, dataset = time.time(), args.dataset
    lock = lock_folder(args.out)  # noqa: F841  (kept until the process ends)
    if os.path.exists(os.path.join(args.out, "annotations", "test.json")):
        sys.exit(f"{args.out} is already complete. To convert it again, delete the folder first.")
    for folder in ("events", "index", "annotations"):
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)
    labels = real_labels() if dataset == "real" else syn_labels(args.zip)
    cut = real_frames if dataset == "real" else syn_frames

    names, n_events = {}, 0

    def finish(video, files):
        nonlocal n_events
        files.sort(key=lambda f: int(f[0].split("_")[0]))  # by start time, as in the official scripts
        names[video], n = write_video(args.out, video, list(cut(files, labels.get(video, {}))))
        n_events += n
        print(f"  {video}: {len(names[video])} frames, {n} events", flush=True)

    current, files = None, []
    for video, name, ev in read_files(args.zip, INNER[dataset]):
        if video != current:
            if current is not None:
                finish(current, files)
            assert video not in names, f"{video} is stored in two places of the archive"
            current, files = video, []
        files.append((name, ev))
    finish(current, files)

    for video, frames in labels.items():  # every released label must have its events
        assert sorted(frames) == sorted(names[video]), f"{video}: labels and events do not match"
    order = sorted(names, key=lambda v: [int(n) for n in re.findall(r"\d+", v)])
    for split, test in (("train", False), ("test", True)):  # test.json is written last: it marks a complete folder
        write_coco(os.path.join(args.out, "annotations", split + ".json"), dataset, split,
                   {v: names[v] for v in order if is_test(dataset, v) == test}, labels)
    print(f"DATA OK: {len(names)} videos, {sum(map(len, names.values()))} frames, {n_events} events, "
          f"{sum(len(b) for v in labels.values() for b in v.values())} boxes ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
