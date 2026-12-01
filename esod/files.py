"""Safe file handling: the server can restart at any moment, and a command can be started twice by mistake."""
import json
import os
import sys
import time


def lock_folder(folder):
    """Only one process may use a folder (Linux). Keep the returned file: the lock ends with the process."""
    os.makedirs(folder, exist_ok=True)
    try:
        import fcntl
    except ImportError:
        return None
    f = open(os.path.join(folder, ".lock"), "a")
    for _ in range(30):  # the workers of a process that was just stopped need a few seconds to end
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            time.sleep(1)
    sys.exit(f"{folder} is in use by another process, nothing was changed")


def replace_file(path, write):
    """write(file) fills a temporary file. It replaces the old file only after it is safely on the disk, so a crash
    leaves either the complete old file or the complete new file."""
    with open(path + ".tmp", "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def save_checkpoint(obj, path):
    import torch  # only here, so that the evaluation of detection files works without PyTorch
    replace_file(path, lambda f: torch.save(obj, f))


def save_json(obj, path, indent=None):
    replace_file(path, lambda f: f.write(json.dumps(obj, indent=indent).encode()))


def read_log(path):
    """The records of a log with one json object per line."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def add_to_log(path, record):
    """Add a record, or replace the old record of the same epoch."""
    records = [r for r in read_log(path) if r["epoch"] != record["epoch"]] + [record]
    replace_file(path, lambda f: f.write("".join(json.dumps(r) + "\n" for r in records).encode()))
