"""GPU job pool: one background worker per GPU, all workers take jobs from one shared queue, in order.
Linux only, standard library only. Run everything from the repo root with the training environment activated.

  python tools/pool.py start 0 1          start a worker on GPU 0 and on GPU 1 (they survive logout)
  python tools/pool.py add real_s2 -- --data ../prepared/real --seed 2
                                          training job: python tools/train.py --out run/real_s2 --resume auto <args>
  python tools/pool.py add syn2real --need run/syn_fixed/final.json -- --data ../prepared/real --eval-only run/syn_fixed/last.pt
                                          --need FILE: start only once FILE exists
  python tools/pool.py add other -- python my_script.py --x 1
                                          any other command (starts from scratch again if it is interrupted)
  python tools/pool.py status
  python tools/pool.py stop 0             free GPU 0 now: its job goes back to the queue and the worker exits
  python tools/pool.py retry NAME         queue a failed job again
  python tools/pool.py remove NAME        take a job off the list (its output files are kept)

Rules
- A worker starts a job only when its GPU is free (less than FREE_MIB used), so it never joins somebody else's job.
- A job is never started twice: if a process of this job is already alive (started by the pool, or by hand with the
  same --out folder), the job waits until that process has ended. It is then started once more; a finished training
  run exits at once, an interrupted one continues from last.pt.
- Exit code 0 = done. A job that fails after more than LONG_RUN seconds is queued again (at most MAX_TRIES starts),
  a job that fails earlier is marked as failed. If nvidia-smi cannot read the GPU any more, the job goes back to the
  queue for the other GPU. After two failures in a row a worker stops, so a bad GPU cannot use up the whole queue.
- Only processes started by this pool are ever killed, and only by 'stop'.
State: run/pool/ (jobs.json, gpu<N>.log); output of a job: log/<name>.log (always appended).
"""
import contextlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time

try:
    import fcntl
except ImportError:
    sys.exit("tools/pool.py only runs on Linux")

# The POOL_* variables exist for tools/test_pool.py.
ROOT = os.path.realpath(os.environ.get("POOL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SMI = os.environ.get("POOL_SMI", "nvidia-smi").split()
POLL = float(os.environ.get("POOL_POLL", 30))  # seconds between two looks at the GPU and the queue
POOL, LOG = os.path.join(ROOT, "run", "pool"), os.path.join(ROOT, "log")
FREE_MIB = 1000
LONG_RUN = 3600
MAX_TRIES = 3
stopping = False


def pool_file(name):
    return os.path.join(POOL, name)


def now():
    return time.strftime("%m-%d %H:%M:%S")


def say(msg):
    print(f"[{now()}] {msg}", flush=True)


# ---------------------------------------------------------------- shared state

@contextlib.contextmanager
def job_list():
    """Exclusive access to the job list. Changes are saved when the block ends without an error. Do not nest."""
    with open(pool_file("mutex"), "a") as m:
        fcntl.flock(m, fcntl.LOCK_EX)
        jobs = []
        if os.path.exists(pool_file("jobs.json")):
            with open(pool_file("jobs.json"), encoding="utf-8") as f:
                jobs = json.load(f)
        yield jobs
        with open(pool_file("jobs.json.tmp"), "w", encoding="utf-8") as f:
            json.dump(jobs, f, indent=1, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(pool_file("jobs.json.tmp"), pool_file("jobs.json"))


def find(jobs, name):
    return next((j for j in jobs if j["name"] == name), None)


def take_gpu_lock(gpu):
    """The lock file of a GPU if no worker holds it, else None. Only call inside job_list()."""
    f = open(pool_file(f"gpu{gpu}.lock"), "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def has_worker(gpu):
    """Is a worker running on this GPU? Only call inside job_list()."""
    f = take_gpu_lock(gpu)
    if f is None:
        return True
    f.close()
    return False


def worker_alive(gpu):
    with job_list():
        return has_worker(gpu)


# ---------------------------------------------------------------- processes and GPUs

def out_dir(argv, cwd):
    """Absolute --out folder of a command line, or None."""
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            return os.path.realpath(os.path.join(cwd, argv[i + 1]))
        if a.startswith("--out="):
            return os.path.realpath(os.path.join(cwd, a[len("--out="):]))
    return None


def job_tag(name):
    return f"{POOL}:{name}"


def pids_of(job):
    """PIDs of live processes of a job: started by this pool, or by hand with the same --out folder."""
    mark, out, pids = "POOL_JOB=" + job_tag(job["name"]), out_dir(job["cmd"], ROOT), []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                env = f.read().decode(errors="replace").split("\0")
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = f.read().decode(errors="replace").split("\0")
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:  # gone, or another user's process
            continue
        if mark in env or (out and out_dir(argv, cwd) == out):
            pids.append(int(pid))
    return sorted(pids)


def query_gpu(gpu, *what):
    """Output lines of nvidia-smi for one GPU, or None if it cannot read the GPU (e.g. it fell off the bus)."""
    try:
        r = subprocess.run([*SMI, "-i", str(gpu), *what, "--format=csv,noheader,nounits"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.decode(errors="replace").split("\n") if r.returncode == 0 else None


def gpu_state(gpu):
    """'free', 'busy' or 'error'."""
    lines = query_gpu(gpu, "--query-gpu=memory.used")
    try:
        return "free" if int(lines[0]) < FREE_MIB else "busy"
    except (TypeError, ValueError, IndexError):
        return "error"


# ---------------------------------------------------------------- worker

def stop_wanted(gpu):
    return stopping or os.path.exists(pool_file(f"gpu{gpu}.stop"))


def nap(gpu, seconds):
    end = time.time() + seconds
    while time.time() < end and not stop_wanted(gpu):
        time.sleep(min(1, POLL))


def missing(job):
    return [n for n in job["need"] if not os.path.exists(os.path.join(ROOT, n))]


def next_job(gpu):
    """Claim the first job that can start now (called by the idle worker that owns this GPU)."""
    with job_list() as jobs:
        for j in jobs:  # jobs whose worker is gone (reboot, kill) and whose processes have ended: queue them again
            if j["state"] == "run" and (j["gpu"] == gpu or not has_worker(j["gpu"])) and not pids_of(j):
                j.update(state="wait", gpu=None, tries=j["tries"] - 1, note="worker 中断过，重新排队")
        for j in jobs:
            if j["state"] == "wait" and not missing(j) and not pids_of(j):
                j.update(state="run", gpu=gpu, tries=j["tries"] + 1, note="", time=now())
                return dict(j)
    return None


def run_job(job, gpu):
    """Run one job. Returns its exit code, or None if it was stopped on request."""
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
               POOL_JOB=job_tag(job["name"]))
    cmd = [sys.executable if job["cmd"][0] == "python" else job["cmd"][0], *job["cmd"][1:]]
    with open(os.path.join(LOG, job["name"] + ".log"), "a", encoding="utf-8") as log:
        log.write(f"\n[pool] {now()} start on GPU {gpu}: {' '.join(job['cmd'])}\n")
        log.flush()
        try:  # its own session: the job and its data-loader workers form one process group
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            log.write(f"[pool] cannot start: {e}\n")
            return 127
        say(f"开始 {job['name']}（PID {p.pid}）")
        while p.poll() is None:
            if stop_wanted(gpu):
                for sig in (signal.SIGTERM, signal.SIGKILL):  # SIGKILL also ends a process paused by kill -STOP
                    with contextlib.suppress(OSError):  # the group is already gone
                        os.killpg(p.pid, sig)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        p.wait(20)
                return None
            time.sleep(min(2, POLL))
        return p.returncode


def finish(job, gpu, code, seconds):
    """Record how a run ended. Returns the new state of the job."""
    gpu_broken = code not in (0, None) and gpu_state(gpu) == "error"
    with job_list() as jobs:
        j = find(jobs, job["name"])
        if code == 0:
            j.update(state="done", note="")
        elif code is None or gpu_broken:  # not the job's fault
            j.update(state="wait", tries=j["tries"] - 1, note="被 stop 停下" if code is None else f"卡 {gpu} 读不到了")
        elif seconds >= LONG_RUN and j["tries"] < MAX_TRIES:
            j.update(state="wait", note=f"跑了 {seconds / 3600:.1f} 小时后出错（退出码 {code}），重新排队")
        else:
            j.update(state="fail", note=f"退出码 {code}，看 log/{j['name']}.log")
        j.update(gpu=None, time=now())
        say(f"结束 {j['name']}：{seconds / 3600:.2f} 小时，{STATES[j['state']]} {j['note']}")
        return j["state"]


def worker(gpu):
    def on_signal(*_):
        global stopping
        stopping = True

    with job_list():
        lock = take_gpu_lock(gpu)
        if lock is not None:
            with contextlib.suppress(FileNotFoundError):
                os.remove(pool_file(f"gpu{gpu}.stop"))
    if lock is None:
        say(f"卡 {gpu} 已经有 worker，这个退出")
        return
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    say(f"卡 {gpu} 的 worker 启动（PID {os.getpid()}）")
    fails, shown = 0, ""
    while not stop_wanted(gpu):
        state = gpu_state(gpu)
        job = next_job(gpu) if state == "free" else None
        if job is None:
            msg = {"free": "没有可以跑的任务，等新任务", "busy": "卡上有别的任务，等它空出来",
                   "error": "nvidia-smi 读不到这张卡，不取任务"}[state]
            if msg != shown:
                say(msg)
                shown = msg
            nap(gpu, POLL)
            continue
        shown, t = "", time.time()
        code = run_job(job, gpu)
        finish(job, gpu, code, time.time() - t)
        fails = 0 if code in (0, None) else fails + 1
        if fails == 2:
            say("连续 2 次出错，worker 停下，查明原因后用 start 重新启动")
            break
    with contextlib.suppress(FileNotFoundError):
        os.remove(pool_file(f"gpu{gpu}.stop"))
    say("worker 退出")


# ---------------------------------------------------------------- commands

STATES = {"wait": "排队", "run": "在跑", "done": "完成", "fail": "失败"}


def cmd_start(gpus):
    if importlib.util.find_spec("torch") is None:
        sys.exit(f"{sys.executable} 里没有 torch，先激活训练环境再启动")
    for g in gpus:
        if worker_alive(g):
            print(f"卡 {g}：worker 已经在跑，没有重复启动")
            continue
        with open(pool_file(f"gpu{g}.log"), "a") as log:
            subprocess.Popen([sys.executable, os.path.abspath(__file__), "_worker", str(g)], cwd=ROOT,
                             env=dict(os.environ, PYTHONIOENCODING="utf-8"), stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True)
        end = time.time() + 10
        while not worker_alive(g) and time.time() < end:
            time.sleep(0.1)
        print(f"卡 {g}：" + ("worker 已启动" if worker_alive(g) else f"启动失败，看 run/pool/gpu{g}.log"))


def cmd_stop(gpus):
    asked = []
    for g in gpus:
        with job_list():
            if has_worker(g):
                open(pool_file(f"gpu{g}.stop"), "w").close()
                asked.append(g)
    for g in gpus:
        end = time.time() + 120
        while g in asked and worker_alive(g) and time.time() < end:
            time.sleep(0.5)
        if g not in asked:
            print(f"卡 {g}：没有 worker 在跑")
        else:
            print(f"卡 {g}：" + ("120 秒内没停下来，看 run/pool/gpu%d.log" % g if worker_alive(g)
                                else "worker 已停，正在跑的任务放回了队列"))
        left = [x.strip() for x in query_gpu(g, "--query-compute-apps=pid") or [] if x.strip()]
        if left:
            print(f"  这张卡上还有不归池子管的进程：PID {', '.join(left)}（池子不会动它们）")


def cmd_add(args):
    usage = "用法：python tools/pool.py add 名字 [--need 文件] -- 训练参数或完整命令"
    if "--" not in args:
        sys.exit(usage)
    head, cmd = args[:args.index("--")], args[args.index("--") + 1:]
    name, opts, need = head[0] if head else "", head[1:], []
    while len(opts) >= 2 and opts[0] == "--need":
        need.append(opts[1])
        opts = opts[2:]
    if not re.fullmatch(r"\w[\w.-]*", name, re.ASCII) or opts or not cmd:
        sys.exit(usage)
    with job_list() as jobs:
        if find(jobs, name):
            sys.exit(f"已经有叫 {name} 的任务，没有重复添加")
    if cmd[0].startswith("-"):
        if out_dir(cmd, ROOT) or any(a.split("=")[0] == "--resume" for a in cmd):
            sys.exit("训练任务不用写 --out 和 --resume：输出目录固定是 run/名字，有 last.pt 会自动接着跑")
        cmd = ["python", "tools/train.py", "--out", f"run/{name}", "--resume", "auto", *cmd]
        # find typos and settings that do not match an existing checkpoint now, not when the job starts
        r = subprocess.run([sys.executable, *cmd[1:], "--dry-run"], cwd=ROOT, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        text = r.stdout.decode(errors="replace").strip().split("\n")
        if r.returncode:
            sys.exit("参数检查没通过，没有添加：\n" + "\n".join(text[-5:]))
        print("\n".join(t for t in text if t.startswith("[dry-run] would")) or "[dry-run] 从头开始")
    with job_list() as jobs:
        if find(jobs, name):
            sys.exit(f"已经有叫 {name} 的任务，没有重复添加")
        jobs.append({"name": name, "cmd": cmd, "need": need, "state": "wait", "gpu": None, "tries": 0, "note": "",
                     "time": now()})
    print(f"已加入队列：{name}")


def cmd_retry(name):
    with job_list() as jobs:
        j = find(jobs, name)
        if j is None or j["state"] != "fail":
            sys.exit(f"{name} 不在失败的任务里")
        j.update(state="wait", tries=0, note="", time=now())
    print(f"重新排队：{name}")


def cmd_remove(name):
    with job_list() as jobs:
        j = find(jobs, name)
        if j is None:
            sys.exit(f"没有叫 {name} 的任务")
        if j["state"] == "run":
            sys.exit(f"{name} 正在跑，先用 stop 停下它所在的卡")
        jobs.remove(j)
    print(f"已从列表里删掉：{name}（输出文件都还在）")


def progress(job):
    """Saved epoch (from last.pt) and latest evaluation of a job with an --out folder."""
    out, parts = out_dir(job["cmd"], ROOT), []
    if out and os.path.exists(os.path.join(out, "last.pt")):
        try:
            import torch
            ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=False)
            parts.append(f"已存第 {ck['epoch']}/{ck['args']['epochs']} 个 epoch")
        except Exception as e:  # status must still work when one checkpoint cannot be read
            parts.append(f"last.pt 读不了：{type(e).__name__}")
    if out and os.path.exists(os.path.join(out, "metrics.jsonl")):
        with open(os.path.join(out, "metrics.jsonl"), encoding="utf-8") as f:
            lines = [x for x in f.read().split("\n") if x.strip()]
        with contextlib.suppress(ValueError, KeyError, IndexError):
            r = json.loads(lines[-1])
            parts.append(f"{r['tag']}：mAP {100 * r['mAP']:.1f} / {100 * r['mAP50']:.1f} / {100 * r['mAP75']:.1f}")
    return "；".join(parts)


def cmd_status():
    with job_list() as jobs:
        jobs = [dict(j) for j in jobs]
        gpus = sorted(int(m.group(1)) for m in (re.fullmatch(r"gpu(\d+)\.lock", f) for f in os.listdir(POOL)) if m)
        alive = {g: has_worker(g) for g in gpus}
    for g in gpus:
        last = ""
        if os.path.exists(pool_file(f"gpu{g}.log")):
            with open(pool_file(f"gpu{g}.log"), encoding="utf-8", errors="replace") as f:
                last = (f.read().strip().split("\n") or [""])[-1]
        print(f"卡 {g}：worker {'在跑' if alive[g] else '没在跑'}，{last}")
    if not gpus:
        print("还没有启动过 worker")
    print(f"任务 {len(jobs)} 个（mAP / mAP50 / mAP75，百分数）：")
    for i, j in enumerate(jobs, 1):
        pids, state, note = pids_of(j), STATES[j["state"]], j["note"]
        if j["state"] == "run":
            state += f"（卡 {j['gpu']}" + ("" if alive.get(j["gpu"]) else "，worker 不在") + "）"
        elif pids:
            state = f"池子外面正在跑（PID {pids[0]}），等它结束"
        elif j["state"] == "wait" and missing(j):
            note = "等 " + "、".join(missing(j))
        print(f"  {i}. {j['name']}：{state}" + (f"，{note}" if note else ""))
        p = progress(j)
        if p:
            print(f"     {p}")


def main():
    os.makedirs(POOL, exist_ok=True)
    os.makedirs(LOG, exist_ok=True)
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd in ("start", "stop", "_worker") and args and all(a.isdigit() for a in args):
        gpus = [int(a) for a in args]
        worker(gpus[0]) if cmd == "_worker" else {"start": cmd_start, "stop": cmd_stop}[cmd](gpus)
    elif cmd == "add":
        cmd_add(args)
    elif cmd in ("retry", "remove") and len(args) == 1:
        {"retry": cmd_retry, "remove": cmd_remove}[cmd](args[0])
    elif cmd == "status" and not args:
        cmd_status()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
