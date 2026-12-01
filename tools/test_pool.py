"""Self-test of tools/pool.py in a temporary folder: fake GPUs, fake training jobs, no real GPU or data is used.
Run it on the server before using the pool for the first time (about 1-2 minutes):

  python tools/test_pool.py          the last line must be: POOL TEST OK
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

POOL_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pool.py")

# stands in for tools/train.py: one "epoch" per second, saved to epoch.txt, continues from there
FAKE_TRAIN = r'''
import os, subprocess, sys, time
a = sys.argv[1:]
out = a[a.index("--out") + 1]
n = int(a[a.index("--epochs") + 1])
if "--typo" in a:
    sys.exit("unrecognized arguments: --typo")
f = os.path.join(out, "epoch.txt")
start = int(open(f).read()) if os.path.exists(f) else 0
if "--dry-run" in a:
    print("[dry-run] OK")
    sys.exit()
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "starts.txt"), "a") as h:
    h.write("%d gpu%s\n" % (start, os.environ.get("CUDA_VISIBLE_DEVICES")))
helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])  # like a data-loader worker
for e in range(start, n):
    time.sleep(1)
    with open(f + ".tmp", "w") as h:
        h.write(str(e + 1))
    os.replace(f + ".tmp", f)
helper.kill()
helper.wait()
open(os.path.join(out, "final.json"), "w").close()
'''

# stands in for nvidia-smi: the used memory of GPU n is read from the file mem<n>
FAKE_SMI = r'''
import os, sys
a = sys.argv[1:]
if "--query-gpu=memory.used" in a:
    v = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mem" + a[a.index("-i") + 1])).read()
    sys.exit(1) if v == "error" else print(v)
'''

# a short job that writes down when and where it ran
LOG_JOB = ("import os,sys,time; t=time.time(); time.sleep(1.5); "
           "open('ran.txt','a').write('%s %s %.2f %.2f\\n' % (sys.argv[1], os.environ['CUDA_VISIBLE_DEVICES'], t, time.time()))")


class Pool:
    def __init__(self):
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="pooltest_"))
        os.makedirs(os.path.join(self.root, "tools"))
        for name, text in (("tools/train.py", FAKE_TRAIN), ("smi.py", FAKE_SMI), ("mem0", "2"), ("mem1", "2")):
            self.write(name, text)
        self.env = dict(os.environ, POOL_ROOT=self.root, POOL_POLL="0.3", PYTHONIOENCODING="utf-8",
                        POOL_SMI=f"{sys.executable} {os.path.join(self.root, 'smi.py')}")

    def path(self, *p):
        return os.path.join(self.root, *p)

    def write(self, name, text):
        with open(self.path(name), "w") as f:
            f.write(text)

    def read(self, name):
        if not os.path.exists(self.path(name)):
            return ""
        with open(self.path(name), encoding="utf-8") as f:
            return f.read()

    def __call__(self, *args, ok=True):
        r = subprocess.run([sys.executable, POOL_PY, *map(str, args)], env=self.env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=200)
        text = r.stdout.decode("utf-8", "replace")
        assert (r.returncode == 0) == ok, f"pool.py {args}: exit code {r.returncode}\n{text}"
        return text

    def job(self, name):
        return next(j for j in json.loads(self.read("run/pool/jobs.json")) if j["name"] == name)

    def wait(self, what, cond, seconds=40):
        end = time.time() + seconds
        while not cond():
            if time.time() > end:
                logs = "".join(f"--- {f}\n{self.read('run/pool/' + f)}" for f in ("gpu0.log", "gpu1.log"))
                raise AssertionError(f"timeout: {what}\n{self('status')}\n{logs}")
            time.sleep(0.1)

    def wait_state(self, name, state, seconds=40):
        self.wait(f"{name} -> {state}", lambda: self.job(name)["state"] == state, seconds)

    def worker_pid(self, gpu):
        line = [x for x in self.read(f"run/pool/gpu{gpu}.log").split("\n") if "的 worker 启动" in x][-1]
        return int(line.split("PID ")[1].split("）")[0])


def processes_of(root):
    """Command lines of live processes that belong to the jobs of this test."""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                if f"POOL_JOB={root}".encode() in f.read():
                    found.append(int(pid))
        except OSError:
            pass
    return found


def test_order_and_one_job_per_gpu(p):
    for i in range(6):
        p("add", f"j{i}", "--", "python", "-c", LOG_JOB, f"j{i}")
    assert "没有重复添加" in p("add", "j0", "--", "python", "-c", "0", ok=False)
    p("start", 0, 1)
    assert p("start", 0, 1).count("没有重复启动") == 2  # commands pasted twice
    for i in range(6):
        p.wait_state(f"j{i}", "done")
    runs = [r.split() for r in p.read("ran.txt").strip().split("\n")]
    assert sorted(r[0] for r in runs) == [f"j{i}" for i in range(6)], runs  # every job exactly once
    assert {r[0] for r in runs[:2]} == {"j0", "j1"} and {r[0] for r in runs[-2:]} == {"j4", "j5"}, runs  # in order
    for gpu in "01":
        mine = sorted((float(r[2]), float(r[3])) for r in runs if r[1] == gpu)
        assert len(mine) >= 2, runs  # both GPUs were used
        assert all(a[1] <= b[0] for a, b in zip(mine, mine[1:])), runs  # never two jobs at once on one GPU


def test_late_job_and_need(p):  # workers are idle now; jobs added later are picked up
    p("add", "late", "--need", "go.txt", "--", "python", "-c", LOG_JOB, "late")
    p("add", "late2", "--", "python", "-c", LOG_JOB, "late2")
    p.wait_state("late2", "done")
    assert p.job("late")["state"] == "wait" and "等 go.txt" in p("status")
    p.write("go.txt", "")
    p.wait_state("late", "done")


def test_busy_and_broken_gpu(p):
    p.write("mem0", "15000")  # somebody else uses GPU 0
    p.write("mem1", "error")  # GPU 1 fell off the bus
    time.sleep(2)
    p("add", "polite", "--", "python", "-c", LOG_JOB, "polite")
    time.sleep(3)
    assert p.job("polite")["state"] == "wait", "started on a GPU that is not free"
    p.write("mem0", "2")
    p.wait_state("polite", "done")
    p.write("mem1", "2")


def test_arguments_are_checked_when_added(p):
    assert "参数检查没通过" in p("add", "bad", "--", "--epochs", 3, "--typo", ok=False)
    assert "不用写 --out" in p("add", "bad", "--", "--epochs", 3, "--out", "run/x", ok=False)
    p("add", "bad name", "--", "--epochs", 3, ok=False)
    p("add", "noargs", ok=False)
    assert '"bad"' not in p.read("run/pool/jobs.json")


def test_stop_and_resume(p):
    p("add", "long", "--", "--epochs", 14)
    p.wait("long saved 3 epochs", lambda: p.read("run/long/epoch.txt") >= "3")
    gpu = p.job("long")["gpu"]
    assert len(processes_of(p.root)) == 2  # the job and its helper process
    p("stop", 1 - gpu)  # otherwise the other GPU would take the job over at once
    p("stop", gpu)
    assert p.job("long")["state"] == "wait" and not processes_of(p.root), processes_of(p.root)
    assert "没有 worker 在跑" in p("stop", gpu)
    saved = int(p.read("run/long/epoch.txt"))
    time.sleep(2)
    assert int(p.read("run/long/epoch.txt")) == saved, "still running after stop"
    p("start", 0, 1)
    p.wait_state("long", "done")
    starts = [int(x.split()[0]) for x in p.read("run/long/starts.txt").strip().split("\n")]
    assert starts == [0, saved], starts  # continued where it was stopped
    assert p.job("long")["tries"] == 1  # a stop does not count as a failed start


def test_stop_ends_a_paused_job(p):  # kill -STOP, as used on 11-27
    p("add", "paused", "--", "--epochs", 60)
    p.wait("paused runs", lambda: p.read("run/paused/epoch.txt") >= "1")
    for pid in processes_of(p.root):
        os.kill(pid, signal.SIGSTOP)
    p("stop", 0, 1)
    assert not processes_of(p.root) and p.job("paused")["state"] == "wait"
    p("remove", "paused")
    p("start", 0, 1)


def test_job_started_by_hand_is_not_started_twice(p):
    hand = subprocess.Popen([sys.executable, "tools/train.py", "--out", "run/hand", "--epochs", "6"], cwd=p.root)
    p.wait("hand runs", lambda: os.path.exists(p.path("run/hand/starts.txt")))
    p("add", "hand", "--", "--epochs", 6)
    p("add", "after_hand", "--need", "run/hand/final.json", "--", "python", "-c", LOG_JOB, "after_hand")
    time.sleep(2)
    assert p.job("hand")["state"] == "wait" and "池子外面正在跑" in p("status")
    assert len(p.read("run/hand/starts.txt").strip().split("\n")) == 1, "a second copy was started"
    hand.wait()
    p.wait_state("hand", "done")  # started once more, finds nothing left to do
    p.wait_state("after_hand", "done")


def test_killed_worker(p):  # the worker is gone but its job still runs: no second copy, and it is finished later
    p("add", "orphan", "--", "--epochs", 8)
    p.wait("orphan runs", lambda: p.read("run/orphan/epoch.txt") >= "1")
    gpu = p.job("orphan")["gpu"]
    os.kill(p.worker_pid(gpu), signal.SIGKILL)
    p.wait("worker is gone", lambda: f"卡 {gpu}：worker 没在跑" in p("status"))
    p("start", gpu)
    time.sleep(2)
    assert len(p.read("run/orphan/starts.txt").strip().split("\n")) == 1, "a second copy was started"
    p.wait_state("orphan", "done")
    starts = [x.split()[0] for x in p.read("run/orphan/starts.txt").strip().split("\n")]
    assert starts == ["0", "8"], starts


def test_reboot(p):  # worker and job die together: the job continues from its last saved epoch
    p("stop", 0, 1)
    p("start", 0)
    p("add", "reboot", "--", "--epochs", 8)
    p.wait("reboot saved 2 epochs", lambda: p.read("run/reboot/epoch.txt") >= "2")
    os.kill(p.worker_pid(0), signal.SIGKILL)
    for pid in processes_of(p.root):
        os.kill(pid, signal.SIGKILL)
    saved = p.read("run/reboot/epoch.txt")
    p.wait("everything is gone", lambda: not processes_of(p.root) and "卡 0：worker 没在跑" in p("status"))
    p("start", 1)  # the other GPU may take the job over
    p.wait_state("reboot", "done")
    starts = p.read("run/reboot/starts.txt").strip().split("\n")
    assert starts == ["0 gpu0", f"{saved} gpu1"], starts


def test_failures(p):
    for name in ("f1", "f2", "f3"):
        p("add", name, "--", "python", "-c", "import sys; print('some error'); sys.exit(3)")
    p.wait("the worker stops after two failures", lambda: "卡 1：worker 没在跑" in p("status"))
    assert [p.job(n)["state"] for n in ("f1", "f2", "f3")] == ["fail", "fail", "wait"]
    assert "some error" in p.read("log/f1.log") and "退出码 3" in p("status")
    p("retry", "f1")
    assert p.job("f1")["state"] == "wait"
    p("retry", "f3", ok=False)
    for name in ("f1", "f2", "f3"):
        p("remove", name)


def main():
    p = Pool()
    t = time.time()
    try:
        for test in (test_order_and_one_job_per_gpu, test_late_job_and_need, test_busy_and_broken_gpu,
                     test_arguments_are_checked_when_added, test_stop_and_resume, test_stop_ends_a_paused_job,
                     test_job_started_by_hand_is_not_started_twice, test_killed_worker, test_reboot, test_failures):
            test(p)
            print(f"ok  {test.__name__}", flush=True)
    finally:
        p("stop", 0, 1)
        for pid in processes_of(p.root):
            os.kill(pid, signal.SIGKILL)
    shutil.rmtree(p.root, ignore_errors=True)
    print(f"POOL TEST OK ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
