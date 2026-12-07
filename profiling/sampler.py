"""Sample node CPU utilisation (from /proc/stat) and the CPU use of one process tree every INTERVAL s.
usage: sampler.py <root_pid> <out.csv> [interval]"""
import os
import sys
import time

root, out = int(sys.argv[1]), sys.argv[2]
iv = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
HZ = os.sysconf("SC_CLK_TCK")


def cpu():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    idle = v[3] + v[4]
    return sum(v), idle


def mem_avail():
    return next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 2**20


def tree_ticks():
    kids = {}
    stats = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            s = open(f"/proc/{p}/stat").read()
        except OSError:
            continue
        r = s[s.rindex(")") + 2:].split()
        ppid = int(r[1])
        kids.setdefault(ppid, []).append(int(p))
        stats[int(p)] = int(r[11]) + int(r[12])  # utime + stime
    tot, n, todo = 0, 0, [root]
    main = stats.get(root, 0)
    while todo:
        p = todo.pop()
        if p in stats:
            tot += stats[p]
            n += 1
        todo.extend(kids.get(p, []))
    return tot, main, n


with open(out, "w") as f:
    f.write("t,node_busy_pct,tree_cores,main_cores,n_procs,mem_avail_gb\n")
    a0, i0 = cpu()
    t0, m0, _ = tree_ticks()
    tw = time.time()
    while os.path.exists(f"/proc/{root}"):
        time.sleep(iv)
        a1, i1 = cpu()
        t1, m1, n = tree_ticks()
        now = time.time()
        dt = now - tw
        busy = 100.0 * (1 - (i1 - i0) / max(1, a1 - a0))
        # tree ticks can go down when worker processes exit; clamp
        f.write(f"{now:.1f},{busy:.1f},{max(0, t1 - t0) / HZ / dt:.2f},{max(0, m1 - m0) / HZ / dt:.2f},{n},{mem_avail():.1f}\n")
        f.flush()
        a0, i0, t0, m0, tw = a1, i1, t1, m1, now
