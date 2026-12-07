"""GPU (nvidia-smi dmon) and CPU (sampler.py) utilisation per phase.  usage: util.py <run_dir>"""
import datetime as dt
import json
import sys

r = sys.argv[1]
d = json.load(open(f"{r}/timers.json"))
w0 = d["wall0"]
names = ("train", "validate[val]", "test_model[per_epoch]", "test_model[final]", "create_zeroshot_dataloader")
ev = [(e["name"], e["ctx"], w0 + e["t"], e["dur"]) for e in d["events"] if e["name"] in names]
g = []
for line in open(f"{r}/dmon.txt"):
    p = line.split()
    if line.startswith("#") or len(p) < 9:
        continue
    try:
        g.append((p[0], int(p[2]), int(p[8])))
    except ValueError:
        pass
cpu = [tuple(float(x) for x in l.strip().split(",")) for l in open(f"{r}/cpu.csv").readlines()[1:]]
tod = lambda ts: dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%H:%M:%S")
print(f"| phase | wall s | GPU SM % (mean) | GPU mem max MiB | main-process cores | process-tree cores |\n|---|---|---|---|---|---|")
for name, ctx, t0, du in ev:
    a, b = tod(t0), tod(t0 + du)
    gg = [x for x in g if a <= x[0] <= b]
    cc = [x for x in cpu if t0 <= x[0] <= t0 + du]
    sm = sum(x[1] for x in gg) / max(1, len(gg))
    mem = max((x[2] for x in gg), default=0)
    mc = sum(x[3] for x in cc) / max(1, len(cc))
    tc = sum(x[2] for x in cc) / max(1, len(cc))
    print(f"| {ctx}/{name} | {du:.0f} | {sm:.1f} | {mem} | {mc:.2f} | {tc:.1f} |")
