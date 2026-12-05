"""Phase tables from a prof_wrap timers.json.  usage: analyse.py <run_dir> [...]"""
import collections
import json
import re
import sys


def load(run):
    d = json.load(open(f"{run}/timers.json"))
    agg = collections.defaultdict(float)
    cnt = collections.defaultdict(int)
    for r in d["agg"]:
        agg[(r["ctx"], r["name"])] += r["sec"]
        cnt[(r["ctx"], r["name"])] += r["n"]
    return d, agg, cnt


def sub(agg, ctx, names):
    return sum(agg.get((ctx, n), 0.0) for n in names)


LOOP = ["data_wait", "data_wait.first_batch", "dataloader_iter_create(workers spawn)", "forward",
        "compute_loss", "backward", "clip_grad_norm", "optimizer.step", "print_debug_table"]


def validate_breakdown(agg, ctx):
    total = agg.get(tuple(ctx.rsplit("/", 1)), 0.0)
    parts = collections.OrderedDict()
    parts["worker spawn"] = agg.get((ctx, "dataloader_iter_create(workers spawn)"), 0)
    parts["data wait (first batch)"] = agg.get((ctx, "data_wait.first_batch"), 0)
    parts["data wait (rest)"] = agg.get((ctx, "data_wait"), 0)
    parts["forward"] = agg.get((ctx, "forward"), 0)
    parts["compute_loss"] = agg.get((ctx, "compute_loss"), 0)
    parts["to_rows"] = agg.get((ctx, "to_rows"), 0)
    parts["save_csv (pred csv)"] = sum(v for (c, n), v in agg.items() if c == ctx and n.startswith("save_csv"))
    parts["wandb.plot.bar"] = agg.get((ctx, "wandb.plot.bar"), 0)
    parts["other (metrics, DataFrame, groupby, prints)"] = total - sum(parts.values())
    return total, parts


def report(run):
    d, agg, cnt = load(run)
    out = []
    p = out.append
    p(f"## {run.rstrip('/').split('/')[-1]}  (total wall {d['total']:.0f} s)\n")
    epochs = sorted({int(m.group(1)) for (c, n) in agg for m in [re.match(r"epoch(\d+)$", c)] if m})
    # startup
    st = {n: v for (c, n), v in agg.items() if c == "startup"}
    stc = {n: v for (c, n), v in agg.items() if c == "startup/create_zeroshot_dataloader"}
    p("### start-up")
    for n, v in sorted(st.items(), key=lambda x: -x[1]):
        p(f"- {n}: {v:.1f} s")
    for n, v in sorted(stc.items(), key=lambda x: -x[1]):
        p(f"  - create_zeroshot_dataloader/{n}: {v:.1f} s ({cnt[('startup/create_zeroshot_dataloader', n)]} calls)")
    first_epoch_start = min(e["t"] for e in d["events"] if e["name"] == "train")
    p(f"- time until first train step (wall): {first_epoch_start:.1f} s")
    for e in d["events"]:
        if e["name"] == "collate_bench":
            pb = e["per_batch"]
            p(f"- collate bench: {len(pb)} train batches of {e['batch_size']}, mean {sum(pb)/len(pb):.3f} s/batch single-process")
    p("")
    for ep in epochs:
        c = f"epoch{ep}"
        p(f"### epoch {ep}")
        ev = [e for e in d["events"] if e["ctx"] == c]
        tot_epoch = 0
        rows = []
        for e in ev:
            rows.append((e["name"], e["dur"]))
        top = collections.OrderedDict()
        for n, v in rows:
            top[n] = top.get(n, 0) + v
        # wandb.log and the rest are aggregated (no event)
        top["wandb.log (epoch ctx)"] = agg.get((c, "wandb.log"), 0)
        for n, v in top.items():
            tot_epoch += v
        p(f"total accounted: {tot_epoch:.1f} s")
        for n, v in top.items():
            p(f"- {n}: {v:.1f} s ({100*v/tot_epoch:.1f} %)")
        tc = f"{c}/train"
        p("  - train breakdown:")
        tr_total = top.get("train", 0)
        acc = 0
        for n in LOOP:
            v = agg.get((tc, n), 0)
            acc += v
            p(f"    - {n}: {v:.1f} s  (n={cnt.get((tc, n), 0)})")
        p(f"    - rest of loop (.item(), metrics, tqdm, batch_to): {tr_total - acc:.1f} s")
        vctx = f"{c}/validate[val]"
        tot, parts = validate_breakdown(agg, vctx)
        p(f"  - validate[val] {tot:.1f} s: " + ", ".join(f"{k} {v:.1f}" for k, v in parts.items()))
        tm = f"{c}/test_model[per_epoch]"
        tmt = agg.get((c, "test_model[per_epoch]"), 0)
        p(f"  - test_model[per_epoch] {tmt:.1f} s:")
        for (cc, n), v in sorted(agg.items()):
            if cc == tm:
                p(f"    - {n}: {v:.1f} s")
                if n.startswith("validate["):
                    tot, parts = validate_breakdown(agg, f"{tm}/{n}")
                    p("      - " + ", ".join(f"{k} {vv:.1f}" for k, vv in parts.items()))
        p("")
    # final test
    for (c, n), v in agg.items():
        if n == "test_model[final]":
            p(f"### final test (best checkpoint): {v:.1f} s")
            fc = f"{c}/test_model[final]"
            for (cc, nn), vv in sorted(agg.items()):
                if cc == fc:
                    p(f"- {nn}: {vv:.1f} s")
    return "\n".join(out)


if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(report(r))
