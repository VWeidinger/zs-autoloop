"""
Profiling wrapper for ldb_models main.py (profile/2026-12-04). Changes no training logic:
it wraps existing functions with wall-clock timers and then runs main.py as __main__.

Env:
  PROF_OUT          directory for timing output (required)
  PROF_SYNC=1       torch.cuda.synchronize() at the end of forward/backward/opt step
                    (the loop already syncs every step via loss.item(); this only moves
                    GPU time into the right bucket)
  PROF_TORCH=a:b    run torch.profiler over global train steps [a, b)
  PROF_COLLATE_BENCH=N  collate N train batches in-process before training (single core cost)
  PROF_PERSISTENT=1 variant: DataLoader(persistent_workers=True) (measures the speed-up only)
"""
import atexit
import collections
import contextlib
import functools
import json
import os
import runpy
import sys
import threading
import time

OUT = os.environ["PROF_OUT"]
os.makedirs(OUT, exist_ok=True)
SYNC = os.environ.get("PROF_SYNC", "0") == "1"
T0 = time.perf_counter()
WALL0 = time.time()

_ctx = ["startup"]  # context stack, e.g. ["epoch0", "train"]
_agg = collections.defaultdict(lambda: [0.0, 0])  # (ctx, name) -> [seconds, count]
_events = []  # coarse events (one per call of a top-level phase)
_lock = threading.RLock()
_gc_log = []  # (ctx, generation, seconds); appended lock-free from the gc callback


def ctx():
    return "/".join(_ctx)


def add(name, dt, c=None):
    with _lock:
        a = _agg[(c or ctx(), name)]
        a[0] += dt
        a[1] += 1


def event(name, t_start, dt, **extra):
    _events.append(dict(name=name, ctx=ctx(), t=t_start - T0, dur=dt, **extra))


def dump():
    with _lock:
        rows = [dict(ctx=k[0], name=k[1], sec=v[0], n=v[1]) for k, v in list(_agg.items())]
    evs = list(_events)
    gca = collections.defaultdict(lambda: [0.0, 0])
    for c, g, dt in list(_gc_log):
        gca[(c, f"gc.gen{g}")][0] += dt
        gca[(c, f"gc.gen{g}")][1] += 1
    rows += [dict(ctx=k[0], name=k[1], sec=v[0], n=v[1]) for k, v in gca.items()]
    tmp = os.path.join(OUT, "timers.json.tmp")
    with open(tmp, "w") as f:
        json.dump(dict(wall0=WALL0, total=time.perf_counter() - T0, agg=rows, events=evs), f, indent=1)
    os.replace(tmp, os.path.join(OUT, "timers.json"))


atexit.register(dump)


def _periodic_dump():
    while True:
        time.sleep(30)
        try:
            dump()
        except Exception as e:  # never break the run because of the profiler
            print(f"[PROF] dump failed: {e}", flush=True)


threading.Thread(target=_periodic_dump, daemon=True).start()
_t_import = time.perf_counter()


@contextlib.contextmanager
def phase(name, push=True, **extra):
    t = time.perf_counter()
    if push:
        _ctx.append(name)
    try:
        yield
    finally:
        dt = time.perf_counter() - t
        if push:
            _ctx.pop()
        event(name, t, dt, **extra)
        add(name, dt)
        print(f"[PROF] {ctx()}/{name}: {dt:.2f}s", flush=True)


def timed(name, push=False, sync=False, label=None):
    def deco(fn):
        @functools.wraps(fn)
        def w(*a, **k):
            lab = label(a, k) if label else name
            if push:
                with phase(lab):
                    return fn(*a, **k)
            t = time.perf_counter()
            r = fn(*a, **k)
            if sync and SYNC:
                import torch
                torch.cuda.synchronize()
            add(lab, time.perf_counter() - t)
            return r
        w.__prof_orig__ = fn
        return w
    return deco


def patch(mod, attr, wrapper):
    """Replace mod.attr and every other module-level reference to the same object."""
    orig = getattr(mod, attr)
    new = wrapper(orig)
    for m in list(sys.modules.values()):
        d = getattr(m, "__dict__", None)
        if not d:
            continue
        for k, v in list(d.items()):
            if v is orig:
                try:
                    setattr(m, k, new)
                except Exception:
                    pass
    setattr(mod, attr, new)
    return new


# ---------------------------------------------------------------- imports
src = os.environ.get("PROF_SRC")  # <clone>/src/ldb_models
sys.path.insert(0, src)
t = time.perf_counter()
import torch  # noqa: E402
import dgl  # noqa: E402,F401
import wandb  # noqa: E402
add("import.torch_dgl_wandb", time.perf_counter() - t)
t = time.perf_counter()
import ldb_models.training.dataset.dataset_creation as dc  # noqa: E402
import ldb_models.training.training.validate as val  # noqa: E402
import ldb_models.training.training.test as tst  # noqa: E402
import ldb_models.training.training.train_epoch as te  # noqa: E402
import ldb_models.training.training.checkpoint as ck  # noqa: E402
import ldb_models.training.training.provenance as prov  # noqa: E402
import ldb_models.training.evaluate_query_optimization as qo  # noqa: E402
import ldb_models.train as tr  # noqa: E402
import ldb_models.classes as classes_mod  # noqa: E402
from ldb_models.models.zeroshot.specific_models.postgres_zero_shot import PostgresZeroShotModel  # noqa: E402
add("import.ldb_models", time.perf_counter() - t)

# --------------------------------------------------------------- startup phases
patch(dc, "read_workload_runs",
      timed("read_workload_runs", label=lambda a, k: f"read_workload_runs[{len(k.get('workload_run_paths', a[0] if a else []))} files]"))
patch(dc, "create_datasets", timed("create_datasets"))
patch(dc, "derive_label_normalizer", timed("derive_label_normalizer"))
patch(dc, "split_plans_in_train_val", timed("split_plans_in_train_val"))
patch(dc, "get_json_schema", timed("get_json_schema"))
patch(dc, "load_json", timed("load_json"))
patch(prov, "collect_training_info", timed("collect_training_info"))
patch(prov, "write_training_info", timed("write_training_info"))
patch(prov, "write_training_split", timed("write_training_split"))
patch(prov, "record_split", timed("record_split"))

_loaders = {}


def _wrap_cz(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        with phase("create_zeroshot_dataloader"):
            r = fn(*a, **k)
        _, _, train_loader, val_loader, test_loaders, _ = r
        _loaders["train"] = train_loader
        n = int(os.environ.get("PROF_COLLATE_BENCH", "0"))
        if n and train_loader is not None:
            ds = train_loader.dataset
            bs = train_loader.batch_size
            cf = train_loader.collate_fn
            ts = []
            for b in range(n):
                items = [ds[i] for i in range(b * bs, (b + 1) * bs)]
                t = time.perf_counter()
                cf(items)
                ts.append(time.perf_counter() - t)
            event("collate_bench", time.perf_counter(), sum(ts), per_batch=ts, batch_size=bs)
            print(f"[PROF] collate bench: {n} batches, mean {sum(ts)/n:.3f}s/batch (single process)", flush=True)
        return r
    return w


patch(dc, "create_zeroshot_dataloader", _wrap_cz)

# model construction
_orig_init = PostgresZeroShotModel.__init__


def _init(self, *a, **k):
    t = time.perf_counter()
    _orig_init(self, *a, **k)
    add("model_construct", time.perf_counter() - t)


PostgresZeroShotModel.__init__ = _init

# --------------------------------------------------------------- per-epoch phases
_epoch = [0]


def _wrap_train_epoch(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        ep = _epoch[0]
        _ctx[:] = [f"epoch{ep}"]
        with phase("train"):
            return fn(*a, **k)
    return w


patch(te, "train_epoch", _wrap_train_epoch)


def _val_label(a, k):
    tp = k.get("target_path")
    if tp is None:
        return "validate[val]"
    return f"validate[{os.path.basename(str(tp))}]"


patch(val, "validate_model", timed("validate", push=True, label=_val_label))
patch(val, "to_rows", timed("to_rows"))
patch(ck, "save_csv", timed("save_csv", label=lambda a, k: "save_csv[" + os.path.basename(str(k.get('target_csv_path', a[1] if len(a) > 1 else '')))[-40:] + "]"))
patch(ck, "torch_save", timed("torch_save(checkpoint)"))
patch(tst, "test_model", timed("test_model", push=True,
                               label=lambda a, k: "test_model[per_epoch]" if k.get("is_per_epoch") else "test_model[final]"))
patch(qo, "evaluate_join_order", timed("qo.evaluate_join_order"))
patch(qo, "evaluate_physical_plan_selection", timed("qo.evaluate_physical_plan_selection"))
patch(qo, "evaluate_access_path_selection", timed("qo.evaluate_access_path_selection"))
patch(wandb.plot, "bar", timed("wandb.plot.bar"))


def _wrap_save_ckpt(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        with phase("save_checkpoint"):
            r = fn(*a, **k)
        # save_checkpoint is the last per-epoch step before wandb.log / epoch++
        dump()
        return r
    return w


patch(ck, "save_checkpoint", _wrap_save_ckpt)


def _wrap_step_sched(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        _epoch[0] += 1
        _ctx[:] = [f"epoch{_epoch[0]}"]
        return fn(*a, **k)
    return w


import ldb_models.training.scheduler as sch  # noqa: E402
patch(sch, "step_scheduler", _wrap_step_sched)

# wandb
from wandb.sdk import wandb_run as _wr  # noqa: E402
_wr.Run.log = timed("wandb.log")(_wr.Run.log)
_wr.Run.watch = timed("wandb.watch")(_wr.Run.watch)
_wr.Run.finish = timed("wandb.finish", push=False)(_wr.Run.finish)
patch(wandb, "init", timed("wandb.init"))

# DataLoader: time spent waiting for the next batch (includes worker start-up on first batch)
from torch.utils.data import dataloader as _dl  # noqa: E402

_orig_next = _dl._BaseDataLoaderIter.__next__
_orig_iter = _dl.DataLoader.__iter__


def _next(self):
    t = time.perf_counter()
    first = getattr(self, "_prof_first", True)
    r = _orig_next(self)
    dt = time.perf_counter() - t
    add("data_wait.first_batch" if first else "data_wait", dt)
    self._prof_first = False
    return r


def _iter(self):
    t = time.perf_counter()
    r = _orig_iter(self)
    add("dataloader_iter_create(workers spawn)", time.perf_counter() - t)
    return r


_dl._BaseDataLoaderIter.__next__ = _next
_dl.DataLoader.__iter__ = _iter

if os.environ.get("PROF_PERSISTENT") == "1":
    _orig_dl_init = _dl.DataLoader.__init__

    def _dl_init(self, *a, **k):
        if k.get("num_workers", 0) > 0:
            k["persistent_workers"] = True
        _orig_dl_init(self, *a, **k)

    _dl.DataLoader.__init__ = _dl_init

# model forward / loss / backward / opt step
PostgresZeroShotModel.forward = timed("forward", sync=True)(PostgresZeroShotModel.forward)
PostgresZeroShotModel.compute_loss = timed("compute_loss", sync=True)(PostgresZeroShotModel.compute_loss)
torch.Tensor.backward = timed("backward", sync=True)(torch.Tensor.backward)
patch(torch.nn.utils, "clip_grad_norm_", timed("clip_grad_norm", sync=True))

import ldb_models.training.training.utils as tu  # noqa: E402
patch(tu, "print_debug_table", timed("print_debug_table"))

# optimizer step + torch profiler window
_step = [0]
_prof = [None]
_pt = os.environ.get("PROF_TORCH")
_pt_a, _pt_b = (int(x) for x in _pt.split(":")) if _pt else (-1, -1)
_orig_adamw_step = torch.optim.AdamW.step


def _opt_step(self, *a, **k):
    t = time.perf_counter()
    r = _orig_adamw_step(self, *a, **k)
    if SYNC:
        torch.cuda.synchronize()
    add("optimizer.step", time.perf_counter() - t)
    _step[0] += 1
    if _step[0] == _pt_a:
        _prof[0] = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, with_stack=False)
        _prof[0].__enter__()
        print(f"[PROF] torch.profiler start at step {_step[0]}", flush=True)
    elif _step[0] == _pt_b and _prof[0] is not None:
        torch.cuda.synchronize()
        _prof[0].__exit__(None, None, None)
        p = _prof[0]
        _prof[0] = None
        ka = p.key_averages()
        with open(os.path.join(OUT, "torch_profiler.txt"), "w") as f:
            f.write(f"steps {_pt_a}..{_pt_b} ({_pt_b - _pt_a} optimizer steps)\n\n== by self CUDA time ==\n")
            f.write(ka.table(sort_by="self_cuda_time_total", row_limit=40))
            f.write("\n\n== by self CPU time ==\n")
            f.write(ka.table(sort_by="self_cpu_time_total", row_limit=40))
            f.write("\n\n== by total CPU time ==\n")
            f.write(ka.table(sort_by="cpu_time_total", row_limit=40))
        p.export_chrome_trace(os.path.join(OUT, "torch_trace.json"))
        print(f"[PROF] torch.profiler stop at step {_step[0]}", flush=True)
    return r


_wrap_opt = functools.wraps(_orig_adamw_step)(_opt_step)
torch.optim.AdamW.step = _wrap_opt
# torch wraps step via a hook at instantiation (profile_hook_step); patching the class attr is enough
# as long as it happens before the optimizer is constructed.

# cyclic GC pauses in the main process, per generation (attributed to the current context)
import gc  # noqa: E402
_gc_t = [0.0]


def _gc_cb(phase_, info):
    if phase_ == "start":
        _gc_t[0] = time.perf_counter()
    else:
        # never take a lock here: gc can run inside add() while _lock is held (run C deadlocked on this)
        _gc_log.append((ctx(), info["generation"], time.perf_counter() - _gc_t[0]))


gc.callbacks.append(_gc_cb)
if os.environ.get("PROF_GC_FREEZE") == "1":
    # variant: freeze all objects alive after data loading, so full collections do not traverse them
    def _wrap_freeze(fn):
        @functools.wraps(fn)
        def w(*a, **k):
            gc.disable()  # no cyclic GC while millions of plan dicts are created
            try:
                r = fn(*a, **k)
            finally:
                gc.enable()
            t = time.perf_counter()
            gc.collect()
            gc.freeze()
            add("gc.collect+freeze (variant)", time.perf_counter() - t)
            print(f"[PROF] gc.freeze(): {gc.get_freeze_count()} objects frozen", flush=True)
            return r
        return w
    patch(dc, "create_zeroshot_dataloader", _wrap_freeze)

if os.environ.get("PROF_NOFILL") == "1":
    torch.utils.deterministic.fill_uninitialized_memory = False
if os.environ.get("PROF_NOASSERT") == "1":
    from ldb_models.models.zeroshot.zero_shot_model import ZeroShotModelEncoder
    _enc_fwd = ZeroShotModelEncoder.forward

    def _enc_forward(self, *a, **k):
        self.run_with_assertions = False
        return _enc_fwd(self, *a, **k)

    ZeroShotModelEncoder.forward = _enc_forward
if os.environ.get("PROF_SHARING"):
    import torch.multiprocessing as _tmp  # noqa: E402
    _tmp.set_sharing_strategy(os.environ["PROF_SHARING"])
    print(f"[PROF] sharing strategy: {_tmp.get_sharing_strategy()}", flush=True)

add("prof_wrap_setup", time.perf_counter() - _t_import)

# --------------------------------------------------------------- run main.py
_ctx[:] = ["startup"]
main_path = os.path.join(src, "main.py")
sys.argv = [main_path] + sys.argv[1:]
os.chdir(src)
try:
    with phase("main", push=False):
        runpy.run_path(main_path, run_name="__main__")
finally:
    _ctx[:] = ["end"]
    dump()
