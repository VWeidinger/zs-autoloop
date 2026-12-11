"""The loop. Plain Python: it waits for free (no tokens) and calls the agent only to PLAN and ANALYSE.

    round r:  PLAN (agent writes <= N specs)  ->  submit to free GPUs  ->  watch (gates, no LLM)
              -> every finished/killed experiment: evaluate (harness) + ANALYSE (agent)
              -> when all experiments of the round are analysed: next round. A full run or a proxy projected
                 to need > carry_over.projected_hours does not hold the round: it is carried over, keeps its
                 GPU, and is analysed when it ends (in whatever round that is)
    after `rounds_before_review` rounds: AWAITING_REVIEW, notify, exit. You review, edit
    autoloop/REVIEW.md, then `python -m autoloop.harness resume` and start the driver again.
    `touch <agent_root>/state/STOP` (or `python -m autoloop.harness pause`) stops the driver at
    the next tick; trainings keep running and are picked up when the driver starts again.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import agent, evaluate, launcher, ledger, notify, subplex_analysis, watcher
from .remote import probe_host
from .config import Config
from .remote import Runner
from .spec import Spec, load_spec, validate_spec



def log(cfg: Config, msg: str) -> None:
    """Timestamped driver event, to stderr and to <agent_root>/state/driver.log (survives without tee)."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, file=sys.stderr, flush=True)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.state_dir / "driver.log", "a") as f:
        f.write(line + "\n")


def _state_path(cfg: Config) -> Path:
    return cfg.state_dir / "driver.json"


def load_state(cfg: Config) -> Dict:
    p = _state_path(cfg)
    if p.exists():
        return json.loads(p.read_text())
    return {"phase": "RUNNING", "round": 1, "rounds_since_review": 0, "rounds": {}, "review_started": None}


def save_state(cfg: Config, st: Dict) -> None:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    _state_path(cfg).write_text(json.dumps(st, indent=1))


def _round(st: Dict) -> Dict:
    return st["rounds"].setdefault(str(st["round"]), {"planned": False, "experiments": [], "analysed": []})


def ready_specs(cfg: Config, exclude: List[str]) -> List[Spec]:
    out = []
    for p in sorted(cfg.experiments_dir.glob("e*/spec.yaml")):
        s = load_spec(p)
        if s.status == "ready" and s.id not in exclude:
            out.append(s)
    return out


def next_experiment_number(cfg: Config) -> int:
    nums = [int(m.group(1)) for p in cfg.experiments_dir.glob("e*")
            if (m := re.match(r"e(\d{3})-", p.name))]
    return max(nums, default=0) + 1


def _status_text(cfg: Config) -> str:
    lines = []
    for rid, s in launcher.all_states(cfg).items():
        lines.append(f"- {rid}: {s.get('status')} host={s.get('host')} gpu={s.get('gpu')} "
                     f"epoch={s.get('last_epoch')} {s.get('kill_reason', '')}")
    return "\n".join(lines) or "(no runs yet)"


def _experiment_runs_ended(cfg: Config, exp: str) -> bool:
    spec = load_spec(cfg.experiments_dir / exp / "spec.yaml")
    sts = [launcher.read_state(cfg, rid).get("status") for rid in spec.run_ids()]
    return all(s in ("finished", "failed", "killed", "launch_failed") for s in sts)


ENDED = ("finished", "failed", "killed", "launch_failed")


def _projected_hours(s: Dict, epochs: Optional[int]) -> Optional[float]:
    """Wall time a running run will need in total, from its speed so far (None before epoch 3)."""
    started, epoch = s.get("submitted_at"), s.get("last_epoch")
    if not started or not epoch or epoch < 3 or not epochs:
        return None
    return (time.time() - started) / 3600 / epoch * epochs


def carry_over_reason(cfg: Config, spec: Spec) -> Optional[str]:
    """Why an unfinished experiment may stay running while the loop moves on to the next round, or None.

    A round would otherwise wait for its slowest run (a full run, or a structural proxy that is several
    times slower than the others) while the other GPUs idle. Carried experiments keep running, are
    analysed as soon as their runs end (in whatever round that is), and keep their GPU slots."""
    co = cfg["loop"].get("carry_over") or {}
    if not co.get("enabled"):
        return None
    states = [launcher.read_state(cfg, rid) for rid in spec.run_ids()]
    open_runs = [s for s in states if s.get("status") not in ENDED]
    if not open_runs:
        return None                       # all ended: analyse it now, do not carry
    if spec.tier in co.get("tiers", []):
        return f"tier {spec.tier}"
    if any(s.get("status") is None for s in open_runs):
        return None                       # not even submitted yet: the round waits for a slot
    hours = [_projected_hours(s, spec.epochs) for s in open_runs]
    limit = co.get("projected_hours", 8)
    if all(h is not None and h > limit for h in hours):
        return f"projected {max(hours):.1f} h > {limit} h"
    return None


def _carried_text(cfg: Config, st: Dict) -> str:
    rows = []
    for c in st.get("carried", []):
        try:
            spec = load_spec(cfg.experiments_dir / c["exp"] / "spec.yaml")
        except Exception:
            continue
        runs = ", ".join(f"{rid} {launcher.read_state(cfg, rid).get('status')} "
                         f"epoch {launcher.read_state(cfg, rid).get('last_epoch')}" for rid in spec.run_ids())
        rows.append(f"- {c['exp']} (round {c['round']}, {c['reason']}): {runs}")
    return "\n".join(rows) or "(none)"


def _commit_generated(cfg: Config, dry_run: bool = False) -> None:
    """Regenerate LEADERBOARD.md / FRAMEWORK_REPORT.md and commit them with the framework usage log."""
    from . import framework_trace
    if dry_run:
        return
    (cfg.autoloop_dir / "LEADERBOARD.md").write_text(evaluate.leaderboard(cfg))
    (cfg.autoloop_dir / "FRAMEWORK_REPORT.md").write_text(framework_trace.report(cfg))
    paths = ["autoloop/LEADERBOARD.md", "autoloop/FRAMEWORK_REPORT.md", "autoloop/framework_usage"]
    git = ["git", "-C", str(cfg.repo)]
    subprocess.run(git + ["add", "--", *paths], capture_output=True)
    if subprocess.run(git + ["diff", "--cached", "--quiet"]).returncode != 0:
        subprocess.run(git + ["commit", "-q", "-m", "autoloop: leaderboard, framework report, framework usage log"],
                       capture_output=True)


def push_progress(cfg: Config, dry_run: bool = False) -> Optional[str]:
    """Push the agent's local commits (main + agent/* branches) to origin after every phase.

    Runs here, outside the sandbox, with your git credentials; the agent itself cannot push.
    Never forced: if origin diverged (someone pushed), the push fails and is only logged."""
    if dry_run or not cfg.get("git", {}).get("auto_push", False):
        return None
    cmd = ["git", "-C", str(cfg.repo), "push", "--porcelain", "origin", "main",
           "refs/heads/agent/*:refs/heads/agent/*"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    msg = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
    log(cfg, f"push: rc={p.returncode} {msg[0]}")
    return None if p.returncode == 0 else msg[0]


def _local_gpu(cfg: Config, run: Runner) -> str:
    """A free GPU on the driver's host for the subplex annotation, '' (= CPU) if none is idle."""
    host = cfg["subplex"]["local_host"]
    busy = {s.get("gpu") for s in launcher.active_runs(cfg).values() if s.get("host") == host}
    for g in probe_host(run, host):
        if g.idle(cfg["cluster"]["free_mem_mib"]) and g.index not in busy:
            return str(g.index)
    return ""


def _refill(cfg: Config, st: Dict, rnd: Dict, run: Runner, dry_run: bool, history) -> None:
    """Analyses take hours in a large round: between them, notice ended runs and give their GPUs to waiting ones."""
    if dry_run or not rnd["planned"]:
        return
    try:
        for ev in watcher.tick(cfg, run, history):
            log(cfg, f"run event: {ev}")
        specs = [load_spec(cfg.experiments_dir / e / "spec.yaml") for e in rnd["experiments"]]
        started = launcher.submit(cfg, specs, run)
        if started:
            log(cfg, f"submitted runs: {started}")
    except Exception as e:  # the next step tries again and reports it properly
        log(cfg, f"refill between analyses failed: {type(e).__name__}: {e}")


# analyses running or queued in the background, by (agent root, run id); see `subplex.parallel_analyses`
_pool: Optional[ThreadPoolExecutor] = None
_jobs: Dict[Tuple[str, str], Future] = {}
_gpu_lock = threading.Lock()
_gpus_in_use: set = set()


def _needs_subplex(cfg: Config, spec: Spec, seed: int, dry_run: bool) -> bool:
    rid = f"{spec.id}-s{seed}"
    st = launcher.read_state(cfg, rid)
    # killed runs are analysed too when a checkpoint exists: it shows why the run went wrong
    has_ckpt = any((cfg.agent_root / "models" / rid).rglob(f"*_{seed}.pt"))
    prev = st.get("subplex") or {}
    done = (prev.get("returncode") == 0 or prev.get("unsupported") or prev.get("model_code_error")
            or (dry_run and st.get("subplex")))
    return not done and st.get("status") in ("finished", "killed") and (has_ckpt or dry_run)


def _analyse_run(cfg: Config, spec: Spec, seed: int, run: Runner, dry_run: bool) -> None:
    rid = f"{spec.id}-s{seed}"
    with _gpu_lock:                          # two analyses must not pick the same idle GPU
        gpu = _local_gpu(cfg, run)
        gpu = "" if gpu in _gpus_in_use else gpu
        _gpus_in_use.add(gpu)
    log(cfg, f"subplex analysis {rid} started")
    try:
        res = subplex_analysis.run_analysis(cfg, spec, seed, gpu, dry_run=dry_run)
    except subprocess.TimeoutExpired:        # a failed analysis like any other, not a crash of the loop
        res = {"returncode": 124, "log": str(subplex_analysis.out_root(cfg, rid) / "analysis.log")}
    finally:
        with _gpu_lock:
            _gpus_in_use.discard(gpu)
    log(cfg, f"subplex analysis {rid} done: {res.get('returncode')}")
    launcher.write_state(cfg, rid, subplex=res)


def _start_analyses(cfg: Config, spec: Spec, run: Runner) -> List[Tuple[str, str]]:
    """Queues the missing analyses of an experiment; one already queued or running is not started twice."""
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(cfg["subplex"]["parallel_analyses"], thread_name_prefix="subplex")
    keys = []
    for seed in spec.seeds:
        key = (str(cfg.agent_root), f"{spec.id}-s{seed}")
        if key not in _jobs and _needs_subplex(cfg, spec, seed, False):
            _jobs[key] = _pool.submit(_analyse_run, cfg, spec, seed, run, False)
        if key in _jobs:
            keys.append(key)
    return keys


def _stop_analyses(cfg: Config) -> None:
    """The driver ends: queued analyses are dropped (the next start queues them again), running ones finish."""
    global _pool
    if _pool is not None:
        running = [k[1] for k, f in _jobs.items() if f.running()]
        if running:
            log(cfg, f"waiting for running analyses: {running}")
        _pool.shutdown(wait=True, cancel_futures=True)
        _pool = None
        _jobs.clear()


def _run_subplex(cfg: Config, spec: Spec, run: Runner, dry_run: bool, refill=lambda: None, ahead: Sequence[Spec] = ()) -> None:
    """Analyses every ended run of the experiment. With `parallel_analyses` > 1 its seeds run side by side and free
    workers already start on ``ahead``, the experiments that are analysed next."""
    if dry_run or cfg["subplex"].get("parallel_analyses", 1) <= 1:
        for seed in spec.seeds:
            if _needs_subplex(cfg, spec, seed, dry_run):
                refill()
                _analyse_run(cfg, spec, seed, run, dry_run)
        return
    mine = _start_analyses(cfg, spec, run)
    for other in ahead:
        _start_analyses(cfg, other, run)
    waiting = [_jobs[k] for k in mine]
    while waiting:
        refill()
        waiting = list(wait(waiting, timeout=cfg["loop"]["poll_interval_s"]).not_done)
    for key in mine:
        _jobs.pop(key).result()


def _write_result(cfg: Config, exp: str) -> None:
    spec = load_spec(cfg.experiments_dir / exp / "spec.yaml")
    runs = {}
    for rid in spec.run_ids():
        p = cfg.runs_dir / rid / "eval.json"
        st = launcher.read_state(cfg, rid)
        runs[rid] = json.loads(p.read_text()) if p.exists() else {"status": st.get("status"),
                                                                  "kill_reason": st.get("kill_reason"),
                                                                  "score": None}
        runs[rid]["subplex"] = st.get("subplex")
    evaluate.write_result(cfg, cfg.experiments_dir / exp, runs, evaluate.load_reference(cfg))
    (cfg.autoloop_dir / "LEADERBOARD.md").write_text(evaluate.leaderboard(cfg))


def _budget_stop(cfg: Config, st: Dict, dry_run: bool, phase: str = "plan") -> bool:
    """Before every agent phase: if the budget cannot cover another phase, stop cleanly (no crash).

    The loop waits in AWAITING_REVIEW; running trainings keep going and are picked up later.
    To continue: raise budget.total_usd in the config, then `harness resume --force` and start the driver."""
    if dry_run or ledger.can_afford_phase(cfg, phase):
        return False
    st.update(phase="AWAITING_REVIEW", review_started=time.time(), stop_reason="budget")
    save_state(cfg, st)
    msg = (f"budget reached: spent ${ledger.spent(cfg):.2f} of ${cfg['budget']['total_usd']} "
           f"(next {phase} phase may cost up to ${ledger.phase_limit(cfg, phase)}). Trainings keep running. "
           f"To continue: raise budget.total_usd, then `harness resume --force` and restart the driver.")
    log(cfg, msg)
    notify.notify(cfg, f"{cfg['name']}: budget reached", msg, dry_run)
    return True


def _halt(cfg: Config, st: Dict, reason: str, detail: str, dry_run: bool) -> str:
    """Circuit breaker: stop spending, wait for the human. Trainings keep running."""
    st.update(phase="AWAITING_REVIEW", review_started=time.time(), stop_reason=reason)
    save_state(cfg, st)
    log(cfg, f"HALT ({reason}): {detail}")
    notify.notify(cfg, f"{cfg['name']}: halted - {reason}", detail, dry_run)
    return "awaiting_review"


def step(cfg: Config, run: Runner, dry_run: bool = False, history=watcher.wandb_history) -> str:
    if (cfg.state_dir / "STOP").exists():
        return "paused"
    st = load_state(cfg)
    if st["phase"] == "AWAITING_REVIEW":
        return "awaiting_review"
    rnd = _round(st)

    # 1. watch (no LLM)
    if not dry_run:
        for ev in watcher.tick(cfg, run, history):
            log(cfg, f"run event: {ev}")

    # 2. analyse experiments whose runs all ended: this round's, and those carried over from earlier rounds
    todo = [(exp, st["round"], rnd) for exp in rnd["experiments"]]
    todo += [(c["exp"], c["round"], st["rounds"][str(c["round"])]) for c in st.get("carried", [])]
    ready = lambda exp, owner: exp not in owner["analysed"] and _experiment_runs_ended(cfg, exp)
    for n, (exp, exp_round, owner) in enumerate(todo):
        if not ready(exp, owner):
            continue
        spec = load_spec(cfg.experiments_dir / exp / "spec.yaml")
        ahead = [load_spec(cfg.experiments_dir / e / "spec.yaml") for e, _, o in todo[n + 1:] if ready(e, o)]
        _run_subplex(cfg, spec, run, dry_run, refill=lambda: _refill(cfg, st, rnd, run, dry_run, history), ahead=ahead)
        _refill(cfg, st, rnd, run, dry_run, history)
        sub = [launcher.read_state(cfg, rid).get("subplex") for rid in spec.run_ids()]
        attempted = [x for x in sub if x and "returncode" in x]
        unsupported = [x["unsupported"] for x in attempted if x.get("unsupported")]
        code_errors = [x["model_code_error"] for x in attempted if x.get("model_code_error")]
        broken = [x for x in attempted if x["returncode"] != 0
                  and not x.get("unsupported") and not x.get("model_code_error")]
        if not dry_run and attempted and broken and all(x["returncode"] != 0 for x in attempted):
            # the agent would only debug tooling here - a harness problem is for the human
            return _halt(cfg, st, "subplex analysis failed",
                         f"{exp}: subplex failed for every run, see {[x.get('log') for x in broken]}", dry_run)
        if unsupported:
            log(cfg, f"subplex does not support the model family of {exp}; analysed without subplex evidence")
        if code_errors:
            log(cfg, f"the model code of {exp} failed on subplex inputs; analysed with partial subplex evidence")
        _write_result(cfg, exp)
        try:
            compared = subplex_analysis.run_seed_compare(cfg, spec, dry_run)
            log(cfg, f"seed comparison {exp}: {compared or 'not available'}")
        except Exception as e:  # evidence, never a reason to stop
            log(cfg, f"seed comparison {exp} failed: {type(e).__name__}: {e}")
        prompt = agent.render_prompt("analyse", experiment=exp, round=exp_round,
                                     subplex_root=cfg.agent_root / "subplex",
                                     status=_status_text(cfg), budget_left=_budget_left(cfg))
        if unsupported:
            prompt += (
                "\n\n## Note from the harness: no subplex evidence for this experiment\n"
                "subplex cannot annotate this model family yet (a known coverage gap, NOT a harness problem; do not "
                f"report it as one and do not try to work around it). subplex said: {unsupported[0]}\n"
                "Analyse from result.json, the per-benchmark selection metrics and the prediction CSVs in the "
                "evaluation dir. In Step 1/2/3 write what the selection metrics show and mark the subplex part "
                "'not available (model family unsupported)'. In Framework value, state what this gap cost the "
                "analysis. Consider it when you plan: such experiments cannot be explained with subplex.\n")
        if code_errors:
            prompt += (
                "\n\n## Note from the harness: the run's own model code failed on subplex inputs\n"
                "subplex itself works; the ldb_models code of this run (its snapshot) raised while featurizing "
                "subplex's benchmark subplans (subplans cut out of the middle of a plan). This is a finding about "
                "the model change, NOT a harness problem; do not report it as one. The error: "
                f"{code_errors[0]}\n"
                "subplex stopped at that benchmark, so its output is partial: use what exists under the run's "
                "subplex folder (benchmark candidates/annotations written before the error) plus result.json and "
                "the prediction CSVs. Say in Step 1/2/3 which parts are missing and why. If the idea is worth "
                "keeping, the fix belongs in the model code (handle such nodes behind the flag), so subplex can "
                "explain it next time; note that in the plan.\n")
        if _budget_stop(cfg, st, dry_run, "analyse"):
            return "awaiting_review"
        log(cfg, f"agent ANALYSE {exp} started")
        r = agent.run_phase(cfg, f"analyse-{exp}", prompt, dry_run=dry_run)
        log(cfg, f"agent ANALYSE {exp} done: rc={r.get('returncode')} usd={r.get('usd')}")
        if not dry_run and r.get("returncode") != 0:
            return _halt(cfg, st, "agent error", f"ANALYSE {exp} exited {r.get('returncode')}, see {r.get('log')}", dry_run)
        _commit_generated(cfg, dry_run)
        push_progress(cfg, dry_run)
        owner["analysed"].append(exp)
        if exp_round != st["round"]:
            st["carried"] = [c for c in st.get("carried", []) if c["exp"] != exp]
            log(cfg, f"carried-over experiment {exp} (round {exp_round}) analysed")
        save_state(cfg, st)

    # 3. plan the round
    if not rnd["planned"]:
        rf = cfg.autoloop_dir / "REVIEW.md"
        review = rf.read_text() if rf.exists() else "(no review yet)"
        # specs the supervisor queued (status ready, not yet in any round) take their runs from this round's cap
        done_so_far = [e for r in st["rounds"].values() for e in r["experiments"]] + [c["exp"] for c in st.get("carried", [])]
        queued = ready_specs(cfg, exclude=done_so_far)
        queued_runs = sum(len(s.seeds) for s in queued)
        queued_text = "\n".join(f"- {s.id} ({len(s.seeds)} run(s), {s.tier}): {s.hypothesis[:160]}" for s in queued) or "(none)"
        prompt = agent.render_prompt(
            "plan", round=st["round"], max_runs=max(cfg["loop"]["max_runs_per_round"] - queued_runs, 0),
            max_experiments=max(cfg["loop"].get("max_experiments_per_round", cfg["loop"]["max_runs_per_round"]) - len(queued), 0),
            queued=queued_text,
            max_full=cfg["loop"]["max_full_runs_per_round"], next_id=f"e{next_experiment_number(cfg):03d}",
            status=_status_text(cfg), budget_left=_budget_left(cfg), review=review,
            subplex_root=cfg.agent_root / "subplex", carried=_carried_text(cfg, st))
        if _budget_stop(cfg, st, dry_run):
            return "awaiting_review"
        log(cfg, f"agent PLAN round {st['round']} started")
        r = agent.run_phase(cfg, f"plan-r{st['round']}", prompt, dry_run=dry_run)
        log(cfg, f"agent PLAN round {st['round']} done: rc={r.get('returncode')} usd={r.get('usd')}")
        if not dry_run and r.get("returncode") != 0:
            return _halt(cfg, st, "agent error", f"PLAN round {st['round']} exited {r.get('returncode')}, see {r.get('log')}", dry_run)
        _commit_generated(cfg, dry_run)
        push_progress(cfg, dry_run)
        done_before = [e for r in st["rounds"].values() for e in r["experiments"]]
        existing = [load_spec(cfg.experiments_dir / e / "spec.yaml") for e in rnd["experiments"]]
        specs = _enforce_round_caps(cfg, ready_specs(cfg, exclude=done_before), already=existing)
        # a re-plan (e.g. after a harness fix) adds to the round, it never drops what is already in it
        new_ids = [s.id for s in specs]
        rnd["experiments"] = rnd["experiments"] + new_ids
        specs = existing + specs
        rnd["planned"] = True
        save_state(cfg, st)
        if not dry_run and not new_ids and existing:
            # the agent planned nothing of its own (it reports why in the notebook): let the human look first
            return _halt(cfg, st, "plan without experiments",
                         "PLAN added no experiment of the agent; see the end of autoloop/NOTEBOOK.md", dry_run)
        if not specs:
            st["phase"] = "AWAITING_REVIEW"
            st["review_started"] = time.time()
            save_state(cfg, st)
            notify.notify(cfg, f"{cfg['name']}: agent planned nothing",
                          f"Round {st['round']}: no valid ready spec. Review needed.", dry_run)
            return "awaiting_review"

    # 4. submit what fits
    specs = [load_spec(cfg.experiments_dir / e / "spec.yaml")
             for e in rnd["experiments"] + [c["exp"] for c in st.get("carried", [])]]
    started = launcher.submit(cfg, specs, run, dry_run=dry_run)
    if started:
        log(cfg, f"submitted runs: {started}")

    # 5. round complete? Every experiment analysed, or still running but allowed to carry over.
    pending = [e for e in rnd["experiments"] if e not in rnd["analysed"]]
    reasons = {e: carry_over_reason(cfg, load_spec(cfg.experiments_dir / e / "spec.yaml")) for e in pending}
    if rnd["experiments"] and all(reasons.values()):
        for e, why in reasons.items():
            st.setdefault("carried", []).append({"exp": e, "round": st["round"], "reason": why})
            log(cfg, f"carry over {e} into the next round ({why}); analysed when its runs end")
        st["rounds_since_review"] += 1
        st["round"] += 1
        if st["rounds_since_review"] >= cfg["loop"]["rounds_before_review"]:
            st["phase"] = "AWAITING_REVIEW"
            st["review_started"] = time.time()
            save_state(cfg, st)
            notify.notify(cfg, f"{cfg['name']}: review needed - all runs analysed",
                          _review_summary(cfg, st), dry_run)
            return "awaiting_review"
        save_state(cfg, st)
        return "round_done"
    save_state(cfg, st)
    return "waiting"


def _review_summary(cfg: Config, st: Dict) -> str:
    """The review mail: scores of the rounds since the last review, spend, what to read and do."""
    lines = [f"{st['rounds_since_review']} round(s) done, all runs analysed; the loop waits for you. "
             f"Spent ${ledger.spent(cfg):.2f} of ${cfg['budget']['total_usd']}."]
    best = None
    for n in range(st["round"] - st["rounds_since_review"], st["round"]):
        rnd = st["rounds"].get(str(n)) or {}
        lines.append(f"Round {n}:")
        for exp in rnd.get("experiments", []):
            try:
                spec = load_spec(cfg.experiments_dir / exp / "spec.yaml")
            except Exception:
                continue
            parts = []
            for rid in spec.run_ids():
                ev = cfg.runs_dir / rid / "eval.json"
                rs = launcher.read_state(cfg, rid)
                score = json.loads(ev.read_text()).get("score") if ev.exists() else None
                parts.append(f"{score:.3f}" if score else rs.get("status", "?"))
                if score and (best is None or score < best[0]):
                    best = (score, rid)
            lines.append(f"  {exp}: {' / '.join(parts)}")
    if best:
        lines.append(f"Best: {best[1]} {best[0]:.3f} (lower is better).")
    if st.get("carried"):
        lines.append("Still running (carried over, analysed after you resume): "
                     + ", ".join(f"{c['exp']} ({c['reason']})" for c in st["carried"]))
    lines.append("Read autoloop/NOTEBOOK.md (round diagnosis + plan + one entry per experiment) and LEADERBOARD.md. "
                 "Write autoloop/REVIEW.md, then `python3 -m autoloop.harness resume` and ./autoloop/start.sh.")
    return "\n".join(lines)


def _enforce_round_caps(cfg: Config, specs: List[Spec], already: Optional[List[Spec]] = None) -> List[Spec]:
    already = already or []
    out = []
    runs = sum(len(s.seeds) for s in already)
    full = sum(len(s.seeds) for s in already if s.tier == "full")
    max_experiments = cfg["loop"].get("max_experiments_per_round", cfg["loop"]["max_runs_per_round"])
    for s in specs:
        errs = validate_spec(s, cfg)
        if errs:
            log(cfg, f"rejected spec {s.id}: {errs}")
            continue
        n = len(s.seeds)
        if len(already) + len(out) >= max_experiments:
            continue
        if runs + n > cfg["loop"]["max_runs_per_round"]:
            continue
        if s.tier == "full":
            if full + n > cfg["loop"]["max_full_runs_per_round"]:
                continue
            full += n
        runs += n
        out.append(s)
    return out


def _budget_left(cfg: Config) -> str:
    return f"{cfg['budget']['total_usd'] - ledger.spent(cfg):.2f} USD"


def run_loop(cfg: Config, run: Runner, dry_run: bool = False, max_steps: Optional[int] = None) -> str:
    try:
        return _loop(cfg, run, dry_run, max_steps)
    finally:
        _stop_analyses(cfg)


def _loop(cfg: Config, run: Runner, dry_run: bool = False, max_steps: Optional[int] = None) -> str:
    n = 0
    while True:
        try:
            r = step(cfg, run, dry_run=dry_run)
        except Exception as e:  # an unexpected crash must not end the loop silently
            import traceback
            log(cfg, f"CRASH: {e!r}\n{traceback.format_exc()}")
            notify.notify(cfg, f"{cfg['name']}: driver crashed", f"{e!r} - see state/driver.log", dry_run)
            raise
        n += 1
        if r in ("paused", "awaiting_review") or (max_steps and n >= max_steps):
            return r
        if r != "round_done":
            time.sleep(0 if dry_run else cfg["loop"]["poll_interval_s"])


def resume(cfg: Config, force: bool = False) -> str:
    st = load_state(cfg)
    (cfg.state_dir / "STOP").unlink(missing_ok=True)
    if st["phase"] == "AWAITING_REVIEW":
        rf = cfg.autoloop_dir / "REVIEW.md"
        reviewed = rf.exists() and st.get("review_started") and rf.stat().st_mtime > st["review_started"]
        if not (reviewed or force):
            return "write autoloop/REVIEW.md first (or --force)"
        st["phase"] = "RUNNING"
        # only a real review restarts the count; after a halt (harness problem, budget) the rounds
        # since the last review still count, so the next review comes when it was planned
        if not st.get("stop_reason"):
            st["rounds_since_review"] = 0
        st.pop("stop_reason", None)
        save_state(cfg, st)
    return "resumed"
