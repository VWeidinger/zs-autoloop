"""Run the subplex framework (~/subplex) on a finished run: plain Python, called by the driver.

Output: <agent_root>/subplex/<run_id>/
    report/summary.json, overview.csv          per benchmark: slowdown, wrong picks, diagnoses, vs reference
    report/critical_<b>.csv                    the wrong picks that make up 80 % of the lost runtime
    report/flips_<b>.csv                       statement by statement: better / worse than the reference
    report/compare_<b>_worst<k>_step<n>.csv    node-level selected vs optimal plan of the worst picks
    annotate_subplans/<run_id>/<dataset>.json  the model's prediction on every IMDB subplan (step 2)
    tmp/step4/<run_id>/<dataset>/...           step 2 error curve (curve.*); on the subplan datasets also the
                                               step 3 missing-feature scan (feature_gap.*), shape.*, watchlist.*
    tmp/step5/<run_id>/<dataset>/input_gap.*   step 3 gap against the model's decoded real input
    tmp/step7/filter_check/filter_check.txt    step 3 filter predicates: cost per row, error by operator and type
    tmp/step6/counterfactual/<run_id>/...      step 3 counterfactual elasticities
    stages_status.json                         which optional step 3 stages ran / failed (and why)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from . import command
from .config import Config
from .spec import Spec


def out_root(cfg: Config, run_id: str) -> Path:
    return cfg.agent_root / "subplex" / run_id


def is_ppv50(spec: Spec) -> bool:
    return "parsed_plans50" in spec.plans_dir or "parsed_plans_version50" in spec.model_type


def analysis_command(cfg: Config, spec: Spec, seed: int, stages: Optional[List[str]] = None) -> List[str]:
    s = cfg["subplex"]
    rid = f"{spec.id}-s{seed}"
    ppv50 = is_ppv50(spec)
    cmd = [s["uv"], "run", "--frozen", "--project", s["repo"], "python", "-m", "subplex.external_model",
           "--name", rid, "--architecture", spec.model_type, "--seed", str(seed),
           "--model-dir", str(cfg.agent_root / "models" / rid),
           "--eval-dir", str(cfg.agent_root / "evaluation" / rid),
           "--code-src", str(command.run_dir(cfg, rid) / "code" / "src"),
           "--feature-statistics", str(cfg.resolve_data(spec.statistics_file)),
           "--out-root", str(out_root(cfg, rid)),
           "--reference", s["reference_ppv50"] if ppv50 else s["reference_pp3"],
           "--subplan-datasets", *s["subplan_datasets"]]
    if ppv50:
        cmd.append("--ppv50")
    if "reproducible_message_passing" not in spec.model_type:
        cmd.append("--batch-independent")
    if stages is None:
        stages = ["annotate-benchmarks", "annotate-subplans", "report", "step4"] + (["step3"] if s.get("step3") else [])
        # step 3, input side: never fail the analysis; outcome per stage in <out-root>/stages_status.json
        stages += (["step3-gap"] if s.get("step3_gap") else []) + (["step3-input-gap"] if s.get("step3_input_gap") else [])
        stages += ["step3-filters"] if s.get("step3_filters") else []
        stages += ["step7-cards"] if s.get("step7_cards") else []
    cmd += ["--stages", *stages]
    return cmd


# further seeds of an experiment show whether picks and curves repeat; the causes (step 3) come from the first
REPEAT_STAGES = ["annotate-benchmarks", "annotate-subplans", "report", "step4", "step7-cards"]


def run_analysis(cfg: Config, spec: Spec, seed: int, gpu: str, dry_run: bool = False) -> Dict[str, object]:
    rid = f"{spec.id}-s{seed}"
    root = out_root(cfg, rid)
    cmd = analysis_command(cfg, spec, seed, None if seed == spec.seeds[0] else REPEAT_STAGES) + ["--gpu", gpu] + (["--dry-run"] if dry_run else [])
    if dry_run:
        return {"command": cmd}
    root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SUBPLEX_TMP_DIR": str(root / "tmp"), "CUDA_VISIBLE_DEVICES": gpu}
    if cfg["subplex"].get("threads"):      # several analyses share the host (parallel_analyses), and so do other people
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(cfg["subplex"]["threads"])
    with open(root / "analysis.log", "w") as log:
        code = subprocess.run(["nice", "-n", "10", *cmd], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=cfg["subplex"]["repo"],
                              timeout=cfg["subplex"]["timeout_min"] * 60).returncode
    summary = root / "report" / "summary.json"
    res = {"returncode": code, "summary": str(summary) if summary.exists() else None,
           "log": str(root / "analysis.log")}
    if code != 0:
        why = unsupported_reason(root)
        if why:
            res["unsupported"] = why
        else:
            err = model_code_error(root, command.run_dir(cfg, rid) / "code")
            if err:
                res["model_code_error"] = err
            elif spec.model_type.startswith("pm-zs_sumo"):
                # SUMO comparison runs: their score comes from the harness either way; a subplex gap for
                # this family must not halt the loop
                res["unsupported"] = f"subplex failed on the SUMO run (exit {code}); see {root / 'analysis.log'}"
    return res


def seed_baseline(cfg: Config, spec: Spec) -> List[str]:
    """The runs an experiment's seeds are compared with: the true-card base for true-card runs, else e000's seeds."""
    group = "true_card" if "TrueCard" in spec.model_type else "pg"
    return [r for r in cfg["subplex"].get("seed_baselines", {}).get(group, []) if not r.startswith(spec.id + "-s")]


def run_seed_compare(cfg: Config, spec: Spec, dry_run: bool = False) -> Optional[Path]:
    """<agent_root>/subplex/<experiment>/seed_compare.txt: what holds for every seed (subplex.step1.seed_compare)."""
    baseline = seed_baseline(cfg, spec)
    if not baseline or dry_run:
        return None
    out = cfg.agent_root / "subplex" / spec.id
    cmd = [cfg["subplex"]["uv"], "run", "--frozen", "--project", cfg["subplex"]["repo"], "python", "-m", "subplex.step1.seed_compare",
           "--runs-root", str(cfg.agent_root / "subplex"), "--out", str(out),
           *[x for s in spec.seeds for x in ("--run", f"{spec.id}-s{s}")], *[x for r in baseline for x in ("--baseline", r)]]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "seed_compare.log", "w") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=cfg["subplex"]["repo"], timeout=1800).returncode
    return out / "seed_compare.txt" if code == 0 else None


def model_code_error(root: Path, code_dir: Path) -> Optional[str]:
    """The run's own ldb_models code (its snapshot) raised on subplex inputs, e.g. a featurization that
    cannot handle a subplan cut out of the middle of a plan. That is a finding about the model code, not a
    broken tool: the agent analyses the run with the partial subplex output and the error."""
    code_dir = str(code_dir)
    logs = [root / "analysis.log", *sorted(root.rglob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)]
    for log in logs:
        try:
            lines = log.read_text(errors="replace").splitlines()
        except OSError:
            continue
        starts = [i for i, l in enumerate(lines) if l.startswith("Traceback")]
        if not starts:
            continue
        block = lines[starts[-1]:]
        frames = [i for i, l in enumerate(block) if l.lstrip().startswith('File "')]
        if not frames or code_dir not in block[frames[-1]]:
            continue
        where = block[frames[-1]].strip()
        err = next((l for l in block[frames[-1] + 1:] if l and not l.startswith(" ")), "")
        return f"{err[:300]} (raised at {where[:250]}; log {log})"
    return None


UNSUPPORTED_MARK = "does not support yet"


def unsupported_reason(root: Path) -> Optional[str]:
    """subplex refuses some model families on purpose (e.g. zs_rank). That is a known coverage gap,
    not a broken tool: the run is analysed without subplex evidence instead of halting the loop."""
    for log in [root / "analysis.log", *sorted(root.rglob("*.candidates.log"))]:
        try:
            text = log.read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if UNSUPPORTED_MARK in line:
                return line.strip()[:400]
    return None


# --- reference diagnosis: steps 1-2 of the reference models, from their existing annotations ----------

LDB = Path("/mnt/labstore/vweidinger/subplex/learned_db")
REFERENCE_MODELS = {
    # short name: (registry name, checkpoint, architecture, ppv50, batch_independent)
    "ref-zs-pg_opt": ("pm-zeroshot-pg_opt",
                      "/mnt/labstore/SIGs/ML/learned_db/models/pm-zeroshot-pg_opt/imdb/pm-zeroshot-pg_opt_9.pt",
                      "pm-zeroshot-include_pg_opt_workloads-join_repr_modesum", False, True),
    "ref-zs-ppv50-jit": ("pm-zeroshot-pg_opt-RMP-epochs200-limitpf10050-PPV50-JIT",
                         str(LDB / "models/pm-zeroshot-pg_opt-RMP-epochs200-limitpf10050-PPV50-JIT/imdb/"
                                   "pm-zeroshot-pg_opt-RMP-epochs200-limitpf10050-PPV50-JIT_9.pt"),
                         "pm-zeroshot-include_pg_opt_workloads-reproducible_message_passing-epochs200"
                         "-limit_plans_per_file10050-parsed_plans_version50-use_jit_features", True, False),
    "ref-sumo-ppv50-jit": ("pm-zs_sumo-hi-PostgresEstLoopsIdxCond-hidden_dim256-subpW10-RMP-epochs20-limitpf10050-PPV50-JIT",
                           str(LDB / "models/pm-zs_sumo-hi-PostgresEstLoopsIdxCond-hidden_dim256-subpW10-RMP-epochs20"
                                     "-limitpf10050-PPV50-JIT/imdb/pm-zs_sumo-hi-PostgresEstLoopsIdxCond-hidden_dim256"
                                     "-subpW10-RMP-epochs20-limitpf10050-PPV50-JIT_9.pt"),
                           "pm-zs_sumo-include_hint_idx_workloads-PostgresEstLoopsIdxCond-hidden_dim256-subplan_weight10"
                           "-reproducible_message_passing-epochs20-limit_plans_per_file10050-parsed_plans_version50"
                           "-use_jit_features", True, False),
}


def reference_diagnosis(cfg: Config, dry_run: bool = False) -> Dict[str, str]:
    """Steps 1-2 (CPU) for the reference models into <agent_root>/subplex/_reference/<short>/.

    Their existing annotations are linked (read-only), nothing is re-predicted. Step 3 of the
    reference Zero-Shot exists already in ~/subplex/tmp_with_jit/step6/ (REPORT.md, counterfactual/)."""
    results = {}
    for short, (registry, ckpt, arch, ppv50, bi) in REFERENCE_MODELS.items():
        root = cfg.agent_root / "subplex" / "_reference" / short
        src = LDB / "annotate_subplans" / registry
        dst = root / "annotate_subplans" / short
        cmd = [cfg["subplex"]["uv"], "run", "--frozen", "--project", cfg["subplex"]["repo"], "python", "-m",
               "subplex.external_model", "--name", short, "--architecture", arch, "--checkpoint", ckpt,
               "--out-root", str(root), "--stages", "report", "step4",
               "--subplan-datasets", *cfg["subplex"]["subplan_datasets"]]
        if registry != cfg["subplex"]["reference_pp3"]:
            cmd += ["--reference", cfg["subplex"]["reference_pp3"]]
        if ppv50:
            cmd.append("--ppv50")
        if bi:
            cmd.append("--batch-independent")
        if dry_run:
            results[short] = " ".join(cmd)
            continue
        (dst / "benchmarks").mkdir(parents=True, exist_ok=True)
        for f in list((src / "benchmarks").glob("*.candidates.csv.gz")) + list((src / "benchmarks").glob("subplex_*.json")):
            link = dst / "benchmarks" / f.name
            if not link.exists():
                link.symlink_to(f)
        for ds in cfg["subplex"]["subplan_datasets"]:
            link = dst / f"{ds}.json"
            if not link.exists() and (src / f"{ds}.json").exists():
                link.symlink_to(src / f"{ds}.json")
        env = {**os.environ, "SUBPLEX_TMP_DIR": str(root / "tmp"), "CUDA_VISIBLE_DEVICES": ""}
        with open(root / "analysis.log", "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                  cwd=cfg["subplex"]["repo"]).returncode
        results[short] = f"exit {code}: {root}"
    return results
