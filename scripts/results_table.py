#!/usr/bin/env python3
"""Success-rate table of a set of runs, per refinement method, action evaluator, task and seed, next to the paper's numbers.

    python scripts/results_table.py [RUNS_DIR ...] [--bon16-dir DIR] [--runs] [--json FILE]

    RUNS_DIR      directories holding run directories (default: $RUNS_ROOT, as scripts/env.sh sets it)
    --bon16-dir   also read DICE-RL evals stored as <DIR>/<run name>_<step>.json (the reference machine's layout);
                  this repository writes them to <run>/evals/<step>.json (scripts/eval_all.sh)
    --runs        add one line per run (number of evals, last evaluated step, mean and spread of the 350k-600k evals)
    --json FILE   write the per-run numbers as JSON

Two protocols, never to be mixed in one comparison; both are 100 episodes on env seeds 10000-10099:

    DICE-RL   best of 16 base-policy samples ranked by the run's own evaluator, deterministic residual; every 50k
              checkpoint, scored after the fact (experiments/eval_bon16.py)
    DSRL      ONE noise draw per chunk, no best-of-N; every 25k checkpoint, scored during the run
              (<run>/evals/<step>.json, mirrored as kind=eval rows of metrics.jsonl)

Per run:   final  the paper's number (Table 6): the mean of the last three evaluations up to 600k env steps
                  (DICE-RL: 500k, 550k, 600k; DSRL: 550k, 575k, 600k). Empty until the 600k checkpoint is scored.
Per cell:  mean +- sample standard deviation of `final` over the seeds, and the paper's entry for that cell.
--runs adds, per run: the mean of the evaluations from 350k to 600k, the 600k evaluation, and for longer runs the
last evaluation.

A cell is identified from each run's config.json (method, evaluator, value initialisation, distillation), never from
its name; runs of the pre-rename research code are read through online_rl_mimicgen/legacy.py. Only evals of exactly
100 episodes on seeds 10000+ count (DICE-RL: strategy bon16); others are reported in the `bad` column of --runs.
What a single number is worth: one 100-episode eval has a binomial standard error of 3 to 5 points, and across the
three seeds of a reference cell single 600k evaluations span 8.5 points in the median and up to 21. Compare `final`
or window means, not single checkpoints or peaks.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from online_rl_mimicgen import legacy  # noqa: E402

TASKS = ("square_d0", "square_d1", "hammer_cleanup_d1", "threading_d0", "lift_peg")
NAMES = {"square_d0": "Square-D0", "square_d1": "Square-D1", "hammer_cleanup_d1": "HammerCleanup-D1",
         "threading_d0": "Threading-D0", "lift_peg": "LiftPegUpright"}
WINDOW, AT600, FINAL = (345_000, 605_000), (595_000, 605_000), 605_000
PROTOCOL = {
    "DICE-RL": "best of 16 base-policy samples ranked by the run's evaluator, deterministic residual; 100 episodes, env "
               "seeds 10000-10099; every 50k checkpoint",
    "DSRL": "one noise draw per chunk, no best-of-N; 100 episodes, env seeds 10000-10099; every 25k checkpoint",
}
ARMS = ("DVD (ours)", "Direct-Q", "DVD, Monte Carlo init", "DVD, random init", "DVD + online distillation (not in the paper)")
# The paper's numbers. MimicGen: Table 6 (final success at 600k, mean +- sd over seeds 43, 44, 45). LiftPegUpright:
# the ID columns of Table 1, which were evaluated on another cluster with their own episode sets (DSRL 300, DICE-RL
# 100 initial states); they are printed for orientation and are not the metric of this script.
PAPER = {
    ("DICE-RL", "DVD (ours)"): {"square_d0": "92.3 +- 1.3", "square_d1": "58.8 +- 2.3", "hammer_cleanup_d1": "53.7 +- 0.6",
                                "threading_d0": "83.3 +- 1.8", "lift_peg": "95.3 (Table 1)"},
    ("DICE-RL", "DVD, Monte Carlo init"): {"square_d0": "90.6 +- 2.3", "square_d1": "58.7 +- 1.7",
                                           "hammer_cleanup_d1": "55.6 +- 0.8", "threading_d0": "77.2 +- 4.8"},
    ("DICE-RL", "DVD, random init"): {"square_d0": "89.0 +- 0.6", "square_d1": "55.0 +- 1.5", "hammer_cleanup_d1": "54.3 +- 0.9",
                                      "threading_d0": "67.0 +- 12.1"},
    ("DICE-RL", "Direct-Q"): {"square_d0": "81.0 +- 0.0", "square_d1": "43.0 +- 4.2", "hammer_cleanup_d1": "42.4 +- 2.9",
                              "threading_d0": "94.0 +- 1.5", "lift_peg": "94.7 (Table 1)"},
    ("DSRL", "DVD (ours)"): {"square_d0": "90.1 +- 3.3", "square_d1": "56.2 +- 1.4", "hammer_cleanup_d1": "61.3 +- 4.4",
                             "threading_d0": "86.2 +- 5.4", "lift_peg": "88.7 (Table 1)"},
    ("DSRL", "DVD, Monte Carlo init"): {"square_d0": "89.7 +- 2.7", "square_d1": "57.6 +- 3.6", "hammer_cleanup_d1": "57.7 +- 3.2",
                                        "threading_d0": "85.3 +- 2.5"},
    ("DSRL", "DVD, random init"): {"square_d0": "89.2 +- 2.3", "square_d1": "48.4 +- 4.5", "hammer_cleanup_d1": "60.8 +- 2.2",
                                   "threading_d0": "81.8 +- 2.8"},
    ("DSRL", "Direct-Q"): {"square_d0": "72.1 +- 1.3", "square_d1": "39.7 +- 3.8", "hammer_cleanup_d1": "43.2 +- 0.5",
                           "threading_d0": "85.8 +- 1.0", "lift_peg": "80.4 (Table 1)"},
}


def cell_of(config: dict) -> tuple[str, str] | None:
    """(method, arm) of a run, from its config."""
    kind = config.get("method")
    if kind == "dice_rl":
        method, direct_q = "DICE-RL", not float(config.get("dvd_weight") or 0.0)
        distils = bool(config.get("value_distill_robometer"))
    elif kind in ("dsrl_na_q_dino", "dsrl_na_dvd_dino"):
        method, direct_q = "DSRL", kind == "dsrl_na_q_dino"
        distils = not config.get("no_value_distill")
    else:
        return None
    if direct_q:
        return method, "Direct-Q"
    if config.get("value_scratch"):
        return method, "DVD, random init"
    if "mc_return" in str(config.get("value_model")):
        return method, "DVD, Monte Carlo init"
    return method, ARMS[4] if distils else "DVD (ours)"


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def dsrl_evals(run: Path) -> tuple[dict[int, float], int]:
    evals, bad = {}, 0
    for path in sorted((run / "evals").glob("*.json")):
        row = read_json(path)
        if not re.fullmatch(r"\d{6,7}", path.stem) or not isinstance(row, dict) or "success_rate" not in row:
            continue
        if int(row.get("episodes", 0)) != 100 or int(row.get("seed_start", 10000)) != 10000:
            bad += 1
            continue
        evals[int(path.stem)] = float(row["success_rate"])
    try:
        lines = (run / "metrics.jsonl").read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:                       # the trainer's own record of the same evals (fills in a lost JSON)
        if '"kind": "eval"' in line:
            row = json.loads(line)
            if int(row.get("episodes", 0)) == 100:
                evals.setdefault(int(row["env_steps"]), float(row["success_rate"]))
    return evals, bad


def dice_rl_evals(run: Path, flat: Path | None) -> tuple[dict[int, float], int]:
    evals, bad = {}, 0
    files = [(path, path.stem) for path in (run / "evals").glob("*.json")]
    if flat is not None:
        files += [(path, path.stem[len(run.name) + 1:]) for path in flat.glob(f"{run.name}_*.json")]
    for path, stem in sorted(files):
        if not re.fullmatch(r"\d{6,7}", stem):          # .partial.json, another run sharing the prefix
            continue
        row = read_json(path)
        if not isinstance(row, dict) or "success_rate" not in row:
            continue
        if row.get("strategy") != "bon16" or int(row.get("episodes", 0)) != 100 or int(row.get("seed_start", -1)) != 10000:
            bad += 1
            continue
        evals[int(row.get("env_steps") or stem)] = float(row["success_rate"])
    return evals, bad


def summarise(evals: dict[int, float], total: int) -> dict:
    def inside(span):
        return [rate for step, rate in sorted(evals.items()) if span[0] <= step <= span[1]]
    window, at600 = inside(WINDOW), inside(AT600)
    upto = [rate for step, rate in sorted(evals.items()) if step <= FINAL]
    last = max(evals) if evals else None
    return {
        "evals": len(evals), "last_step": last, "last_rate": evals[last] if last is not None else None,
        "finished": last is not None and last >= total - 1000,
        "at600": at600[-1] if at600 else None,
        "final": statistics.mean(upto[-3:]) if at600 and len(upto) >= 3 else None,      # the paper's number
        "win": statistics.mean(window) if window else None, "win_n": len(window),
        "win_sd": statistics.pstdev(window) if len(window) > 1 else None,
    }


def collect(dirs: list[Path], flat: Path | None) -> list[dict]:
    rows = []
    for parent in dirs:
        for config_path in sorted(parent.glob("*/config.json")):
            run = config_path.parent
            raw = read_json(config_path)
            if not isinstance(raw, dict):
                continue
            config = legacy.upgrade_config(raw, strict=False)
            cell = cell_of(config)
            if cell is None or config.get("task") not in TASKS:
                continue
            evals, bad = dsrl_evals(run) if cell[0] == "DSRL" else dice_rl_evals(run, flat)
            total = int(config.get("total_env_steps") or 0)
            rows.append({"run": run.name, "method": cell[0], "arm": cell[1], "task": config["task"],
                         "seed": int(config.get("seed", -1)), "total": total, "bad": bad, **summarise(evals, total)})
    return rows


def num(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def seed_entry(row: dict) -> str:
    """The run's `final`; while its 600k checkpoint is not scored, where the run is instead (marked *)."""
    if row["final"] is not None:
        return num(row["final"])
    if row["last_step"] is None:
        return "*no eval"
    return f"*{num(row['last_rate'], 0)} at {round(row['last_step'] / 1000)}k"


def table(rows: list[dict], per_run: bool) -> str:
    out = []
    for method in ("DICE-RL", "DSRL"):
        mine = [row for row in rows if row["method"] == method]
        if not mine:
            continue
        seeds = sorted({row["seed"] for row in mine})
        out += [f"## {method}: {PROTOCOL[method]}", "",
                "Per seed: `final`, the mean of the last three evaluations up to 600k env steps (`*` = the 600k checkpoint "
                "is not scored yet). Then mean +- sd over the seeds that have it, and the paper's entry.", "",
                "| action evaluator | task | " + " | ".join(f"s{seed}" for seed in seeds) + " | mean +- sd | paper |",
                "|---|---|" + "---|" * (len(seeds) + 2)]
        for arm in ARMS:
            for task in TASKS:
                cell = [row for row in mine if row["arm"] == arm and row["task"] == task]
                if not cell:
                    continue
                entries = []
                for seed in seeds:
                    found = [row for row in cell if row["seed"] == seed]
                    entries.append(" / ".join(seed_entry(row) for row in found) if found else "")
                finals = [row["final"] for row in cell if row["final"] is not None]
                spread = f" +- {num(statistics.stdev(finals))}" if len(finals) > 1 else ""
                mean = f"{num(statistics.mean(finals))}{spread} (n={len(finals)})" if finals else "-"
                out.append(f"| {arm} | {NAMES[task]} | " + " | ".join(entries) + f" | {mean} | {PAPER.get((method, arm), {}).get(task, '')} |")
        out.append("")
        if per_run:
            out += ["| run | steps | evals | last eval at | final | 350k-600k mean (n, sd) | 600k | last | bad |", "|---|---|---|---|---|---|---|---|---|"]
            for row in sorted(mine, key=lambda r: (ARMS.index(r["arm"]), TASKS.index(r["task"]), r["seed"], r["total"])):
                out.append(f"| {row['run']} | {row['total'] // 1000}k | {row['evals']} | {row['last_step'] or '-'} | "
                           f"{num(row['final'])} | {num(row['win'])} ({row['win_n']}, {num(row['win_sd'])}) | "
                           f"{num(row['at600'], 0)} | {num(row['last_rate'], 0)} | {row['bad']} |")
            out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dirs", nargs="*", type=Path)
    ap.add_argument("--bon16-dir", type=Path, default=None)
    ap.add_argument("--runs", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    dirs = args.dirs
    if not dirs:
        default = os.environ.get("RUNS_ROOT") or str(Path(os.environ.get("ASSET_ROOT", Path(__file__).resolve().parents[1] / "assets")) / "runs")
        dirs = [Path(default)]
    rows = collect(dirs, args.bon16_dir)
    if not rows:
        raise SystemExit(f"no DICE-RL or DSRL run directory (a directory with a config.json) directly below {[str(d) for d in dirs]}")
    print(table(rows, args.runs))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
