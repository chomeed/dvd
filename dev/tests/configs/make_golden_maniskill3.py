"""Regenerate dev/tests/configs/golden/maniskill3/ from the configurations the reference LiftPegUpright runs logged.
PROVENANCE TOOL: it needs a directory with those logged configurations (one JSON per run, named
<run name>__<wandb run id>.json; the release of 2026-12-03 holds them as
experiments/N09_maniskill/configs/wandb_all_maniskill_runs/). The committed golden files are its output.

    python dev/tests/configs/make_golden_maniskill3.py --configs <dir> [--out dev/tests/configs/golden/maniskill3]

The four MimicGen-style golden sets come from running the reference launchers (make_golden.py). The LiftPegUpright
runs were launched on another cluster (dev/reference/maniskill3/run_dsrl.sbatch and run_dicerl.sbatch), so their golden
files are taken from what each run logged at start: the trainer's resolved configuration (301 TrainConfig fields for
DICE-RL, the 91 parser arguments for DSRL). One file per method x evaluator holds the seed-43 configuration; the
other seeds of the cell (DICE-RL 43-45, DSRL 43-46) must equal it except seed, run name and output directory.

Normalisations, so that nothing names a machine:

  base_output             .../priors/lift_peg_10k                       -> <CKPT_ROOT>/priors/lift_peg_10k
  base_checkpoint         .../<LeRobot run of the base policy>/checkpoints/010000/pretrained_model (the cluster's
                          priors/lift_peg_10k was a link to that run, and the trainer resolves links)
                                                                        -> <CKPT_ROOT>/priors/lift_peg_10k/checkpoints/010000/pretrained_model
  value_model             .../value/<V dir>                             -> <CKPT_ROOT>/value/<V dir>
  dino_wm_ckpt            .../wm/maniskill3_lift_peg_224x224_dinowm_<tag>/<file> (DSRL) or the same file through the
                          link .../wm_alias/mimicgen_lift_peg_224x224_dinowm_<tag>/ (DICE-RL, recorded as
                          source.wm_layout = "alias"; src/online_rl_mimicgen/train_online.py now accepts the real name)
                                                                        -> <CKPT_ROOT>/wm/maniskill3_lift_peg_224x224_dinowm_<tag>/<file>
  value_distill_robometer .../spool_unused/lift_peg (inert: --no-value-distill) -> <SPOOL_ROOT>/lift_peg
  output_dir              .../<run name>                                -> <RUNS_ROOT>/<run name>
  async_eval_workers      2. The cluster launcher passed 1 on GPUs under 30 GB and 2 otherwise (how many background
                          evaluations run at once; the evaluations are the same). The runs that logged 1 are listed in
                          source.async_eval_workers_1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TASK, PRIOR, STEP = "lift_peg", "lift_peg_10k", "010000"
DSRL_DVD = ("dsrl-na-dvd1.0_lift_peg_lift_peg_10k_ph_conv_150k_cont150k_mqattn_pv4_dpinitvtd_img_bs64_dvdrowsall_ue4_utd2as2_"
            "alr1.5e-3_lsm5_mish_ramp75k_exec56resample_demo1.0to0.1x40k_nodistill_600k_s{seed}")
DSRL_Q = ("dsrl-na-q_lift_peg_lift_peg_10k_img_bs256_ue1_ncrit10_ncs1_ramp75k_mish_lsm5_alr1.5e-3_pd2_buf100k_exec56resample_"
          "demo1.0to0.1x40k_600k_s{seed}")
CELLS = {      # (method, evaluator) -> (run name pattern, seeds, launcher under dev/reference/maniskill3)
    ("dicerl", "dvd"): ("dicerl-dvd_lift_peg_lift_peg_10k_ph_conv_150k_cont150k_mqattn_pv4_dpinitvtd_tdonly_600k_s{seed}", (43, 44, 45), "run_dicerl.sbatch"),
    ("dicerl", "q"): ("dicerl-q_lift_peg_lift_peg_10k_pixq_600k_s{seed}", (43, 44, 45), "run_dicerl.sbatch"),
    ("dsrl", "dvd"): (DSRL_DVD, (43, 44, 45, 46), "run_dsrl.sbatch"),
    ("dsrl", "q"): (DSRL_Q, (43, 44, 45, 46), "run_dsrl.sbatch"),
}
PER_RUN = ("seed", "wandb_name", "output_dir", "async_eval_workers")


def normalise(config: dict, name: str, notes: dict) -> dict:
    out = dict(config)
    if out.get("base_output"):
        assert PurePosixPath(out["base_output"]).name == PRIOR, out["base_output"]
        out["base_output"] = f"<CKPT_ROOT>/priors/{PRIOR}"
    if out.get("base_checkpoint"):
        path = PurePosixPath(out["base_checkpoint"])
        assert path.parts[-3:] == ("checkpoints", STEP, "pretrained_model"), out["base_checkpoint"]
        notes["base_policy_run"] = path.parts[-4]
        out["base_checkpoint"] = f"<CKPT_ROOT>/priors/{PRIOR}/checkpoints/{STEP}/pretrained_model"
    if out.get("value_model"):
        out["value_model"] = f"<CKPT_ROOT>/value/{PurePosixPath(out['value_model']).name}"
    if out.get("dino_wm_ckpt"):
        path = PurePosixPath(out["dino_wm_ckpt"])
        tag = re.fullmatch(r"wm_dinov2s14_(.+)\.pt", path.name).group(1)
        folder = f"maniskill3_{TASK}_224x224_dinowm_{tag}"
        assert path.parent.name in (folder, f"mimicgen_{TASK}_224x224_dinowm_{tag}"), out["dino_wm_ckpt"]
        notes["wm_layout"] = "per-task" if path.parent.name == folder else "alias"
        out["dino_wm_ckpt"] = f"<CKPT_ROOT>/wm/{folder}/{path.name}"
    if out.get("value_distill_robometer"):
        assert PurePosixPath(out["value_distill_robometer"]).name == TASK, out["value_distill_robometer"]
        out["value_distill_robometer"] = f"<SPOOL_ROOT>/{TASK}"
    assert PurePosixPath(out["output_dir"]).name == name == out["wandb_name"], (out["output_dir"], out["wandb_name"], name)
    out["output_dir"] = f"<RUNS_ROOT>/{name}"
    for key, value in out.items():
        assert not (isinstance(value, str) and value.startswith("/")), f"{key} still holds a machine path: {value}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--configs", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "golden" / "maniskill3")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for (method, evaluator), (pattern, seeds, launcher) in CELLS.items():
        first, runs, one_worker, notes = None, [], [], {}
        for seed in seeds:
            name = pattern.format(seed=seed)
            found = sorted(args.configs.glob(f"{name}__*.json"))
            assert len(found) == 1, f"{name}: {len(found)} logged configurations in {args.configs}"
            config = normalise(json.loads(found[0].read_text()), name, notes)
            assert config["seed"] == seed and config["task"] == TASK and config["total_env_steps"] == 600000, name
            if config.get("async_eval_workers") == 1:
                one_worker.append(seed)
            if "async_eval_workers" in config:
                config["async_eval_workers"] = 2
            runs.append({"name": name, "wandb_id": found[0].stem.rsplit("__", 1)[1]})
            if first is None:
                first = config
            else:
                differing = sorted(key for key in set(first) | set(config) if first.get(key) != config.get(key))
                assert set(differing) <= set(PER_RUN), f"{name}: differs from seed {seeds[0]} in {differing}"
        script = REPO / "dev" / "reference" / "maniskill3" / launcher
        golden = {
            "_about": "Resolved configuration of one LiftPegUpright (ManiSkill3) run of the paper, as its reference run "
                      "logged it, normalised by dev/tests/configs/make_golden_maniskill3.py (see its docstring). Do not edit.",
            "cell": {"method": method, "evaluator": evaluator, "task": TASK},
            "source": {"launcher": f"dev/reference/maniskill3/{launcher}", "launcher_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                       "seed": seeds[0], "steps": 600000, "name": pattern.format(seed=seeds[0]), "runs": runs,
                       "async_eval_workers_1": one_worker, **notes},
            "config": first,
        }
        path = args.out / f"{method}_{evaluator}__{TASK}.json"
        path.write_text(json.dumps(golden, indent=1) + "\n")
        print(f"{path.name}: {len(first)} keys, seeds {list(seeds)} agree, {notes}")


if __name__ == "__main__":
    main()
