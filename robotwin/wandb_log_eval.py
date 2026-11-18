#!/usr/bin/env python3
"""Log the per-checkpoint RoboTwin evals of one training run to wandb, in a COMPANION run (scripts/wandb_eval_mirror.py
convention: a training run never takes a second writer).

    python robotwin/wandb_log_eval.py --run-dir <outputs>/<run>          # every <run>/evals/<step>.json not yet logged

companion: id <training run id>-eval, name <training run name>_eval, the training run's project/entity/group,
job_type eval, config = the training run's config + eval protocol. Keys (x axis eval/ckpt_step = the training step):
  eval/success_rate (percent), eval/successes, eval/episodes, eval/avg_actions, eval/ckpt_step, and up to two
  eval/video_* clips (wandb media files; NO wandb artifacts are created). Steps already in the companion's history
  are skipped, so re-running is safe.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path


def train_run(run_dir: Path):
    import wandb

    files = sorted(glob.glob(str(run_dir / "wandb" / "*" / "run-*.wandb")), key=os.path.getmtime)
    if not files:
        raise SystemExit(f"no wandb run under {run_dir}/wandb")
    run_id = Path(files[-1]).stem.split("-", 1)[1]
    tc = json.loads(next((run_dir / "checkpoints").glob("*/pretrained_model/train_config.json")).read_text())
    w = tc["wandb"]
    api = wandb.Api()
    entity = w.get("entity") or api.default_entity
    return api.run(f"{entity}/{w['project']}/{run_id}"), entity, w["project"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    a = ap.parse_args()
    import wandb

    evals = sorted((a.run_dir / "evals").glob("[0-9]*.json"))
    if not evals:
        print("[wandb_log_eval] nothing to log")
        return
    tr, entity, project = train_run(a.run_dir)
    cid = f"{tr.id}-eval"
    logged = set()
    try:
        comp = wandb.Api().run(f"{entity}/{project}/{cid}")
        logged = {int(r["eval/ckpt_step"]) for r in comp.scan_history(keys=["eval/ckpt_step"]) if r.get("eval/ckpt_step") is not None}
    except wandb.errors.CommError:
        pass
    todo = [p for p in evals if int(json.loads(p.read_text())["step"]) not in logged]
    if not todo:
        print(f"[wandb_log_eval] all {len(evals)} evals already in {cid}")
        return
    first = json.loads(todo[0].read_text())
    run = wandb.init(id=cid, resume="allow", entity=entity, project=project, group=tr.group, job_type="eval",
                     name=f"{tr.name}_eval", tags=["eval", "robotwin"], save_code=False,
                     config={**dict(tr.config), "train_run_id": tr.id, "train_run_name": tr.name,
                             "eval_protocol": first["protocol"], "eval_task": first["task"],
                             "eval_text": first["text"], "eval_episodes": first["episodes"]})
    run.define_metric("eval/ckpt_step")
    run.define_metric("eval/*", step_metric="eval/ckpt_step")
    for p in sorted(todo, key=lambda p: int(json.loads(p.read_text())["step"])):
        e = json.loads(p.read_text())
        row = {"eval/ckpt_step": int(e["step"]), "eval/success_rate": e["success_rate"],
               "eval/successes": e["successes"], "eval/episodes": e["episodes"], "eval/avg_actions": e["avg_actions"]}
        vids = sorted((a.run_dir / "evals" / "videos" / f"{int(e['step']):06d}").glob("*.mp4"))[:2]
        for i, v in enumerate(vids):
            row[f"eval/video_{i}"] = wandb.Video(str(v), format="mp4", caption=v.stem)
        run.log(row)
        print(f"[wandb_log_eval] {cid} step {e['step']}: {e['success_rate']:.1f}% ({e['successes']}/{e['episodes']})")
    run.summary["eval/last_success_rate"] = row["eval/success_rate"]
    run.finish()


if __name__ == "__main__":
    main()
