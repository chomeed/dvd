#!/usr/bin/env python3
"""Upload one checkpoint of a RoboTwin MT-DiT run to the Hub and add it to the RoboTwin collection.

    python robotwin/upload_hf.py --run-dir <outputs>/<run> --step 040000 [--repo <ns>/<name>] [--public]

Uploads ONLY checkpoints/<step>/pretrained_model (config, model.safetensors, pre/post-processors, tokenizer,
train_config.json: the file set of chomeed/mimicgen_square_d0_224x224_mtdit_flow_40k_robotstate9) plus a README with
the per-checkpoint RoboTwin success rates found in <run>/evals/*.json. The repo is private unless --public (the
reference square_d0 repo is private). The collection is found by its title (--collection, default "RoboTwin") in
the token owner's collections; nothing is created if it does not exist.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

README = """---
library_name: lerobot
pipeline_tag: robotics
tags: [LeRobot, RoboTwin, multi_task_dit, flow_matching, {task}]
datasets: [{dataset}]
---
# {name}

LeRobot `multi_task_dit` policy (flow matching) trained on [{dataset}](https://huggingface.co/datasets/{dataset})
(RoboTwin 2.0 `{task}`, aloha-agilex, demo_clean, 50 demonstrations, 224x224, 15 fps). This is step {step} of a
{steps}-step run.

Recipe: that of `chomeed/mimicgen_square_d0_224x224_mtdit_flow_40k_robotstate9` — pinned LeRobot 0.6.2
(`4aaff99b`), every policy field at its default (CLIP ViT-B/16 vision + text encoders, 2 observation frames, horizon
32, 24 executed actions, DiT 512 x 6 layers x 8 heads, 100 Euler integration steps), batch 64, Adam 2e-5 (vision
encoder x 0.1), cosine schedule over all steps, gradient clip 10, fp32, seed 1000, no image augmentation.
Inputs: `observation.state` (14-D joint positions: 6 + gripper per arm) and four cameras `cam_high`,
`cam_left_wrist`, `cam_right_wrist`, `cam_front`. Output: 14-D absolute joint targets.
Host difference: each batch of 64 was run as micro-batches of {micro} with one optimizer step on the summed gradient
(identical schedule and update to an unsplit batch of 64; one 32 GB GPU).

## RoboTwin success rate (per checkpoint)

{table}

Protocol: RoboTwin `scripts/eval_policy_xpolicylab.py` at commit `ea8b2112` (the dataset's): task config demo_clean,
the first {episodes} test seeds from 100000 whose expert demonstration succeeds (expert check run once and shared by
all checkpoints), step limit {step_lim}, success = RoboTwin's `check_success` during execution. Instruction: the
training sentence "{text}". Observations: the 320x240 renders squashed to 224x224 (cv2.INTER_AREA), as in the dataset.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--step", required=True)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--collection", default="RoboTwin")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()["name"]
    pm = a.run_dir / "checkpoints" / a.step / "pretrained_model"
    tc = json.loads((pm / "train_config.json").read_text())
    repo = a.repo or f"{me}/{tc['job_name']}"
    evals = sorted((json.loads(p.read_text()) for p in (a.run_dir / "evals").glob("[0-9]*.json")), key=lambda e: e["step"])
    if not evals:
        raise SystemExit(f"no evals in {a.run_dir}/evals: evaluate before uploading")
    rows = ["| step | success | episodes |", "|---|---|---|"]
    rows += [f"| {e['step']} | **{e['success_rate']:.1f} %** | {e['successes']}/{e['episodes']} |" for e in evals]
    e0 = evals[-1]
    step_lim = next(iter(e0["per_episode"].values()))["step_lim"]
    micro = int((a.run_dir / "MICRO_BATCH").read_text()) if (a.run_dir / "MICRO_BATCH").exists() else 8
    readme = README.format(task=e0["task"], dataset=tc["dataset"]["repo_id"], name=repo.split("/")[-1],
                           step=int(a.step), steps=tc["steps"], micro=micro, table="\n".join(rows),
                           episodes=e0["episodes"], step_lim=step_lim, text=e0["text"])
    api.create_repo(repo, repo_type="model", private=not a.public, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(pm),
                      commit_message=f"{tc['job_name']} step {a.step}")
    api.upload_file(repo_id=repo, repo_type="model", path_or_fileobj=readme.encode(), path_in_repo="README.md",
                    commit_message="README: recipe and RoboTwin success rates")
    cols = [c for c in api.list_collections(owner=me, limit=100) if c.title == a.collection]
    if len(cols) != 1:
        raise SystemExit(f"{len(cols)} collections titled {a.collection!r} for {me}; uploaded {repo} but not added")
    api.add_collection_item(cols[0].slug, item_id=repo, item_type="model", exists_ok=True)
    print(f"[upload_hf] https://huggingface.co/{repo} (private={not a.public}) added to {cols[0].slug}")


if __name__ == "__main__":
    main()
