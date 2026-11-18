#!/usr/bin/env python3
"""Upload the two rollout datasets of robotwin/record_rollouts.py to the Hub and add them to the RoboTwin collection.

    python robotwin/upload_rollouts.py --root $DATA_ROOT --name robotwin2_open_laptop_224x224_mtdit_flow_20k [--public]

Pushes <root>/<name>_success and <root>/<name>_failure with LeRobotDataset.push_to_hub (codebase-version tag, dataset
card) to <token owner>/<name>_{success,failure}, private unless --public, then adds both to the collection titled
--collection (default "RoboTwin") of the token owner. meta/rollout_info.json (prior, seeds, counts, hangs) goes along.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--collection", default="RoboTwin")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    from lerobot.datasets import LeRobotDataset

    api = HfApi()
    me = api.whoami()["name"]
    repos = []
    for outcome in ("success", "failure"):
        root = a.root / f"{a.name}_{outcome}"
        info = json.loads((root / "meta/rollout_info.json").read_text())
        repo = f"{me}/{a.name}_{outcome}"
        ds = LeRobotDataset(repo, root=root)
        assert ds.num_episodes == info["counts"][outcome], (ds.num_episodes, info["counts"])
        ds.push_to_hub(private=not a.public, tags=["lerobot", "robotwin2", info["task"], "v3.0", "rollout", outcome, "multi_task_dit"],
                       upload_large_folder=True)
        local = {str(f.relative_to(root)) for f in root.rglob("*") if f.is_file() and "images" not in f.relative_to(root).parts}
        stale = [f for f in api.list_repo_files(repo, repo_type="dataset")
                 if f not in local and f not in (".gitattributes", "README.md")]
        if stale:   # files of an earlier upload that the local dataset no longer has (a re-recording)
            api.delete_files(repo, delete_patterns=stale, repo_type="dataset",
                             commit_message="remove files of the previous recording")
        print(f"[upload_rollouts] {repo}: {ds.num_episodes} episodes, {ds.num_frames} frames (private={not a.public})"
              f"{f'; removed {len(stale)} stale file(s)' if stale else ''}", flush=True)
        repos.append(repo)
    cols = [c for c in api.list_collections(owner=me, limit=100) if c.title == a.collection]
    if len(cols) != 1:
        raise SystemExit(f"{len(cols)} collections titled {a.collection!r}; uploaded {repos} but did not add them")
    for repo in repos:
        api.add_collection_item(cols[0].slug, item_id=repo, item_type="dataset", exists_ok=True)
    print(f"[upload_rollouts] added {repos} to {cols[0].slug}", flush=True)


if __name__ == "__main__":
    main()
