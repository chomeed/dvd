#!/usr/bin/env python3
"""Record rollouts of a RoboTwin MT-DiT checkpoint (the frozen prior) as two LeRobot v3 datasets, one per outcome:
the world-model / V training data D_off (the RoboTwin counterpart of rl/online_rl_mimicgen/record_rollouts.py).

    python robotwin/record_rollouts.py --ckpt <run>/checkpoints/<step>/pretrained_model --task open_laptop \\
        --output-root $DATA_ROOT --repo-prefix chomeed/robotwin2_open_laptop_224x224_mtdit_flow_20k \\
        [--successes 50] [--failures 50] [--workers 2] [--seed-cache <json>] [--overwrite]

Writes <output-root>/<prefix name>_success and _failure. Schema, fps (15) and task string are the demo dataset's
(--dataset, default the checkpoint's training set): 4 cameras at 224x224 (cam_high, cam_left_wrist, cam_right_wrist,
cam_front), observation.state (14 joints), action (the 14-D joint target sent to the simulator), aux.endpose (16),
reward / success (RoboTwin's eval_success after the step), done / is_last (last frame), is_terminal (success),
is_first, source_demo_index and env_seed (= the RoboTwin seed). Frame t holds the observation BEFORE action t, as in
the demos. meta/rollout_info.json lists every kept episode with its seed, and the run's settings.

Episodes: the expert-feasible test seeds from 100000 upward (the eval's --seed-cache, extended as needed), handed out
in order to --workers simulators; each episode is run exactly as robotwin/eval_ckpt.py runs it (same policy queries,
step limit, success test, renderer). An episode is kept if its outcome's quota is not yet full; a hung simulator is
respawned and the episode rerun; an episode with a simulator error is dropped. Policy noise is not seeded per episode.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ckpt import (DEFAULT_ROBOTWIN_PY, DEFAULT_ROBOTWIN_ROOT, ST_SEED, Sims, SimHung,  # noqa: E402
                       atomic_write, train_text)

CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist", "cam_front")


def build_features(dataset_root: Path) -> tuple[dict, int, str]:
    from lerobot.utils.constants import DEFAULT_FEATURES

    info = json.loads((dataset_root / "meta/info.json").read_text())
    feats = {}
    for k, spec in info["features"].items():
        if k in DEFAULT_FEATURES:
            continue
        spec = dict(spec)
        spec.pop("info", None)
        feats[k] = spec
    return feats, int(info["fps"]), info.get("robot_type") or "aloha-agilex"


def verify_videos(root: Path) -> None:
    """Every camera's per-episode video span must equal the episode length, contiguous from 0, and every video file
    must hold exactly the frames its episodes claim (decoded count). Raises on any mismatch."""
    import glob

    import av
    import pyarrow.parquet as pq

    import pandas as pd

    ep = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))])
    ep = ep.sort_values("episode_index")
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    for cam in CAMS:
        k = f"videos/observation.images.{cam}"
        span = np.round((ep[f"{k}/to_timestamp"] - ep[f"{k}/from_timestamp"]).to_numpy() * fps).astype(int)
        bad = np.flatnonzero(span != ep["length"].to_numpy())
        if len(bad):
            raise SystemExit(f"{root.name} {cam}: episodes {bad.tolist()} span {span[bad].tolist()} frames, "
                             f"length {ep['length'].to_numpy()[bad].tolist()}")
        for (chunk, file), g in ep.groupby([f"{k}/chunk_index", f"{k}/file_index"]):
            path = root / info["video_path"].format(video_key=f"observation.images.{cam}", chunk_index=chunk,
                                                    file_index=file)
            n = sum(1 for _ in av.open(str(path)).decode(video=0))
            want = int(round(g[f"{k}/to_timestamp"].max() * fps))
            if n != want:
                raise SystemExit(f"{path}: {n} decoded frames, its episodes end at frame {want}")
    print(f"[record] {root.name}: videos verified ({len(ep)} episodes x {len(CAMS)} cameras)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--task", required=True)
    ap.add_argument("--output-root", required=True, type=Path)
    ap.add_argument("--repo-prefix", required=True)
    ap.add_argument("--dataset", type=Path, default=None, help="demo dataset root (schema, fps, task string)")
    ap.add_argument("--successes", type=int, default=50)
    ap.add_argument("--failures", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed-cache", type=Path, required=True)
    ap.add_argument("--max-episodes", type=int, default=1000, help="cap on attempted rollouts")
    ap.add_argument("--robotwin-root", type=Path, default=DEFAULT_ROBOTWIN_ROOT)
    ap.add_argument("--robotwin-python", type=Path, default=DEFAULT_ROBOTWIN_PY)
    ap.add_argument("--torch-seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    ckpt = a.ckpt.resolve()
    tc = json.loads((ckpt / "train_config.json").read_text())
    ds_root = a.dataset or Path(tc["dataset"]["root"] or "")
    if not (ds_root / "meta/info.json").exists():
        raise SystemExit(f"demo dataset not found at {ds_root!s}; pass --dataset")
    features, fps, robot_type = build_features(ds_root)
    text = train_text(ckpt)
    quotas = {"success": a.successes, "failure": a.failures}
    name = a.repo_prefix.split("/")[-1]
    roots = {o: a.output_root / f"{name}_{o}" for o in quotas}
    for r in roots.values():
        if r.exists():
            if not a.overwrite:
                raise SystemExit(f"{r} exists; pass --overwrite to replace it")
            shutil.rmtree(r)
    cache = json.loads(a.seed_cache.read_text()) if a.seed_cache.exists() else {"st_seed": ST_SEED, "checked": {}}
    assert cache["st_seed"] == ST_SEED
    torch.manual_seed(a.torch_seed)
    t0 = time.time()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    cfg.pretrained_path, cfg.device = str(ckpt), a.device
    policy = get_policy_class(cfg.type).from_pretrained(str(ckpt), config=cfg).to(a.device).eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(ckpt),
                                         preprocessor_overrides={"device_processor": {"device": a.device}})
    cams = [k.split(".")[-1] for k in cfg.image_features]
    assert set(cams) == set(CAMS), cams
    datasets = {o: LeRobotDataset.create(repo_id=f"{a.repo_prefix}_{o}", fps=fps, features=features, root=roots[o],
                                         robot_type=robot_type, use_videos=True, image_writer_processes=0,
                                         image_writer_threads=4, streaming_encoding=False)
                # NOT streaming: LeRobot's streaming encoder dropped one cam_front frame inside an episode of the first
                # recording (meta then spans 699 frames for a 700-frame episode); save_episode encodes from the saved
                # frames instead, and verify_videos() below checks every camera of every episode.
                for o in quotas}
    sims = Sims(a.workers, a.task, a.robotwin_root.resolve(), a.robotwin_python,
                a.output_root / f"{name}_record_logs", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print(f"[record] {ckpt} | {a.task} | text={text!r} | quotas {quotas} | workers={a.workers}", flush=True)

    lock, gpu_lock, write_lock, cache_lock = (threading.Lock() for _ in range(4))
    counts = dict.fromkeys(quotas, 0)
    kept: dict[str, list] = {o: [] for o in quotas}
    log: list[dict] = []
    errors: list[BaseException] = []
    next_seed = [ST_SEED]
    n_ended = [0] * a.workers
    hangs: list[dict] = []

    def full() -> bool:
        return all(counts[o] >= quotas[o] for o in quotas)

    def feasible(slot, seed) -> bool:
        key = str(seed)
        if key not in cache["checked"]:
            r = sims.call(slot, cmd="check", seed=seed)
            with cache_lock:
                cache["checked"][key] = {"feasible": bool(r["feasible"]), **({"reason": r["reason"]} if "reason" in r else {})}
                atomic_write(a.seed_cache, cache)
        return cache["checked"][key]["feasible"]

    def act(queues, obs):
        batch = {f"observation.images.{c}": torch.from_numpy(obs["images"][c]).permute(2, 0, 1)[None].float() / 255
                 for c in cams}
        batch["observation.state"] = torch.from_numpy(obs["state"])[None]
        batch["task"] = [text]
        with gpu_lock, torch.inference_mode():
            policy._queues = queues
            action = post(policy.select_action(pre(batch)))
            return policy._queues, action.detach().float().cpu().numpy().reshape(-1).astype(np.float32)

    def episode(slot, seed):
        """(frames, success) or None if the simulator failed; raises SimHung."""
        r = sims.call(slot, cmd="start", seed=seed, ep=n_ended[slot])
        if not r["ok"]:
            return None
        obs, step_lim = r["obs"], r["step_lim"]
        with gpu_lock:
            policy.reset()
            queues = policy._queues
        steps, success = [], False
        try:
            while True:
                queues, action = act(queues, obs)
                s = sims.call(slot, cmd="step", action=action)
                steps.append((obs, action, bool(s["success"])))
                obs, success = s["obs"], bool(s["success"])
                if s["done"]:
                    break
        except RuntimeError as e:
            print(f"[record] seed {seed}: simulator error, dropped: {str(e).splitlines()[-1]}", flush=True)
            steps = None
        n_ended[slot] += 1
        sims.call(slot, cmd="end", clear_cache=(n_ended[slot] % 5 == 0))
        if steps is None:
            return None
        last = len(steps) - 1
        frames = []
        for t, (o, action, succ) in enumerate(steps):
            f = {"task": text, "action": action, "observation.state": o["state"].astype(np.float32),
                 "aux.endpose": o["endpose"].astype(np.float32),
                 "reward": np.asarray([float(succ)], np.float32), "success": np.asarray([succ]),
                 "done": np.asarray([t == last]), "is_first": np.asarray([t == 0]), "is_last": np.asarray([t == last]),
                 "is_terminal": np.asarray([succ]), "source_demo_index": np.asarray([seed], np.int64),
                 "env_seed": np.asarray([seed], np.int64)}
            for c in CAMS:
                f[f"observation.images.{c}"] = o["images"][c]
            frames.append(f)
        return frames, success, step_lim

    def loop(slot):
        while True:
            with lock:
                if errors or full() or next_seed[0] >= ST_SEED + a.max_episodes * 3 or len(log) >= a.max_episodes:
                    return
                seed = next_seed[0]
                next_seed[0] += 1
            try:
                if not feasible(slot, seed):
                    continue
                res = None
                for attempt in range(3):
                    try:
                        res = episode(slot, seed)
                        break
                    except SimHung as e:
                        hangs.append({"seed": seed, "attempt": attempt, "error": str(e), "time": time.strftime("%F %T")})
                        print(f"[record] seed {seed}: {e}; respawning sim {slot}", flush=True)
                        sims.restart(slot)
                        n_ended[slot] = 0
                if res is None:
                    with lock:
                        log.append({"seed": seed, "outcome": "dropped"})
                    continue
                frames, success, step_lim = res
                outcome = "success" if success else "failure"
                with write_lock:
                    keep = counts[outcome] < quotas[outcome]
                    if keep:
                        ds = datasets[outcome]
                        for f in frames:
                            ds.add_frame(f)
                        ds.save_episode()
                        kept[outcome].append({"episode_index": counts[outcome], "seed": seed, "length": len(frames)})
                        counts[outcome] += 1
                    with lock:
                        log.append({"seed": seed, "outcome": outcome, "length": len(frames), "kept": keep})
                print(f"[record] seed {seed}: {outcome} in {len(frames)}/{step_lim} {'kept' if keep else 'dropped'} | "
                      f"success {counts['success']}/{quotas['success']} failure {counts['failure']}/{quotas['failure']}"
                      f" | {len(log)} attempted, {(time.time() - t0) / 60:.1f} min", flush=True)
            except BaseException as e:  # noqa: BLE001
                with lock:
                    errors.append(e)
                return

    threads = [threading.Thread(target=loop, args=(s,), daemon=True) for s in range(a.workers)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sims.close()
    for o, ds in datasets.items():
        ds.finalize()
        verify_videos(roots[o])
    summary = {"checkpoint": str(ckpt), "task": a.task, "task_config": "demo_clean", "text": text,
               "seed_start": ST_SEED, "quotas": quotas, "counts": counts, "episodes_attempted": len(log),
               "attempts": log, "sim_hangs": hangs, "workers": a.workers,
               "renderer": f"ray tracing, denoiser {os.environ.get('RTW_DENOISER', 'optix')}",
               "wall_s": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for o in quotas:
        (roots[o] / "meta/rollout_info.json").write_text(json.dumps(dict(summary, outcome=o, episodes=kept[o]), indent=1))
    print(json.dumps({k: summary[k] for k in ("counts", "episodes_attempted", "wall_s")}), flush=True)
    if errors:
        raise errors[0]
    if not full():
        raise SystemExit(f"quotas not met: {counts} of {quotas}")


if __name__ == "__main__":
    main()
