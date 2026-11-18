#!/usr/bin/env python3
"""Success rate of one LeRobot checkpoint on a RoboTwin 2.0 task, with RoboTwin's evaluation protocol.

    python robotwin/eval_ckpt.py --ckpt <run>/checkpoints/<step>/pretrained_model --task open_laptop --out <json>
           [--episodes 100] [--workers 2] [--videos 2] [--device cuda]

PROTOCOL (scripts/eval_policy_xpolicylab.py at RoboTwin ea8b2112, the commit the dataset was converted with):
  task config demo_clean (the data's), eval_mode on; test seeds from 100000 * (1 + 0) = 100000 upward; a seed counts
  only if RoboTwin's expert solves it (setup_demo -> play_once -> plan_success and check_success); the first
  --episodes such seeds are the episodes; each runs until eval_success or take_action_cnt == step_lim
  (env_cfg/task_config/_eval_step_limit.yml: open_laptop 700); success = eval_success (check_success() after every
  simulator step of take_action). A seed whose rollout setup is unstable is skipped, as in RoboTwin.
DIFFERENCES, all deliberate:
  - the expert check depends on the seed only, never on the policy: it is run once per task and kept in
    --seed-cache, so every checkpoint is scored on the SAME seeds (RoboTwin re-runs it per evaluation; cuRobo's GPU
    planning can make a borderline seed flip between runs);
  - the instruction is the dataset's single training sentence (meta/tasks.parquet of the checkpoint's dataset,
    "Use one arm to open the laptop." for open_laptop), not a sampled RoboTwin episode instruction: the policy was
    trained on that one sentence, so a sampled one would test language generalisation, not the task;
  - --workers simulators run in parallel; seeds are handed out in increasing order and every started seed is
    finished, so the episode set is exactly the sequential one. The policy is one model on --device whose
    observation/action queues are swapped per simulator; flow-matching noise is drawn from torch's global RNG in
    arrival order, so a re-run is not bit-identical.
The policy acts as in lerobot_eval: select_action every step (2-frame history, a 32-step plan of which 24 actions are
executed), images float [0, 1], the checkpoint's own pre/post-processors (normaliser, CLIP tokenizer).
The simulator runs in RoboTwin's own conda env (robotwin/sim_worker.py); this file never imports RoboTwin.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEFAULT_ROBOTWIN_ROOT = HERE.parents[1] / "third_party" / "RoboTwin"
DEFAULT_ROBOTWIN_PY = Path.home() / "miniconda" / "envs" / "robotwin" / "bin" / "python"
ST_SEED = 100000


def atomic_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def train_text(ckpt: Path) -> str:
    import pandas as pd

    tc = json.loads((ckpt / "train_config.json").read_text())
    root = Path(tc["dataset"]["root"])
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    names = list(tasks.index) if "task" not in tasks.columns else list(tasks["task"])
    if len(names) != 1:
        raise SystemExit(f"{root}: {len(names)} tasks in meta/tasks.parquet; pass --text")
    return str(names[0])


# Reply timeouts (s). RoboTwin's ray-traced renderer occasionally blocks forever inside the driver on this host (no Xid,
# ~once per 10-20 sim-minutes); a hung simulator is killed, respawned and its episode rerun (SimHung).
SIM_TIMEOUT = {"check": 900, "start": 300, "step": 120, "chunk": 300, "end": 120, "quit": 60}


class SimHung(Exception):
    pass


class Sims:
    """--workers RoboTwin processes, each behind one connection."""

    def __init__(self, n: int, task: str, robotwin_root: Path, robotwin_py: Path, log_dir: Path, gpu: str | None):
        self.tmp = tempfile.mkdtemp(prefix="rtw_")
        address = os.path.join(self.tmp, "sock")
        key = secrets.token_hex(16)
        self.listener = Listener(address, family="AF_UNIX", authkey=key.encode())
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env.update(PYTHONNOUSERSITE="1", SIM_WORKER_AUTHKEY=key, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        log_dir.mkdir(parents=True, exist_ok=True)
        self.cmd = [str(robotwin_py), str(HERE / "sim_worker.py"), "--address", address, "--task", task]
        self.root, self.env, self.log_dir = str(robotwin_root), env, log_dir
        self.spawn_lock = threading.Lock()
        self.procs, self.logs, self.conns = [None] * n, [None] * n, [None] * n
        self.restarts = 0
        for i in range(n):
            self._spawn(i)

    def _spawn(self, i: int) -> None:
        with self.spawn_lock:   # one pending connect at a time, so accept() returns worker i's connection
            if self.logs[i] is None:
                self.logs[i] = open(self.log_dir / f"sim_worker_{i}.log", "w")
            self.procs[i] = subprocess.Popen(self.cmd, cwd=self.root, env=self.env, stdout=self.logs[i],
                                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            c = self.listener.accept()
            hello = c.recv()
            assert hello.get("ready"), hello
            self.conns[i] = c

    def restart(self, i: int) -> None:
        self.procs[i].kill()
        self.procs[i].wait()
        self.conns[i].close()
        self.logs[i].write(f"\n===== killed by eval_ckpt (hung) at {time.strftime('%F %T')}; respawning =====\n")
        self.logs[i].flush()
        self.restarts += 1
        self._spawn(i)

    def call(self, i: int, **msg) -> dict:
        self.conns[i].send(msg)
        timeout = SIM_TIMEOUT.get(msg.get("cmd"), 300)
        if not self.conns[i].poll(timeout):   # a hung renderer would otherwise block the eval forever
            raise SimHung(f"sim {i}: no reply to {msg.get('cmd')!r} in {timeout} s")
        r = self.conns[i].recv()
        if not r.get("ok", False) and "error" in r:
            raise RuntimeError(f"sim {i}: {r['error']}")
        return r

    def close(self) -> None:
        for i, c in enumerate(self.conns):
            try:
                c.send({"cmd": "quit"})
                if c.poll(60):
                    c.recv()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
        for log in self.logs:
            log.close()
        self.listener.close()


def ordered_until(n_slots: int, seeds, k: int, run, valid):
    """run(slot, seed) over `seeds` in increasing order on n_slots threads until k valid results are done; every
    started seed is finished, so the started seeds are a prefix and the first k valid ones are the sequential set."""
    lock = threading.Lock()
    it = iter(seeds)
    results: dict[int, dict] = {}
    errors: list[BaseException] = []

    def loop(slot):
        while True:
            with lock:
                if errors or sum(1 for r in results.values() if valid(r)) >= k:
                    return
                seed = next(it, None)
            if seed is None:
                return
            try:
                r = run(slot, seed)
            except BaseException as e:  # noqa: BLE001  (re-raised below, after every thread stopped)
                with lock:
                    errors.append(e)
                return
            with lock:
                results[seed] = r

    threads = [threading.Thread(target=loop, args=(s,), daemon=True) for s in range(n_slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    chosen = [s for s in sorted(results) if valid(results[s])][:k]
    return chosen, results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, type=Path, help="checkpoints/<step>/pretrained_model")
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--videos", type=int, default=2, help="record cam_high of the first N episodes (by seed)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--text", default=None, help="instruction; default: the dataset's single training task")
    ap.add_argument("--seed-cache", type=Path, default=None,
                    help="expert-check results [<out dir>/<task>_demo_clean_expert_check.json]")
    ap.add_argument("--max-seed-attempts", type=int, default=2000)
    ap.add_argument("--robotwin-root", type=Path, default=DEFAULT_ROBOTWIN_ROOT)
    ap.add_argument("--robotwin-python", type=Path, default=DEFAULT_ROBOTWIN_PY)
    ap.add_argument("--torch-seed", type=int, default=0)
    a = ap.parse_args()

    ckpt = a.ckpt.resolve()
    step = ckpt.parent.name
    text = a.text or train_text(ckpt)
    cache_path = a.seed_cache or a.out.parent / f"{a.task}_demo_clean_expert_check.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {"st_seed": ST_SEED, "checked": {}}
    assert cache["st_seed"] == ST_SEED
    t0 = time.time()
    torch.manual_seed(a.torch_seed)

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    cfg.pretrained_path, cfg.device = str(ckpt), a.device
    policy = get_policy_class(cfg.type).from_pretrained(str(ckpt), config=cfg).to(a.device).eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(ckpt),
                                         preprocessor_overrides={"device_processor": {"device": a.device}})
    cams = [k.split(".")[-1] for k in cfg.image_features]
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    sims = Sims(a.workers, a.task, a.robotwin_root.resolve(), a.robotwin_python, a.out.parent / "logs" / step, gpu)
    print(f"[eval] {ckpt} | {a.task} | text={text!r} | cams={cams} | workers={a.workers}", flush=True)

    try:
        # ---- phase 1: the first episodes(+slack) expert-feasible seeds, cached -------------------------------
        cache_lock = threading.Lock()

        def check(slot, seed):
            key = str(seed)
            if key in cache["checked"]:
                return cache["checked"][key]
            r = sims.call(slot, cmd="check", seed=seed)
            rec = {"feasible": bool(r["feasible"]), **({"reason": r["reason"]} if "reason" in r else {})}
            with cache_lock:
                cache["checked"][key] = rec
                atomic_write(cache_path, cache)
            return rec

        need = a.episodes + 20   # slack for seeds whose rollout setup is unstable
        feasible, _ = ordered_until(a.workers, range(ST_SEED, ST_SEED + a.max_seed_attempts), need, check,
                                    lambda r: r["feasible"])
        if len(feasible) < a.episodes:
            raise SystemExit(f"[eval] only {len(feasible)} feasible seeds in {a.max_seed_attempts} (see {cache_path})")
        print(f"[eval] {len(feasible)} feasible seeds, {feasible[0]}..{feasible[-1]} "
              f"({sum(1 for s in cache['checked'] if int(s) <= feasible[-1])} checked)", flush=True)

        # ---- phase 2: rollouts ------------------------------------------------------------------------------
        gpu_lock = threading.Lock()
        n_ended = [0] * a.workers
        video_seeds = set(feasible[: a.videos])
        clear_cache_freq = 5   # demo_clean.yml clear_cache_freq

        def act(queues, obs):
            batch = {f"observation.images.{c}": torch.from_numpy(obs["images"][c]).permute(2, 0, 1)[None].float() / 255
                     for c in cams}
            batch["observation.state"] = torch.from_numpy(obs["state"])[None]
            batch["task"] = [text]
            with gpu_lock, torch.inference_mode():
                policy._queues = queues
                action = post(policy.select_action(pre(batch)))
                return policy._queues, action.detach().float().cpu().numpy().reshape(-1)

        hangs = []

        def rollout(slot, seed):
            for attempt in range(3):
                try:
                    return rollout_once(slot, seed)
                except SimHung as e:
                    hangs.append({"seed": int(seed), "attempt": attempt, "error": str(e), "time": time.strftime("%F %T")})
                    print(f"[eval] seed {seed}: {e}; respawning sim {slot} and rerunning the episode", flush=True)
                    sims.restart(slot)
                    n_ended[slot] = 0
            return {"valid": False, "reason": "simulator hung 3 times"}

        def rollout_once(slot, seed):
            r = sims.call(slot, cmd="start", seed=seed, ep=n_ended[slot])
            if not r["ok"]:
                return {"valid": False, "reason": r.get("reason")}
            obs, step_lim = r["obs"], r["step_lim"]
            with gpu_lock:
                policy.reset()
                queues = policy._queues
            frames = [obs["images"]["cam_high"]] if seed in video_seeds else None
            success, t, err = False, 0, None
            try:
                while True:
                    queues, action = act(queues, obs)
                    s = sims.call(slot, cmd="step", action=action)
                    obs, success, t = s["obs"], s["success"], s["t"]
                    if frames is not None:
                        frames.append(obs["images"]["cam_high"])
                    if s["done"]:
                        break
            except RuntimeError as e:     # a simulator error mid-rollout counts as a failure (RoboTwin: same)
                err = str(e)[-2000:]
            n_ended[slot] += 1
            sims.call(slot, cmd="end", clear_cache=(n_ended[slot] % clear_cache_freq == 0))
            if err is not None and t == 0:
                return {"valid": False, "reason": f"env error before first action: {err[-300:]}"}
            if frames is not None:
                import imageio.v2 as imageio

                vdir = a.out.parent / "videos" / step
                vdir.mkdir(parents=True, exist_ok=True)
                imageio.mimwrite(vdir / f"seed{seed}_{'success' if success else 'fail'}.mp4", frames, fps=15,
                                 macro_block_size=1)
            print(f"[eval] seed {seed}: {'SUCCESS' if success else 'fail'} in {t}/{step_lim} actions"
                  + (f" (error: {err.splitlines()[-1]})" if err else ""), flush=True)
            return {"valid": True, "success": bool(success), "actions": int(t), "step_lim": int(step_lim),
                    **({"error": err} if err else {})}

        chosen, results = ordered_until(a.workers, feasible, a.episodes, rollout, lambda r: r["valid"])
    finally:
        sims.close()

    if len(chosen) < a.episodes:
        raise SystemExit(f"only {len(chosen)} valid episodes (feasible seeds exhausted); raise --max-seed-attempts")
    succ = [results[s]["success"] for s in chosen]
    out = {
        "ckpt": str(ckpt), "step": int(step) if step.isdigit() else step, "task": a.task, "task_config": "demo_clean",
        "text": text, "episodes": len(chosen), "successes": int(sum(succ)),
        "success_rate": 100.0 * sum(succ) / len(chosen),
        "avg_actions": float(np.mean([results[s]["actions"] for s in chosen])),
        "seeds": chosen, "per_episode": {str(s): results[s] for s in chosen},
        "skipped_rollout_seeds": {str(s): r["reason"] for s, r in results.items() if not r["valid"]},
        "protocol": "RoboTwin eval_policy_xpolicylab @ea8b2112: demo_clean, seeds 100000+, expert-checked "
                    "(cached), step_lim from _eval_step_limit.yml, success = eval_success; training instruction",
        "renderer": f"ray tracing, denoiser {os.environ.get('RTW_DENOISER', 'optix')}", "sim_hangs": hangs,
        "workers": a.workers, "device": a.device, "wall_s": round(time.time() - t0, 1),
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    atomic_write(a.out, out)
    print(f"[eval] {a.task} step {step}: {out['successes']}/{out['episodes']} = {out['success_rate']:.1f}% "
          f"({out['wall_s']:.0f} s) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
