#!/usr/bin/env python3
"""Download the released models and the demonstration datasets to the paths configs/tasks.sh expects.

    bash scripts/fetch_assets.sh [--task TASK ...] [--tier eval|train|offline] [--with GROUPS] [--dry-run | --check [--sha256]]
    python scripts/fetch_assets.py ...        # the same, after `source scripts/env.sh` and with HF_HUB_OFFLINE unset

Everything of a task is in ONE public repository, https://huggingface.co/chomeed/<benchmark>_<task>
(dvd_mimicgen_square_d0, dvd_mimicgen_square_d1, dvd_mimicgen_threading_d0, dvd_mimicgen_hammer_cleanup_d1, dvd_maniskill3_lift_peg_upright;
the collection: https://huggingface.co/collections/chomeed/dvd-6acf4093c7708d288bf0c223). Each holds
    demos/  base_policy/  rollouts/  dynamics/  value/  robometer/  refined_policies/
This script puts each part where the code looks for it.

What a tier holds (each tier includes the one before it; sizes for all five tasks):

  eval     evaluate the base policy or a checkpoint                                                  about 6.3 GB
           DINOv2-S/14 and CLIP ViT-B/16 (into the Hugging Face cache), meta/ of the demo dataset (state scaler),
           the base policy, the dynamics model(s) and the value models of each task
  train    [default] run online RL                                                                   about 5.5 GB more
           the whole demo dataset. The demo pixel cache (46-86 GB per task) is then built locally:
           bash scripts/build_pixel_cache.sh TASK
  offline  refit dynamics models and value models, retrain base policies (docs/AGENTS.md, section 5.5)       about 1.3 GB more
           the base policy's rollout datasets, the RoboMeter score tables, the base dynamics models that only the
           value-model fits read. MimicGen tasks only

--task     square_d0 square_d1 threading_d0 hammer_cleanup_d1 lift_peg, or all [default]
--with     optional groups, comma-separated; never part of a tier:
             refined     the paper's refined policies (checkpoints after online refinement, with each run's
                         config.json), 0.5 to 3.6 GB per task -> $CKPT_ROOT/refined_policies/; scripts/eval.sh scores one
             robometer   the fine-tuned RoboMeter models, 9.4 GB each. Only configs/extras/*_distill.sh and the
                         offline labelling of rollouts need them
--only / --skip   comma-separated groups: base dataset base_policy dynamics value robometer refined rollouts scores cache
--dry-run  print every item (repository, path in it, target path, size, what is at the target now), download nothing
--check    like --dry-run, but exit 1 unless every published item of the selection is in place with the Hub's file
           names and sizes; --sha256 also hashes every file (LFS files: SHA-256, others: git blob id). Locally built
           items never fail it.
--mirror DIR   take the files of the task repositories from local copies of them, DIR/<repository name>/ (e.g. made
           with `hf download chomeed/dvd_mimicgen_square_d0 --local-dir DIR/dvd_mimicgen_square_d0`) instead of the Hub;
           --mirror-mode link [default] | copy
--namespace    Hugging Face account that hosts the task repositories [HF_NAMESPACE, else the default of scripts/env.sh]
--no-hub   (--dry-run / --check) do not contact the Hub: recorded sizes, existence of the target only

Every item is one of
  folder / file          downloaded: one folder of a repository (renamed to the target directory) or one file.
                         Files already at the target with the Hub's size are not downloaded again; README.md and
                         .gitattributes are left out.
  hf-cache               a public base model, into the Hugging Face cache ($HF_HOME) at the repository's head; the
                         revision the paper's runs used is printed next to it
  build                  made locally by a command of this repository (pixel caches, frame caches); only reported

Every repository is public: no login is needed. Nothing is ever uploaded, and nothing outside the target paths, the
Hugging Face cache and a .fetch_tmp_* staging directory next to each target is written. An interrupted download
resumes on the next call.
Afterwards:  python dev/tests/configs/test_configs.py     (test_installed_assets lists what a run still misses)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TIERS = ("eval", "train", "offline")
GROUPS = ("base", "dataset", "base_policy", "dynamics", "value", "robometer", "refined", "rollouts", "scores", "cache")
OPTIONAL = ("robometer", "refined")                 # never part of a tier: --with
TASK_REVISION = ""                                  # "" = each task repository's head (not pinned yet)
RECORDED = "2026-12-28"

# Per task: what configs/tasks.sh, src/online_rl_mimicgen/common.py (TASKS), pretrain/dinowm/common_ws.py (ROLLOUTS) and
# pretrain/robometer/teachers.sh name. `repo` is the task's repository below the namespace; `hub` is the task's folder
# below $CKPT_ROOT/refined_policies. `demo_rev` is the revision of the dataset repository <namespace>/<demo> that demos/
# is a copy of: the one the base policy was trained on. Sizes are those recorded on RECORDED.
TASKS = {
    "square_d0": dict(
        sim="mimicgen", repo="dvd_mimicgen_square_d0", hub="mimicgen/square_d0", demo="mimicgen_square_d0_224x224",
        prior="square_d0_40k_rs9", step="040000", prior_mb=999.7, wm="150k", wm_base_in_runs=False, seg=False,
        demo_rev="7214ccb9aabdc0bb8c1d3fc7e7907c6c2c4e6f5d",
        demo_mb=714.1, meta_mb=9.8, rollouts="mimicgen_square_d0_224x224_mtdit_flow_40k", success_mb=67.2, failure_mb=165.0,
        robometer={"failure_cut": "robometer-4b-lora-square-d0-seg"},
        refined=("dicerl_dvd", "dicerl_q", "dsrl_dvd", "dsrl_q"), refined_seeds=(43, 44, 45), pixel_gb=46.2, frames_gb=16.9),
    "square_d1": dict(
        sim="mimicgen", repo="dvd_mimicgen_square_d1", hub="mimicgen/square_d1", demo="mimicgen_square_d1_224x224",
        prior="square_d1_45k_statefix", step="045000", prior_mb=996.0, wm="150k", wm_base_in_runs=False, seg=True,
        demo_rev="85ac2ae2a78b1158aef50a9ed5588621244556f6",
        demo_mb=650.9, meta_mb=10.1, rollouts="mimicgen_square_d1_224x224_mtdit_flow_45k", success_mb=79.9, failure_mb=171.6,
        robometer={"full_episodes": "robometer-4b-lora-square-d1", "failure_cut": "robometer-4b-lora-square-d1-seg-c095"},
        refined=("dicerl_dvd", "dicerl_q", "dsrl_dvd", "dsrl_q"), refined_seeds=(43, 44, 45), pixel_gb=45.9, frames_gb=17.6),
    "threading_d0": dict(
        sim="mimicgen", repo="dvd_mimicgen_threading_d0", hub="mimicgen/threading_d0", demo="mimicgen_threading_d0_224x224",
        prior="threading_d0_55k_statefix", step="055000", prior_mb=996.0, wm="168k", wm_base_in_runs=False, seg=True,
        demo_rev="f8d4e7697a8685ba6c98806bba6a99b32dc4f044",
        demo_mb=807.0, meta_mb=12.6, rollouts="mimicgen_threading_d0_224x224_mtdit_flow_55k", success_mb=81.9, failure_mb=149.5,
        robometer={"failure_cut": "robometer-4b-lora-threading-d0-seg", "full_episodes": "robometer-4b-lora-threading-d0"},
        refined=("dicerl_dvd", "dicerl_q", "dsrl_dvd", "dsrl_q"), refined_seeds=(43, 44, 45), pixel_gb=67.6, frames_gb=18.8),
    "hammer_cleanup_d1": dict(
        sim="mimicgen", repo="dvd_mimicgen_hammer_cleanup_d1", hub="mimicgen/hammer_cleanup_d1",
        demo="mimicgen_hammer_cleanup_d1_224x224",
        prior="hammer_cleanup_d1_35k_statefix", step="035000", prior_mb=996.0, wm="217k", wm_base_in_runs=True, seg=False,
        demo_rev="7477bc233b7031f4ebb0022e0fdbc6849510f44d",
        demo_mb=1436.5, meta_mb=11.5, rollouts="mimicgen_hammer_cleanup_d1_224x224_mtdit_flow_35k", success_mb=146.4,
        failure_mb=243.3, robometer={"failure_cut": "robometer-4b-lora-hammer-cleanup-seg"},
        refined=("dicerl_dvd", "dicerl_q", "dsrl_dvd", "dsrl_q"), refined_seeds=(43, 44, 45), pixel_gb=86.4, frames_gb=24.0),
    "lift_peg": dict(
        sim="maniskill3", repo="dvd_maniskill3_lift_peg_upright", hub="maniskill3/lift_peg_upright",
        demo="maniskill3_lift_peg_upright_224x224_robotstate9",
        prior="lift_peg_10k", step="010000", prior_mb=999.7, wm="150k", wm_base_in_runs=False, seg=False,
        demo_rev="8785af7e7373b5756e6d5527951539ea08367e88",
        demo_mb=1892.0, meta_mb=9.0, robometer={"failure_cut": "robometer-4b-lora-lift-peg-seg"},
        refined=("dicerl_dvd", "dicerl_q"), refined_seeds=(43,), pixel_gb=61.7),
}
REFINED_MB = {"dicerl_dvd": 343.5, "dicerl_q": 143.5, "dsrl_dvd": 384.5, "dsrl_q": 328.7}     # one seed
# The base models every run loads by name, with the revision and the files the reference machine's cache holds.
BASE_MODELS = (
    dict(repo="facebook/dinov2-small", rev="ed25f3a31f01632728cabb09d1542f84ab7b0056", mb=88.3,
         files=("config.json", "model.safetensors"), what="DINOv2-S/14 (encoder of the dynamics model and the value model)"),
    dict(repo="openai/clip-vit-base-patch16", rev="57c216476eefef5ab752ec549e440a49ae4ae5f3", mb=602.4,
         files=("config.json", "preprocessor_config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
                "vocab.json", "merges.txt", "special_tokens_map.json"),
         what="CLIP ViT-B/16 (vision and text encoder of every base policy)"),
)
IGNORED = (".gitattributes", "README.md")           # repository housekeeping: not downloaded, not required at a target


@dataclass(frozen=True)
class Item:
    tiers: tuple          # the tiers that include it; () for the optional groups (--with)
    group: str            # one of GROUPS (--only / --skip / --with)
    task: str | None      # None: needed whatever the task
    what: str
    kind: str             # folder | file | hf-cache | build
    root: str             # DATA_ROOT | CKPT_ROOT | CACHE_ROOT | HF_CACHE
    target: str           # path below the root (a directory; kind file: the file)
    repo: str = ""        # a full repository id (the base models), or a task repository's name below the namespace
    revision: str = ""    # "" = the repository's head
    folder: str = ""      # kind folder: the folder in the repository; kind file: the file in the repository
    files: tuple = ()     # kind hf-cache: the files to fetch
    mb: float = 0.0       # size recorded on RECORDED
    note: str = ""        # who needs it; for build: how to make it

    def repo_id(self, namespace: str) -> str:
        return self.repo if "/" in self.repo else f"{namespace}/{self.repo}"


def default_namespace() -> str:
    """HF_NAMESPACE, else the default written in scripts/env.sh (the one place that names the account)."""
    if os.environ.get("HF_NAMESPACE"):
        return os.environ["HF_NAMESPACE"]
    match = re.search(r"^export HF_NAMESPACE=\$\{HF_NAMESPACE:-([\w.-]+)\}", (REPO / "scripts" / "env.sh").read_text(), re.M)
    if not match:
        raise SystemExit("HF_NAMESPACE is not set and scripts/env.sh names no default; pass --namespace")
    return match.group(1)


def roots() -> dict[str, Path]:
    """The asset roots exactly as scripts/env.sh derives them."""
    assets = Path(os.environ.get("ASSET_ROOT", REPO / "assets"))
    return {"DATA_ROOT": Path(os.environ.get("DATA_ROOT", assets / "datasets")),
            "CKPT_ROOT": Path(os.environ.get("CKPT_ROOT", assets / "checkpoints")),
            "CACHE_ROOT": Path(os.environ.get("CACHE_ROOT", assets / "cache")),
            "RUNS_ROOT": Path(os.environ.get("RUNS_ROOT", assets / "runs"))}


def table() -> list[Item]:
    """Every asset, in the order it is fetched."""
    every, train_up, offline = TIERS, TIERS[1:], TIERS[2:]
    out = [Item(every, "base", None, m["what"], "hf-cache", "HF_CACHE", m["repo"], repo=m["repo"], revision=m["rev"],
                files=m["files"], mb=m["mb"], note="read by name at start-up; must be cached before HF_OFFLINE=1")
           for m in BASE_MODELS]
    for task, t in TASKS.items():
        demo, tag = t["demo"], f"ph_conv_{t['wm']}"
        cont = f"{tag}_cont{t['wm']}"
        wm_dir = f"wm/{t['sim']}_{task}_224x224_dinowm"
        v_dir = f"value/v_dino_robometer_pred_progress_{task}_{tag}_mqattn_pv4"
        here = dict(repo=t["repo"], revision=TASK_REVISION)          # everything of a task is in its repository
        out.append(Item(("eval",), "dataset", task, "demo dataset, meta/ only", "folder", "DATA_ROOT", f"{demo}/meta",
                        folder="demos/meta", mb=t["meta_mb"], note="meta/stats.json is the state scaler of every evaluator",
                        **here))
        out.append(Item(train_up, "dataset", task, "demo dataset", "folder", "DATA_ROOT", demo, folder="demos",
                        mb=t["demo_mb"], note="state scaler, demonstrations in the replay, source of the pixel cache", **here))
        out.append(Item(every, "base_policy", task, "base policy", "folder", "CKPT_ROOT",
                        f"priors/{t['prior']}/checkpoints/{t['step']}/pretrained_model", folder="base_policy",
                        mb=t["prior_mb"], note="every run and every evaluation", **here))
        # dynamics models: the continued one is what the runs load; DICE-RL on hammer_cleanup_d1 loads the base one,
        # which is otherwise read by the value-model fits only (offline tier)
        names = [(cont, "DSRL + DVD" if task == "hammer_cleanup_d1" else "DICE-RL + DVD and DSRL + DVD", every)]
        if t["wm_base_in_runs"]:
            names.insert(0, (tag, "DICE-RL + DVD; every value model of the task was fitted through it", every))
        elif t["sim"] == "mimicgen":
            names.append((tag, "every value model of the task was fitted through it; no run loads it", offline))
        for name, user, tiers in names:
            for suffix, mb in ((".pt", 57.6), (".json", 0.002)):
                base = " (base; value-model fits only)" if tiers == offline else ""
                out.append(Item(tiers, "dynamics", task, f"dynamics model {name}{base}{' (config)' if suffix == '.json' else ''}",
                                "file", "CKPT_ROOT", f"{wm_dir}_{name}/wm_dinov2s14_{name}{suffix}",
                                folder=f"dynamics/wm_dinov2s14_{name}{suffix}", mb=mb, note=user, **here))
        seg_user = "DICE-RL + DVD" if t["seg"] else "DICE-RL + DVD and DSRL + DVD"
        out.append(Item(every, "value", task, "value model, RoboMeter progress", "folder", "CKPT_ROOT", v_dir,
                        folder="value/robometer_progress", mb=13.5, note=seg_user, **here))
        if t["seg"]:
            out.append(Item(every, "value", task, "value model, RoboMeter progress (failure-cut labels)", "folder",
                            "CKPT_ROOT", f"{v_dir}_seg", folder="value/robometer_progress_failure_cut",
                            mb=13.5, note="DSRL + DVD", **here))
        out.append(Item(every, "value", task, "value model, Monte Carlo return", "folder", "CKPT_ROOT",
                        f"value/v_dino_mc_return_{task}_{tag}_mqattn_pv4", folder="value/mc_return", mb=13.5,
                        note="VALUE_INIT=mc (value-initialisation ablation)", **here))
        for variant, name in t["robometer"].items():
            out.append(Item((), "robometer", task, f"fine-tuned RoboMeter-4B ({variant})", "folder", "CKPT_ROOT",
                            f"robometer/{name}", folder=f"robometer/{variant}", mb=9442.8,
                            note="configs/extras/*_distill.sh and the offline labelling of rollouts", **here))
        for cell in t["refined"]:
            for seed in t["refined_seeds"]:
                out.append(Item((), "refined", task, f"refined policy {cell}, seed {seed}", "folder", "CKPT_ROOT",
                                f"refined_policies/{t['hub']}/{cell}/seed{seed}", folder=f"refined_policies/{cell}/seed{seed}",
                                mb=REFINED_MB[cell], note="bash scripts/eval.sh <the .pt or .zip in it>", **here))
        out.append(Item(train_up, "cache", task, "demo pixel cache", "build", "CACHE_ROOT",
                        f"pixel_cache/pixel_cache_{demo}_224.npy", mb=t["pixel_gb"] * 1000,
                        note=f"bash scripts/build_pixel_cache.sh {task}   (every run; needs the whole demo dataset)"))
        if t["sim"] != "mimicgen":
            continue                                # the offline pipeline of this repository covers the MimicGen tasks
        for split in ("success", "failure"):
            out.append(Item(offline, "rollouts", task, f"base-policy rollouts, {split} (100 episodes)", "folder", "DATA_ROOT",
                            f"{t['rollouts']}_{split}", folder=f"rollouts/{split}", mb=t[f"{split}_mb"],
                            note="frame cache, dynamics model, value-model fit", **here))
        out.append(Item(offline, "scores", task, "RoboMeter score table", "file", "CKPT_ROOT",
                        f"rm_scores/{task}/predictions.parquet", folder="value/robometer_scores/predictions.parquet", mb=0.13,
                        note="target of the RoboMeter-progress fit, row set of the Monte Carlo fit", **here))
        out.append(Item(offline, "dataset", task, "9-D state copy of the demo dataset (base-policy training only)", "build",
                        "DATA_ROOT", f"{demo}_robotstate9",
                        note=f"TASK={task} STAGE=data bash pretrain/prior/train_prior.sh   (CPU, seconds; needs the whole demo dataset)"))
        out.append(Item(offline, "cache", task, "base-policy rollout frame cache", "build", "CACHE_ROOT",
                        f"wm_frames/{task}_frames_u8.npy", mb=t["frames_gb"] * 1000,
                        note=f"WS_TASK={task} python pretrain/dinowm/build_cache.py   (about 30 s; needs both rollout datasets)"))
    out.append(Item(train_up, "cache", None, "DSRL demo stores (0.6-1.2 GB per task)", "build", "CACHE_ROOT", "dsrl_demo_store",
                    note="(nothing to run) the first DSRL run of a task builds its store in about 20 min; ahead of time: "
                         "python -m online_rl_mimicgen.baselines.build_demo_store. Stores are not portable between machines"))
    return out


def select(tier: str, tasks: list[str], only: set[str], skip: set[str], extra: set[str] = frozenset()) -> list[Item]:
    """The items of a tier, plus the optional groups named in `extra` (--with) or in `only`."""
    asked = set(extra) | (set(only) & set(OPTIONAL))
    return [item for item in table()
            if (tier in item.tiers or (not item.tiers and item.group in asked))
            and (item.task is None or item.task in tasks)
            and (not only or item.group in only) and item.group not in skip]


# ---------------------------------------------------------------------------------------------------------------- Hub
class Hub:
    """Read-only access to the Hub: file listings (cached per repository) and downloads."""

    def __init__(self, namespace: str, workers: int):
        from huggingface_hub import HfApi
        self.api, self.namespace, self.workers = HfApi(), namespace, workers
        self._listings: dict = {}
        self.warnings: list[str] = []
        try:
            self.user = self.api.whoami()["name"]
        except Exception:                                   # no token, or no network: public repositories still work
            self.user = None

    def listing(self, item: Item) -> tuple[str, dict[str, tuple[int, str | None, str | None]]]:
        """(commit, {path in the repository: (size, lfs sha256 or None, git blob id or None)}) at the item's revision."""
        from huggingface_hub.errors import RevisionNotFoundError
        repo_id = item.repo_id(self.namespace)
        revision = None if item.kind == "hf-cache" else (item.revision or None)
        key = (repo_id, revision)
        if key not in self._listings:
            try:
                info = self.api.model_info(repo_id, revision=revision, files_metadata=True)
            except RevisionNotFoundError:
                self.warnings.append(f"{repo_id}: the recorded revision {revision[:12]} is not in this repository; its "
                                     f"current head is used")
                info = self.api.model_info(repo_id, files_metadata=True)
            files = {s.rfilename: (int(s.size or 0), getattr(s.lfs, "sha256", None) if s.lfs else None, s.blob_id)
                     for s in info.siblings}
            self._listings[key] = (info.sha, files)
        return self._listings[key]

    def files(self, item: Item) -> tuple[str, dict[str, tuple]]:
        """(revision, {path RELATIVE TO THE TARGET: (repository path, size, sha256, blob id)}) of what an item holds."""
        sha, listing = self.listing(item)
        return sha, pick(item, listing)

    def download(self, item: Item, sha: str, wanted: dict[str, tuple], target: Path) -> None:
        """Fetch `wanted` ({relative path: (repository path, ...)}) into a staging directory, then move it to the target."""
        from huggingface_hub import snapshot_download
        stage = target.parent / f".fetch_tmp_{target.name or 'file'}"
        stage.mkdir(parents=True, exist_ok=True)
        snapshot_download(item.repo_id(self.namespace), revision=sha,
                          allow_patterns=[source for source, *_ in wanted.values()], local_dir=stage,
                          max_workers=self.workers)
        for relative, (source, *_) in wanted.items():
            final = target / relative if relative else target
            final.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stage / source), str(final))
        shutil.rmtree(stage, ignore_errors=True)

    def cache_model(self, item: Item) -> str:
        """A base model into the Hugging Face cache at its head (so that it is found by name offline); returns the revision."""
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(item.repo, allow_patterns=list(item.files), max_workers=self.workers)).name


class Mirror:
    """Local copies of the task repositories (--mirror DIR: DIR/<repository name>/), with the interface of Hub."""

    def __init__(self, directory: Path, mode: str):
        self.directory, self.mode = directory.resolve(), mode
        if not self.directory.is_dir():
            raise SystemExit(f"--mirror {directory} is not a directory")
        self.repos = {t["repo"] for t in TASKS.values() if (self.directory / t["repo"]).is_dir()}
        if not self.repos:
            raise SystemExit(f"--mirror {directory} holds no copy of a task repository "
                             f"(expected a folder such as {directory}/{next(iter(TASKS.values()))['repo']})")
        self._listings: dict = {}

    def holds(self, item: Item) -> bool:
        return item.kind in ("folder", "file") and item.repo in self.repos

    def files(self, item: Item) -> tuple[str, dict[str, tuple]]:
        if item.repo not in self._listings:
            root, listing = self.directory / item.repo, {}
            for path in sorted(root.rglob("*")):
                relative = path.relative_to(root)
                if path.is_file() and not any(part.startswith(".") for part in relative.parts):
                    listing[relative.as_posix()] = (path.stat().st_size, None, None)
            self._listings[item.repo] = listing
        return "mirror", pick(item, self._listings[item.repo])

    def download(self, item: Item, sha: str, wanted: dict[str, tuple], target: Path) -> None:
        for relative, (source, *_) in wanted.items():
            final = target / relative if relative else target
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.is_symlink() or final.exists():
                final.unlink()
            origin = (self.directory / item.repo / source).resolve()
            if self.mode == "copy":
                shutil.copy2(origin, final)
            else:
                final.symlink_to(origin)


def pick(item: Item, listing: dict[str, tuple]) -> dict[str, tuple]:
    """{path RELATIVE TO THE TARGET: (repository path, size, sha256, blob id)} of an item, out of a repository listing."""
    out = {}
    for path, (size, lfs, blob) in listing.items():
        if Path(path).name in IGNORED:
            continue
        if item.kind == "folder" and path.startswith(item.folder + "/"):
            out[path[len(item.folder) + 1:]] = (path, size, lfs, blob)
        elif item.kind == "file" and path == item.folder:
            out[""] = (path, size, lfs, blob)
        elif item.kind == "hf-cache" and path in item.files:
            out[path] = (path, size, lfs, blob)
    return out


def hub_cache() -> Path:
    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    return Path(os.environ.get("HF_HUB_CACHE", home / "hub"))


def cached_base_model(item: Item) -> tuple[int, str]:
    """(how many of the item's files the Hugging Face cache resolves BY NAME, i.e. as an offline run would; the snapshot)."""
    from huggingface_hub import try_to_load_from_cache
    found = {}
    for name in item.files:
        path = try_to_load_from_cache(item.repo, name)
        if isinstance(path, str):
            found[name] = path
    snapshots = sorted({Path(path).parents[len(Path(name).parts) - 1].name for name, path in found.items()})
    return len(found), "/".join(snapshots)


def git_blob_id(path: Path) -> str:
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(target: Path, files: dict[str, tuple], hashes: bool) -> tuple[dict[str, tuple], list[str]]:
    """(the files still to download, one line per file that is absent or differs) of a target against a listing."""
    todo, problems = {}, []
    for relative, entry in files.items():
        _, size, lfs, blob = entry
        path = target / relative if relative else target
        if not path.is_file():
            todo[relative] = entry
            problems.append(f"missing: {relative or path.name}")
        elif path.stat().st_size != size:
            todo[relative] = entry
            problems.append(f"size {path.stat().st_size} != {size}: {relative or path.name}")
        elif hashes and ((lfs and sha256(path) != lfs) or (not lfs and blob and git_blob_id(path) != blob)):
            todo[relative] = entry
            problems.append(f"content differs from the Hub's: {relative or path.name}")
    return todo, problems


def exists(path: Path) -> bool:
    return path.is_file() or (path.is_dir() and any(path.iterdir()))


def handle(item: Item, target: Path, source_of, namespace: str, report_only: bool, hashes: bool):
    """Report on one item and, unless report_only, fetch it. -> (source, size in MB, state, bucket, MB to fetch).
    source_of(item) is the Hub, the mirror, or None when nothing may be contacted."""
    origin = source_of(item)
    if item.kind in ("folder", "file"):
        source = f"{item.repo_id(namespace)} / {item.folder}"
        if origin is None:
            present = exists(target)
            return (source, item.mb, "present (not compared with the Hub)" if present else "missing",
                    "present" if present else "to fetch", 0.0 if present else item.mb)
        sha, files = origin.files(item)
        if not files:
            raise RuntimeError(f"{source} holds no such file at revision {sha[:12]}")
        source += f" @{sha[:12]}"
        size = sum(entry[1] for entry in files.values()) / 1e6
        todo, problems = compare(target, files, hashes)
        todo_mb = sum(entry[1] for entry in todo.values()) / 1e6
        if not todo:
            return (source, size, f"present: {len(files)} file(s), names, sizes" + (" and hashes" if hashes else "") +
                    " equal the source's", "present", 0.0)
        if report_only:
            if len(todo) == len(files) and not exists(target):
                return source, size, f"missing ({len(files)} file(s))", "to fetch", todo_mb
            return (source, size, f"INCOMPLETE: {len(files) - len(todo)} of {len(files)} file(s) in place; "
                    + "; ".join(problems[:6]) + (" ..." if len(problems) > 6 else ""), "incomplete", todo_mb)
        print(f"  fetching {len(todo)} file(s), {fmt_size(todo_mb)}: {source}", flush=True)
        origin.download(item, sha, todo, target)
        left, problems = compare(target, files, False)
        if left:
            raise RuntimeError("after the download: " + "; ".join(problems[:4]))
        return source, size, f"fetched {len(todo)} file(s), {fmt_size(todo_mb)}", "fetched", 0.0

    if item.kind == "hf-cache":
        source = f"{item.repo} (the paper's runs used revision {item.revision[:12]})"
        have, snapshot = cached_base_model(item)
        bucket = "present" if have == len(item.files) else "to fetch"
        if bucket == "to fetch" and isinstance(origin, Hub) and not report_only:
            print(f"  caching {item.repo}", flush=True)
            origin.cache_model(item)
            have, snapshot = cached_base_model(item)
            bucket = "fetched"
        state = f"{have} of {len(item.files)} files in the cache"
        if have:
            state += f", snapshot {snapshot[:12]}" + ("" if snapshot == item.revision else
                                                      f" -- NOT the reference revision {item.revision[:12]}")
        if isinstance(origin, Hub):
            head, _ = origin.listing(item)
            if head != item.revision:
                origin.warnings.append(f"{item.repo}: its head is now {head[:12]}; the paper's runs used "
                                       f"{item.revision[:12]} (docs/environment.md)")
        return source, item.mb, state, bucket, item.mb if bucket == "to fetch" else 0.0

    present = exists(target)                                 # kind build
    return "built locally", item.mb, "present" if present else "not built yet", "present" if present else "local step", 0.0


def fmt_size(mb: float) -> str:
    return f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{mb:.1f} MB" if mb >= 1 else f"{mb * 1000:.0f} kB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 2)[2],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=TIERS, default="train")
    parser.add_argument("--task", nargs="+", default=["all"], choices=(*TASKS, "all"), metavar="TASK")
    parser.add_argument("--with", dest="extra", default="", metavar="GROUPS")
    parser.add_argument("--only", default="", metavar="GROUPS")
    parser.add_argument("--skip", default="", metavar="GROUPS")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--sha256", action="store_true")
    parser.add_argument("--mirror", type=Path, default=None, metavar="DIR")
    parser.add_argument("--mirror-mode", choices=("link", "copy"), default="link")
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--no-hub", action="store_true")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads per item [8]")
    args = parser.parse_args()

    only, skip, extra = ({g for g in value.split(",") if g} for value in (args.only, args.skip, args.extra))
    if (only | skip) - set(GROUPS):
        parser.error(f"unknown group(s) {sorted((only | skip) - set(GROUPS))}; groups: {' '.join(GROUPS)}")
    if extra - set(OPTIONAL):
        parser.error(f"--with takes the optional groups {' '.join(OPTIONAL)} (got {sorted(extra - set(OPTIONAL))})")
    if args.sha256 and not args.check:
        parser.error("--sha256 belongs to --check")
    report_only = args.dry_run or args.check
    if args.no_hub and not report_only:
        parser.error("--no-hub belongs to --dry-run or --check")
    tasks = list(TASKS) if "all" in args.task else args.task
    namespace = args.namespace or default_namespace()
    root = roots()
    items = select(args.tier, tasks, only, skip, extra)

    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")
    mirror = Mirror(args.mirror, args.mirror_mode) if args.mirror else None
    from_hub = [item for item in items if item.kind != "build" and not (mirror and mirror.holds(item))]
    hub = None
    if not args.no_hub and not offline:
        hub = Hub(namespace, args.workers)
    if hub is None and not report_only and from_hub:
        raise SystemExit("HF_HUB_OFFLINE is set (HF_OFFLINE=1 before scripts/env.sh), so nothing can be downloaded. Run\n"
                         "  bash scripts/fetch_assets.sh ...     (clears the offline switches for this command), or\n"
                         "  env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE python scripts/fetch_assets.py ...\n"
                         f"(with --mirror, restrict the call to what the mirror holds: {len(from_hub)} selected item(s) "
                         f"come from elsewhere, e.g. {from_hub[0].what}; --skip base)")

    def source_of(item: Item):
        return mirror if mirror and mirror.holds(item) else hub

    mode = "dry run" if args.dry_run else "check" if args.check else "download"
    repos = " ".join(dict.fromkeys(f"{namespace}/{TASKS[task]['repo']}" for task in tasks))
    print(f"{mode}: tier {args.tier}{' + ' + ', '.join(sorted(extra)) if extra else ''}, task(s) {' '.join(tasks)}; from "
          f"{'the mirror ' + str(mirror.directory) if mirror else repos}"
          + ("" if hub else "; the Hub is NOT contacted (recorded sizes, existence only)")
          + (f"; logged in as {hub.user}" if hub and hub.user else ""))
    for name in ("DATA_ROOT", "CKPT_ROOT", "CACHE_ROOT"):
        print(f"  {name}={root[name]}")

    totals = dict.fromkeys(("present", "fetched", "to fetch", "incomplete", "failed", "local step"), 0)
    fetch_mb, steps = 0.0, []
    for item in items:
        if item.root == "HF_CACHE":
            target = hub_cache() / ("models--" + item.repo.replace("/", "--"))
        else:
            target = root[item.root] / item.target if item.target else root[item.root]
        try:
            source, size, state, bucket, todo_mb = handle(item, target, source_of, namespace, report_only, args.sha256)
        except KeyboardInterrupt:
            raise SystemExit("\ninterrupted; the next call resumes (staging directories .fetch_tmp_* are kept)")
        except Exception as error:                           # one failing repository must not hide the others
            kind = type(error).__name__
            hint = (" (not found or no access: a private copy needs `hf auth login` with an account that can read it)"
                    if kind in ("RepositoryNotFoundError", "GatedRepoError") else "")
            source = item.repo_id(namespace) if item.repo else ""
            size, bucket, todo_mb = item.mb, "failed", 0.0
            state = f"FAILED {kind}{hint}: {(str(error).splitlines() or [''])[0][:160]}"
        totals[bucket] += 1
        fetch_mb += todo_mb
        if bucket == "local step":
            steps.append(item.note)
        print(f"[{(item.tiers[0] if item.tiers else 'optional'):<8}] {item.task or 'all tasks':<17} {item.what}")
        print(f"    {item.kind:<8} {source}{'   ' + fmt_size(size) if size else ''}")
        print(f"    -> {target}")
        print(f"    {state}")
        if item.note and item.kind != "build":
            print(f"    for: {item.note}")
        elif item.note and bucket == "local step":
            print(f"    how: {item.note}")

    print()
    for warning in (hub.warnings if hub else []):
        print(f"WARNING {warning}")
    print("summary: " + ", ".join(f"{count} {name}" for name, count in totals.items() if count)
          + (f"; {fmt_size(fetch_mb)} to download" if report_only and fetch_mb else ""))
    if steps:
        print("local steps still to run:")
        for line in dict.fromkeys(steps):
            print(f"  {line}")
    print("then check what a run still misses:  python dev/tests/configs/test_configs.py")
    if totals["failed"]:
        return 1
    if args.check and (totals["to fetch"] or totals["incomplete"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
