"""RoboTwin 2.0 RBM sets for RoboMeter fine-tuning: segment the prior's failures at the outcome and write the
train / test sets in one step (the RoboTwin counterpart of segment_*.py + make_rbm_from_seg.py; NOTES.md).

usage: python robometer/finetune/make_rbm_robotwin.py --name robotwin2_open_laptop --out <dir> \\
           --failure <failure rollouts> --success <success rollouts> --demos <expert demos> --lang-json <json>
           [--train-eps 0-39] [--test-eps 40-49] [--cam observation.images.cam_high] [--stall-radius 0.03]

Layout and labels follow chomeed/robotwin2_handover_mic_{train,test}_seg_rfm: per episode index e of the split, three
rows in the order failure_e, success_e, demo_e (ids <name>_{failure,success,demo}_<e>), 64 frames each, 224x224, head
camera, h264 yuv420p; frames are np.linspace(0, n-1, 64) of the clip (repeated when n < 64) and the clip keeps its real
duration (frame rate 64 * fps / n). Both splits' parquet files are named train-00000-of-00001.parquet (the Hub split of
both repositories is "train"; NOTES.md step 3). Writes <out>/{train,test}/<name>_{train,test}_seg_rfm/ and
<out>/segmentation.json (the cut of every clip).

What each clip is:
  success  the policy's success rollout, whole: record_rollouts.py ends it at the first success (asserted: the success
           flag is set on the last frame and on no earlier one).
  demo     the expert demo, whole: the expert stops at its own success check (open_laptop: lid at >= 50 % of its range,
           stricter than the 40 % evaluation threshold), so it ends at a success too (asserted: success on the last frame).
  failure  the failure rollout (700-step timeout) cut at the STALL ONSET of the active arm (open_laptop): the arm reaches
           the laptop and then hovers / jitters at the lid without lifting it for the rest of the episode. Active arm =
           the arm whose TCP (aux.endpose) travels farther; stall onset t* = the first frame after which that TCP never
           again leaves a --stall-radius ball around its position at t*. The clip is frames 0..t*.
lang_vector: the all-MiniLM-L6-v2 embedding of the task sentence (--lang-json {task, lang_vector}; the method was
checked against the handover_mic set's vector: cos 1.0000001).
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

N_FRAMES = 64


def span(s: str) -> list[int]:
    a, b = s.split("-")
    return list(range(int(a), int(b) + 1))


def load(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    info = json.loads((root / "meta/info.json").read_text())
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/*/*.parquet")))])
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))])
    return data.sort_values("index"), eps.set_index("episode_index"), info


def flags(g: pd.DataFrame) -> np.ndarray:
    return np.asarray([float(np.ravel(v)[0]) for v in g["success"]]) > 0


def stall_onset(endpose: np.ndarray, radius: float) -> tuple[int, str]:
    left, right = endpose[:, 0:3], endpose[:, 8:11]
    path = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())  # noqa: E731
    arm, p = ("left", left) if path(left) > path(right) else ("right", right)
    far = np.array([np.linalg.norm(p[t:] - p[t], axis=1).max() for t in range(len(p))])
    inside = np.flatnonzero(far <= radius)
    return (int(inside[0]) if len(inside) else len(p) - 1), arm


def frames_of(root: Path, eps: pd.DataFrame, cam: str, fps: int, wanted: dict[int, list[int]]) -> dict[int, np.ndarray]:
    """{episode: (64, H, W, 3) uint8} for the per-episode frame indices in `wanted`, one sequential decode per file."""
    by_file: dict[tuple[int, int], dict[int, list[tuple[int, int]]]] = {}  # file -> {frame in file: [(episode, k)]}
    for e, idx in wanted.items():
        row = eps.loc[e]
        key = (int(row[f"videos/{cam}/chunk_index"]), int(row[f"videos/{cam}/file_index"]))
        start = int(round(float(row[f"videos/{cam}/from_timestamp"]) * fps))
        for k, i in enumerate(idx):
            by_file.setdefault(key, {}).setdefault(start + int(i), []).append((e, k))
    out = {e: [None] * len(idx) for e, idx in wanted.items()}
    for (ci, fi), need in by_file.items():
        path = root / f"videos/{cam}/chunk-{ci:03d}/file-{fi:03d}.mp4"
        with av.open(str(path)) as box:
            for n, frame in enumerate(box.decode(video=0)):
                if n in need:
                    img = frame.to_ndarray(format="rgb24")
                    for e, k in need[n]:
                        out[e][k] = img
                if n >= max(need):
                    break
    missing = sum(v is None for ks in out.values() for v in ks)
    if missing:
        raise SystemExit(f"{root}: {missing} wanted frames not decoded (a video shorter than its metadata)")
    return {e: np.stack(v) for e, v in out.items()}


def encode(frames: np.ndarray, n_src: int, fps: int, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                    "-framerate", f"{N_FRAMES * fps}/{n_src}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(dst)], input=frames.tobytes(), check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="dataset name prefix, e.g. robotwin2_open_laptop")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--failure", required=True, type=Path)
    ap.add_argument("--success", required=True, type=Path)
    ap.add_argument("--demos", required=True, type=Path)
    ap.add_argument("--lang-json", required=True, type=Path)
    ap.add_argument("--train-eps", default="0-39")
    ap.add_argument("--test-eps", default="40-49")
    ap.add_argument("--cam", default="observation.images.cam_high")
    ap.add_argument("--stall-radius", type=float, default=0.03, help="metres")
    a = ap.parse_args()
    lang = json.loads(a.lang_json.read_text())
    task, vec = lang["task"], [float(x) for x in lang["lang_vector"]]
    assert len(vec) == 384

    sources = {"failure": a.failure, "success": a.success, "demo": a.demos}
    loaded = {k: load(p) for k, p in sources.items()}
    for k, (_, _, info) in loaded.items():
        t = pd.read_parquet(sources[k] / "meta/tasks.parquet").index.tolist()
        assert t == [task], f"{sources[k]}: task {t} != {task!r}"
    splits = {"train": span(a.train_eps), "test": span(a.test_eps)}

    cuts: dict[str, dict[int, dict]] = {k: {} for k in sources}
    for kind, (data, eps, info) in loaded.items():
        for e in splits["train"] + splits["test"]:
            g = data[data["episode_index"] == e]
            n, ok = len(g), flags(g)
            if kind == "failure":
                assert not ok.any(), f"failure episode {e} has a success flag"
                t, arm = stall_onset(np.stack(g["aux.endpose"].values).astype(np.float64), a.stall_radius)
                cuts[kind][e] = {"length": n, "cut": t, "frames": t + 1, "active_arm": arm,
                                 "seed": int(np.ravel(g["env_seed"].iloc[0])[0])}
            else:
                assert ok[-1] and not ok[:-1].any(), f"{kind} episode {e}: success not exactly on the last frame"
                cuts[kind][e] = {"length": n, "cut": n - 1, "frames": n,
                                 "seed": int(np.ravel(g["env_seed"].iloc[0])[0])}

    frames = {}
    for kind, (data, eps, info) in loaded.items():
        wanted = {e: np.round(np.linspace(0, c["frames"] - 1, N_FRAMES)).astype(int).tolist()
                  for e, c in cuts[kind].items()}
        frames[kind] = frames_of(sources[kind], eps, a.cam, int(info["fps"]), wanted)
        print(f"[rbm] decoded {kind}: {len(wanted)} clips", flush=True)

    schema = pa.schema([("id", pa.string()), ("task", pa.string()), ("lang_vector", pa.list_(pa.float32())),
                        ("data_source", pa.string()), ("frames", pa.string()), ("is_robot", pa.bool_()),
                        ("quality_label", pa.string()), ("partial_success", pa.float32())])
    for sp, ep_list in splits.items():
        name = f"{a.name}_{sp}_seg_rfm"
        rows, idx = [], 0
        for e in ep_list:
            for kind in ("failure", "success", "demo"):
                rel = f"{name}/batch_{idx // 1000:04d}/trajectory_{idx:04d}.mp4"
                fps = int(loaded[kind][2]["fps"])
                encode(frames[kind][e], cuts[kind][e]["frames"], fps, a.out / sp / rel)
                cuts[kind][e].setdefault("rbm", {})[sp] = rel
                label = "failure" if kind == "failure" else "successful"
                rows.append(dict(id=f"{a.name}_{kind}_{e}", task=task, lang_vector=vec, data_source=name, frames=rel,
                                 is_robot=True, quality_label=label, partial_success=0.0 if kind == "failure" else 1.0))
                idx += 1
        table = pa.Table.from_pydict({k: [r[k] for r in rows] for k in rows[0]}, schema=schema)
        p = a.out / sp / name / "train-00000-of-00001.parquet"
        pq.write_table(table, p)
        n_fail = sum(r["quality_label"] == "failure" for r in rows)
        print(f"[rbm] {sp}: {len(rows)} trajectories ({len(rows) - n_fail} successful / {n_fail} failure) -> {p}",
              flush=True)

    meta = {"name": a.name, "task": task, "cam": a.cam, "n_frames": N_FRAMES, "train_eps": a.train_eps,
            "test_eps": a.test_eps, "stall_radius_m": a.stall_radius,
            "sources": {k: str(p) for k, p in sources.items()},
            "rule": {"failure": "frames 0..t*, t* = stall onset of the active arm's TCP (aux.endpose): first frame after "
                                "which the TCP never leaves a stall_radius ball around its position at t*",
                     "success": "whole rollout (ends at its first success)",
                     "demo": "whole demo (ends at the expert's own success check)"},
            "clips": {k: {str(e): c for e, c in v.items()} for k, v in cuts.items()}}
    (a.out / "segmentation.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[rbm] OK {a.out}", flush=True)


if __name__ == "__main__":
    main()
