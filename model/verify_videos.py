"""
Verify LIBERO demo video integrity for encode-act training.

Checks per demo:
- required files exist (actions.npy, qpos.npy, bird/front/wrist.mp4)
- actions/qpos can be loaded and have matching lengths
- each camera video can be opened by OpenCV
- selected probe frames can be decoded

Optional:
- full decode scan for each video
- write failing demo list for filtering
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np


CAMERAS = ("bird", "front", "wrist")


def _frame_count(cap):
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    except Exception:
        return 0


def _probe_indices(total_frames, probes):
    if total_frames <= 0:
        return [0]
    if probes <= 1:
        return [0]
    if probes == 2:
        return [0, max(0, total_frames - 1)]
    # Evenly spread probes across clip.
    idxs = np.linspace(0, max(0, total_frames - 1), probes, dtype=np.int64).tolist()
    return sorted(set(int(i) for i in idxs))


def check_video(video_path, probe_frames=3, full_scan=False):
    result = {
        "path": str(video_path),
        "exists": video_path.exists(),
        "size_bytes": int(video_path.stat().st_size) if video_path.exists() else 0,
        "open_ok": False,
        "frame_count_reported": 0,
        "probe_failures": [],
        "full_scan_decoded_frames": None,
        "status": "ok",
        "reason": "",
    }

    if not result["exists"]:
        result["status"] = "fail"
        result["reason"] = "missing_file"
        return result

    if result["size_bytes"] <= 0:
        result["status"] = "fail"
        result["reason"] = "empty_file"
        return result

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        result["status"] = "fail"
        result["reason"] = "opencv_open_failed"
        cap.release()
        return result

    result["open_ok"] = True
    total = _frame_count(cap)
    result["frame_count_reported"] = total

    for idx in _probe_indices(total, probe_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            result["probe_failures"].append(int(idx))

    if full_scan:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        decoded = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            decoded += 1
        result["full_scan_decoded_frames"] = decoded

    cap.release()

    if result["probe_failures"]:
        result["status"] = "fail"
        result["reason"] = "probe_decode_failed"
    else:
        result["status"] = "ok"
        result["reason"] = ""
    return result


def check_demo(demo_dir, probe_frames=3, full_scan=False):
    demo_dir = Path(demo_dir)
    out = {
        "demo": demo_dir.name,
        "path": str(demo_dir),
        "status": "ok",
        "issues": [],
        "actions_len": None,
        "qpos_len": None,
        "videos": {},
    }

    actions_path = demo_dir / "actions.npy"
    qpos_path = demo_dir / "qpos.npy"

    if not actions_path.exists():
        out["issues"].append("missing_actions_npy")
    if not qpos_path.exists():
        out["issues"].append("missing_qpos_npy")

    if actions_path.exists():
        try:
            actions = np.load(actions_path, mmap_mode="r")
            out["actions_len"] = int(actions.shape[0]) if actions.ndim > 0 else 0
        except Exception as exc:
            out["issues"].append(f"actions_load_error:{exc}")
    if qpos_path.exists():
        try:
            qpos = np.load(qpos_path, mmap_mode="r")
            out["qpos_len"] = int(qpos.shape[0]) if qpos.ndim > 0 else 0
        except Exception as exc:
            out["issues"].append(f"qpos_load_error:{exc}")

    if out["actions_len"] is not None and out["qpos_len"] is not None:
        if out["actions_len"] != out["qpos_len"]:
            out["issues"].append("actions_qpos_length_mismatch")

    for cam in CAMERAS:
        vp = demo_dir / f"{cam}.mp4"
        vres = check_video(vp, probe_frames=probe_frames, full_scan=full_scan)
        out["videos"][cam] = vres
        if vres["status"] != "ok":
            out["issues"].append(f"{cam}:{vres['reason']}")

    if out["issues"]:
        out["status"] = "fail"
    return out


def main():
    parser = argparse.ArgumentParser(description="Verify encode-act demo video integrity.")
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Path to demo root (contains task_demoid directories).",
    )
    parser.add_argument(
        "--probe_frames",
        type=int,
        default=3,
        help="Number of probe frames per video (default: 3).",
    )
    parser.add_argument(
        "--full_scan",
        action="store_true",
        help="Decode every frame of every video (slow but strict).",
    )
    parser.add_argument(
        "--report_json",
        type=str,
        default=None,
        help="Optional path to write full JSON report.",
    )
    parser.add_argument(
        "--bad_demos_out",
        type=str,
        default=None,
        help="Optional path to write newline-separated failing demo names.",
    )
    args = parser.parse_args()

    root = Path(args.data_root)
    if not root.exists():
        raise FileNotFoundError(f"data_root not found: {root}")

    demo_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not demo_dirs:
        raise RuntimeError(f"No demo directories found under: {root}")

    results = []
    bad = []
    for i, demo_dir in enumerate(demo_dirs, start=1):
        res = check_demo(demo_dir, probe_frames=args.probe_frames, full_scan=args.full_scan)
        results.append(res)
        if res["status"] != "ok":
            bad.append(res["demo"])
            print(f"[FAIL] {i}/{len(demo_dirs)} {res['demo']} -> {', '.join(res['issues'])}")
        else:
            print(f"[ OK ] {i}/{len(demo_dirs)} {res['demo']}")

    total = len(results)
    failed = len(bad)
    print("")
    print(f"Checked demos: {total}")
    print(f"Failed demos: {failed}")
    print(f"Pass demos:   {total - failed}")

    if args.bad_demos_out:
        out_path = Path(args.bad_demos_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(bad) + ("\n" if bad else ""), encoding="utf-8")
        print(f"Wrote failing demo list: {out_path}")

    if args.report_json:
        out_path = Path(args.report_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {out_path}")

    # Non-zero exit makes it useful in CI or shell scripts.
    if failed > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
