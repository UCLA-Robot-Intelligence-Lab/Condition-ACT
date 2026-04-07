import copy
import os
from pathlib import Path

import numpy as np
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.utils.dataset import SequenceDataset
import torch
from torch.utils.data import Dataset

try:
    import cv2
except ImportError:
    cv2 = None

"""
    Helper function from Robomimic to read hdf5 demonstrations into sequence dataset

    ISSUE: robomimic's SequenceDataset has two properties: seq_len and frame_stack,
    we should in principle use seq_len, but the paddings of the two are different.
    So that's why we currently use frame_stack instead of seq_len.
"""


def _flatten_obs_keys(obs_modality):
    all_obs_keys = []
    for _, modality_list in obs_modality.items():
        all_obs_keys += modality_list
    return all_obs_keys


class ExtractedSequenceDataset(Dataset):
    """
    Minimal SequenceDataset-compatible adapter for extracted LIBERO demos.

    Supported per-demo files (render_dataset.py format):
      - front.mp4 / wrist.mp4
      - actions.npy
      - qpos.npy  (used as joint_states)

    The dataset_path passed by LIBERO is usually .../<suite>/<task>_demo.hdf5.
    If that file does not exist, we look for extracted demo folders named
    <task>_<demo_id> recursively under the suite root's parent.
    """

    RGB_SOURCE_CANDIDATES = {
        "agentview_rgb": ("front.mp4", "agentview.mp4", "agentview_rgb.npy"),
        "eye_in_hand_rgb": ("wrist.mp4", "robot0_eye_in_hand.mp4", "eye_in_hand_rgb.npy"),
    }
    LOW_DIM_SOURCE_CANDIDATES = {
        "joint_states": ("qpos.npy", "joint_states.npy"),
        "gripper_states": ("gripper_states.npy",),
        "ee_states": ("ee_states.npy",),
    }

    def __init__(self, dataset_path, obs_keys, seq_length=1, frame_stack=1):
        if cv2 is None:
            raise ImportError(
                "OpenCV (cv2) is required to train LIBERO from extracted mp4/npy demos."
            )
        if frame_stack != 1:
            raise NotImplementedError(
                "ExtractedSequenceDataset currently supports frame_stack=1 only."
            )

        self.dataset_path = str(dataset_path)
        self.obs_keys = list(obs_keys)
        self.seq_length = int(seq_length)
        self.frame_stack = int(frame_stack)
        self._warned_missing_low_dim = set()

        self.demos = []
        demo_dirs = self._resolve_demo_dirs(self.dataset_path)
        if len(demo_dirs) == 0:
            raise FileNotFoundError(
                f"No extracted demo folders found for task path: {self.dataset_path}"
            )

        for demo_dir in demo_dirs:
            demo = self._load_demo_metadata(Path(demo_dir))
            if demo is not None:
                self.demos.append(demo)

        if len(self.demos) == 0:
            raise RuntimeError(
                f"Found extracted demo folders for {self.dataset_path}, but none were valid."
            )

        self.n_demos = len(self.demos)
        self.total_num_sequences = int(sum(d["length"] for d in self.demos))
        self._cum_lengths = np.cumsum([d["length"] for d in self.demos]).astype(np.int64)
        self.shape_meta = self._build_shape_meta()

    def __len__(self):
        return self.total_num_sequences

    def __getitem__(self, idx):
        idx = int(idx)
        demo_idx = int(np.searchsorted(self._cum_lengths, idx, side="right"))
        start = idx - (0 if demo_idx == 0 else int(self._cum_lengths[demo_idx - 1]))
        demo = self.demos[demo_idx]
        T = self.seq_length

        obs = {}
        for obs_key in self.obs_keys:
            if obs_key in self.RGB_SOURCE_CANDIDATES:
                frames = []
                for t in range(T):
                    frame_idx = min(start + t, demo["length"] - 1)
                    frame_rgb = self._read_rgb_frame(demo["rgb_sources"][obs_key], frame_idx)
                    proc = ObsUtils.process_obs(torch.from_numpy(frame_rgb), obs_key=obs_key).float()
                    frames.append(proc)
                obs[obs_key] = torch.stack(frames, dim=0)
            else:
                arr = demo["low_dim"].get(obs_key, None)
                if arr is None:
                    if obs_key not in self._warned_missing_low_dim:
                        self._warned_missing_low_dim.add(obs_key)
                        raise KeyError(
                            f"Missing extracted low-dim source for '{obs_key}' in {demo['dir']}. "
                            f"If your extracted data only has qpos.npy, train with "
                            "data.use_gripper=false data.use_ee=false "
                            "data.obs.modality.low_dim=[joint_states]."
                        )
                    raise KeyError(f"Missing extracted low-dim source for '{obs_key}'")
                seq = self._slice_with_last_pad(arr, start, T)
                proc = ObsUtils.process_obs(torch.from_numpy(seq), obs_key=obs_key).float()
                obs[obs_key] = proc

        actions = self._slice_with_last_pad(demo["actions"], start, T)
        return {
            "obs": obs,
            "actions": torch.from_numpy(actions.astype(np.float32)),
        }

    def _build_shape_meta(self):
        demo0 = self.demos[0]
        shapes = {}
        for obs_key in self.obs_keys:
            if obs_key in self.RGB_SOURCE_CANDIDATES:
                frame_rgb = self._read_rgb_frame(demo0["rgb_sources"][obs_key], 0)
                proc = ObsUtils.process_obs(torch.from_numpy(frame_rgb), obs_key=obs_key)
                shapes[obs_key] = tuple(proc.shape)
            else:
                arr = demo0["low_dim"].get(obs_key, None)
                if arr is None:
                    continue
                proc = ObsUtils.process_obs(torch.from_numpy(arr[0]), obs_key=obs_key)
                shapes[obs_key] = tuple(proc.shape)
        return {
            "ac_dim": int(demo0["actions"].shape[-1]),
            "all_shapes": shapes,
            "all_obs_keys": list(self.obs_keys),
        }

    def _load_demo_metadata(self, demo_dir):
        if not demo_dir.is_dir():
            return None
        actions_path = demo_dir / "actions.npy"
        if not actions_path.exists():
            return None

        actions = np.load(actions_path).astype(np.float32)
        if actions.ndim != 2 or len(actions) == 0:
            return None

        rgb_sources = {}
        for obs_key in [k for k in self.obs_keys if k in self.RGB_SOURCE_CANDIDATES]:
            src = None
            for name in self.RGB_SOURCE_CANDIDATES[obs_key]:
                cand = demo_dir / name
                if cand.exists():
                    src = self._open_rgb_source(cand)
                    break
            if src is None:
                return None
            rgb_sources[obs_key] = src

        low_dim = {}
        for obs_key in [k for k in self.obs_keys if k not in self.RGB_SOURCE_CANDIDATES]:
            for name in self.LOW_DIM_SOURCE_CANDIDATES.get(obs_key, (f"{obs_key}.npy",)):
                cand = demo_dir / name
                if cand.exists():
                    low_dim[obs_key] = np.load(cand).astype(np.float32)
                    break

        lengths = [len(actions)]
        for src in rgb_sources.values():
            lengths.append(int(src["length"]))
        for arr in low_dim.values():
            lengths.append(len(arr))
        min_len = int(min(lengths))
        if min_len <= 0:
            return None

        actions = actions[:min_len]
        for k, arr in list(low_dim.items()):
            low_dim[k] = arr[:min_len]

        return {
            "dir": str(demo_dir),
            "actions": actions,
            "rgb_sources": rgb_sources,
            "low_dim": low_dim,
            "length": min_len,
        }

    def _resolve_demo_dirs(self, dataset_path):
        p = Path(dataset_path)
        if p.is_dir():
            return sorted([d for d in p.iterdir() if d.is_dir() and (d / "actions.npy").exists()])

        task_name = p.name
        if task_name.endswith("_demo.hdf5"):
            task_name = task_name[: -len("_demo.hdf5")]

        demo_dirs = []
        for cand in [p.with_suffix(""), p.parent / task_name, p.parent / f"{task_name}_demo"]:
            if cand.is_dir():
                nested = [d for d in cand.iterdir() if d.is_dir() and (d / "actions.npy").exists()]
                if nested:
                    demo_dirs.extend(nested)
                elif (cand / "actions.npy").exists():
                    demo_dirs.append(cand)

        if demo_dirs:
            return sorted({str(d): d for d in demo_dirs}.values())

        # Typical local extracted layout is flat: <root>/data/<task_name>_<demo_id>
        search_root = p.parents[1] if len(p.parents) > 1 else p.parent
        pattern = f"{task_name}_*"
        matches = [
            d
            for d in search_root.rglob(pattern)
            if d.is_dir() and (d / "actions.npy").exists()
        ]
        return sorted(matches)

    @staticmethod
    def _slice_with_last_pad(arr, start, length):
        seq = arr[start : start + length]
        if len(seq) == length:
            return seq
        pad_len = length - len(seq)
        last = seq[-1:] if len(seq) > 0 else arr[-1:]
        return np.concatenate([seq, np.repeat(last, pad_len, axis=0)], axis=0)

    @staticmethod
    def _open_rgb_source(path):
        path = Path(path)
        if path.suffix == ".mp4":
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise IOError(f"Cannot open video file: {path}")
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count <= 0:
                # fall back to counting frames
                frame_count = 0
                while True:
                    ok, _ = cap.read()
                    if not ok:
                        break
                    frame_count += 1
                cap.release()
                cap = cv2.VideoCapture(str(path))
                if not cap.isOpened():
                    raise IOError(f"Cannot reopen video file: {path}")
            cap.release()
            return {"type": "mp4", "path": str(path), "length": frame_count}

        if path.suffix == ".npy":
            arr = np.load(path, mmap_mode="r")
            if arr.ndim != 4:
                raise ValueError(f"Expected 4D rgb npy for {path}, got shape {arr.shape}")
            return {"type": "npy", "path": str(path), "array": arr, "length": arr.shape[0]}

        raise ValueError(f"Unsupported RGB source format: {path}")

    @staticmethod
    def _read_rgb_frame(src, frame_idx):
        if src["type"] == "mp4":
            cap = cv2.VideoCapture(src["path"])
            if not cap.isOpened():
                raise IOError(f"Cannot open video file: {src['path']}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame_bgr = cap.read()
            cap.release()
            if not ok:
                raise IOError(f"Failed to read frame {frame_idx} from {src['path']}")
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        arr = src["array"][int(frame_idx)]
        if arr.ndim != 3:
            raise ValueError(f"Invalid frame shape from npy RGB source: {arr.shape}")
        if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        arr = np.asarray(arr)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr


def get_dataset(
    dataset_path,
    obs_modality,
    initialize_obs_utils=True,
    seq_len=1,
    frame_stack=1,
    filter_key=None,
    hdf5_cache_mode="low_dim",
    *args,
    **kwargs
):

    if initialize_obs_utils:
        ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})

    all_obs_keys = _flatten_obs_keys(obs_modality)

    if not os.path.isfile(dataset_path):
        dataset = ExtractedSequenceDataset(
            dataset_path=dataset_path, obs_keys=all_obs_keys, seq_length=seq_len, frame_stack=frame_stack
        )
        return dataset, dataset.shape_meta

    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=dataset_path, all_obs_keys=all_obs_keys, verbose=False
    )

    seq_len = seq_len
    filter_key = filter_key
    dataset = SequenceDataset(
        hdf5_path=dataset_path,
        obs_keys=shape_meta["all_obs_keys"],
        dataset_keys=["actions"],
        load_next_obs=False,
        frame_stack=frame_stack,
        seq_length=seq_len,  # length-10 temporal sequences
        pad_frame_stack=True,
        pad_seq_length=True,  # pad last obs per trajectory to ensure all sequences are sampled
        get_pad_mask=False,
        goal_mode=None,
        hdf5_cache_mode=hdf5_cache_mode,  # cache dataset in memory to avoid repeated file i/o
        hdf5_use_swmr=False,
        hdf5_normalize_obs=None,
        filter_by_attribute=filter_key,  # can optionally provide a filter key here
    )
    return dataset, shape_meta


class SequenceVLDataset(Dataset):
    def __init__(self, sequence_dataset, task_emb):
        self.sequence_dataset = sequence_dataset
        self.task_emb = task_emb
        self.n_demos = self.sequence_dataset.n_demos
        self.total_num_sequences = self.sequence_dataset.total_num_sequences

    def __len__(self):
        return len(self.sequence_dataset)

    def __getitem__(self, idx):
        return_dict = self.sequence_dataset.__getitem__(idx)
        return_dict["task_emb"] = self.task_emb
        return return_dict


class GroupedTaskDataset(Dataset):
    def __init__(self, sequence_datasets, task_embs):
        self.sequence_datasets = sequence_datasets
        self.task_embs = task_embs
        self.group_size = len(sequence_datasets)
        self.n_demos = sum([x.n_demos for x in self.sequence_datasets])
        self.total_num_sequences = sum(
            [x.total_num_sequences for x in self.sequence_datasets]
        )
        self.lengths = [len(x) for x in self.sequence_datasets]
        self.task_group_size = len(self.sequence_datasets)

        # create a map that maps the current idx of dataloader to original task data idx
        # imagine we have task 1,2,3, with sizes 3,5,4, then the idx looks like
        # task-1  task-2  task-3
        #   0       1       2
        #   3       4       5
        #   6       7       8
        #           9       10
        #           11
        # by doing so, when we concat the dataset, every task will have equal number of demos
        self.map_dict = {}
        sizes = np.array(self.lengths)
        row = 0
        col = 0
        for i in range(sum(sizes)):
            while sizes[col] == 0:
                col = col + 1
                if col >= self.task_group_size:
                    col -= self.task_group_size
                    row += 1
            self.map_dict[i] = (row, col)
            sizes[col] -= 1
            col += 1
            if col >= self.task_group_size:
                col -= self.task_group_size
                row += 1
        self.n_total = sum(self.lengths)

    def __len__(self):
        return self.n_total

    def __get_original_task_idx(self, idx):
        return self.map_dict[idx]

    def __getitem__(self, idx):
        oi, oti = self.__get_original_task_idx(idx)
        return_dict = self.sequence_datasets[oti].__getitem__(oi)
        return_dict["task_emb"] = self.task_embs[oti]
        return return_dict


class TruncatedSequenceDataset(Dataset):
    def __init__(self, sequence_dataset, buffer_size):
        self.sequence_dataset = sequence_dataset
        self.buffer_size = buffer_size

    def __len__(self):
        return self.buffer_size

    def __getitem__(self, idx):
        return self.sequence_dataset.__getitem__(idx)
