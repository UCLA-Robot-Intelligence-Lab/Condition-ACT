"""
Gaze-conditioned ACT dataset.

Per-frame gaze points (bird_annotations.npy) replace BERT task embeddings
as the conditioning signal. Gaze coordinates are normalized to [0, 1] by
dividing by the bird-view image resolution (512×512).

Per-demo expected files:
    - actions.npy            (T, 7) control targets (OSC_POSE deltas)
    - qpos.npy               (T, 7) true robot joint positions
    - bird_annotations.npy   (T, 2) gaze pixel coordinates on bird-view
    - bird.mp4, front.mp4, wrist.mp4
"""
import glob
import os
import time
from collections import OrderedDict
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF


def _resolve_camera_video_path(demo_dir, camera_name):
    """Resolve canonical camera video path and reject backup/temp variants.

    Expected canonical filename is exactly `<camera_name>.mp4` (case-insensitive
    fallback allowed). Files like `front.mp4~` are intentionally ignored.
    """
    expected_name = f"{camera_name}.mp4"
    expected_path = os.path.join(demo_dir, expected_name)
    if os.path.isfile(expected_path):
        return expected_path

    try:
        entries = os.listdir(demo_dir)
    except OSError:
        return None

    # Case-insensitive exact match fallback (e.g., FRONT.MP4).
    for name in entries:
        full = os.path.join(demo_dir, name)
        if os.path.isfile(full) and name.lower() == expected_name:
            return full

    # Helpful warning for common accidental backup/temp files.
    suspicious = []
    prefix = expected_name
    for name in entries:
        full = os.path.join(demo_dir, name)
        if os.path.isfile(full) and name.lower().startswith(prefix):
            suspicious.append(name)
    if suspicious:
        print(
            f"[EncodeACTDataset] Found non-canonical {camera_name} video candidates "
            f"in {demo_dir}: {sorted(suspicious)}. Expected exactly {expected_name}."
        )
    return None


def _video_is_readable(video_path):
    """Lightweight sanity check to avoid worker crashes on bad videos."""
    cap = _open_video_capture(video_path, max_retries=2)
    if cap is None:
        return False
    ok, _ = cap.read()
    cap.release()
    return bool(ok)


def _open_video_capture(video_path, max_retries=3):
    """Open video with retry + backend fallback for transient worker failures."""
    backends = []
    if hasattr(cv2, "CAP_FFMPEG"):
        backends.append(cv2.CAP_FFMPEG)
    backends.append(cv2.CAP_ANY)

    for attempt in range(max_retries):
        for backend in backends:
            if backend == cv2.CAP_ANY:
                cap = cv2.VideoCapture(video_path)
            else:
                cap = cv2.VideoCapture(video_path, backend)
            if cap.isOpened():
                return cap
            cap.release()
        if attempt + 1 < max_retries:
            time.sleep(0.03 * (attempt + 1))
    return None


def _parse_task_name_from_demo_dir(demo_dir):
    name = os.path.basename(os.path.normpath(demo_dir))
    if "_" not in name:
        raise ValueError(f"Invalid demo dir name (expected <task>_<demoid>): {name}")
    task_name, _ = name.rsplit("_", 1)
    return task_name



class EncodeACTDataset(Dataset):
    """Single-frame dataset for gaze-conditioned ACT training.

    Returns one observation frame, per-frame gaze conditioning, and an action
    chunk of num_queries future actions.
    """

    GAZE_IMAGE_SIZE = 512.0  # bird-view resolution used to normalize gaze to [0, 1]

    def __init__(
        self,
        data_root,
        task_suite_name="libero_goal",
        task_order_index=0,
        num_queries=10,
        pad=True,
        transform="resnet_normalization",
        max_demos=None,
        max_frames_per_demo=None,
        preload=False,
        frame_size=None,
        predict_current=True,
    ):
        self.data_root = data_root
        self.num_queries = num_queries
        self.pad = pad
        self.transform_type = transform
        self.preload = preload
        self.frame_size = frame_size
        self.predict_current = predict_current
        self.task_suite_name = task_suite_name
        self.task_order_index = task_order_index
        self._video_caps = OrderedDict()
        self._max_open_video_caps = int(os.environ.get("ENCODE_ACT_MAX_OPEN_VIDEOS", "64"))
        cv2.setNumThreads(1)

        if "resnet_normalization" in transform:
            self.normalize_transform = transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )

        # Data augmentation (matching LIBERO: color jitter + random translation)
        # Disable for inference by passing transform="resnet_normalization_no_aug"
        self.use_augmentation = "no_aug" not in transform
        self.color_jitter = transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02,
        )
        self._translate_pad = 10  # pixels of random translation

        self.demos = []
        self.indices = []
        self.total_frames = 0

        demo_dirs = sorted(
            [d for d in glob.glob(os.path.join(data_root, "*")) if os.path.isdir(d)]
        )
        if max_demos is not None:
            demo_dirs = demo_dirs[:max_demos]

        all_actions = []
        all_qpos = []

        for demo_idx, demo_dir in enumerate(demo_dirs):
            paths = {}
            missing_videos = []
            unreadable_videos = []
            for cam in ("bird", "front", "wrist"):
                video_path = _resolve_camera_video_path(demo_dir, cam)
                if video_path is None:
                    missing_videos.append(os.path.join(demo_dir, f"{cam}.mp4"))
                    continue
                if not _video_is_readable(video_path):
                    unreadable_videos.append(video_path)
                    continue
                paths[cam] = video_path

            actions_path = os.path.join(demo_dir, "actions.npy")
            qpos_path = os.path.join(demo_dir, "qpos.npy")
            gaze_path = os.path.join(demo_dir, "bird_annotations.npy")
            required_paths = [actions_path, qpos_path, gaze_path]
            missing_required = [p for p in required_paths if not os.path.exists(p)]
            if missing_videos or unreadable_videos or missing_required:
                details = []
                if missing_required:
                    details.append(f"missing={missing_required}")
                if missing_videos:
                    details.append(f"missing_videos={missing_videos}")
                if unreadable_videos:
                    details.append(f"unreadable_videos={unreadable_videos}")
                print(f"[EncodeACTDataset] Skipping {demo_dir} ({'; '.join(details)})")
                continue

            actions = np.load(actions_path).astype(np.float32)
            qpos = np.load(qpos_path).astype(np.float32)
            gaze = np.load(gaze_path).astype(np.float32)
            task_name = _parse_task_name_from_demo_dir(demo_dir)

            lengths = [len(actions), len(qpos), len(gaze)]
            if len(set(lengths)) != 1:
                min_len = min(lengths)
                print(
                    f"[EncodeACTDataset] Length mismatch in {demo_dir}: "
                    f"actions={len(actions)}, qpos={len(qpos)}, gaze={len(gaze)}. "
                    f"Truncating to {min_len}."
                )
                actions = actions[:min_len]
                qpos = qpos[:min_len]
                gaze = gaze[:min_len]

            if max_frames_per_demo is not None:
                actions = actions[:max_frames_per_demo]
                qpos = qpos[:max_frames_per_demo]
                gaze = gaze[:max_frames_per_demo]

            num_frames = len(actions)
            if num_frames < 1:
                print(f"[EncodeACTDataset] Skipping {demo_dir} (no frames)")
                continue

            # Normalize gaze to [0, 1] range (pixel coords / image size)
            gaze_norm = gaze / self.GAZE_IMAGE_SIZE

            demo = {
                "dir": demo_dir,
                "task_name": task_name,
                "paths": paths,
                "actions": actions,
                "qpos": qpos,
                "gaze": gaze_norm,
                "num_frames": num_frames,
            }
            self.demos.append(demo)

            all_actions.append(actions)
            all_qpos.append(qpos)
            self.total_frames += num_frames

            # Every frame is a valid sample index — targets are padded if needed.
            for frame_idx in range(num_frames):
                self.indices.append((len(self.demos) - 1, frame_idx))

        if not self.demos:
            raise RuntimeError(f"No valid demos found in {data_root}")

        # Build task vocabulary from demo folder names (metadata only, not used for conditioning).
        task_names = []
        seen_tasks = set()
        for demo in self.demos:
            task_name = demo["task_name"]
            if task_name in seen_tasks:
                continue
            seen_tasks.add(task_name)
            task_names.append(task_name)

        self.task_names = task_names
        self.task_to_id = {name: i for i, name in enumerate(task_names)}
        self.num_tasks = len(task_names)
        for demo in self.demos:
            demo["task_id"] = self.task_to_id[demo["task_name"]]

        # Gaze conditioning: raw input is 2D, model encodes to 768 internally.
        self.cond_dim = 2
        self.conditioning_type = "gaze_point"

        all_actions = np.concatenate(all_actions, axis=0)
        all_qpos = np.concatenate(all_qpos, axis=0)

        self.action_mean = torch.from_numpy(all_actions.mean(axis=0)).float()
        self.action_std = torch.from_numpy(all_actions.std(axis=0)).float().clamp(min=1e-2)
        self.qpos_mean = torch.from_numpy(all_qpos.mean(axis=0)).float()
        self.qpos_std = torch.from_numpy(all_qpos.std(axis=0)).float().clamp(min=1e-2)

        print(
            f"[EncodeACTDataset] Loaded {len(self.demos)} demos, "
            f"{self.total_frames} total frames, {len(self.indices)} frame slices, "
            f"{self.num_tasks} tasks | conditioning={self.conditioning_type} | "
            f"gaze_image_size={self.GAZE_IMAGE_SIZE}"
        )
        for i, name in enumerate(self.task_names):
            print(f"  Task {i}: {name}")

        if self.preload:
            self._preload_frames()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        demo_idx, frame_idx = self.indices[idx]
        demo = self.demos[demo_idx]

        actions = demo["actions"]
        qpos_arr = demo["qpos"]

        # --- Single frame at frame_idx ---
        if self.preload:
            bird_frame = demo["frames"]["bird"][frame_idx]
            front_frame = demo["frames"]["front"][frame_idx]
            wrist_frame = demo["frames"]["wrist"][frame_idx]
        else:
            bird_frame = self._read_frame(demo["paths"]["bird"], frame_idx, self.frame_size)
            front_frame = self._read_frame(demo["paths"]["front"], frame_idx, self.frame_size)
            wrist_frame = self._read_frame(demo["paths"]["wrist"], frame_idx, self.frame_size)

        bird_tensor = TF.to_tensor(bird_frame)
        front_tensor = TF.to_tensor(front_frame)
        wrist_tensor = TF.to_tensor(wrist_frame)

        # Data augmentation: color jitter + random translation
        if self.use_augmentation:
            bird_tensor = self._augment(bird_tensor)
            front_tensor = self._augment(front_tensor)
            wrist_tensor = self._augment(wrist_tensor)

        if "resnet_normalization" in self.transform_type:
            bird_tensor = self.normalize_transform(bird_tensor)
            front_tensor = self.normalize_transform(front_tensor)
            wrist_tensor = self.normalize_transform(wrist_tensor)

        # (num_cam, C, H, W)
        stacked_images = torch.stack([wrist_tensor, bird_tensor, front_tensor], dim=0)

        # (state_dim,)
        qpos_raw = torch.from_numpy(qpos_arr[frame_idx]).float()
        qpos = (qpos_raw - self.qpos_mean) / self.qpos_std

        # Gaze conditioning — per-frame 2D point, normalized to [0, 1]
        gaze_cond = torch.from_numpy(demo["gaze"][frame_idx]).float()

        # --- Action targets starting at current frame ---
        target_start = frame_idx if self.predict_current else (frame_idx + 1)
        slice_end = min(actions.shape[0], target_start + self.num_queries)
        future_actions = actions[target_start:slice_end]

        is_pad = torch.zeros(self.num_queries, dtype=torch.bool)
        if self.pad:
            pad_len = self.num_queries - len(future_actions)
            if pad_len > 0:
                pad_actions = np.zeros((pad_len, actions.shape[1]), dtype=np.float32)
                future_actions = np.concatenate([future_actions, pad_actions], axis=0)
                is_pad[-pad_len:] = True

        prediction_actions = torch.from_numpy(future_actions).float()
        prediction_actions = (prediction_actions - self.action_mean) / self.action_std

        return qpos, stacked_images, prediction_actions, gaze_cond, is_pad

    def _augment(self, img_tensor):
        """Apply color jitter + random translation to a (C, H, W) tensor in [0, 1]."""
        # Color jitter
        img_tensor = self.color_jitter(img_tensor)
        # Random translation (pad then random crop back to original size)
        p = self._translate_pad
        _, h, w = img_tensor.shape
        img_tensor = TF.pad(img_tensor, [p, p, p, p], padding_mode="edge")
        i = torch.randint(0, 2 * p, (1,)).item()
        j = torch.randint(0, 2 * p, (1,)).item()
        img_tensor = TF.crop(img_tensor, i, j, h, w)
        return img_tensor

    def _preload_frames(self):
        total_bytes = 0
        for demo in self.demos:
            frames = {}
            for cam in ("bird", "front", "wrist"):
                frames[cam] = self._load_video_frames(
                    demo["paths"][cam],
                    demo["num_frames"],
                    self.frame_size,
                )
                if frames[cam]:
                    sample = frames[cam][0]
                    total_bytes += len(frames[cam]) * sample.size * sample.itemsize
            demo["frames"] = frames

        total_gb = total_bytes / (1024 ** 3)
        print(f"[EncodeACTDataset] preload enabled: approx memory {total_gb:.2f} GB")

    def __del__(self):
        for cap in self._video_caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._video_caps.clear()

    def _get_or_open_video_cap(self, video_path):
        cap = self._video_caps.get(video_path)
        if cap is not None and cap.isOpened():
            self._video_caps.move_to_end(video_path)
            return cap

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            self._video_caps.pop(video_path, None)

        cap = _open_video_capture(video_path)
        if cap is None:
            return None

        self._video_caps[video_path] = cap
        self._video_caps.move_to_end(video_path)

        while len(self._video_caps) > self._max_open_video_caps:
            _, old_cap = self._video_caps.popitem(last=False)
            try:
                old_cap.release()
            except Exception:
                pass
        return cap

    @staticmethod
    def _read_video_shape(video_path):
        cap = _open_video_capture(video_path, max_retries=2)
        if cap is None:
            return None, None
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            ret, frame = cap.read()
            if ret:
                height, width = frame.shape[:2]
        cap.release()
        if width <= 0 or height <= 0:
            return None, None
        return height, width

    @staticmethod
    def _load_video_frames(video_path, num_frames, frame_size):
        cap = _open_video_capture(video_path)
        if cap is None:
            raise IOError(f"Cannot open video file: {video_path}")
        frames = []
        for _ in range(num_frames):
            ret, frame_bgr = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if frame_size is not None:
                frame_rgb = cv2.resize(
                    frame_rgb,
                    (frame_size, frame_size),
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(frame_rgb)
        cap.release()
        return frames

    def _read_frame(self, video_path, frame_idx, frame_size):
        cap = self._get_or_open_video_cap(video_path)
        if cap is None:
            raise IOError(
                f"Cannot open video file: {video_path}. "
                "Likely unreadable/corrupt file or transient OpenCV+worker open failure."
            )

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame_bgr = cap.read()
        if not ret:
            # Recover once by reopening the capture and retrying this frame.
            try:
                cap.release()
            except Exception:
                pass
            self._video_caps.pop(video_path, None)
            cap = self._get_or_open_video_cap(video_path)
            if cap is None:
                raise IOError(f"Cannot reopen video file: {video_path}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame_bgr = cap.read()
            if not ret:
                raise IOError(f"Failed to read frame {frame_idx} from {video_path}")
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if frame_size is not None:
            frame_rgb = cv2.resize(
                frame_rgb,
                (frame_size, frame_size),
                interpolation=cv2.INTER_AREA,
            )
        return frame_rgb
