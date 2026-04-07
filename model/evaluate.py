"""
Simulation-based evaluation for encode-act.

Runs rollouts in LIBERO environments with:
- Task-name BERT task embeddings (matching training)
- Single-frame input (standard ACT)
- GMM action sampling with temporal aggregation across action chunks

Usage:
    python evaluate.py --checkpoint weights/encode_act/policy_best.pth \
                       --norm-path normalization/encode_act_stats.npz \
                       --task-suite libero_goal
"""
import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm

# Setup paths before imports
script_dir = Path(__file__).resolve().parent
repo_root = script_dir.parent.parent
sys.path.insert(0, str(script_dir))
sys.path.insert(0, str(script_dir.parent / "libero"))

import os
os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero.envs import OffScreenRenderEnv
from libero.libero.benchmark import get_benchmark

from core import build
from loader import _compute_task_embs


def load_model(args, norm_data):
    """Load encode-act model from checkpoint."""
    num_queries = int(norm_data.get("num_queries", 10))
    cond_dim = int(norm_data["task_embs"].shape[-1])

    class ModelArgs:
        def __init__(self):
            self.num_queries = num_queries
            self.camera_names = ["wrist", "bird", "front"]
            self.hidden_dim = args.hidden_dim
            self.dropout = 0.1
            self.nheads = 8
            self.dim_feedforward = args.dim_feedforward
            self.enc_layers = args.enc_layers
            self.dec_layers = args.dec_layers
            self.pre_norm = False
            self.position_embedding = "sine"
            self.backbone = "resnet18"
            self.lr_backbone = 1e-5
            self.masks = False
            self.dilation = False
            self.state_dim = 7
            self.condition_dim = cond_dim
            self.num_modes = 5

    model = build(ModelArgs())

    state_dict = torch.load(args.checkpoint, map_location=args.device)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    model.to(args.device)
    model.eval()

    return model, num_queries


def load_norm_stats(path):
    """Load normalization statistics and task embeddings."""
    data = np.load(path, allow_pickle=True)
    return {
        "action_mean": data["action_mean"].astype(np.float32),
        "action_std": data["action_std"].astype(np.float32),
        "qpos_mean": data["qpos_mean"].astype(np.float32),
        "qpos_std": data["qpos_std"].astype(np.float32),
        "task_embs": data["task_embs"].astype(np.float32),
        "task_names": data["task_names"],
        "task_id_strings": data["task_id_strings"],
        "num_queries": data.get("num_queries", 10),
    }


class ImagePreprocessor:
    """Preprocesses raw env observations into normalized tensors."""

    def __init__(self, device, camera_hw=128):
        self.device = device
        self.camera_hw = camera_hw
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def process_frame(self, obs):
        """Convert a single observation dict to (num_cam, C, H, W) tensor."""
        cam_keys = [
            ("robot0_eye_in_hand_image", "wrist"),
            ("birdview_image", "bird"),
            ("agentview_image", "front"),
        ]
        cam_tensors = []
        for env_key, _ in cam_keys:
            rgb = obs[env_key]
            if rgb.shape[0] != self.camera_hw or rgb.shape[1] != self.camera_hw:
                rgb = cv2.resize(rgb, (self.camera_hw, self.camera_hw),
                                 interpolation=cv2.INTER_AREA)
            # (H, W, 3) -> (3, H, W) float [0, 1]
            t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            t = self.normalize(t)
            cam_tensors.append(t)

        # (num_cam, C, H, W) - order: wrist, bird, front
        return torch.stack(cam_tensors, dim=0)


def get_task_emb(task_id, norm_stats, task_suite, device):
    """Get the BERT task embedding for a given task ID.

    First tries to use embeddings from norm_stats (saved during training).
    Falls back to computing from benchmark descriptions.
    """
    if task_id < len(norm_stats["task_embs"]):
        emb = torch.from_numpy(norm_stats["task_embs"][task_id]).float()
    else:
        # Recompute from benchmark task names (same path as training).
        benchmark = get_benchmark(task_suite)()
        task_names = [str(benchmark.get_task(i).name) for i in range(benchmark.n_tasks)]
        embs, _ = _compute_task_embs(task_names)
        emb = embs[task_id]

    return emb.unsqueeze(0).to(device)  # (1, 768)


def _extract_qpos_from_obs(obs: dict, env) -> np.ndarray:
    """Extract 7D robot joint state from env observations/sim."""
    for key in ("robot0_joint_pos", "joint_states"):
        if key in obs:
            q = np.asarray(obs[key], dtype=np.float32).reshape(-1)
            if q.shape[0] >= 7:
                return q[:7]

    env_impl = getattr(env, "env", env)
    robots = getattr(env_impl, "robots", None)
    if robots:
        robot = robots[0]
        for attr in ("_ref_joint_pos_indexes", "joint_pos_indexes"):
            idx = getattr(robot, attr, None)
            if idx is not None:
                try:
                    q = np.asarray(env_impl.sim.data.qpos[idx], dtype=np.float32).reshape(-1)
                    if q.shape[0] >= 7:
                        return q[:7]
                except Exception:
                    pass

    raise KeyError(
        "Could not extract 7D qpos from observations/environment. "
        f"Available obs keys (sample): {list(obs.keys())[:20]}"
    )


def run_single_rollout(
    model,
    env,
    init_state,
    norm_stats,
    task_emb,
    num_queries,
    device,
    max_steps=600,
    preprocessor=None,
    temporal_agg=True,
):
    """Run a single episode rollout."""
    env.reset()
    if init_state is not None:
        env.set_init_state(init_state)

    obs = env.env._get_observations()

    # Temporal aggregation for action chunks
    if temporal_agg:
        past_predictions = deque(maxlen=num_queries * 2)
        decay = 0.01
        decay_weights = np.array([np.exp(-decay * i) for i in range(num_queries * 2)],
                                 dtype=np.float32)

    action_mean = norm_stats["action_mean"]
    action_std = norm_stats["action_std"]
    qpos_mean = norm_stats["qpos_mean"]
    qpos_std = norm_stats["qpos_std"]

    with torch.inference_mode():
        for step in range(max_steps):
            # Process current observation
            frame_tensor = preprocessor.process_frame(obs)  # (num_cam, C, H, W)

            # Normalize true env qpos (matches training input semantics).
            qpos_raw = _extract_qpos_from_obs(obs, env)
            qpos_norm = (qpos_raw - qpos_mean) / qpos_std

            # Single-frame forward: (1, 7) qpos, (1, num_cam, C, H, W) image
            qpos_input = torch.from_numpy(qpos_norm).float().unsqueeze(0).to(device)
            image_input = frame_tensor.unsqueeze(0).to(device)

            # Forward pass — returns GMM distribution
            gmm = model(qpos_input, image_input, task_emb)

            # Sample from GMM
            action_chunk = gmm.sample()  # (1, num_queries, 7)
            action_chunk = action_chunk.squeeze(0).cpu().numpy()  # (num_queries, 7)

            # Temporal aggregation across overlapping chunks
            if temporal_agg:
                past_predictions.append(action_chunk)
                n_preds = len(past_predictions)
                action_norm = np.zeros(7, dtype=np.float32)
                weight_sum = 0.0
                for i in range(n_preds):
                    chunk = past_predictions[-(i + 1)]
                    if i < chunk.shape[0]:
                        w = decay_weights[i]
                        action_norm += chunk[i] * w
                        weight_sum += w
                action_norm = action_norm / max(weight_sum, 1e-8)
            else:
                action_norm = action_chunk[0]

            # Denormalize
            action = action_norm * action_std + action_mean

            # Clip to reasonable bounds
            action = np.clip(action, -1.0, 1.0)

            # Step environment
            obs, reward, done, info = env.step(action)

            # Check for success
            if env.env._check_success():
                return {"success": True, "steps": step + 1}

    return {"success": False, "steps": max_steps}


def evaluate_task(
    model,
    task_suite,
    task_id,
    norm_stats,
    num_queries,
    device,
    camera_hw=128,
    num_trials=20,
    max_steps=600,
    temporal_agg=True,
):
    """Evaluate model on a specific task with multiple trials."""
    benchmark = get_benchmark(task_suite)()
    task = benchmark.get_task(task_id)
    task_name = task.name
    task_language = task.language

    bddl_path = (
        script_dir.parent / "libero" / "libero" / "bddl_files"
        / task.problem_folder / task.bddl_file
    )

    env_kwargs = {
        "bddl_file_name": str(bddl_path),
        "has_renderer": False,
        "has_offscreen_renderer": True,
        "ignore_done": True,
        "use_camera_obs": True,
        "camera_depths": False,
        "camera_names": ["robot0_eye_in_hand", "birdview", "agentview"],
        "reward_shaping": True,
        "control_freq": 20,
        "camera_heights": camera_hw,
        "camera_widths": camera_hw,
    }

    env = OffScreenRenderEnv(**env_kwargs)
    env.seed(42)
    env.reset()

    # Load init states
    init_states_path = (
        script_dir.parent / "libero" / "libero" / "init_files"
        / task.problem_folder / f"{task_name}.pruned_init"
    )
    init_states = None
    if init_states_path.exists():
        init_states = torch.load(init_states_path)

    # Get task embedding
    task_emb = get_task_emb(task_id, norm_stats, task_suite, device)

    preprocessor = ImagePreprocessor(device, camera_hw)

    tqdm.write(f"\n[TASK {task_id}] {task_name}")
    tqdm.write(f"  Language: {task_language}")

    results = []
    successes = 0
    trial_pbar = tqdm(range(num_trials), desc="  Trials", unit="trial", leave=False)

    for trial in trial_pbar:
        init_state = None
        if init_states is not None:
            init_state = init_states[trial % len(init_states)]

        result = run_single_rollout(
            model=model,
            env=env,
            init_state=init_state,
            norm_stats=norm_stats,
            task_emb=task_emb,
            num_queries=num_queries,
            device=device,
            max_steps=max_steps,
            preprocessor=preprocessor,
            temporal_agg=temporal_agg,
        )
        results.append(result)

        if result["success"]:
            successes += 1

        rate = successes / (trial + 1) * 100
        status = "ok" if result["success"] else "X"
        trial_pbar.set_postfix({"sr": f"{rate:.0f}%", "last": status})

    env.close()

    success_rate = successes / num_trials * 100
    tqdm.write(f"  Result: {successes}/{num_trials} = {success_rate:.1f}%")

    return {
        "task_id": task_id,
        "task_name": task_name,
        "task_language": task_language,
        "num_trials": num_trials,
        "successes": successes,
        "success_rate": success_rate,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate encode-act on LIBERO")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--norm-path", type=str, required=True)
    parser.add_argument("--task-suite", type=str, default="libero_goal")
    parser.add_argument("--task-ids", type=str, default="all",
                        help="Comma-separated task IDs or 'all'")
    parser.add_argument("--num-trials", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--camera-hw", type=int, default=128)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-temporal-agg", action="store_true",
                        help="Disable temporal aggregation (use first action from chunk)")

    # Architecture args (must match training)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--enc_layers", type=int, default=4)
    parser.add_argument("--dec_layers", type=int, default=7)

    args = parser.parse_args()

    print("=" * 70)
    print("ENCODE-ACT EVALUATION")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Task suite: {args.task_suite}")
    print(f"Trials per task: {args.num_trials}")
    print(f"Max steps: {args.max_steps}")
    print(f"Temporal aggregation: {not args.no_temporal_agg}")
    print("=" * 70)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Load normalization stats and model
    norm_stats = load_norm_stats(args.norm_path)
    model, num_queries = load_model(args, norm_stats)

    print(f"\nModel loaded: num_queries={num_queries}")
    print(f"Task embeddings: {norm_stats['task_id_strings']}")

    # Determine tasks
    benchmark = get_benchmark(args.task_suite)()
    num_tasks = benchmark.n_tasks

    if args.task_ids == "all":
        task_ids = list(range(num_tasks))
    else:
        task_ids = [int(x.strip()) for x in args.task_ids.split(",")]

    print(f"Evaluating {len(task_ids)} tasks: {task_ids}\n")

    # Evaluate
    all_stats = []
    overall_pbar = tqdm(task_ids, desc="Overall", unit="task", position=0)

    for task_id in overall_pbar:
        stats = evaluate_task(
            model=model,
            task_suite=args.task_suite,
            task_id=task_id,
            norm_stats=norm_stats,
            num_queries=num_queries,
            device=args.device,
            camera_hw=args.camera_hw,
            num_trials=args.num_trials,
            max_steps=args.max_steps,
            temporal_agg=not args.no_temporal_agg,
        )
        all_stats.append(stats)

        total_succ = sum(s["successes"] for s in all_stats)
        total_tri = sum(s["num_trials"] for s in all_stats)
        overall_pbar.set_postfix({"overall_sr": f"{total_succ/total_tri*100:.1f}%"})

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    total_successes = sum(s["successes"] for s in all_stats)
    total_trials = sum(s["num_trials"] for s in all_stats)
    overall_sr = total_successes / total_trials * 100

    print(f"\n{'Task':<55} {'Success Rate':>12}")
    print("-" * 70)
    for s in all_stats:
        name = s["task_name"][:52] + "..." if len(s["task_name"]) > 55 else s["task_name"]
        print(f"{name:<55} {s['success_rate']:>11.1f}%")
    print("-" * 70)
    print(f"{'OVERALL':.<55} {overall_sr:>11.1f}%")
    print(f"\nTotal: {total_successes}/{total_trials} successful trials")

    return all_stats


if __name__ == "__main__":
    main()
