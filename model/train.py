"""
Training script for gaze-conditioned ACT with GMM head.

Key properties:
1) Uses true per-frame state input (qpos.npy), not control targets.
2) Predicts actions starting at current frame t (matching LIBERO).
3) Single-frame input (standard ACT), action chunk output (num_queries).
4) Conditioning = per-frame gaze point (bird_annotations.npy), 2D → 768 via MLP.
5) GMM policy head (5 modes) with NLL loss.
6) Gaze concatenated before GMM head (dense pathway, can't be ignored).
"""
import argparse
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, random_split
from tqdm import tqdm

from core import build
from loader import EncodeACTDataset


def _save_loss_curves(ckpt_dir, epoch_history, train_losses, val_losses):
    """Best-effort loss curve plot, safe to call from finally."""
    if len(epoch_history) == 0:
        return

    os.makedirs(ckpt_dir, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        plt.plot(epoch_history, train_losses, label="train")
        plt.plot(epoch_history, val_losses, label="val")
        plt.xlabel("Epoch")
        plt.ylabel("GMM NLL Loss")
        plt.title("encode-act Loss Curves")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        out_path = os.path.join(ckpt_dir, "loss_curves.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[Master] Saved loss curves: {out_path}")
    except Exception as exc:
        print(f"[WARN] Failed to save loss curve image: {exc}")


def setup_ddp():
    """Initialize distributed process group when launched with torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return rank, local_rank, world_size

    print("Not using DDP. Running on single GPU.")
    return 0, 0, 1


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def main(args):
    # 1) Setup
    global_rank, local_rank, _ = setup_ddp()
    is_master = global_rank == 0
    if local_rank == 0 and not dist.is_initialized():
        local_rank = args.gpu_number
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(42 + global_rank)
    np.random.seed(42 + global_rank)

    ckpt_dir = os.path.join("weights", args.save_name)
    if is_master:
        os.makedirs(ckpt_dir, exist_ok=True)
        print(f"[Master] Checkpoints will be saved to: {ckpt_dir}")
        print("[Master] Architecture: encode-act (gaze-conditioned, GMM head)")

    data_root = args.data_root
    if data_root is None:
        data_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))

    # 2) Dataset
    dataset = EncodeACTDataset(
        data_root=data_root,
        task_suite_name=args.task_suite,
        task_order_index=args.task_order_index,
        num_queries=args.num_queries,
        pad=True,
        transform="resnet_normalization",
        max_demos=args.max_demos,
        max_frames_per_demo=args.max_frames_per_demo,
        preload=args.preload,
        frame_size=args.frame_size,
        predict_current=True,
    )

    if is_master:
        os.makedirs("normalization", exist_ok=True)
        stats_path = os.path.join("normalization", f"encode_act_stats_{args.save_name}.npz")
        stats_payload = dict(
            action_mean=dataset.action_mean.numpy(),
            action_std=dataset.action_std.numpy(),
            qpos_mean=dataset.qpos_mean.numpy(),
            qpos_std=dataset.qpos_std.numpy(),
            task_names=np.asarray(dataset.task_names),
            task_suite_name=np.asarray(dataset.task_suite_name),
            task_order_index=np.asarray(dataset.task_order_index, dtype=np.int64),
            conditioning_type=np.asarray(dataset.conditioning_type),
            gaze_image_size=np.asarray(dataset.GAZE_IMAGE_SIZE),
            num_queries=np.asarray(args.num_queries, dtype=np.int64),
        )
        np.savez(stats_path, **stats_payload)
        default_stats_path = os.path.join("normalization", "encode_act_stats.npz")
        np.savez(default_stats_path, **stats_payload)
        print(f"[Master] Normalization stats saved to: {stats_path}")
        print(f"[Master] Task vocabulary size: {dataset.num_tasks}")
        print(f"[Master] Conditioning: {dataset.conditioning_type} (raw_dim={dataset.cond_dim})")
        print(f"[Master] Action chunk size (num_queries): {args.num_queries}")

    if dist.is_initialized():
        dist.barrier(device_ids=[local_rank])

    train_len = int(0.95 * len(dataset))
    val_len = len(dataset) - train_len
    train_dataset, val_dataset = random_split(dataset, [train_len, val_len])

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if dist.is_initialized() else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if dist.is_initialized() else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    # 3) Model
    class ModelArgs:
        def __init__(self):
            self.num_queries = args.num_queries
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
            self.condition_dim = dataset.cond_dim
            self.num_modes = 5

    model = build(ModelArgs()).to(device)

    if dist.is_initialized():
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False, static_graph=True)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    best_val_loss = float("inf")
    epoch_history = []
    train_loss_history = []
    val_loss_history = []

    try:
        # 4) Train
        for epoch in range(args.epochs):
            if dist.is_initialized():
                train_sampler.set_epoch(epoch)

            model.train()
            running_loss = 0.0
            loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}", unit="batch", disable=not is_master)

            for batch_idx, data in enumerate(loop):
                qpos, image, actions, task_cond, is_pad = data
                qpos = qpos.to(device, non_blocking=True)
                image = image.to(device, non_blocking=True)
                actions = actions.to(device, non_blocking=True)
                task_cond = task_cond.to(device, non_blocking=True)
                is_pad = is_pad.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                # Forward: returns GMM distribution
                gmm = model(qpos, image, task_cond)

                # GMM negative log-likelihood loss with padding mask
                log_probs = gmm.log_prob(actions)  # (B, num_queries)
                mask = (~is_pad).float()
                loss = -(log_probs * mask).sum() / mask.sum()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

                running_loss += loss.item()
                if is_master:
                    loop.set_postfix(
                        loss=running_loss / (batch_idx + 1),
                        lr=optimizer.param_groups[0]["lr"],
                    )

                if args.dry_run:
                    break
                if args.max_steps is not None and batch_idx + 1 >= args.max_steps:
                    break

            scheduler.step()

            if args.dry_run:
                break

            # 5) Validate
            model.eval()
            val_running = 0.0
            with torch.no_grad():
                for qpos, image, actions, task_cond, is_pad in val_loader:
                    qpos = qpos.to(device)
                    image = image.to(device)
                    actions = actions.to(device)
                    task_cond = task_cond.to(device)
                    is_pad = is_pad.to(device)

                    gmm = model(qpos, image, task_cond)
                    log_probs = gmm.log_prob(actions)
                    mask_val = (~is_pad).float()
                    val_running += (-(log_probs * mask_val).sum() / mask_val.sum()).item()

            avg_val = val_running / max(len(val_loader), 1)

            if is_master:
                avg_train = running_loss / max(len(train_loader), 1)
                epoch_history.append(epoch + 1)
                train_loss_history.append(float(avg_train))
                val_loss_history.append(float(avg_val))
                print(f"-> Epoch {epoch + 1} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")

                if (epoch + 1) % args.save_steps == 0:
                    save_path = os.path.join(ckpt_dir, f"policy_epoch_{epoch + 1}.pth")
                    state_dict = model.module.state_dict() if dist.is_initialized() else model.state_dict()
                    torch.save(state_dict, save_path)
                    print(f"Saved checkpoint: {save_path}")

                if avg_val < best_val_loss:
                    best_val_loss = avg_val
                    save_path = os.path.join(ckpt_dir, "policy_best.pth")
                    state_dict = model.module.state_dict() if dist.is_initialized() else model.state_dict()
                    torch.save(state_dict, save_path)
                    print(f"Saved best model: {save_path} (val_loss: {avg_val:.4f})")

        if is_master and not args.dry_run:
            save_path = os.path.join(ckpt_dir, "policy_last.pth")
            state_dict = model.module.state_dict() if dist.is_initialized() else model.state_dict()
            torch.save(state_dict, save_path)
            print(f"Saved final model: {save_path}")
    finally:
        if is_master:
            _save_loss_curves(
                ckpt_dir=ckpt_dir,
                epoch_history=epoch_history,
                train_losses=train_loss_history,
                val_losses=val_loss_history,
            )
        cleanup_ddp()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train gaze-conditioned ACT policy (GMM head)")
    parser.add_argument("-e", "--epochs", type=int, default=8000)
    parser.add_argument("-b", "--batch", type=int, default=8)
    parser.add_argument("-q", "--num_queries", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=100.0)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=1)
    parser.add_argument("--data_root", type=str, default="/home/jonsouy/Gaze-ALOHA/libero_data")
    parser.add_argument(
        "--task_suite",
        type=str,
        default="libero_goal",
        help="Metadata only. Task IDs are derived from demo folder names.",
    )
    parser.add_argument(
        "--task_order_index",
        type=int,
        default=0,
        help="Metadata only. Task IDs are derived from demo folder names.",
    )
    parser.add_argument("--gpu_number", type=int, default=0)
    parser.add_argument("--max_demos", type=int, default=None)
    parser.add_argument("--max_frames_per_demo", type=int, default=None)
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--frame_size", type=int, default=128)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--save_name", type=str, default="encode_act")

    # Architecture args
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--enc_layers", type=int, default=4)
    parser.add_argument("--dec_layers", type=int, default=7)

    main(parser.parse_args())

# Example (from encode-act/):
# CUDA_VISIBLE_DEVICES=1,2,3 NCCL_P2P_DISABLE=1 torchrun --nproc_per_node=3 --master_port=29501 train.py --num_workers 4 --prefetch_factor 1 --epochs 100 --batch 128 --save_steps 10 --save_name encode

# Working training command:
#CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_P2P_DISABLE=1 torchrun --nproc_per_node=4 --master_port=29501 train.py --epochs 100 --batch 64 --save_steps 10 --save_name encode