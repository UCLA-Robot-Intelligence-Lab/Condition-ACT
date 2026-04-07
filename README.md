# Point-Conditioned ACT

Gaze-point-conditioned Action Chunking Transformer with a GMM policy head.

The policy takes a 2D gaze point (pixel coordinate on the bird-view camera) as a conditioning signal alongside RGB images and joint state, and outputs a chunk of future actions. This was the architecture that worked for point conditioning — all three conditioning pathways are required.

---

## Architecture

The conditioning signal is a raw 2D gaze point `(x, y) ∈ [0, 1]²` sourced from `bird_annotations.npy` during training, or live from the Aria glasses at deployment. The first thing that happens is the point is encoded to a 768-dim vector via a small MLP (`model/core.py:125-129`), matching the dimensionality LIBERO uses for BERT language embeddings so the downstream conditioning machinery is identical. That 768-dim embedding is then injected in three places simultaneously:

**1. FiLM conditioning in the ResNet backbone** (`model/model.py:107-122`)

The gaze embedding modulates every ResNet feature map via Feature-wise Linear Modulation. Four linear projections (`lang_proj1`–`lang_proj4`, defined at `model/model.py:83-86`) each map the 768-dim embedding to `2 × channel_dim` scale/shift parameters, which are applied after each of ResNet's four stages. The actual modulation is `(1 + γ) * h + β` where γ and β come from the projection (`model/model.py:89-95`).

**2. Prepended conditioning token in the transformer encoder** (`model/core.py:212-215`)

The gaze embedding is projected to `hidden_dim` and passed through a small MLP (`model/core.py:156-160`), then stacked with the proprioception token and prepended to the front of the encoder's input sequence. The encoder therefore sees `[proprio_token, gaze_token, image_patch_tokens...]` and can attend between the gaze token and all visual tokens.

**3. Concatenation before the GMM head** (`model/core.py:231-233`)

After the transformer decoder produces output vectors, the gaze embedding is projected to 128-dim (`model/core.py:134-138`) and concatenated onto every query's output vector before the GMM action head. This is the dense pathway — the matrix multiply inside the GMM head physically cannot skip the gaze features.

All three pathways are required. Ablation (`ablation-point-3` on `main`) confirmed that pathway 3 alone does not produce a policy that responds to the gaze condition. The intuition from LIBERO is that the transformer learns to ignore pathway 2 on its own, and pathway 1 alone is not enough — the hard concatenation in pathway 3 is what forces the network to actually use the signal.

---

## Repository Layout

```
model/                 # Policy model (train + sim eval)
libero/                # LIBERO simulator (sim eval dependency)
perception/            # Live gaze pipeline (Aria glasses → 2D point)
control/               # ROS robot arm utilities
inference/             # Real-robot inference
data_collection/       # Data recording scripts
```

---

## `model/`

The policy implementation. All files are self-contained within this directory.

| File | Description |
|------|-------------|
| `core.py` | `DETRPolicy` — the full model: gaze encoder MLP, FiLM backbone, transformer encoder/decoder, GMM head with all three conditioning pathways |
| `model.py` | `Backbone` (ResNet + FiLM layers) and `Transformer` (encoder + decoder) modules |
| `loader.py` | `EncodeACTDataset` — loads `.mp4` videos, `qpos.npy`, `actions.npy`, `bird_annotations.npy`; computes normalization stats |
| `train.py` | Training loop with DDP support; saves checkpoints and normalization stats to `weights/<save_name>/` |
| `evaluate.py` | LIBERO simulation evaluation — runs rollouts in MuJoCo and reports success rate. **Note:** currently uses BERT task embeddings as the condition (copied from encode-act); needs to be updated to feed a live 2D gaze point instead |
| `position_encoding.py` | Sinusoidal/learned 2D positional encodings for the transformer |
| `verify_videos.py` | Dataset integrity checker — scans demo folders for missing or corrupt files |
| `IMPLEMENTATION_ANALYSIS.md` | Internal notes on how this model maps to the LIBERO codebase |

---

## `libero/`

The LIBERO robotics simulation framework. Required only for running `model/evaluate.py`. Install with:

```bash
pip install -e libero/
```

---

## `perception/aria-gaze/`

Pipeline for getting a live 2D gaze point from Meta Project Aria glasses and projecting it into bird-view camera coordinates. This is what produces the condition input at deployment time.

```
streaming/
  streaming_subscribe.py      # Main script: connects to Aria, runs gaze model, projects to bird-view pixel
  homography.py               # Coordinate transform: Aria eye gaze → RealSense bird-view pixel coordinates
  record_data.py              # Synchronized multi-camera + gaze data collection (used to build the dataset)
  rs_streamer.py              # RealSense camera wrapper
  common.py                   # Aria SDK utilities (iptables, quit handler)
  write_frame.py              # Video frame writing helper
  test.py                     # Hardware connection test
  check_realsense_serial_number.py  # Identifies connected RealSense cameras by serial

  gaze_model/
    inference/
      infer.py                # Gaze model inference entry point
      model/                  # Social Eyes Uncertainty model architecture
        pretrained_weights/   # Pretrained weights (.pth) + config (.yaml)

README.md                     # Aria streaming setup instructions
environment.yml               # Conda environment for the gaze pipeline
requirements.txt              # Pip deps for the gaze pipeline
```

Setup:
```bash
cd perception/aria-gaze
conda env create -f environment.yml
conda activate aria-gaze
python streaming/streaming_subscribe.py --device-ip <GLASSES_IP>
```

---

## `control/`

ROS-based utilities for interfacing with the robot arms. These scripts existed before the current model architecture.

| File | Description |
|------|-------------|
| `ros_pub.py` | Publishes joint trajectories to `/arm_joint_target_position` at high frequency |
| `joint_lisener.py` | ROS subscriber that reads joint state feedback from the robot |
| `inference.py` | Early real-robot inference loop (RealSense + ROS); loads an old checkpoint via `torch.load` — **not compatible with the current model** |
| `inference_1.py` | Variant of `inference.py` with action chunking (K=80) added |
| `ROSTry.py` | Early ROS test/scratch script |
| `ros_receive,py` | *(note: filename has a comma — typo)* ROS receive utility |
| `test_pipeline.py` | Tests the full data pipeline end-to-end |
| `store_joint.py` | Records joint states to disk |

---

## `inference/`

Real-robot inference. Currently contains one script:

- **`click_gaze_inference.py`** — the operator clicks a point on the bird-view camera feed to set the gaze condition, which is then fed to the policy at each timestep. This is the intended real-robot deployment interface for this model. **Note:** still references `core_new` (an older module) — needs to be updated to import from `model/core.py`.

---

## Data Format

Each demo folder under `data_root` must contain:

| File | Shape | Description |
|------|-------|-------------|
| `bird.mp4` | `(T, H, W, 3)` | Bird-view camera |
| `front.mp4` | `(T, H, W, 3)` | Front camera |
| `wrist.mp4` | `(T, H, W, 3)` | Wrist camera |
| `qpos.npy` | `(T, 7)` | True robot joint positions |
| `actions.npy` | `(T, 7)` | Control targets |
| `bird_annotations.npy` | `(T, 2)` | Gaze pixel coordinates on bird-view, normalized to `[0, 1]` |

---

## Installation

```bash
pip install -r requirements.txt
pip install -e libero/
```

---

## Training

Single GPU:
```bash
cd model
python train.py --data_root /path/to/data --save_name my_run --frame_size 128
```

Multi-GPU:
```bash
cd model
CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_P2P_DISABLE=1 \
  torchrun --nproc_per_node=4 --master_port=29501 \
  train.py --epochs 100 --batch 64 --save_steps 10 --save_name my_run
```

Key arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_root` | *(required)* | Path to demo dataset root |
| `--save_name` | `encode_act` | Checkpoint directory name under `weights/` |
| `--epochs` | `8000` | Training epochs |
| `--batch` | `8` | Batch size per GPU |
| `--num_queries` | `10` | Action chunk length |
| `--frame_size` | `128` | Camera resolution (H=W) |
| `--lr` | `1e-5` | Learning rate |

---

## Simulation Evaluation (LIBERO)

```bash
cd model
python evaluate.py \
  --checkpoint weights/my_run/policy_best.pth \
  --norm-path weights/my_run/normalization_stats.npz \
  --task-suite libero_goal
```
