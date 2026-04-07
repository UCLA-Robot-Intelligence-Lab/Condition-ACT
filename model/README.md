# model — Point-Conditioned ACT

Gaze-point-conditioned ACT with a GMM policy head. This is the architecture that worked for point conditioning.

## How the conditioning works

The raw 2D gaze point `(x, y) ∈ [0, 1]²` (from `bird_annotations.npy`) is first encoded to a 768-dim vector via a small learned MLP (`core.py:125-129`). That embedding is then injected in three places:

### 1. FiLM in the ResNet backbone — `model.py:107-122`

Four linear projections (`lang_proj1`–`lang_proj4`, `model.py:83-86`) each map the 768-dim embedding to scale/shift parameters that modulate ResNet feature maps after layers 1–4 via `(1 + γ) * h + β` (`model.py:89-95`). The backbone sees the gaze condition at every spatial scale.

### 2. Prepended token in the transformer encoder — `core.py:212-215`

The gaze embedding is projected to `hidden_dim` and prepended to the encoder's input sequence alongside the proprioception token: `[proprio, gaze, image_patches...]`. The encoder can attend between the gaze token and all visual tokens.

### 3. Concatenation before the GMM head — `core.py:231-233`

After the decoder, the gaze embedding is projected to 128-dim and concatenated onto every query output vector. The GMM head's first linear layer physically cannot skip these features — this is the hard pathway that forces the network to use the condition.

**All three are required.** Removing pathways 1 and 2 (keeping only 3) does not produce a policy that follows the gaze — the transformer learns to ignore the token (pathway 2) and FiLM alone (pathway 1) is insufficient. The dense concatenation in pathway 3 is necessary but not sufficient on its own.

## Files

| File | Description |
|------|-------------|
| `core.py` | `DETRPolicy` — full model forward pass, gaze encoder MLP, all three injection points, GMM head |
| `model.py` | `Backbone` (ResNet + FiLM) and `Transformer` (encoder + decoder) |
| `loader.py` | `EncodeACTDataset` — loads `.mp4` videos + `.npy` arrays, computes normalization stats |
| `train.py` | Training loop with DDP support; saves checkpoints to `weights/<save_name>/` |
| `evaluate.py` | LIBERO simulation evaluation. **Note:** currently uses BERT task embeddings as condition (stale copy from encode-act) — needs updating to pass a live 2D gaze point |
| `position_encoding.py` | 2D sinusoidal positional encodings for the transformer |
| `verify_videos.py` | Scans dataset for missing/corrupt files before training |

## Data format

Each demo folder under `data_root` must contain:

| File | Shape | Description |
|------|-------|-------------|
| `bird.mp4` | `(T, H, W, 3)` | Bird-view camera |
| `front.mp4` | `(T, H, W, 3)` | Front camera |
| `wrist.mp4` | `(T, H, W, 3)` | Wrist camera |
| `qpos.npy` | `(T, 7)` | True robot joint positions |
| `actions.npy` | `(T, 7)` | Control targets |
| `bird_annotations.npy` | `(T, 2)` | Gaze pixel coordinates, normalized to `[0, 1]` |

## Training

```bash
python train.py --data_root /path/to/data --save_name my_run --frame_size 128
```

Multi-GPU:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_P2P_DISABLE=1 \
  torchrun --nproc_per_node=4 --master_port=29501 \
  train.py --epochs 100 --batch 64 --save_steps 10 --save_name my_run
```
