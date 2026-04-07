"""
Gaze-conditioned ACT policy with GMM head.

DETR-style encoder-decoder with:
- FiLM-conditioned ResNet backbone (spatial encoding)
- 5-mode GMM policy head (replaces deterministic L1)
- Per-frame gaze point conditioning (2D → 768 via learned MLP encoder)
- Gaze concatenated before GMM head (dense pathway, can't be ignored)
"""
import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F
from model import build_backbone, build_transformer


class GMMHead(nn.Module):
    """Gaussian Mixture Model policy head.

    Based on LIBERO's GMMHead (libero/lifelong/models/policy_head.py).
    """

    def __init__(
        self,
        input_size,
        output_size,
        hidden_size=1024,
        num_layers=2,
        min_std=0.0001,
        num_modes=5,
        activation="softplus",
    ):
        super().__init__()
        self.num_modes = num_modes
        self.output_size = output_size
        self.min_std = min_std

        if num_layers > 0:
            sizes = [input_size] + [hidden_size] * num_layers
            layers = []
            for i in range(num_layers):
                layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.ReLU()]
            layers += [nn.Linear(sizes[-2], sizes[-1])]
            self.share = nn.Sequential(*layers)
        else:
            self.share = nn.Identity()

        self.mean_layer = nn.Linear(hidden_size, output_size * num_modes)
        self.logstd_layer = nn.Linear(hidden_size, output_size * num_modes)
        self.logits_layer = nn.Linear(hidden_size, num_modes)

        if activation == "softplus":
            self.actv = F.softplus
        else:
            self.actv = torch.exp

    def forward_fn(self, x):
        """Forward for a single time slice. x: (B, input_size)."""
        share = self.share(x)
        means = self.mean_layer(share).view(-1, self.num_modes, self.output_size)
        means = torch.tanh(means)
        logits = self.logits_layer(share)

        logstds = self.logstd_layer(share).view(-1, self.num_modes, self.output_size)
        stds = self.actv(logstds) + self.min_std
        return means, stds, logits

    def forward(self, x):
        """
        Args:
            x: (B, num_queries, hidden_dim) decoder output

        Returns:
            gmm: MixtureSameFamily distribution
        """
        if x.ndim == 3:
            # Apply forward_fn per timestep
            B, T, d = x.shape
            x_flat = x.reshape(B * T, d)
            means, scales, logits = self.forward_fn(x_flat)
            means = means.view(B, T, self.num_modes, self.output_size)
            scales = scales.view(B, T, self.num_modes, self.output_size)
            logits = logits.view(B, T, self.num_modes)
        elif x.ndim == 2:
            means, scales, logits = self.forward_fn(x)
        else:
            raise ValueError(f"GMMHead expects 2D or 3D input, got {x.ndim}D")

        compo = D.Normal(loc=means, scale=scales)
        compo = D.Independent(compo, 1)
        mix = D.Categorical(logits=logits)
        gmm = D.MixtureSameFamily(
            mixture_distribution=mix, component_distribution=compo
        )
        return gmm


class DETRPolicy(nn.Module):
    """
    ACT/DETR policy with GMM head and gaze conditioning.

    Single-frame input. Processes one observation through FiLM-conditioned
    ResNet backbones, feeds spatial tokens to the DETR encoder-decoder,
    then concatenates gaze before the GMM action head.

    Gaze input (2D) is first encoded to 768-dim via a learned MLP, then
    flows through the same pipeline that previously used BERT embeddings:
    FiLM backbone conditioning, prepended encoder token, and dense
    concatenation before the GMM head.
    """

    GAZE_EMBED_DIM = 768  # match BERT embedding size to keep downstream unchanged

    def __init__(self, backbones, transformer, state_dim, num_queries,
                 camera_names, condition_dim, num_modes=5):
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.condition_dim = condition_dim
        self.transformer = transformer
        hidden_dim = transformer.d_model

        # Gaze encoder: 2D point → 768-dim embedding (replaces BERT)
        # Everything downstream expects 768-dim, so we project up here.
        self.gaze_encoder = nn.Sequential(
            nn.Linear(condition_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.GAZE_EMBED_DIM),
        )

        # Gaze projection for feature-concatenation before GMM head
        # (dense pathway — can't be ignored by the GMM head)
        self.cond_proj_dim = 128
        self.cond_proj = nn.Sequential(
            nn.Linear(self.GAZE_EMBED_DIM, self.cond_proj_dim),
            nn.ReLU(),
            nn.Linear(self.cond_proj_dim, self.cond_proj_dim),
        )

        # GMM policy head — input is transformer output + gaze projection
        self.gmm_head = GMMHead(
            input_size=hidden_dim + self.cond_proj_dim,
            output_size=state_dim,
            hidden_size=1024,
            num_layers=2,
            num_modes=num_modes,
        )
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # Input projections
        self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
        self.backbones = nn.ModuleList(backbones)
        self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)

        # Gaze conditioning token encoder (operates on 768-dim gaze embedding)
        self.input_proj_condition = nn.Linear(self.GAZE_EMBED_DIM, hidden_dim)
        self.condition_mlp = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Positional embeddings for prepended tokens: [proprio, condition]
        self.additional_pos_embed = nn.Embedding(2, hidden_dim)

    def forward(self, qpos, image, condition):
        """
        Args:
            qpos: (B, state_dim) joint states
            image: (B, num_cam, C, H, W) camera images
            condition: (B, 2) raw gaze point, normalized to [0, 1]

        Returns:
            gmm: MixtureSameFamily distribution over (B, num_queries, state_dim)
        """
        bs = qpos.shape[0]

        # Encode raw 2D gaze to 768-dim embedding (replaces BERT)
        cond_emb = self.gaze_encoder(condition)  # (B, 768)

        proprio_input = self.input_proj_robot_state(qpos)  # (B, hidden)
        cond_input = self.input_proj_condition(cond_emb)
        cond_input = self.condition_mlp(cond_input)  # (B, hidden)

        # Process each camera through its backbone with FiLM conditioning
        cam_features = []
        cam_pos = []
        for cam_id, cam_name in enumerate(self.camera_names):
            features, pos = self.backbones[cam_id](
                image[:, cam_id], langs=cond_emb
            )
            features = features[0]
            pos = pos[0]
            cam_features.append(self.input_proj(features))
            cam_pos.append(pos)

        # Concatenate cameras along width: (B, hidden, H, W_total)
        src = torch.cat(cam_features, axis=3)
        pos_embed = torch.cat(cam_pos, axis=3)

        # Flatten spatial dims: (B, hidden, H*W_total) -> (H*W_total, B, hidden)
        src = src.flatten(2).permute(2, 0, 1)  # (HW, B, D)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)  # (HW, B, D)

        # Positional encoding has batch=1; expand to match actual batch size
        if pos_embed.shape[1] == 1 and bs > 1:
            pos_embed = pos_embed.expand(-1, bs, -1)

        # Prepare query embeddings
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)

        # Prepend [proprio, condition] tokens with their positional embeddings
        additional_pos = self.additional_pos_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        pos_embed = torch.cat([additional_pos, pos_embed], dim=0)
        addition_input = torch.stack([proprio_input, cond_input], dim=0)  # (2, B, D)
        src = torch.cat([addition_input, src], dim=0)  # (2+HW, B, D)

        # Transformer encoder-decoder
        tgt = torch.zeros_like(query_embed)
        memory = self.transformer.encoder(src, pos=pos_embed)
        hs = self.transformer.decoder(
            tgt, memory, pos=pos_embed, query_pos=query_embed
        )

        # hs shape: (1, num_queries, B, D) or (num_queries, B, D)
        if hs.dim() == 4:
            hs = hs.squeeze(0)
        hs = hs.transpose(0, 1)  # (B, num_queries, D)

        # Feature-concatenate gaze onto every query's output vector.
        # This forces the GMM head to process gaze (dense matmul can't skip it).
        cond_feat = self.cond_proj(cond_emb)  # (B, cond_proj_dim)
        cond_feat = cond_feat.unsqueeze(1).expand(-1, hs.shape[1], -1)  # (B, num_queries, cond_proj_dim)
        hs = torch.cat([hs, cond_feat], dim=-1)  # (B, num_queries, hidden_dim + cond_proj_dim)

        gmm = self.gmm_head(hs)
        return gmm


def build(args):
    """Build the policy model."""
    state_dim = getattr(args, 'state_dim', 7)
    condition_dim = getattr(args, "condition_dim", None)
    if condition_dim is None:
        condition_dim = getattr(args, "task_dim", None)
    if condition_dim is None:
        raise ValueError("encode-act requires args.condition_dim (task embedding dimension)")

    num_modes = getattr(args, "num_modes", 5)

    backbones = []
    for _ in args.camera_names:
        backbone = build_backbone(args)
        backbones.append(backbone)

    transformer = build_transformer(args)

    model = DETRPolicy(
        backbones,
        transformer,
        state_dim=state_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        condition_dim=condition_dim,
        num_modes=num_modes,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters / 1e6,))

    return model
