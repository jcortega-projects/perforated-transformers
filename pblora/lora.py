"""LoRA for Hugging Face GPT-2 (which uses Conv1D layers instead of nn.Linear).

GPT-2 Conv1D computes  y = x @ W + b  with W stored as [in_features, out_features].
LoRA keeps W frozen and learns a low-rank update:

    y = x @ W + b  +  scale * B(A(x))        A: in -> r,  B: r -> out,  scale = alpha / r

A starts random and B starts at zero, so at step 0 the model is exactly pretrained GPT-2.
"""
import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D

# The four projection layers inside each GPT-2 block that LoRA can target.
SUBLAYERS = {
    "attn.c_attn": (768, 2304),   # x -> fused Q, K, V
    "attn.c_proj": (768, 768),    # attention output projection
    "mlp.c_fc":    (768, 3072),   # MLP up-projection
    "mlp.c_proj":  (3072, 768),   # MLP down-projection
}


class LoRAConv1D(nn.Module):
    def __init__(self, base: Conv1D, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)                 # pretrained weights never change
        in_dim, out_dim = base.weight.shape             # Conv1D stores [in, out]
        self.rank = rank
        self.scale = alpha / rank
        self.A = nn.Linear(in_dim, rank, bias=False)    # PB can wrap this ...
        self.B = nn.Linear(rank, out_dim, bias=False)   # ... and/or this
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)  # same init as PEFT
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x)) * self.scale

    @torch.no_grad()
    def merged(self) -> Conv1D:
        """Fold the adapter into W so inference costs nothing extra.
        x @ A^T @ B^T = x @ (B A)^T, so W_new = W + scale * (B A)^T  (shape [in, out])."""
        in_dim, out_dim = self.base.weight.shape
        out = Conv1D(out_dim, in_dim)
        out.weight.copy_(self.base.weight + self.scale * (self.B.weight @ self.A.weight).T)
        out.bias.copy_(self.base.bias)
        return out.to(self.base.weight.device)


def apply_lora(model, rank=8, alpha=16, sublayers=("attn.c_attn",), blocks=None):
    """Freeze the whole model, then wrap the chosen sublayers of the chosen blocks with LoRA.
    Returns the list of wrapped module paths, e.g. 'transformer.h.0.attn.c_attn'."""
    model.requires_grad_(False)
    n_blocks = len(model.transformer.h)
    blocks = list(range(n_blocks)) if blocks is None else list(blocks)
    paths = []
    for i in blocks:
        block = model.transformer.h[i]
        for sub in sublayers:
            parent_name, child_name = sub.split(".")          # 'attn', 'c_attn'
            parent = getattr(block, parent_name)
            setattr(parent, child_name, LoRAConv1D(getattr(parent, child_name), rank, alpha))
            paths.append(f"transformer.h.{i}.{sub}")
    return paths


def merge_lora(model):
    """Replace every LoRAConv1D by its merged Conv1D (used only for the latency measurement)."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRAConv1D):
                setattr(module, child_name, child.merged())
    return model


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lora_params_per_rank(sublayers=("attn.c_attn",), n_blocks=12):
    """Trainable params that ONE unit of rank costs: sum over layers of (in + out)."""
    return n_blocks * sum(i + o for i, o in (SUBLAYERS[s] for s in sublayers))


def dendrite_params(sublayers=("attn.c_attn",), rank=8, pb_on="A", n_blocks=12, n_dendrites=1):
    """Params added by integrated PB dendrites. A dendrite is a copy of the wrapped layer plus one
    output weight per neuron:  on A: in*r + r,  on B: r*out + out."""
    total = 0
    for s in sublayers:
        i, o = SUBLAYERS[s]
        if "A" in pb_on:
            total += i * rank + rank
        if "B" in pb_on:
            total += rank * o + o
    return n_blocks * n_dendrites * total


def matched_rank(sublayers=("attn.c_attn",), rank=8, pb_on="A", n_blocks=12, n_dendrites=1):
    """Plain-LoRA rank with (about) the same trainable params as LoRA-rank-r + PB dendrites."""
    per_rank = lora_params_per_rank(sublayers, n_blocks)
    total = per_rank * rank + dendrite_params(sublayers, rank, pb_on, n_blocks, n_dendrites)
    return round(total / per_rank), total


if __name__ == "__main__":
    # Parameter-count check (pure arithmetic, no model download needed).
    print(f"LoRA r=8 on c_attn, 12 blocks: {lora_params_per_rank() * 8:,} params")
    for pb_on in ["A", "B", "AB"]:
        r, total = matched_rank(pb_on=pb_on)
        print(f"  r=8 + 1 dendrite on {pb_on:2s}: {total:,} params  -> matched plain LoRA rank {r} "
              f"({lora_params_per_rank() * r:,})")
