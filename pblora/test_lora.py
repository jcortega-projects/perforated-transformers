"""Correctness checks for lora.py on a tiny random GPT-2 (runs offline in ~10 s on CPU).
   python test_lora.py"""
import copy
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from lora import apply_lora, merge_lora, count_trainable, LoRAConv1D

torch.manual_seed(0)
cfg = GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=512, n_positions=64,
                 bos_token_id=0, eos_token_id=0)
base = GPT2LMHeadModel(cfg).eval()
x = torch.randint(0, 512, (2, 16))

# 1. With B = 0 the LoRA model must equal the original model exactly.
model = copy.deepcopy(base)
paths = apply_lora(model, rank=4, alpha=8, sublayers=("attn.c_attn", "mlp.c_fc"))
assert torch.equal(model(x).logits, base(x).logits)
print("PASS 1: B=0 -> identical to pretrained model")

# 2. Only A and B train: 2 blocks * [(64+192) + (64+256)] * r=4
assert count_trainable(model) == 2 * ((64 + 192) + (64 + 256)) * 4, count_trainable(model)
print("PASS 2: trainable params =", count_trainable(model), "wrapped:", paths)

# 3. Training changes A/B only; frozen weights stay bit-identical.
frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
model.train()
first = None
for _ in range(30):
    loss = model(x, labels=x).loss
    first = first or loss.item()
    opt.zero_grad(); loss.backward(); opt.step()
assert loss.item() < first, (first, loss.item())
for n, p in model.named_parameters():
    if n in frozen:
        assert torch.equal(p, frozen[n]), n
print(f"PASS 3: loss {first:.3f} -> {loss.item():.3f}, backbone unchanged")

# 4. Merging folds B A into W: same outputs, no LoRA modules left.
model.eval()
merged = merge_lora(copy.deepcopy(model))
assert not any(isinstance(m, LoRAConv1D) for m in merged.modules())
torch.testing.assert_close(merged(x).logits, model(x).logits, rtol=1e-4, atol=1e-4)
print("PASS 4: merged model matches the adapter model")
