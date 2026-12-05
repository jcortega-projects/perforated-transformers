"""Check that lora.py matches Hugging Face PEFT (the reference LoRA implementation) exactly.

  python test_vs_peft.py              # tiny random GPT-2, offline, ~20 s on CPU
  python test_vs_peft.py --pretrained # real GPT-2 small (run this on Colab)

Both models start from the SAME pretrained weights and the SAME initial A/B matrices (copied from
PEFT), see the SAME batches, and use the same AdamW. Then we compare: trainable parameter counts,
outputs before training, gradients, weights after training, outputs after training, merged weights.
"""
import argparse
import copy

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

from lora import apply_lora, count_trainable, merge_lora, LoRAConv1D

SUBS = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]


def lora_layers(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRAConv1D)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)

    if args.pretrained:
        base = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
        vocab = 50257
    else:
        base = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=64, n_head=2, vocab_size=512,
                                          n_positions=64, bos_token_id=0, eos_token_id=0))
        vocab = 512
    base.config.use_cache = False
    batches = [torch.randint(0, vocab, (4, 32)) for _ in range(args.steps)]

    for subs in [["attn.c_attn"], SUBS]:                       # paper default, then all four
        ref = get_peft_model(copy.deepcopy(base), LoraConfig(
            r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, target_modules=subs,
            fan_in_fan_out=True, bias="none"))                 # fan_in_fan_out: GPT-2 Conv1D
        ours = copy.deepcopy(base)
        apply_lora(ours, args.rank, args.alpha, subs)

        # copy PEFT's random A (and zero B) into ours so both start identical
        pairs = []
        for name, layer in lora_layers(ours).items():
            pl = ref.get_submodule("base_model.model." + name)
            with torch.no_grad():
                layer.A.weight.copy_(pl.lora_A["default"].weight)
                layer.B.weight.copy_(pl.lora_B["default"].weight)
            assert pl.scaling["default"] == layer.scale
            pairs.append((name, pl, layer))

        n_ref = sum(p.numel() for p in ref.parameters() if p.requires_grad)
        assert n_ref == count_trainable(ours), (n_ref, count_trainable(ours))

        def max_diff(a, b):
            return (a - b).abs().max().item()

        ref.train(); ours.train()
        x = batches[0]
        # GPT-2 has dropout 0.1 inside: reseed before each forward so both draw the same masks
        torch.manual_seed(123); a = ref(x).logits
        torch.manual_seed(123); b = ours(x).logits
        d0 = max_diff(a, b)

        opt_r = torch.optim.AdamW([p for p in ref.parameters() if p.requires_grad], lr=1e-3)
        opt_o = torch.optim.AdamW([p for p in ours.parameters() if p.requires_grad], lr=1e-3)
        grad_diff = 0.0
        for i, x in enumerate(batches):
            torch.manual_seed(1000 + i); lr_ = ref(x, labels=x).loss
            torch.manual_seed(1000 + i); lo = ours(x, labels=x).loss
            opt_r.zero_grad(); opt_o.zero_grad()
            lr_.backward(); lo.backward()
            for _, pl, layer in pairs:
                grad_diff = max(grad_diff,
                                max_diff(pl.lora_A["default"].weight.grad, layer.A.weight.grad),
                                max_diff(pl.lora_B["default"].weight.grad, layer.B.weight.grad))
            opt_r.step(); opt_o.step()

        w_diff = max(max(max_diff(pl.lora_A["default"].weight, l.A.weight),
                         max_diff(pl.lora_B["default"].weight, l.B.weight)) for _, pl, l in pairs)
        ref.eval(); ours.eval()
        x = batches[0]
        d1 = max_diff(ref(x).logits, ours(x).logits)
        merged_ref = ref.merge_and_unload()
        merged_ours = merge_lora(copy.deepcopy(ours))
        m_diff = max(max_diff(merged_ref.get_submodule(n).weight, merged_ours.get_submodule(n).weight)
                     for n, _, _ in pairs)
        frozen_ok = all(torch.equal(p, q) for (n, p), (_, q) in zip(
            base.named_parameters(), merged_ref.named_parameters()) if not any(s in n for s in subs))

        print(f"\n{subs}  rank={args.rank}  trainable params: PEFT {n_ref:,} = ours {count_trainable(ours):,}")
        print(f"  logits before training   max |diff| = {d0:.2e}")
        print(f"  gradients (all {args.steps} steps) max |diff| = {grad_diff:.2e}")
        print(f"  A/B after training       max |diff| = {w_diff:.2e}")
        print(f"  logits after training    max |diff| = {d1:.2e}  "
              f"(losses PEFT {lr_.item():.6f}, ours {lo.item():.6f})")
        print(f"  merged weights           max |diff| = {m_diff:.2e}")
        print(f"  untouched layers identical: {frozen_ok}")
        tol = 1e-5
        assert max(d0, grad_diff, w_diff, d1, m_diff) < tol and frozen_ok
        print("  PASS")


if __name__ == "__main__":
    main()
