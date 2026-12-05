"""E2E NLG data: turn a restaurant meaning representation (MR) into a sentence.

Example row
  MR : name[The Eagle], eatType[coffee shop], food[French], priceRange[moderate]
  ref: The Eagle is a moderately priced coffee shop that serves French food.

Training text (same "||" separator as the LoRA paper's GPT-2 E2E setup):
  "<MR> || <ref><eos>"
The loss is computed only on the "<ref><eos>" part: prompt tokens get label -100 (ignored).
"""
import random
from collections import OrderedDict

import torch

SEP = " ||"


def load_e2e():
    """Parquet copy first (works with new `datasets` versions that refuse script datasets)."""
    from datasets import load_dataset
    try:
        return load_dataset("tuetschek/e2e_nlg", revision="refs/convert/parquet")
    except Exception:
        return load_dataset("tuetschek/e2e_nlg")


def encode(tokenizer, mr, ref, max_len=128):
    prompt = tokenizer(mr + SEP)["input_ids"]
    target = tokenizer(" " + ref)["input_ids"] + [tokenizer.eos_token_id]
    ids = (prompt + target)[:max_len]
    labels = ([-100] * len(prompt) + target)[:max_len]
    return {"input_ids": ids, "labels": labels}


def make_collate(pad_id):
    """Right-pad a list of examples to the longest one in the batch."""
    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}
    return collate


def build_splits(tokenizer, n_train=8000, n_val=1000, n_test_mrs=300, seed=0, n_test_rows=1000):
    """Fixed subsets (same for every run, independent of the training seed):
       train/val: random rows; test: `n_test_mrs` unique MRs, each with ALL its references for BLEU."""
    ds = load_e2e()
    rng = random.Random(seed)

    def rows(split, n):
        idx = list(range(len(ds[split])))
        rng.shuffle(idx)
        return [encode(tokenizer, ds[split][i]["meaning_representation"],
                       ds[split][i]["human_reference"]) for i in idx[:n]]

    refs = OrderedDict()                      # MR -> list of human references
    for ex in ds["test"]:
        refs.setdefault(ex["meaning_representation"], []).append(ex["human_reference"])
    mrs = list(refs)
    rng.shuffle(mrs)
    test = [(mr, refs[mr]) for mr in mrs[:n_test_mrs]]
    # test_rows: held-out loss on the TEST split (never used for stopping / model selection)
    return rows("train", n_train), rows("validation", n_val), test, rows("test", n_test_rows)


@torch.no_grad()
def eval_loss(model, loader, device):
    """Mean cross-entropy per target token (prompt and padding excluded)."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss                       # HF shifts labels by one internally
        n = (batch["labels"][:, 1:] != -100).sum().item()
        total += loss.item() * n
        count += n
    return total / count


@torch.no_grad()
def eval_bleu(model, tokenizer, test, device, batch_size=32, max_new_tokens=64):
    """Greedy decoding on unique test MRs; corpus BLEU against all references of each MR."""
    import sacrebleu
    model.eval()
    tokenizer.padding_side = "left"           # generation needs the prompt flush against the output
    hyps = []
    for s in range(0, len(test), batch_size):
        prompts = [mr + SEP for mr, _ in test[s:s + batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
        for row in out[:, enc["input_ids"].shape[1]:]:
            hyps.append(tokenizer.decode(row, skip_special_tokens=True).strip().split("\n")[0])
    tokenizer.padding_side = "right"
    n_refs = max(len(r) for _, r in test)
    streams = [[r[k] if k < len(r) else None for _, r in test] for k in range(n_refs)]
    return sacrebleu.corpus_bleu(hyps, streams).score, hyps[:5]
