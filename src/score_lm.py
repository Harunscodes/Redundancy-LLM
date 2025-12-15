from __future__ import annotations
import math
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

@torch.no_grad()
def score_bits_per_char(
    model_name: str,
    text: str,
    *,
    max_len: int = 512,
    stride: int = 256,
    device: str = "mps",
) -> dict:
    """
    Sliding-window evaluation:
    - tokenize text into z_1..z_N
    - for each window, compute next-token NLL
    - only accumulate last `stride` predictions to avoid double-counting
    """
    if stride <= 0 or max_len <= 2:
        raise ValueError("stride must be > 0 and max_len must be > 2")
    if stride >= max_len:
        raise ValueError("stride must be < max_len")

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"][0].to(device)
    n_tokens = int(input_ids.size(0))
    if n_tokens < 2:
        raise ValueError("Text too short after normalization/tokenization.")

    total_nll_nats = 0.0
    total_scored_token_preds = 0

    for start in tqdm(range(0, n_tokens - 1, stride), desc="Scoring windows"):
        end = min(start + max_len, n_tokens)
        window = input_ids[start:end]  # length T

        out = model(window.unsqueeze(0))
        logits = out.logits[0]  # [T, V]

        target = window[1:]          # [T-1]
        pred_logits = logits[:-1, :] # [T-1, V]

        log_probs = torch.log_softmax(pred_logits, dim=-1)
        token_nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1)  # [T-1]

        tail = min(stride, int(token_nll.numel()))
        total_nll_nats += float(token_nll[-tail:].sum().item())
        total_scored_token_preds += tail

        if end == n_tokens:
            break

    total_bits = total_nll_nats / math.log(2)
    C = len(text)
    bpc = total_bits / C

    return {
        "model_name": model_name,
        "device": device,
        "max_len": max_len,
        "stride": stride,
        "chars_C": C,
        "tokens_N": n_tokens,
        "scored_token_preds": total_scored_token_preds,
        "total_bits": total_bits,
        "bits_per_char": bpc,
    }
