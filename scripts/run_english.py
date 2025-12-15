import json
from pathlib import Path
import torch

from src.normalize import normalize_az_space
from src.score_lm import score_bits_per_char
from src.compute_redundancy import redundancy_from_bpc

def main():
    raw_path = Path("data/english_raw.txt")
    if not raw_path.exists():
        raise FileNotFoundError("Create data/english_raw.txt (not committed to git)")

    raw = raw_path.read_text(encoding="utf-8", errors="ignore")
    txt = normalize_az_space(raw)

    # For a quick first run, optionally limit size:
    # txt = txt[:2_000_000]  # 2M chars

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    results = score_bits_per_char(
        model_name="gpt2",
        text=txt,
        max_len=512,
        stride=256,
        device=device,
    )

    bpc = results["bits_per_char"]
    R = redundancy_from_bpc(bpc, alphabet_size=27)
    results["redundancy"] = R
    results["alphabet_size"] = 27

    out_path = Path("data/results_english.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
