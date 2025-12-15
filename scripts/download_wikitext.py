from datasets import load_dataset
from pathlib import Path

def main():
    # Choose dataset:
    # - "wikitext-2-raw-v1"  (~2M tokens, fast)
    # - "wikitext-103-raw-v1" (~100M tokens, publication-grade)
    DATASET_NAME = "wikitext-103-raw-v1"

    # Optional character limit (set to None to keep everything)
    MAX_CHARS = 5_000_000   # 5 million characters is enough for stable estimates

    print(f"Downloading WikiText: {DATASET_NAME}")
    ds = load_dataset("wikitext", DATASET_NAME)

    # Concatenate all splits (train/valid/test)
    texts = []
    for split in ["train", "validation", "test"]:
        texts.extend(ds[split]["text"])

    full_text = "\n".join(texts)

    if MAX_CHARS is not None:
        full_text = full_text[:MAX_CHARS]

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)

    out_path = out_dir / "english_raw.txt"
    out_path.write_text(full_text, encoding="utf-8")

    print(f"Wrote {len(full_text):,} characters to {out_path}")

if __name__ == "__main__":
    main()
