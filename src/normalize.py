import re

def normalize_az_space(text: str) -> str:
    """
    Channel definition (Shannon-like):
    - lowercase
    - keep a-z, map everything else to space
    - collapse whitespace
    Alphabet size = 27 (a-z + space).
    """
    text = text.lower()
    text = re.sub(r"[^a-z]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
