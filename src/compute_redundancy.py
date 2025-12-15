import math

def redundancy_from_bpc(bits_per_char: float, alphabet_size: int = 27) -> float:
    if alphabet_size <= 1:
        raise ValueError("alphabet_size must be > 1")
    Hmax = math.log2(alphabet_size)
    return 1.0 - (bits_per_char / Hmax)
