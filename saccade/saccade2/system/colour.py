"""Colour named right before the target, for example 'the red trash can icon' (EXP-137)."""
import re
import numpy as np

# Hue ranges in degrees.
HUE = dict(red=(345, 15), orange=(15, 42), yellow=(42, 70), green=(70, 170), blue=(180, 255), purple=(255, 310), pink=(300, 345))
HUE["violet"] = HUE["purple"]
FIRST = re.compile(r"^(?:(?:please )?(?:click|tap|press|select|choose)(?: on)? )?(?:the |a |an )?(?:(?:small|little|big|large|round|bright|dark|light) )*("+"|".join(HUE)+r")\b")


def share(x, name):
    """Part of each tight crop (N x 3 x 32 x 32 uint8) with that colour."""
    a = np.asarray(x, np.float32)
    r, g, b = a[:, 0], a[:, 1], a[:, 2]
    top, low = a.max(1), a.min(1)
    d = np.maximum(top-low, 1e-6)
    h = 60*np.where(top == r, (g-b)/d % 6, np.where(top == g, (b-r)/d+2, (r-g)/d+4))
    lo, hi = HUE[name]
    hit = (h >= lo) & (h < hi) if lo < hi else (h >= lo) | (h < hi)
    return (hit & (top-low > 60) & (top-low > .35*top)).mean((1, 2))


def bonus(text, x, weight=2., full=.1):
    m = FIRST.match(" ".join(text.casefold().split()))
    return weight*np.minimum(1, share(x[:, :3], m[1])/full) if m and len(x) else 0.
