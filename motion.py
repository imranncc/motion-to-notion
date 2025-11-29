"""Synthetic activity recognition. Axis samples are expressed in g."""
from collections import deque
from dataclasses import dataclass
import numpy as np

HZ, WIDTH, STRIDE = 50, 128, 64
LABELS = ("S", "W", "R", "H")


@dataclass(frozen=True)
class Trial:
    group: int
    label: str
    samples: np.ndarray
