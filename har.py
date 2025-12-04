"""Activity-derived targets for named, synthetic HAR inputs."""
from typing import NamedTuple
import numpy as np


def target(code):
    if type(code) not in (int, np.int32, np.int64) or code not in range(1, 7):
        raise ValueError("unknown HAR activity")
    return None if code == 6 else int(code in (2, 3))
