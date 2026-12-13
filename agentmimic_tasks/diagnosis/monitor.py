"""Detect the first persistent fault from consecutive 50 Hz position, velocity and command samples."""

from collections import deque

import numpy as np
from diagnose import HEALTHY, SAMPLES, alignment, baseline

PERSISTENCE = 8


class Monitor:
    """One instance consumes a single walk. Stop observing when it issues a diagnosis."""

    def __init__(self):
        self.samples = deque(maxlen=SAMPLES)
        self.candidate = HEALTHY
        self.streak = 0

    def observe(self, sample: np.ndarray) -> str | None:
        """Each row is a 12-joint vector of stance-relative position, speed or requested angle offset."""
        self.samples.append(sample)
        if len(self.samples) < SAMPLES:
            return None
        verdict = baseline(alignment(np.asarray(self.samples)))
        if verdict != self.candidate:
            self.candidate = verdict
            self.streak = 0
        if verdict == HEALTHY:
            return None
        self.streak += 1
        return verdict if self.streak == PERSISTENCE else None
