from typing import Any

import albumentations as A
import numpy as np


class MRIContrast(A.MultiplicativeNoise):
    """Use AlbumentationsX gain sampling without clipping z-scores to [0, 1]."""

    def apply(
        self, img: np.ndarray, multiplier: float | np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        return (img * multiplier).astype(np.float32)


class MRINoise(A.GaussNoise):
    """Use AlbumentationsX full-volume noise sampling without intensity clipping."""

    def apply_to_volume(
        self, volume: np.ndarray, noise_map: np.ndarray, **params: Any
    ) -> np.ndarray:
        return volume + noise_map
