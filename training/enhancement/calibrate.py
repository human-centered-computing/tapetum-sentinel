"""Calibration utility for Retinex Tapetum Enhancement parameters on low-light imagery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from services.common.contracts import EnhancementConfig
from services.enhancement.retinex import enhance_retinex_tapetum


@dataclass(frozen=True)
class CalibrationResult:
    best_config: EnhancementConfig
    score: float
    avg_luminance_after: float
    avg_contrast_after: float
    trials_evaluated: int


def calibrate_retinex_parameters(
    low_light_images: list[np.ndarray],
    target_luminance: float = 0.45,
    target_contrast: float = 0.22,
) -> CalibrationResult:
    """Grid-search Retinex Tapetum gain/gamma/blend values for balanced night-vision recovery."""
    if not low_light_images:
        raise ValueError("Provide at least one image for Retinex calibration.")

    best_score = float("-inf")
    best_cfg = EnhancementConfig(force=True)
    best_luma = 0.0
    best_contrast = 0.0
    trials = 0

    for gain in (1.2, 1.5, 2.0):
        for gamma in (0.60, 0.75, 0.90):
            for blend in (0.65, 0.85):
                trials += 1
                cfg = EnhancementConfig(
                    enabled=True,
                    tapetum_gain=gain,
                    gamma=gamma,
                    blend_strength=blend,
                    force=True,
                )
                lumas: list[float] = []
                contrasts: list[float] = []
                for img in low_light_images:
                    _, metrics = enhance_retinex_tapetum(img, cfg)
                    lumas.append(metrics.mean_luminance_after)
                    contrasts.append(metrics.contrast_after)

                avg_luma = float(np.mean(lumas))
                avg_contrast = float(np.mean(contrasts))
                # Penalize deviation from natural target exposure & contrast without clipping
                score = -(
                    abs(avg_luma - target_luminance) * 1.5
                    + abs(avg_contrast - target_contrast) * 1.2
                )
                if score > best_score:
                    best_score = score
                    best_cfg = cfg
                    best_luma = avg_luma
                    best_contrast = avg_contrast

    return CalibrationResult(
        best_config=best_cfg,
        score=round(best_score, 4),
        avg_luminance_after=round(best_luma, 4),
        avg_contrast_after=round(best_contrast, 4),
        trials_evaluated=trials,
    )
