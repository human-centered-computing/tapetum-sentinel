"""Retinex Tapetum Enhancement: Multi-Scale Retinex with Color Restoration + adaptive low-light gain."""

from __future__ import annotations

import time

import numpy as np
from PIL import Image, ImageFilter

from services.common.contracts import EnhancementConfig, EnhancementMetrics


def compute_luminance_and_contrast(image: np.ndarray) -> tuple[float, float]:
    """Return normalized mean Rec.709 luminance and RMS contrast in [0, 1]."""
    arr = image.astype(np.float32) / 255.0
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    return (float(np.mean(luma)), float(np.std(luma)))


def _gaussian_blur_rgb(image_f32: np.ndarray, sigma: float) -> np.ndarray:
    """Fast RGB Gaussian blur using Pillow's C implementation (no OpenCV/SciPy required)."""
    clipped = np.clip(image_f32, 0.0, 255.0).astype(np.uint8)
    pil_img = Image.fromarray(clipped, mode="RGB")
    blurred = pil_img.filter(ImageFilter.GaussianBlur(radius=max(0.5, float(sigma))))
    return np.asarray(blurred, dtype=np.float32)


def enhance_retinex_tapetum(
    image: np.ndarray,
    config: EnhancementConfig | None = None,
) -> tuple[np.ndarray, EnhancementMetrics]:
    """Enhance low-light or degraded drone frames using Retinex Tapetum processing.

    Combines:
    1. Multi-Scale Retinex (MSR) illumination-reflectance separation.
    2. Color Restoration (MSRCR) to preserve natural field/aerial hues.
    3. Tapetum-inspired shadow reflection gain + adaptive gamma curve that amplifies
       underexposed areas without blowing out bright highlights.
    """
    cfg = config or EnhancementConfig()
    start = time.perf_counter()

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {image.shape}")

    luma_before, contrast_before = compute_luminance_and_contrast(image)

    if not cfg.enabled:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return (
            image.copy(),
            EnhancementMetrics(
                applied=False,
                mean_luminance_before=round(luma_before, 4),
                mean_luminance_after=round(luma_before, 4),
                contrast_before=round(contrast_before, 4),
                contrast_after=round(contrast_before, 4),
                processing_ms=round(elapsed_ms, 2),
            ),
        )

    is_low_light_or_flat = (luma_before < cfg.low_light_threshold) or (contrast_before < 0.14)
    if not cfg.force and not is_low_light_or_flat:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return (
            image.copy(),
            EnhancementMetrics(
                applied=False,
                mean_luminance_before=round(luma_before, 4),
                mean_luminance_after=round(luma_before, 4),
                contrast_before=round(contrast_before, 4),
                contrast_after=round(contrast_before, 4),
                processing_ms=round(elapsed_ms, 2),
            ),
        )

    img_f = image.astype(np.float32) + 1.0  # avoid log(0)
    sigmas = cfg.sigmas or [15.0, 80.0, 200.0]

    # 1. Multi-Scale Retinex
    msr = np.zeros_like(img_f, dtype=np.float32)
    log_img = np.log(img_f)
    for sigma in sigmas:
        blurred = _gaussian_blur_rgb(image.astype(np.float32), sigma) + 1.0
        msr += log_img - np.log(blurred)
    msr /= float(len(sigmas))

    # 2. Color Restoration (MSRCR)
    channel_sum = np.sum(img_f, axis=2, keepdims=True)
    crf = np.log(cfg.color_restoration_alpha * (img_f / (channel_sum + 1e-6)) + 1.0)
    msrcr = msr * crf

    # Robust per-channel percentile stretch to [0, 1]
    restored = np.empty_like(msrcr, dtype=np.float32)
    for c in range(3):
        ch = msrcr[:, :, c]
        lo = float(np.percentile(ch, 1.0))
        hi = float(np.percentile(ch, 99.0))
        if hi - lo < 1e-5:
            restored[:, :, c] = np.clip(image[:, :, c].astype(np.float32) / 255.0, 0.0, 1.0)
        else:
            restored[:, :, c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)

    # 3. Tapetum-inspired low-light adaptive gain (boosts shadow reflectance gently)
    orig_norm = image.astype(np.float32) / 255.0
    luma_map = (
        0.2126 * orig_norm[:, :, 0]
        + 0.7152 * orig_norm[:, :, 1]
        + 0.0722 * orig_norm[:, :, 2]
    )[:, :, None]
    shadow_weight = np.clip(1.0 - luma_map, 0.0, 1.0) ** 1.25
    tapetum_lifted = np.clip(
        orig_norm * (1.0 + (cfg.tapetum_gain - 1.0) * shadow_weight),
        0.0,
        1.0,
    )
    tapetum_lifted = np.power(np.clip(tapetum_lifted, 1e-6, 1.0), cfg.gamma)

    # Blend Retinex local detail with Tapetum shadow-lifted base
    blend = float(np.clip(cfg.blend_strength, 0.0, 1.0))
    combined = blend * (0.55 * restored + 0.45 * tapetum_lifted) + (1.0 - blend) * orig_norm
    enhanced = np.clip(np.round(combined * 255.0), 0, 255).astype(np.uint8)

    luma_after, contrast_after = compute_luminance_and_contrast(enhanced)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return (
        enhanced,
        EnhancementMetrics(
            applied=True,
            mean_luminance_before=round(luma_before, 4),
            mean_luminance_after=round(luma_after, 4),
            contrast_before=round(contrast_before, 4),
            contrast_after=round(contrast_after, 4),
            processing_ms=round(elapsed_ms, 2),
        ),
    )
