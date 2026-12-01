import numpy as np

from services.common.contracts import EnhancementConfig
from services.enhancement.retinex import enhance_retinex_tapetum
from training.enhancement.calibrate import calibrate_retinex_parameters


def _make_dark_scene() -> np.ndarray:
    img = np.full((120, 160, 3), 14, dtype=np.uint8)
    img[30:60, 40:80] = (48, 22, 18)
    img[70:100, 95:135] = (18, 30, 52)
    return img


def test_retinex_enhances_low_light_frame() -> None:
    dark = _make_dark_scene()
    enhanced, metrics = enhance_retinex_tapetum(dark, EnhancementConfig(enabled=True))
    assert metrics.applied is True
    assert enhanced.shape == dark.shape
    assert enhanced.dtype == np.uint8
    assert metrics.mean_luminance_after > metrics.mean_luminance_before
    assert metrics.contrast_after > metrics.contrast_before


def test_retinex_bypasses_well_lit_frame_unless_forced() -> None:
    rng = np.random.default_rng(42)
    bright = np.clip(rng.normal(loc=160, scale=50, size=(96, 128, 3)), 0, 255).astype(np.uint8)

    unchanged, m_auto = enhance_retinex_tapetum(bright, EnhancementConfig(enabled=True, force=False))
    assert m_auto.applied is False
    assert np.array_equal(unchanged, bright)

    forced, m_forced = enhance_retinex_tapetum(bright, EnhancementConfig(enabled=True, force=True))
    assert m_forced.applied is True
    assert forced.shape == bright.shape


def test_retinex_calibration_selects_valid_config() -> None:
    dark = _make_dark_scene()
    result = calibrate_retinex_parameters([dark])
    assert result.trials_evaluated == 18
    assert result.avg_luminance_after > 0.2
    assert result.avg_contrast_after > 0.08
    assert result.best_config.enabled is True
