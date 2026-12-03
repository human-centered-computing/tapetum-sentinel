"""Pluggable image enhancement models: built-in algorithms + universal ONNX & HTTP adapters."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx
import numpy as np

from services.common.contracts import EnhancementConfig
from services.common.media import decode_image_base64, encode_image_base64
from services.enhancement.retinex import compute_luminance_and_contrast, enhance_retinex_tapetum


def compute_sharpness(image: np.ndarray) -> float:
    """Estimate image edge sharpness via mean absolute Laplacian gradient magnitude (0..1 scale)."""
    arr = image.astype(np.float32) / 255.0
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    if luma.shape[0] < 3 or luma.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * luma[1:-1, 1:-1]
        + luma[:-2, 1:-1]
        + luma[2:, 1:-1]
        + luma[1:-1, :-2]
        + luma[1:-1, 2:]
    )
    return float(np.mean(np.abs(lap)))


class EnhancerResult:
    """Standardized output returned by every EnhancerPlugin."""

    def __init__(
        self,
        *,
        image: np.ndarray,
        applied: bool,
        mean_luminance_before: float,
        mean_luminance_after: float,
        contrast_before: float,
        contrast_after: float,
        sharpness_before: float,
        sharpness_after: float,
        processing_ms: float,
    ) -> None:
        self.image = image
        self.applied = applied
        self.mean_luminance_before = mean_luminance_before
        self.mean_luminance_after = mean_luminance_after
        self.contrast_before = contrast_before
        self.contrast_after = contrast_after
        self.sharpness_before = sharpness_before
        self.sharpness_after = sharpness_after
        self.processing_ms = processing_ms


class EnhancerPlugin(Protocol):
    """Model-independent interface implemented by any image enhancement model."""

    enhancer_id: str
    display_name: str
    provider: str

    def enhance(
        self, image: np.ndarray, params: dict[str, Any] | None = None
    ) -> EnhancerResult:
        ...


def _finalize_result(
    original: np.ndarray,
    enhanced: np.ndarray,
    applied: bool,
    start_ts: float,
) -> EnhancerResult:
    luma_b, cont_b = compute_luminance_and_contrast(original)
    luma_a, cont_a = compute_luminance_and_contrast(enhanced)
    sharp_b = compute_sharpness(original)
    sharp_a = compute_sharpness(enhanced)
    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    return EnhancerResult(
        image=enhanced,
        applied=applied,
        mean_luminance_before=round(luma_b, 4),
        mean_luminance_after=round(luma_a, 4),
        contrast_before=round(cont_b, 4),
        contrast_after=round(cont_a, 4),
        sharpness_before=round(sharp_b, 4),
        sharpness_after=round(sharp_a, 4),
        processing_ms=round(elapsed_ms, 2),
    )


class PassthroughEnhancer:
    """Identity baseline returning the original frame untouched."""

    provider = "builtin"

    def __init__(self, enhancer_id: str = "passthrough", display_name: str = "Original (No Enhancement)") -> None:
        self.enhancer_id = enhancer_id
        self.display_name = display_name

    def enhance(self, image: np.ndarray, params: dict[str, Any] | None = None) -> EnhancerResult:
        start = time.perf_counter()
        return _finalize_result(image, image.copy(), applied=False, start_ts=start)


class RetinexTapetumEnhancer:
    """Multi-Scale Retinex with Color Restoration + Tapetum shadow reflection gain."""

    provider = "builtin"

    def __init__(
        self,
        enhancer_id: str = "retinex_tapetum",
        display_name: str = "Retinex Tapetum (MSRCR + Shadow Gain)",
        default_params: dict[str, Any] | None = None,
    ) -> None:
        self.enhancer_id = enhancer_id
        self.display_name = display_name
        self.default_params = dict(default_params or {})

    def enhance(self, image: np.ndarray, params: dict[str, Any] | None = None) -> EnhancerResult:
        start = time.perf_counter()
        merged = {**self.default_params, **(params or {})}
        cfg = EnhancementConfig(
            enabled=True,
            sigmas=list(merged.get("sigmas", [15.0, 80.0, 200.0])),
            low_light_threshold=float(merged.get("low_light_threshold", 0.48)),
            tapetum_gain=float(merged.get("tapetum_gain", 1.45)),
            gamma=float(merged.get("gamma", 0.78)),
            color_restoration_alpha=float(merged.get("color_restoration_alpha", 125.0)),
            blend_strength=float(merged.get("blend_strength", 0.80)),
            force=bool(merged.get("force", True)),
        )
        enhanced, metrics = enhance_retinex_tapetum(image, cfg)
        return _finalize_result(image, enhanced, applied=metrics.applied, start_ts=start)


class AdaptiveCLAHEEnhancer:
    """Tile-based Contrast-Limited Adaptive Histogram Equalization on luminance (pure NumPy)."""

    provider = "builtin"

    def __init__(
        self,
        enhancer_id: str = "clahe_local_contrast",
        display_name: str = "Adaptive CLAHE Local Contrast",
        default_params: dict[str, Any] | None = None,
    ) -> None:
        self.enhancer_id = enhancer_id
        self.display_name = display_name
        self.default_params = dict(default_params or {})

    def enhance(self, image: np.ndarray, params: dict[str, Any] | None = None) -> EnhancerResult:
        start = time.perf_counter()
        merged = {**self.default_params, **(params or {})}
        grid_size = max(1, int(merged.get("grid_size", 4)))
        clip_limit = max(1.0, float(merged.get("clip_limit", 2.5)))
        blend = float(np.clip(merged.get("blend_strength", 0.85), 0.0, 1.0))

        rgb = image.astype(np.float32)
        luma = np.clip(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2], 0, 255)
        luma_u8 = luma.astype(np.uint8)
        h, w = luma_u8.shape

        # Compute clipped CDF lookup tables on a grid of tiles
        tile_h = max(1, h // grid_size)
        tile_w = max(1, w // grid_size)
        cdfs = np.zeros((grid_size, grid_size, 256), dtype=np.float32)

        for gy in range(grid_size):
            y0 = gy * tile_h
            y1 = h if gy == grid_size - 1 else (gy + 1) * tile_h
            for gx in range(grid_size):
                x0 = gx * tile_w
                x1 = w if gx == grid_size - 1 else (gx + 1) * tile_w
                tile = luma_u8[y0:y1, x0:x1]
                hist = np.bincount(tile.ravel(), minlength=256).astype(np.float32)
                avg_bin = max(1.0, float(tile.size) / 256.0)
                limit = clip_limit * avg_bin
                excess = np.maximum(hist - limit, 0.0).sum()
                hist = np.minimum(hist, limit) + (excess / 256.0)
                cdf = np.cumsum(hist)
                cdf = (cdf - cdf.min()) / max(1e-5, float(cdf.max() - cdf.min())) * 255.0
                cdfs[gy, gx] = cdf

        # Bilinearly interpolate tile LUTs per pixel
        ys = (np.arange(h, dtype=np.float32) + 0.5) / h * grid_size - 0.5
        xs = (np.arange(w, dtype=np.float32) + 0.5) / w * grid_size - 0.5
        ys = np.clip(ys, 0.0, grid_size - 1.0001)
        xs = np.clip(xs, 0.0, grid_size - 1.0001)

        y0_idx = np.floor(ys).astype(np.int32)
        x0_idx = np.floor(xs).astype(np.int32)
        y1_idx = np.minimum(y0_idx + 1, grid_size - 1)
        x1_idx = np.minimum(x0_idx + 1, grid_size - 1)
        wy = (ys - y0_idx)[:, None]
        wx = (xs - x0_idx)[None, :]

        vals = luma_u8
        tl = cdfs[y0_idx[:, None], x0_idx[None, :], vals]
        tr = cdfs[y0_idx[:, None], x1_idx[None, :], vals]
        bl = cdfs[y1_idx[:, None], x0_idx[None, :], vals]
        br = cdfs[y1_idx[:, None], x1_idx[None, :], vals]

        eq_luma = (
            (1.0 - wy) * ((1.0 - wx) * tl + wx * tr)
            + wy * ((1.0 - wx) * bl + wx * br)
        )
        blended_luma = blend * eq_luma + (1.0 - blend) * luma
        ratio = (blended_luma + 1.0) / (luma + 1.0)
        ratio = np.clip(ratio, 0.4, 3.8)[:, :, None]
        enhanced = np.clip(np.round(rgb * ratio), 0, 255).astype(np.uint8)
        return _finalize_result(image, enhanced, applied=True, start_ts=start)


class ZeroDCECurveEnhancer:
    """Zero-DCE inspired iterative quadratic light-enhancement curve (I_{n+1} = I_n + A * I_n * (1 - I_n))."""

    provider = "builtin"

    def __init__(
        self,
        enhancer_id: str = "zero_dce_curve",
        display_name: str = "Zero-DCE Light Curve",
        default_params: dict[str, Any] | None = None,
    ) -> None:
        self.enhancer_id = enhancer_id
        self.display_name = display_name
        self.default_params = dict(default_params or {})

    def enhance(self, image: np.ndarray, params: dict[str, Any] | None = None) -> EnhancerResult:
        start = time.perf_counter()
        merged = {**self.default_params, **(params or {})}
        iterations = max(1, min(12, int(merged.get("iterations", 6))))
        alpha_strength = float(np.clip(merged.get("alpha_strength", 0.85), 0.1, 1.0))

        x = image.astype(np.float32) / 255.0
        for _ in range(iterations):
            luma = (0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2])[:, :, None]
            # Spatially adaptive curve parameter A in [0, 1] targeting mid-tone ~0.55
            alpha_map = np.clip((0.60 - luma) * 1.8 * alpha_strength, -0.15, 0.98)
            x = np.clip(x + alpha_map * x * (1.0 - x), 0.0, 1.0)

        enhanced = np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)
        return _finalize_result(image, enhanced, applied=True, start_ts=start)


class MultiExposureHDRFusionEnhancer:
    """Synthetic multi-exposure bracketing fused via Mertens-like contrast & well-exposedness weights."""

    provider = "builtin"

    def __init__(
        self,
        enhancer_id: str = "gamma_hdr_fusion",
        display_name: str = "Multi-Exposure HDR Fusion",
        default_params: dict[str, Any] | None = None,
    ) -> None:
        self.enhancer_id = enhancer_id
        self.display_name = display_name
        self.default_params = dict(default_params or {})

    def enhance(self, image: np.ndarray, params: dict[str, Any] | None = None) -> EnhancerResult:
        start = time.perf_counter()
        merged = {**self.default_params, **(params or {})}
        gammas = [float(g) for g in merged.get("gammas", [0.45, 0.80, 1.25])]
        contrast_w = float(merged.get("contrast_weight", 0.55))

        base = np.clip(image.astype(np.float32) / 255.0, 1e-5, 1.0)
        accum = np.zeros_like(base, dtype=np.float32)
        weight_sum = np.zeros((base.shape[0], base.shape[1], 1), dtype=np.float32)

        for gamma in gammas:
            exp_img = np.power(base, gamma)
            # Well-exposedness Gaussian centered at 0.52
            exposedness = np.exp(-0.5 * ((exp_img - 0.52) / 0.24) ** 2)
            well_exp = np.prod(exposedness, axis=2, keepdims=True)
            # Local gradient magnitude as contrast score
            luma = 0.2126 * exp_img[:, :, 0] + 0.7152 * exp_img[:, :, 1] + 0.0722 * exp_img[:, :, 2]
            gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
            gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
            grad = (gx + gy)[:, :, None]
            weight = (well_exp + 1e-4) * ((grad + 0.05) ** contrast_w)
            accum += exp_img * weight
            weight_sum += weight

        fused = np.clip(accum / np.maximum(weight_sum, 1e-5), 0.0, 1.0)
        enhanced = np.clip(np.round(fused * 255.0), 0, 255).astype(np.uint8)
        return _finalize_result(image, enhanced, applied=True, start_ts=start)


class HTTPEnhancerPlugin:
    """Universal HTTP adapter allowing ANY external enhancement model (PyTorch, Zero-DCE, NAFNet, etc.)."""

    provider = "http"

    def __init__(
        self,
        *,
        enhancer_id: str,
        display_name: str,
        endpoint_url: str,
        default_params: dict[str, Any] | None = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.enhancer_id = enhancer_id
        self.display_name = display_name
        self.endpoint_url = endpoint_url.rstrip("/")
        self.default_params = dict(default_params or {})
        self.timeout_seconds = timeout_seconds

    def enhance(self, image: np.ndarray, params: dict[str, Any] | None = None) -> EnhancerResult:
        start = time.perf_counter()
        merged = {**self.default_params, **(params or {})}
        response = httpx.post(
            self.endpoint_url,
            json={
                "enhancer_id": self.enhancer_id,
                "image_base64": encode_image_base64(image),
                "params": merged,
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        enhanced = decode_image_base64(payload["image_base64"])
        return _finalize_result(image, enhanced, applied=True, start_ts=start)


class ONNXEnhancerPlugin:
    """Universal ONNX Runtime adapter for arbitrary NCHW [0,1] image-to-image enhancement checkpoints."""

    provider = "onnx"

    def __init__(
        self,
        *,
        enhancer_id: str,
        display_name: str,
        checkpoint_path: str | Path,
        default_params: dict[str, Any] | None = None,
    ) -> None:
        self.enhancer_id = enhancer_id
        self.display_name = display_name
        self.checkpoint_path = Path(checkpoint_path)
        self.default_params = dict(default_params or {})
        self._session: Any = None

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required to execute ONNX enhancer models (`pip install onnxruntime`)."
            ) from exc
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"ONNX enhancer checkpoint not found: {self.checkpoint_path}")
        self._session = ort.InferenceSession(str(self.checkpoint_path))
        return self._session

    def enhance(self, image: np.ndarray, params: dict[str, Any] | None = None) -> EnhancerResult:
        start = time.perf_counter()
        session = self._ensure_session()
        inp_name = session.get_inputs()[0].name
        tensor = (image.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        output = session.run(None, {inp_name: tensor})[0]
        if output.ndim == 4:
            output = output[0]
        if output.shape[0] == 3:
            output = output.transpose(1, 2, 0)
        if output.max() <= 1.5:
            output = output * 255.0
        enhanced = np.clip(np.round(output), 0, 255).astype(np.uint8)
        return _finalize_result(image, enhanced, applied=True, start_ts=start)


class CallableEnhancerPlugin:
    """Adapter wrapping any user-supplied Python callable `(np.ndarray, dict) -> np.ndarray`."""

    provider = "custom"

    def __init__(
        self,
        *,
        enhancer_id: str,
        display_name: str,
        fn: Callable[[np.ndarray, dict[str, Any]], np.ndarray],
        default_params: dict[str, Any] | None = None,
    ) -> None:
        self.enhancer_id = enhancer_id
        self.display_name = display_name
        self._fn = fn
        self.default_params = dict(default_params or {})

    def enhance(self, image: np.ndarray, params: dict[str, Any] | None = None) -> EnhancerResult:
        start = time.perf_counter()
        merged = {**self.default_params, **(params or {})}
        out = self._fn(image, merged)
        return _finalize_result(image, out.astype(np.uint8), applied=True, start_ts=start)
