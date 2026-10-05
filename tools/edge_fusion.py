"""Native-resolution edge fusion for the workshop (visual images, never temperatures)."""
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np


# Keep the legacy numerical IDs: alignment tools and saved presets use them.
ALGORITHMS = ("Canny", "Canny-L2", "Laplacian", "Sobel", "Roberts cross", "Scharr", "Clean Canny")
PREPROCESSORS = ("None", "Gaussian blur", "Median filter", "Bilateral filter", "Non-local means")
POSTPROCESSORS = ("None", "Close small gaps", "Remove small protrusions", "Dilate", "Erode")
BLEND_MODES = ("Normal", "Screen", "Multiply", "Overlay", "Soft light", "Add", "Difference")
EDGE_COLORS = ("white", "black", "red", "green", "blue", "yellow", "cyan", "magenta", "Auto contrast", "RGB colours")
PRESET_NAMES = ("Clean architectural", "Bold outlines", "Neon glow", "RGB overlay", "Subtle white")


@dataclass(frozen=True)
class EdgeFusionSettings:
    full_resolution: bool = False
    interpolation: str = "Cubic"
    colormap: str = "inferno"
    n_colors: int = 256
    tmin: float = 0.0
    tmax: float = 100.0
    col_low: str = "c"
    col_high: str = "c"
    algorithm: int = 3
    preprocess: str = "Bilateral filter"
    kernel: int = 3
    clahe: bool = False
    auto_threshold: bool = False
    sensitivity: int = 50
    threshold_low: int = 50
    threshold_high: int = 100
    normalize: bool = False
    edge_floor: int = 0
    min_component: int = 0
    postprocess: str = "None"
    line_width: int = 1
    edge_blur: bool = False
    blur_kernel: int = 3
    color: str = "white"
    opacity: float = 0.7
    blend_mode: str = "Normal"
    outline: bool = False
    glow: float = 0.0
    glow_radius: float = 3.0

    @classmethod
    def from_current(cls, image, edge_params):
        method, color, bilateral, blur, kernel, opacity = edge_params
        low, high = (100, 200) if method == 0 else (50, 100)
        return cls(
            colormap=image.colormap, n_colors=image.n_colors,
            tmin=float(image.tmin_shown), tmax=float(image.tmax_shown),
            col_low=image.user_lim_col_low, col_high=image.user_lim_col_high,
            algorithm=int(method), color=color, opacity=float(opacity),
            preprocess="Bilateral filter" if bilateral else "None",
            edge_blur=bool(blur), blur_kernel=int(kernel),
            threshold_low=low, threshold_high=high,
        )

    def legend_params(self):
        return {"colormap": self.colormap, "n_colors": self.n_colors,
                "tmin": self.tmin, "tmax": self.tmax,
                "col_low": self.col_low, "col_high": self.col_high}


class RenderCancelled(Exception):
    pass


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise RenderCancelled()


def _odd(value, maximum=31):
    value = max(1, min(maximum, int(value)))
    return value if value % 2 else value + 1


def extract_edges(rgb, settings):
    """Preprocess, detect and clean an edge mask at exactly the input dimensions."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    k = _odd(settings.kernel, 15)
    if settings.clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if settings.preprocess == "Gaussian blur":
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    elif settings.preprocess == "Median filter" and k > 1:
        gray = cv2.medianBlur(gray, k)
    elif settings.preprocess == "Bilateral filter":
        gray = cv2.bilateralFilter(gray, k, 75, 75)
    elif settings.preprocess == "Non-local means":
        gray = cv2.fastNlMeansDenoising(gray, None, 6, 7, 21)

    mode = int(settings.algorithm)
    if mode in (0, 1, 6):
        low, high = sorted((settings.threshold_low, settings.threshold_high))
        if settings.auto_threshold or mode == 6:
            if mode == 6 and settings.preprocess == "None":
                gray = cv2.GaussianBlur(gray, (5, 5), 0.9)
            dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            magnitude = cv2.magnitude(dx, dy)
            # A bounded sample avoids copying an entire 48MP gradient for quantiles.
            sample = magnitude[::max(1, gray.shape[0] // 500), ::max(1, gray.shape[1] // 500)]
            positive = sample[sample > 5]
            percentile = np.clip(97 - 0.27 * settings.sensitivity, 65, 97)
            high = max(20.0, float(np.percentile(positive, percentile))) if positive.size else 100.0
            low = high * 0.4
            del dx, dy, magnitude
        edges = cv2.Canny(gray, low, max(low + 1, high), L2gradient=mode != 0)
    elif mode == 2:
        edges = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3))
    elif mode in (3, 4, 5):
        if mode == 4:
            dx = cv2.filter2D(gray, cv2.CV_16S, np.array([[1, 0], [0, -1]], dtype=np.float32))
            dy = cv2.filter2D(gray, cv2.CV_16S, np.array([[0, 1], [-1, 0]], dtype=np.float32))
        elif mode == 5:
            dx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
            dy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
        else:
            dx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
            dy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        if settings.normalize or mode == 5:
            magnitude = cv2.magnitude(dx.astype(np.float32), dy.astype(np.float32))
            sample = magnitude[::max(1, gray.shape[0] // 500), ::max(1, gray.shape[1] // 500)]
            maximum = max(1.0, float(np.percentile(sample, 99)))
            edges = cv2.convertScaleAbs(magnitude, alpha=255.0 / maximum)
        else:
            # Preserve the existing Edge Mix appearance on initial opening.
            edges = cv2.addWeighted(cv2.convertScaleAbs(dx), 0.5, cv2.convertScaleAbs(dy), 0.5, 0)
    else:
        raise ValueError(f"Unknown edge detector: {mode}")

    edges[edges < settings.edge_floor] = 0
    kernel = np.ones((3, 3), dtype=np.uint8)
    if settings.postprocess == "Close small gaps":
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    elif settings.postprocess == "Remove small protrusions":
        edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)
    elif settings.postprocess == "Dilate":
        edges = cv2.dilate(edges, kernel)
    elif settings.postprocess == "Erode":
        edges = cv2.erode(edges, kernel)
    if settings.min_component > 0:
        _, labels, stats, _ = cv2.connectedComponentsWithStats((edges > 0).astype(np.uint8), connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= settings.min_component
        keep[0] = False
        edges[~keep[labels]] = 0
    if settings.line_width > 1:
        edges = cv2.dilate(edges, np.ones((int(settings.line_width), int(settings.line_width)), dtype=np.uint8))
    if settings.edge_blur:
        k = _odd(settings.blur_kernel)
        edges = cv2.GaussianBlur(edges, (k, k), 0)
    return edges


def blend_edges(base, mask, rgb, settings, cancelled=None):
    """Blend in small float32 strips, keeping peak memory bounded for native crops."""
    from .thermal_tools import BGR_COLORS

    if base.shape[:2] != mask.shape or rgb.shape[:2] != mask.shape:
        raise ValueError("Thermal image, edge mask and RGB crop dimensions must match")
    opacity = float(np.clip(settings.opacity, 0, 1))
    if opacity == 0:
        return base.copy()
    result = np.empty_like(base)
    halo = cv2.dilate(mask, np.ones((3, 3), np.uint8)) if settings.outline else None
    glow = cv2.GaussianBlur(mask, (0, 0), max(0.1, settings.glow_radius)) if settings.glow > 0 else None
    for y in range(0, base.shape[0], 128):
        _check_cancel(cancelled)
        part = slice(y, min(base.shape[0], y + 128))
        b = base[part].astype(np.float32) / 255.0
        luminance = cv2.cvtColor(base[part], cv2.COLOR_BGR2GRAY)
        if settings.color == "Auto contrast":
            c = np.where(luminance[:, :, None] < 128, 1.0, 0.0).astype(np.float32)
        elif settings.color == "RGB colours":
            c = rgb[part].astype(np.float32) / 255.0
        else:
            c = np.asarray(BGR_COLORS.get(settings.color, (255, 255, 255)), dtype=np.float32)[None, None, :] / 255.0
        if halo is not None:
            outline_color = np.where(luminance[:, :, None] < 128, 1.0, 0.0)
            a = np.maximum(halo[part].astype(np.float32) - mask[part], 0)[:, :, None] / 255 * opacity
            b = b * (1 - a) + outline_color * a
        if glow is not None:
            a = glow[part, :, None].astype(np.float32) / 255 * settings.glow * opacity
            b = b * (1 - a) + (1 - (1 - b) * (1 - c)) * a
        mode = settings.blend_mode
        if mode == "Normal":
            fused = c
        elif mode == "Screen":
            fused = 1 - (1 - b) * (1 - c)
        elif mode == "Multiply":
            fused = b * c
        elif mode == "Overlay":
            fused = np.where(b < 0.5, 2 * b * c, 1 - 2 * (1 - b) * (1 - c))
        elif mode == "Soft light":
            fused = (1 - 2 * c) * b * b + 2 * c * b
        elif mode == "Add":
            fused = np.minimum(1, b + c)
        elif mode == "Difference":
            fused = np.abs(b - c)
        else:
            raise ValueError(f"Unknown fusion mode: {mode}")
        a = mask[part, :, None].astype(np.float32) / 255 * opacity
        result[part] = np.rint(np.clip(b * (1 - a) + fused * a, 0, 1) * 255)
    # Keep non-edge thermal pixels bit-exact, including opacity=0.
    touched = mask > 0
    if halo is not None:
        touched |= halo > 0
    if glow is not None:
        touched |= glow > 0
    result[~touched] = base[~touched]
    return result


class EdgeFusionEngine:
    """One dialog's renderer; a serial worker owns loading and the mask cache."""
    def __init__(self, temperatures, rgb_loader):
        self.temperatures = np.asarray(temperatures, dtype=np.float32)
        if self.temperatures.ndim != 2 or not self.temperatures.size:
            raise ValueError("No thermal temperature data is available")
        self.rgb_loader = rgb_loader
        self.rgb = None
        self._masks = OrderedDict()
        self.edge_computations = 0

    def render(self, settings, cancelled=None):
        from . import thermal_tools as tt

        _check_cancel(cancelled)
        if not np.isfinite(settings.tmin) or not np.isfinite(settings.tmax) or settings.tmax <= settings.tmin:
            raise ValueError("Maximum temperature must be greater than minimum temperature")
        if self.rgb is None:
            self.rgb = self.rgb_loader()
            if self.rgb is None or not self.rgb.size:
                raise ValueError("The aligned full-resolution RGB crop could not be loaded")
        _check_cancel(cancelled)
        raw_h, raw_w = self.temperatures.shape
        target = (self.rgb.shape[1], self.rgb.shape[0]) if settings.full_resolution else (raw_w, raw_h)
        rgb = self.rgb if settings.full_resolution else cv2.resize(self.rgb, target, interpolation=cv2.INTER_AREA)
        mask_settings = asdict(settings)
        for key in ("full_resolution", "interpolation", "colormap", "n_colors", "tmin", "tmax", "col_low", "col_high", "color", "opacity", "blend_mode", "outline", "glow", "glow_radius"):
            mask_settings.pop(key)
        mask_key = (target, tuple(sorted(mask_settings.items())))
        mask = self._masks.get(mask_key)
        if mask is None:
            mask = extract_edges(rgb, settings)
            self.edge_computations += 1
            self._masks[mask_key] = mask
            while len(self._masks) > 2:
                self._masks.popitem(last=False)
            _check_cancel(cancelled)
        else:
            self._masks.move_to_end(mask_key)
        cmap = tt._legend_colormap(settings.legend_params()).copy()
        if settings.col_low != "c":
            cmap.set_under(settings.col_low)
        if settings.col_high != "c":
            cmap.set_over(settings.col_high)
        normalized = (self.temperatures - settings.tmin) / (settings.tmax - settings.tmin)
        rgba = (cmap(normalized) * 255).astype(np.uint8)
        base = np.ascontiguousarray(rgba[:, :, 2::-1])
        if target != (raw_w, raw_h):
            interpolation = {"Nearest": cv2.INTER_NEAREST, "Linear": cv2.INTER_LINEAR,
                             "Cubic": cv2.INTER_CUBIC, "Lanczos": cv2.INTER_LANCZOS4}[settings.interpolation]
            base = cv2.resize(base, target, interpolation=interpolation)
        _check_cancel(cancelled)
        return blend_edges(base, mask, rgb, settings, cancelled), base


@lru_cache(maxsize=8)
def bundled_preset_recipe(name):
    """Application resources, independent of the user's original recipe paths."""
    import resources as res
    filenames = {"RGB overlay": "rgb_overlay.edge-mix.json", "Subtle white": "subtle_white.edge-mix.json"}
    filename = filenames.get(name)
    if filename is None:
        return None
    return json.loads(Path(res.find(f"edge_fusion_presets/{filename}")).read_text(encoding="utf-8"))


def recipe_settings(payload, current):
    """Reuse a recipe's visual settings, not its source image's temperatures."""
    if payload.get("version") != 1:
        raise ValueError("Unsupported recipe version")
    values = {key: value for key, value in payload["settings"].items()
              if key not in ("tmin", "tmax", "col_low", "col_high")}
    settings = replace(current, **values)
    if not isinstance(settings.algorithm, int) or not 0 <= settings.algorithm < len(ALGORITHMS):
        raise ValueError("Unknown edge detection algorithm")
    return settings


def preset_settings(name, current):
    """Edge looks keep the current palette; bundled recipes supply their own."""
    payload = bundled_preset_recipe(name)
    if payload is not None:
        return recipe_settings(payload, current)
    common = dict(algorithm=6, preprocess="Gaussian blur", kernel=5,
                  auto_threshold=True, normalize=False, edge_floor=0,
                  min_component=8, postprocess="None", line_width=1,
                  edge_blur=False, outline=False, glow=0, blend_mode="Normal")
    if name == "Clean architectural":
        return replace(current, **common, sensitivity=35, color="white", opacity=0.45)
    if name == "Bold outlines":
        common.update(line_width=2, outline=True)
        return replace(current, **common, sensitivity=40, color="Auto contrast", opacity=0.7)
    if name == "Neon glow":
        common.update(glow=0.7, glow_radius=3.0, blend_mode="Screen", edge_blur=True, blur_kernel=3)
        return replace(current, **common, sensitivity=45, color="cyan", opacity=0.8)
    return current
