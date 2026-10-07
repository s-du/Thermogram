"""Smooth, subpixel temperature isolines for previews and exported images.

Only a display copy is smoothed: neither radiometric measurements nor float
TIFFs are changed. No pyplot/GUI state is used, so rendering can run in workers.
"""
import cv2
import numpy as np
from contourpy import contour_generator


CONTOUR_MODES = ('contours', 'contours blended', 'contours soft', 'isotherms (topographic)')
CONTOUR_TOOLTIPS = {
    'contours': 'Anti-aliased, palette-colored temperature lines on white. '
                'Discrete palettes use their band boundaries; continuous palettes use 12 lines.',
    'contours blended': 'Thin temperature lines over the unchanged thermal background. '
                       'Line contrast adapts to the selected palette.',
    'contours soft': 'Smoother temperature lines over the thermal image, without polygon simplification.',
    'isotherms (topographic)': 'Clean topographic-style temperature lines with rounded temperature spacing '
                             'and emphasized major lines. Density is independent of palette size.',
}
_MAX_LEVELS = 24


def _nice_step(span, target=12):
    desired = span / target
    power = 10.0 ** np.floor(np.log10(desired))
    multiples = np.array([1.0, 2.0, 2.5, 5.0, 10.0])
    return float(multiples[np.searchsorted(multiples, desired / power, side='left').clip(0, 4)] * power)


def isotherm_levels(tmin, tmax, n_colors, topographic=False):
    """Strictly interior Celsius levels, bounded independently of palette size."""
    tmin, tmax = float(tmin), float(tmax)
    if not np.isfinite([tmin, tmax]).all() or tmax <= tmin:
        return np.empty(0, np.float64)
    if topographic:
        step = _nice_step(tmax - tmin)
        first = np.floor(tmin / step) + 1
        levels = (first + np.arange(_MAX_LEVELS, dtype=np.float64)) * step
        return levels[(levels > tmin) & (levels < tmax)]
    colors = max(2, int(n_colors))
    if colors <= 32:
        bands = np.unique(np.rint(np.linspace(1, colors - 1, min(_MAX_LEVELS, colors - 1))))
        return tmin + bands * ((tmax - tmin) / colors)
    return np.linspace(tmin, tmax, 14, dtype=np.float64)[1:-1]


def _display_field(data, sigma):
    source = np.ma.asarray(data, dtype=np.float64)
    if source.ndim != 2:
        raise ValueError('Temperature contours require a 2D thermal array')
    values = np.asarray(source.filled(0), dtype=np.float64)
    valid = ~np.ma.getmaskarray(source) & np.isfinite(values)
    # Weighted filtering prevents no-data pixels from behaving like cold pixels.
    field = np.where(valid, values, 0.0)
    if sigma > 0 and valid.any():
        field = cv2.GaussianBlur(field, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
        if not valid.all():
            weight = cv2.GaussianBlur(valid.astype(np.float64), (0, 0), sigma,
                                      borderType=cv2.BORDER_REFLECT_101)
            np.divide(field, weight, out=field, where=weight > 1e-12)
    return np.ma.array(field, mask=~valid), valid


def extract_isotherms(data, levels, sigma=.8, min_length=0.0):
    """Return (temperature, paths) with float pixel-center (x, y) coordinates.

    A path crossing the image boundary stays open. A closed contour repeats its
    first vertex; no artificial connection across the boundary or holes is made.
    """
    field, valid = _display_field(data, sigma)
    if min(field.shape, default=0) < 2 or not valid.any():
        return []
    low, high = float(field.min()), float(field.max())
    if high - low <= 8 * np.finfo(np.float64).eps * max(1.0, abs(low), abs(high)):
        return []
    generator = contour_generator(z=field, name='serial', line_type='Separate', corner_mask=False)
    result = []
    for level in levels:
        level = float(level)
        if not low < level < high or not np.isfinite(level):
            continue
        paths = []
        for path in generator.lines(level):
            if len(path) >= 2 and (min_length <= 0 or
                                   np.linalg.norm(np.diff(path, axis=0), axis=1).sum() >= min_length):
                paths.append(path)
        if paths:
            result.append((level, paths))
    return result


def render_isotherms(data, base_rgb, cmap, tmin, tmax, n_colors, mode):
    """Render at the requested output size, not at the source thermal size."""
    if mode not in CONTOUR_MODES:
        raise ValueError(f'Unknown temperature-contour mode: {mode}')
    base = np.asarray(base_rgb, dtype=np.uint8)
    if base.ndim != 3 or base.shape[2] != 3 or min(base.shape[:2]) < 1:
        raise ValueError('Temperature contours require a nonempty RGB output image')
    only_lines = mode == 'contours'
    output = np.full_like(base, 255) if only_lines else base.copy()
    topographic = mode == 'isotherms (topographic)'
    levels = isotherm_levels(tmin, tmax, n_colors, topographic)
    sigma = 1.6 if mode == 'contours soft' else (1.2 if topographic else .8)
    curves = extract_isotherms(data, levels, sigma=sigma)
    if not curves:
        return output
    source_h, source_w = np.shape(data)
    sx, sy = base.shape[1] / source_w, base.shape[0] / source_h
    stroke_scale = max(.5, np.sqrt(sx * sy))
    minor_width = max(1, round(stroke_scale))
    major_width = max(minor_width, round(1.4 * stroke_scale))
    step = _nice_step(float(tmax) - float(tmin)) if topographic else None
    # Separate layers preserve the untouched thermal pixels between the curves.
    minor_layer, major_layer = output.copy(), output.copy() if topographic else None
    for level, paths in curves:
        points = [np.rint(((path + .5) * (sx, sy) - .5) * 256).astype(np.int32).reshape(-1, 1, 2)
                  for path in paths]
        color = np.asarray(cmap((level - tmin) / (tmax - tmin))[:3], dtype=float)
        if only_lines:
            # Keep lines from near-white palettes readable on the white canvas.
            if np.dot(color, (.2126, .7152, .0722)) > .85:
                color *= .7
            cv2.polylines(minor_layer, points, False, tuple(int(c * 255) for c in color),
                          minor_width, cv2.LINE_AA, shift=8)
            continue
        light = np.dot(color, (.2126, .7152, .0722)) < .5
        ink = (248, 248, 248) if light else (25, 25, 25)
        major = topographic and np.isclose(level / step / 5, round(level / step / 5), atol=1e-8, rtol=0)
        if major:
            # Thick index contours must not turn small valid hot islands into
            # filled dots. Keep those same contours, but with the minor stroke.
            prominent = [np.ptp(path, axis=0).max() >= 8 for path in paths]
            small = [point for point, large in zip(points, prominent) if not large]
            if small:
                cv2.polylines(minor_layer, small, False, ink, minor_width, cv2.LINE_AA, shift=8)
            points = [point for point, large in zip(points, prominent) if large]
            if not points:
                continue
            halo = (25, 25, 25) if light else (248, 248, 248)
            cv2.polylines(major_layer, points, False, halo, major_width + max(1, round(stroke_scale)),
                          cv2.LINE_AA, shift=8)
            cv2.polylines(major_layer, points, False, ink, major_width, cv2.LINE_AA, shift=8)
        else:
            cv2.polylines(minor_layer, points, False, ink, minor_width, cv2.LINE_AA, shift=8)
    if only_lines:
        output = minor_layer
    else:
        opacity = .48 if topographic else (.55 if mode == 'contours soft' else .48)
        output = cv2.addWeighted(base, 1 - opacity, minor_layer, opacity, 0)
        if topographic:
            major_pixels = np.any(major_layer != base, axis=2)
            emphasized = cv2.addWeighted(base, .28, major_layer, .72, 0)
            output[major_pixels] = emphasized[major_pixels]
    # Anti-aliasing must not spill into no-data regions, including upscaled masks.
    source = np.ma.asarray(data, dtype=np.float64)
    valid = (~np.ma.getmaskarray(source) & np.isfinite(source.filled(np.nan)))
    if not valid.all():
        valid = cv2.resize(valid.astype(np.uint8), (base.shape[1], base.shape[0]),
                           interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        output[~valid] = 255 if only_lines else base[~valid]
    return output
