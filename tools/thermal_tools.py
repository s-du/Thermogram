"""Image processing and colormap management for thermal images."""
# Imports
# Standard library imports
import csv
import copy
import itertools
import time
import hashlib
import json
import tempfile
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from types import SimpleNamespace
from PIL import Image, ImageOps, ImageFilter
from matplotlib import cm, colormaps as mpl_colormaps, pyplot as plt
import matplotlib.colors as mcol
from scipy.signal import argrelextrema
from scipy.optimize import least_squares
from blend_modes import dodge, multiply, overlay, normal
from tools.core import *

# PySide6 imports
from PyQt6 import QtCore

# Custom libraries
import resources as res
from utils.config import config, thermal_config
from utils.logger import info, error, debug, warning
from utils.exceptions import ThermogramError, FileOperationError


def _cv_read_all_path_reduced(path, reduction=2):
    """Fast RGB decode for miniature generation.

    Uses OpenCV's reduced-resolution JPEG decoder when available.
    Falls back to full-resolution decode.
    """
    if reduction == 2:
        flag = getattr(cv2, "IMREAD_REDUCED_COLOR_2", None)
    elif reduction == 4:
        flag = getattr(cv2, "IMREAD_REDUCED_COLOR_4", None)
    elif reduction == 8:
        flag = getattr(cv2, "IMREAD_REDUCED_COLOR_8", None)
    else:
        flag = None

    if flag is None:
        return cv_read_all_path(path)

    try:
        arr = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(arr, flag)
        if img is None:
            return cv_read_all_path(path)
        return img
    except Exception:
        return cv_read_all_path(path)


def correct_rgb_distortion(cv_img, drone_model, enabled=True):
    """Apply the model's RGB calibration while preserving image dimensions."""
    if not enabled or cv_img is None:
        return cv_img

    undistorter = getattr(drone_model, "rgb_undistorder", None)
    if undistorter is None:
        rgb_xml_path = getattr(drone_model, "rgb_xml_path", None)
        if not rgb_xml_path:
            raise ValueError("No RGB calibration is available for this drone model")
        undistorter = CameraUndistorter(rgb_xml_path)
        drone_model.rgb_undistorder = undistorter

    corrected, dimensions = undistorter.undis_preserve_size(cv_img)
    if dimensions != (cv_img.shape[1], cv_img.shape[0]):
        raise RuntimeError("RGB lens correction unexpectedly changed image dimensions")
    return corrected


def read_rgb_for_processing(img_obj, reduction=None):
    """Read the full RGB source and apply the project's optional correction."""
    rgb_path = img_obj.rgb_path_original
    if reduction in (2, 4, 8):
        cv_img = _cv_read_all_path_reduced(rgb_path, reduction=reduction)
    else:
        cv_img = cv_read_all_path(rgb_path)
    if cv_img is None:
        return None
    return correct_rgb_distortion(
        cv_img,
        img_obj.drone_model,
        enabled=getattr(img_obj, "correct_rgb_distortion", False),
    )


def read_rgb_for_export(img_obj, undistort_rgb=False):
    """Read an original RGB image using an explicit export correction choice."""
    cv_img = cv_read_all_path(img_obj.rgb_path_original)
    if cv_img is None:
        raise ValueError(f"Could not read RGB image: {img_obj.rgb_path_original}")
    return correct_rgb_distortion(
        cv_img,
        img_obj.drone_model,
        enabled=bool(undistort_rgb),
    )


_RGB_CROP_LOCKS = tuple(Lock() for _ in range(16))


def ensure_rgb_preview(img_obj):
    """Create only the visited image's reduced crop, never a native RGB crop."""
    if getattr(img_obj, 'is_ortho', False):
        return img_obj.rgb_path
    source = img_obj.rgb_path_original
    source_stat = os.stat(source)
    settings = (source, source_stat.st_size, source_stat.st_mtime_ns, img_obj.zoom,
                img_obj.x_offset, img_obj.y_offset, img_obj.dim_undis_ir,
                getattr(img_obj, 'correct_rgb_distortion', False))
    key = hashlib.sha256(repr(settings).encode('utf-8')).hexdigest()[:24]
    directory = os.path.dirname(img_obj.rgb_path)
    destination = os.path.join(directory, f'rgb_preview_{key}.JPG')
    with _RGB_CROP_LOCKS[int(key[:2], 16) % len(_RGB_CROP_LOCKS)]:
        if not os.path.isfile(destination):
            rgb = read_rgb_for_processing(img_obj, reduction=2)
            if rgb is None:
                raise ValueError(f'Could not read RGB image: {source}')
            params = SimpleNamespace(dim_undis_ir=img_obj.dim_undis_ir, zoom=img_obj.zoom,
                                     x_offset=img_obj.x_offset / 2, y_offset=img_obj.y_offset / 2)
            crop = match_rgb_custom_parameters_zoom(rgb, params)
            if crop is None or not crop.size:
                raise ValueError(f'Empty RGB preview crop: {source}')
            scale = min(.6, 2048 / max(crop.shape[:2]))
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)),
                                    max(1, round(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            os.makedirs(directory, exist_ok=True)
            cv_write_all_path(crop, destination, extension='JPG')
    img_obj.rgb_preview_path = destination
    return destination


def full_rgb_crop_path(img_obj, undistort_rgb=None):
    """Lazily cache a lossless, native-resolution crop aligned to the IR.

    ``rgb_path`` remains the import miniature. No source decoding or cache
    creation occurs until a full crop is requested by a consumer.
    Orthomosaics already contain an aligned crop and must not be cropped again.
    """
    if getattr(img_obj, "is_ortho", False):
        return os.path.abspath(img_obj.rgb_path)
    source = getattr(img_obj, "rgb_path_original", "")
    if not source:
        if not getattr(img_obj, "rgb_path", ""):
            return ""
        raise ValueError("The original RGB image is required for a full-resolution crop")
    source = os.path.abspath(source)
    source_stat = os.stat(source)
    correction = bool(getattr(img_obj, "correct_rgb_distortion", False)) if undistort_rgb is None else bool(undistort_rgb)
    calibration = getattr(getattr(img_obj, "drone_model", None), "rgb_xml_path", "") if correction else ""
    calibration_stat = os.stat(calibration) if calibration else None
    settings = {
        "version": 1,
        "source": source,
        "source_stat": (source_stat.st_size, source_stat.st_mtime_ns),
        "zoom": img_obj.zoom,
        "x_offset": img_obj.x_offset,
        "y_offset": img_obj.y_offset,
        "dim_undis_ir": img_obj.dim_undis_ir,
        "correct_rgb_distortion": correction,
        "calibration": calibration,
        "calibration_stat": (calibration_stat.st_size, calibration_stat.st_mtime_ns) if calibration_stat else None,
    }
    key = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]
    miniature = getattr(img_obj, "rgb_path", "")
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(miniature or source)), "full_resolution")
    destination = os.path.join(cache_dir, f"rgb_full_{key}.png")
    # Striped locks bound bookkeeping even for datasets containing thousands
    # of images, and prevent concurrent consumers from decoding the same source.
    with _RGB_CROP_LOCKS[int(key[:2], 16) % len(_RGB_CROP_LOCKS)]:
        if os.path.isfile(destination):
            return destination
        rgb = read_rgb_for_export(img_obj, undistort_rgb=correction)
        crop = match_rgb_custom_parameters_zoom(rgb, img_obj)
        if crop is None or crop.size == 0:
            raise ValueError(f"RGB matching produced an empty crop for: {source}")
        os.makedirs(cache_dir, exist_ok=True)
        success, encoded = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not success:
            raise ValueError(f"Could not encode full RGB crop: {source}")
        # Publish atomically so other consumers never read an incomplete file.
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as temporary:
            temporary_path = temporary.name
            temporary.write(encoded.tobytes())
        try:
            os.replace(temporary_path, destination)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
        return destination


def rgb_crop_for_export(img_obj, undistort_rgb=False):
    """Export a native-resolution crop with the chosen RGB lens correction."""
    crop = cv_read_all_path(full_rgb_crop_path(img_obj, undistort_rgb=undistort_rgb))
    if crop is None or crop.size == 0:
        raise ValueError(f"RGB matching produced an empty crop for: {img_obj.rgb_path_original}")
    return crop


def save_rgb_export(cv_img, source_path, dest_path, file_format='PNG', remove_exif=False):
    """Save a processed RGB image, retaining source EXIF when requested."""
    if cv_img is None or cv_img.size == 0:
        raise ValueError(f"Cannot export an empty RGB image to: {dest_path}")

    if cv_img.ndim == 2:
        pil_image = Image.fromarray(cv_img)
    elif cv_img.shape[2] == 4:
        pil_image = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGRA2RGBA))
    else:
        pil_image = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))

    save_kwargs = {}
    if not remove_exif:
        try:
            with Image.open(source_path) as source_image:
                exif = source_image.getexif()
            if exif:
                save_kwargs["exif"] = exif
        except (OSError, ValueError):
            pass

    output_format = str(file_format).upper()
    if output_format in ("JPG", "JPEG"):
        if pil_image.mode not in ("RGB", "L"):
            pil_image = pil_image.convert("RGB")
        pil_image.save(dest_path, format="JPEG", quality=99, **save_kwargs)
    else:
        pil_image.save(dest_path, format="PNG", compress_level=0, **save_kwargs)

# LISTS __________________________________________________
OUT_LIM = ['continuous', 'black', 'white', 'red']
OUT_LIM_MATPLOT = ['c', 'k', 'w', 'r']
POST_PROCESS = ['none', 'denoise - light', 'denoise - medium', 'denoise - strong', 'smooth', 'sharpen', 'sharpen strong', 'sharpen + denoise', 'edge (simple)', 'contours', 'contours blended', 'contours soft']

# Add a mapping for common color names to BGR tuples used by OpenCV
BGR_COLORS = {
    'black': (0, 0, 0),
    'white': (255, 255, 255),
    'red': (0, 0, 255),
    'green': (0, 255, 0),
    'blue': (255, 0, 0),
    'yellow': (0, 255, 255),
    'cyan': (255, 255, 0),
    'magenta': (255, 0, 255)
}

# Numerical IDs are also used by alignment tools: fix the labels, not the IDs.
EDGE_METHODS = ['Canny', 'Canny-L2', 'Laplacian', 'Sobel', 'Roberts cross']
# Predefined Edge Styles
PREDEFINED_EDGE_STYLES = {
    "Subtle White 1": {"method": 4, "color": "white", "bil": False, "blur": False, "blur_size": 3, "opacity": 1},
    "Thick Line White 1": {"method": 3, "color": "white", "bil": True, "blur": False, "blur_size": 3, "opacity": 0.7},
    "Blurry White 2": {"method": 1, "color": "white", "bil": True, "blur": True, "blur_size": 3, "opacity": 0.6},
    "Crystal Clear White":  {"method": 0, "color": "white", "bil": False, "blur": False, "blur_size": 3, "opacity": 0.4},
    "Subtle Black 1": {"method": 3, "color": "black", "bil": True, "blur": False, "blur_size": 3, "opacity": 0.7},
    "Subtle Black 2": {"method": 1, "color": "black", "bil": True, "blur": True, "blur_size": 3, "opacity": 0.6},
    "Crystal Clear Black": {"method": 0, "color": "black", "bil": False, "blur": False, "blur_size": 3, "opacity": 0.4},
    "Highlight Red": {"method": 3, "color": "red", "bil": False, "blur": False, "blur_size": 3, "opacity": 0.7},
    "Highlight Magenta": {"method": 3, "color": "magenta", "bil": False, "blur": False, "blur_size": 3, "opacity": 0.7},
}

EDGE_STYLE_NAMES = ["Custom"] + list(PREDEFINED_EDGE_STYLES.keys())

# List of palette created for Thermogram
CUSTOM_CMAP_REGISTRY = []

def register_custom_cmap(name, colors):
    """
    Register a new colormap.
    - name: str
    - colors: list of RGB tuples (0–255)
    """
    for i, (existing_name, _) in enumerate(CUSTOM_CMAP_REGISTRY):
        if existing_name == name:
            CUSTOM_CMAP_REGISTRY[i] = (name, colors)
            return
    CUSTOM_CMAP_REGISTRY.append((name, colors))

def get_all_custom_cmaps(n_colors=256):
    """
    Returns a dict {name: cmap} for all registered colormaps.
    Applies n_colors only at runtime.
    """
    colormaps = {}
    for name, colors in CUSTOM_CMAP_REGISTRY:
        # Scale to [0, 1]
        scaled = [tuple(np.array(c).astype(np.float32) / 255) for c in colors]
        cmap = mcol.LinearSegmentedColormap.from_list(name, scaled, N=n_colors)
        colormaps[name] = cmap
    return colormaps


def _load_csv_palette(csv_path):
    colors = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            try:
                rows.append((int(row['index']), int(row['r']), int(row['g']), int(row['b'])))
            except Exception:
                continue
    rows.sort(key=lambda t: t[0])
    for _, r, g, b in rows:
        colors.append((r, g, b))
    return colors


def _register_dji_csv_palettes():
    palette_map = {
        'Fulgurite': ('dji/csv_palettes/fulgurite.csv', [(77, 0, 0), (204, 0, 0), (255, 153, 0), (255, 255, 0), (255, 255, 255)]),
        'Iron Red': ('dji/csv_palettes/iron_red.csv', [(0, 0, 0), (30, 0, 90), (100, 0, 130), (175, 0, 175),
                                              (255, 70, 0), (255, 130, 0), (255, 200, 0),
                                              (255, 255, 0), (255, 255, 200)]),
        'Hot Iron': ('dji/csv_palettes/hot_iron.csv', [(0, 0, 0), (0, 51, 51), (25, 100, 100), (50, 130, 130),
                                              (120, 175, 80), (190, 215, 40), (255, 255, 0),
                                              (255, 102, 0), (255, 0, 0)]),
        'Medical': ('dji/csv_palettes/medical.csv', [(60, 26, 30), (224, 64, 224), (32, 42, 255), (20, 229, 241),
                                            (8, 192, 95), (0, 160, 0), (255, 255, 0),
                                            (255, 0, 0), (255, 255, 255)]),
        'Arctic2': ('dji/csv_palettes/arctic.csv', [(0, 33, 70), (0, 0, 255), (0, 174, 53), (0, 255, 255),
                                           (255, 255, 0), (255, 136, 0), (255, 0, 0),
                                           (255, 25, 255), (255, 25, 255)]),
        'Rainbow1': ('dji/csv_palettes/rainbow1.csv', [(133, 10, 10), (255, 0, 200), (108, 0, 255), (0, 0, 255),
                                              (0, 255, 255), (0, 255, 65), (255, 255, 0),
                                              (255, 160, 0), (255, 0, 0)]),
        'Rainbow2': ('dji/csv_palettes/rainbow2.csv', [(0, 0, 130), (0, 0, 255), (0, 130, 255), (0, 255, 255),
                                              (130, 255, 130), (255, 255, 0), (255, 130, 0),
                                              (255, 0, 0), (130, 0, 0)]),
        'Tint': ('dji/csv_palettes/tint.csv', [(0, 0, 0), (128, 128, 128), (255, 255, 255), (255, 0, 0)]),
    }

    for name, (rel_path, fallback) in palette_map.items():
        try:
            csv_path = res.find(rel_path)
            colors = _load_csv_palette(csv_path)
            if colors:
                register_custom_cmap(name, colors)
            else:
                register_custom_cmap(name, fallback)
        except Exception:
            register_custom_cmap(name, fallback)

register_custom_cmap('Arctic', [(25, 0, 150), (94, 243, 247), (100, 100, 100), (243, 116, 27), (251, 250, 208)])
register_custom_cmap('Iron', [(0, 0, 0), (144, 15, 170), (230, 88, 65), (248, 205, 35), (255, 255, 255)])
register_custom_cmap('Rainbow', [(8, 0, 75), (43, 80, 203), (119, 185, 31), (240, 205, 35), (245, 121, 47),
                                 (236, 64, 100), (240, 222, 203)])
register_custom_cmap('FIJI_Temp', [(70, 0, 115), (70, 0, 151), (70, 0, 217), (57, 27, 255),
                                   (14, 136, 251), (0, 245, 235), (76, 255, 247), (206, 255, 254),
                                   (251, 254, 243), (178, 255, 163), (57, 255, 51), (37, 255, 1),
                                   (162, 255, 21), (242, 241, 43), (255, 175, 37), (255, 70, 16), (255, 0, 0)])
register_custom_cmap('BlueWhiteRed', [(0, 0, 255), (255, 255, 255), (255, 0, 0)])

_register_dji_csv_palettes()

LIST_CUSTOM_NAMES = ['Arctic',
                     'Iron',
                     'Rainbow',
                     'Fulgurite',
                     'Iron Red',
                     'Hot Iron',
                     'Medical',
                     'Arctic2',
                     'Rainbow1',
                     'Rainbow2',
                     'Tint',
                     'BlueWhiteRed',
                     'FIJI_Temp']

# List of all available palette (shown names)
COLORMAP_NAMES = ['WhiteHot',
                  'BlackHot',
                  'Arctic',
                  'Iron',
                  'Rainbow',
                  'DJI_Fulgurite',
                  'DJI_Iron Red',
                  'DJI_Hot Iron',
                  'DJI_Medical',
                  'DJI_Arctic',
                  'DJI_Rainbow1',
                  'DJI_Rainbow2',
                  'DJI_Tint',
                  'Pyplot_Hot',
                  'Pyplot_BlueToRed',
                  'Pyplot_BlueWhiteRed',
                  'Pyplot_Plasma',
                  'Pyplot_Inferno',
                  'Pyplot_Jet',
                  'Pyplot_GNUPlot2',
                  'Pyplot_Spectral',
                  'Pyplot_Cividis',
                  'Pyplot_Viridis',
                  'FIJI_Temp']

COLORMAPS = ['Greys_r',
             'Greys',
             'Arctic',
             'Iron',
             'Rainbow',
             'Fulgurite',
             'Iron Red',
             'Hot Iron',
             'Medical',
             'Arctic2',
             'Rainbow1',
             'Rainbow2',
             'Tint',
             'hot',
             'coolwarm',
             'BlueWhiteRed',
             'plasma',
             'inferno',
             'jet',
             'gnuplot2',
             'Spectral_r',
             'cividis',
             'viridis',
             'FIJI_Temp']

# Runner classes
class RunnerSignals(QtCore.QObject):
    progressed = QtCore.pyqtSignal(int)
    messaged = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal()
    failed = QtCore.pyqtSignal(str)


def _legend_colormap(custom_params):
    colormap = custom_params["colormap"]
    n_colors = max(2, int(custom_params["n_colors"]))
    if colormap in LIST_CUSTOM_NAMES:
        return get_all_custom_cmaps(n_colors)[colormap]
    resolved = mpl_colormaps.get_cmap(colormap)
    return resolved.resampled(n_colors) if hasattr(resolved, "resampled") else resolved


def _legend_display_temp(value, temp_unit):
    value = float(value)
    return value * 9.0 / 5.0 + 32.0 if temp_unit == 'F' else value


def _legend_limit_bgr(value, fallback_rgb):
    color_map = {
        'k': (0, 0, 0),
        'w': (255, 255, 255),
        'r': (0, 0, 255),
    }
    if value == 'c':
        return tuple(int(round(channel * 255)) for channel in fallback_rgb[::-1])
    return color_map.get(value, tuple(int(round(channel * 255)) for channel in fallback_rgb[::-1]))


def build_compact_legend_image(custom_params, target_height, temp_unit='C'):
    """Build the legacy Matplotlib-style vertical legend as a BGR image."""
    tmin = float(custom_params["tmin"])
    tmax = float(custom_params["tmax"])
    map_min = float(custom_params.get("map_min", tmin))
    map_max = float(custom_params.get("map_max", tmax))
    color_high = custom_params["col_high"]
    color_low = custom_params["col_low"]
    custom_cmap = _legend_colormap(custom_params)

    height = max(int(target_height), 120)
    bar_w = 36
    pad = 10
    tick_len = 8
    text_w = 88
    width = bar_w + text_w + (pad * 3) + tick_len

    legend = np.full((height, width, 3), 255, dtype=np.uint8)

    if color_high != 'c':
        custom_cmap.set_over(color_high)
    if color_low != 'c':
        custom_cmap.set_under(color_low)

    y_values = np.linspace(tmax, tmin, height)
    map_span = map_max - map_min
    if abs(map_span) < 1e-9:
        normalized = np.zeros_like(y_values)
    else:
        normalized = np.clip((y_values - map_min) / map_span, 0, 1)

    rgba = custom_cmap(normalized)
    bar_rgb = np.repeat((rgba[:, :3] * 255).astype(np.uint8)[:, np.newaxis, :], bar_w, axis=1)
    bar_bgr = bar_rgb[:, :, ::-1]

    x0 = pad
    legend[:, x0:x0 + bar_w] = bar_bgr
    cv2.rectangle(legend, (x0, 0), (x0 + bar_w, height - 1), (0, 0, 0), 1)

    # Tick labels
    tick_count = 5
    for i, val in enumerate(np.linspace(tmax, tmin, tick_count)):
        y = int(round(i * (height - 1) / (tick_count - 1)))
        cv2.line(legend, (x0 + bar_w + 2, y), (x0 + bar_w + 2 + tick_len, y), (0, 0, 0), 1)
        label = f"{_legend_display_temp(val, temp_unit):.1f}"
        y_text = min(height - 4, max(12, y + 4))
        cv2.putText(
            legend,
            label,
            (x0 + bar_w + 2 + tick_len + 6, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return legend


def build_horizontal_legend_image(custom_params, temp_unit='C', width=740):
    """Build the compact horizontal legend used by the default viewer style."""
    tmin = float(custom_params["tmin"])
    tmax = float(custom_params["tmax"])
    custom_cmap = _legend_colormap(custom_params)
    width = max(320, int(width))
    # Keep the export card deliberately shallow so it complements the image
    # instead of looking like a second panel. A single-stroke title also
    # avoids the artificial bold/outlined effect of Hershey text at export
    # resolutions.
    height = 88
    pad = 16
    title_y = 20
    bar_y = 29
    bar_h = 21
    cap_w = 9
    legend = np.full((height, width, 3), 255, dtype=np.uint8)

    cv2.rectangle(legend, (0, 0), (width - 1, height - 1), (100, 100, 100), 1)
    suffix = 'F' if temp_unit == 'F' else 'C'
    title = f"Temperature [{suffix}]"
    cv2.putText(legend, title, (pad, title_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (32, 36, 42), 1, cv2.LINE_AA)
    palette_name = str(custom_params["colormap"])
    palette_size = cv2.getTextSize(palette_name, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0]
    cv2.putText(
        legend,
        palette_name,
        (width - pad - palette_size[0], title_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (95, 102, 112),
        1,
        cv2.LINE_AA,
    )

    bar_x = pad + cap_w
    bar_w = width - 2 * (pad + cap_w)
    rgba = custom_cmap(np.linspace(0.0, 1.0, bar_w))
    gradient_bgr = (rgba[:, :3] * 255).astype(np.uint8)[:, ::-1]
    legend[bar_y:bar_y + bar_h, bar_x:bar_x + bar_w] = np.repeat(
        gradient_bgr[np.newaxis, :, :], bar_h, axis=0
    )
    low_bgr = _legend_limit_bgr(custom_params.get("col_low", "c"), custom_cmap(0.0)[:3])
    high_bgr = _legend_limit_bgr(custom_params.get("col_high", "c"), custom_cmap(1.0)[:3])
    legend[bar_y:bar_y + bar_h, pad:bar_x] = low_bgr
    legend[bar_y:bar_y + bar_h, bar_x + bar_w:width - pad] = high_bgr
    cv2.rectangle(legend, (pad, bar_y), (width - pad, bar_y + bar_h), (95, 102, 112), 1)

    span = abs(tmax - tmin)
    decimals = 2 if span < 10.0 else 1
    values = [tmin, (tmin + tmax) * 0.5, tmax]
    labels = [f"{_legend_display_temp(value, temp_unit):.{decimals}f} {suffix}" for value in values]
    baseline = 73
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    cv2.putText(legend, labels[0], (pad, baseline), font, scale, (32, 36, 42), 1, cv2.LINE_AA)
    middle_size = cv2.getTextSize(labels[1], font, scale, 1)[0]
    cv2.putText(legend, labels[1], ((width - middle_size[0]) // 2, baseline), font, scale, (32, 36, 42), 1, cv2.LINE_AA)
    max_size = cv2.getTextSize(labels[2], font, scale, 1)[0]
    cv2.putText(legend, labels[2], (width - pad - max_size[0], baseline), font, scale, (32, 36, 42), 1, cv2.LINE_AA)
    return legend


def build_histogram_legend_image(custom_params, raw_data, target_height, temp_unit='C'):
    """Build a vertical palette-colored histogram matching the viewer option."""
    tmin = float(custom_params["tmin"])
    tmax = float(custom_params["tmax"])
    if tmax <= tmin:
        tmax = tmin + 1e-6
    custom_cmap = _legend_colormap(custom_params)
    height = max(180, int(target_height))
    width = 210
    pad = 12
    plot_w = 105
    values = np.asarray(raw_data if raw_data is not None else [], dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size:
        values = np.clip(values, tmin, tmax)
        counts, edges = np.histogram(values, bins=50, range=(tmin, tmax))
    else:
        counts = np.ones(50, dtype=np.float32)
        edges = np.linspace(tmin, tmax, 51)
    counts = counts.astype(np.float32)
    if float(np.max(counts)) > 0:
        counts /= float(np.max(counts))

    legend = np.full((height, width, 3), 255, dtype=np.uint8)
    usable_h = height - 2 * pad
    for index, count in enumerate(counts):
        y_bottom = height - pad - int(round(index * usable_h / len(counts)))
        y_top = height - pad - int(round((index + 1) * usable_h / len(counts)))
        center = (edges[index] + edges[index + 1]) * 0.5
        ratio = 0.0 if tmax == tmin else np.clip((center - tmin) / (tmax - tmin), 0, 1)
        rgb = custom_cmap(ratio)[:3]
        bgr = tuple(int(round(channel * 255)) for channel in rgb[::-1])
        cv2.rectangle(legend, (pad, y_top), (pad + int(round(plot_w * count)), y_bottom), bgr, -1)

    suffix = 'F' if temp_unit == 'F' else 'C'
    for index, value in enumerate(np.linspace(tmax, tmin, 5)):
        y = pad + int(round(index * usable_h / 4))
        cv2.line(legend, (pad + plot_w + 2, y), (pad + plot_w + 9, y), (70, 70, 70), 1)
        label = f"{_legend_display_temp(value, temp_unit):.1f} {suffix}"
        cv2.putText(legend, label, (pad + plot_w + 14, min(height - 4, max(13, y + 4))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (32, 36, 42), 1, cv2.LINE_AA)
    cv2.rectangle(legend, (0, 0), (width - 1, height - 1), (100, 100, 100), 1)
    return legend


def build_export_legend_image(custom_params, legend_type='compact', raw_data=None,
                              temp_unit='C', target_height=360, target_width=740):
    if legend_type == 'histo':
        return build_histogram_legend_image(custom_params, raw_data, target_height, temp_unit=temp_unit)
    if legend_type == 'colorbar':
        return build_compact_legend_image(custom_params, target_height, temp_unit=temp_unit)
    return build_horizontal_legend_image(custom_params, temp_unit=temp_unit, width=target_width)


def append_export_legend(cv_image, custom_params, legend_type='compact', raw_data=None, temp_unit='C'):
    """Append the selected legend outside an exported image without overlap."""
    if cv_image is None or cv_image.size == 0:
        return cv_image
    if cv_image.ndim == 2:
        cv_image = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2BGR)
    elif cv_image.shape[2] == 4:
        cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGRA2BGR)

    image_h, image_w = cv_image.shape[:2]
    if legend_type == 'compact':
        target_width = min(760, max(320, int(image_w * 0.55)))
        legend = build_export_legend_image(
            custom_params,
            legend_type,
            raw_data,
            temp_unit,
            target_width=target_width,
        )
        gap = max(8, image_h // 100)
        canvas = np.full((image_h + gap + legend.shape[0], max(image_w, legend.shape[1]), 3), 255, dtype=np.uint8)
        image_x = (canvas.shape[1] - image_w) // 2
        legend_x = (canvas.shape[1] - legend.shape[1]) // 2
        canvas[:image_h, image_x:image_x + image_w] = cv_image
        canvas[image_h + gap:, legend_x:legend_x + legend.shape[1]] = legend
        return canvas

    target_height = max(180, int(image_h * 0.72))
    legend = build_export_legend_image(
        custom_params,
        legend_type,
        raw_data,
        temp_unit,
        target_height=target_height,
    )
    gap = max(8, image_w // 100)
    canvas = np.full((max(image_h, legend.shape[0]), image_w + gap + legend.shape[1], 3), 255, dtype=np.uint8)
    image_y = (canvas.shape[0] - image_h) // 2
    legend_y = (canvas.shape[0] - legend.shape[0]) // 2
    canvas[image_y:image_y + image_h, :image_w] = cv_image
    canvas[legend_y:legend_y + legend.shape[0], image_w + gap:] = legend
    return canvas


def export_side_by_side(img_object, ir_path, dest_path, file_format='PNG', include_legend=False,
                        custom_params=None, cv_rgb_crop=None, legend_type='compact', temp_unit='C'):
    """Export RGB crop (left) and IR image (right) in a single composed image.

    If include_legend is True, append the currently selected legend style.
    """
    cv_ir = cv_read_all_path(ir_path)
    if cv_rgb_crop is None:
        cv_rgb_crop = cv_read_all_path(full_rgb_crop_path(img_object))

    if cv_ir is None or cv_rgb_crop is None:
        return

    def _ensure_bgr3(arr):
        if arr is None:
            return None
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        if arr.ndim == 3 and arr.shape[2] == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        return arr

    cv_ir = _ensure_bgr3(cv_ir)
    cv_rgb_crop = _ensure_bgr3(cv_rgb_crop)

    h_ir, w_ir = cv_ir.shape[:2]
    if cv_rgb_crop.shape[:2] != (h_ir, w_ir):
        cv_rgb_crop = cv2.resize(cv_rgb_crop, (w_ir, h_ir), interpolation=cv2.INTER_AREA)

    composed = np.hstack([cv_rgb_crop, cv_ir])

    if include_legend and custom_params is not None:
        composed = append_export_legend(
            composed,
            custom_params,
            legend_type=legend_type,
            raw_data=getattr(img_object, 'raw_data', None),
            temp_unit=temp_unit,
        )

    cv_write_all_path(composed, dest_path, extension=file_format)


def unique_export_names(paths, file_format):
    """Keep human filenames, disambiguating repeated names across flights."""
    names = [os.path.splitext(os.path.basename(str(path)))[0] or f'thermal_{i:04d}'
             for i, path in enumerate(paths)]
    counts = Counter(name.casefold() for name in names)
    return [f'{name}_{hashlib.sha256(str(path).encode()).hexdigest()[:8]}_{i}' + '.' + file_format
            if counts[name.casefold()] > 1 else name + '.' + file_format
            for i, (name, path) in enumerate(zip(names, paths))]


class RunnerDJI(QtCore.QRunnable):
    def __init__(self, start, stop, out_folder, img_objects, ref_im, edges, edges_params, individual_settings=False,
                 undis=False, zoom=1, naming_type='rename', file_format='PNG', list_of_ir_export=['IR'],
                 list_of_rgb_export=[], include_legend=False, remove_exif=False, undistort_rgb=False,
                 legend_type='compact', temp_unit='C'):
        super().__init__()

        self.img_objects = img_objects
        self.edges = edges
        self.edges_params = edges_params
        self.ref_im = ref_im

        self.start = start
        self.stop = stop
        self.dest_folder = out_folder

        self.signals = RunnerSignals()
        self.undis = undis
        self.zoom = zoom
        self.naming_type = naming_type
        self.file_format = file_format
        self.list_of_ir_export = list_of_ir_export
        self.list_of_rgb_export = list_of_rgb_export
        self.include_legend = include_legend
        self.remove_exif = remove_exif
        self.undistort_rgb = bool(undistort_rgb)
        self.legend_type = legend_type
        self.temp_unit = temp_unit

        self.individual_settings = individual_settings

        if not individual_settings:  # if global export from current image settings
            self.custom_params = {
                "tmin": ref_im.tmin_shown,
                "tmax": ref_im.tmax_shown,
                "colormap": ref_im.colormap,
                "n_colors": ref_im.n_colors,
                "col_high": ref_im.user_lim_col_high,
                "col_low": ref_im.user_lim_col_low,
                "post_process": ref_im.post_process
            }
            # get global radiometric parameters (deep copy so batch export
            # doesn't overwrite each image's stored thermal_param)
            self.radio_param = copy.deepcopy(ref_im.thermal_param)
        else:
            # Individual settings: params will be read per-image in process_image
            self.custom_params = None
            self.radio_param = None

    def run(self):
        try:
            self._run()
        except Exception as exc:
            self.signals.failed.emit(str(exc))

    def _run(self):
        sources = [getattr(img, 'rgb_path_original', '') or getattr(img, 'path', '')
                   if self.naming_type == 'match_rgb' else getattr(img, 'path', '') for img in self.img_objects]
        ir_names = unique_export_names(sources, self.file_format)
        rgb_names = unique_export_names([getattr(img, 'rgb_path_original', '') for img in self.img_objects], self.file_format)
        skipped = sum(not getattr(img, 'rgb_path_original', '') for img in self.img_objects)
        if skipped and (self.list_of_rgb_export or 'PICPIC' in self.list_of_ir_export):
            self.signals.messaged.emit(f'{skipped} IR-only captures: RGB derivatives will be skipped')
        # Create necessary subfolders upfront to avoid repeated I/O operations
        ir_subfolder = os.path.join(self.dest_folder, 'IR_Images')
        os.makedirs(ir_subfolder, exist_ok=True)

        tiff_subfolder = os.path.join(self.dest_folder, 'TIFF_Images') if 'IR_TIF' in self.list_of_ir_export else None
        if tiff_subfolder:
            os.makedirs(tiff_subfolder, exist_ok=True)

        picpic_subfolder = os.path.join(self.dest_folder,
                                        'Pic-in-Pic_Images') if 'PICPIC' in self.list_of_ir_export else None
        if picpic_subfolder:
            os.makedirs(picpic_subfolder, exist_ok=True)

        rgb_subfolder = os.path.join(self.dest_folder, 'RGB') if 'RGB' in self.list_of_rgb_export else None
        if rgb_subfolder:
            os.makedirs(rgb_subfolder, exist_ok=True)

        rgb_crop_subfolder = os.path.join(self.dest_folder,
                                          'RGB_CROP') if 'RGB_CROP' in self.list_of_rgb_export else None
        if rgb_crop_subfolder:
            os.makedirs(rgb_crop_subfolder, exist_ok=True)

        side_by_side_subfolder = os.path.join(self.dest_folder,
                                              'RGB_IR_SideBySide') if 'SIDE_BY_SIDE' in self.list_of_rgb_export else None
        if side_by_side_subfolder:
            os.makedirs(side_by_side_subfolder, exist_ok=True)

        # Define a worker function for parallel execution
        def process_image(i, img):
            # Do not permanently load every unvisited SDK raster into the
            # project while exporting thousands of images. A temporary copy
            # holds this job's working arrays; visited images keep their cache.
            if getattr(img, 'has_data', True) is False:
                img = copy.copy(img)
            if i <= 9:
                prefix = '000'
            elif i <= 99:
                prefix = '00'
            elif i <= 999:
                prefix = '0'
            else:
                prefix = ''

            iter = int(i * (self.stop - self.start) / len(self.img_objects))

            self.signals.progressed.emit(int(self.start + iter))
            self.signals.messaged.emit(f'Processing image {i}/{len(self.img_objects)} with DJI SDK')

            # Naming the file according to naming convention
            if self.naming_type == 'rename':
                name = f'thermal_{prefix}{i}.' + self.file_format
            else:
                name = ir_names[i]

            dest_path = os.path.join(ir_subfolder, name)
            has_rgb = bool(getattr(img, 'rgb_path_original', ''))

            # Resolve per-image or global params
            if self.individual_settings:
                # Each image uses its own stored radiometric parameters
                radio_param = copy.deepcopy(img.thermal_param)
                custom_params = {
                    "tmin": img.tmin_shown,
                    "tmax": img.tmax_shown,
                    "colormap": img.colormap,
                    "n_colors": img.n_colors,
                    "col_high": img.user_lim_col_high,
                    "col_low": img.user_lim_col_low,
                    "post_process": img.post_process
                }
                custom_params = {key: value for key, value in custom_params.items() if value is not None}
            else:
                radio_param = self.radio_param
                custom_params = self.custom_params

            # Process raw data for IR image
            process_raw_data(img,
                             dest_path,
                             edges=self.edges and has_rgb,
                             radio_param=radio_param,
                             edge_params=self.edges_params,
                             custom_params=custom_params,
                             undis=self.undis,
                             zoom=self.zoom,
                             change_shown=False)
            if self.individual_settings:
                custom_params.setdefault('tmin', img.tmin_shown)
                custom_params.setdefault('tmax', img.tmax_shown)

            # Export IR TIFF if needed
            if tiff_subfolder:
                dest_path_tiff = os.path.join(tiff_subfolder, name)
                process_raw_data(img,
                                 dest_path_tiff,
                                 edges=self.edges and has_rgb,
                                 radio_param=radio_param,
                                 edge_params=self.edges_params,
                                 custom_params=custom_params,
                                 export_tif=True,
                                 undis=self.undis,
                                 zoom=self.zoom,
                                 change_shown=False)

            # Export Pic-in-Pic if needed
            if picpic_subfolder and has_rgb:
                picpic_path = os.path.join(picpic_subfolder, name)
                insert_th_in_rgb(img, dest_path, picpic_path, img, self.file_format)

            # Export RGB Image if needed
            if rgb_subfolder and has_rgb:
                rgb_path = os.path.join(rgb_subfolder, rgb_names[i])
                if self.undistort_rgb:
                    rgb_image = read_rgb_for_export(img, undistort_rgb=True)
                    save_rgb_export(
                        rgb_image,
                        img.rgb_path_original,
                        rgb_path,
                        file_format=self.file_format,
                        remove_exif=self.remove_exif,
                    )
                else:
                    with Image.open(img.rgb_path_original) as rgb_im:
                        if self.remove_exif:
                            rgb_im.save(rgb_path, compress_level=0)
                        else:
                            exif = rgb_im.getexif()
                            rgb_im.save(rgb_path, exif=exif, compress_level=0)

            # Export RGB Crop if needed
            export_rgb_crop = None
            if rgb_crop_subfolder and has_rgb:
                export_rgb_crop = rgb_crop_for_export(
                    img,
                    undistort_rgb=self.undistort_rgb,
                )
                rgb_crop_path = os.path.join(rgb_crop_subfolder, os.path.splitext(name)[0] + '_RGB_crop.' + self.file_format)
                cv_write_all_path(export_rgb_crop, rgb_crop_path, extension=self.file_format)

            # Export side-by-side (RGB crop left, IR right)
            if side_by_side_subfolder and has_rgb:
                if export_rgb_crop is None:
                    export_rgb_crop = rgb_crop_for_export(
                        img,
                        undistort_rgb=self.undistort_rgb,
                    )
                side_path = os.path.join(side_by_side_subfolder, name)
                export_side_by_side(
                    img,
                    dest_path,
                    side_path,
                    file_format=self.file_format,
                    include_legend=self.include_legend,
                    custom_params=custom_params,
                    cv_rgb_crop=export_rgb_crop,
                    legend_type=self.legend_type,
                    temp_unit=self.temp_unit,
                )

            # Attach the selected legend to the processed IR export only after
            # other derivative exports have consumed the original image size.
            if self.include_legend:
                cv_ir_export = cv_read_all_path(dest_path)
                cv_ir_export = append_export_legend(
                    cv_ir_export,
                    custom_params,
                    legend_type=self.legend_type,
                    raw_data=getattr(img, 'raw_data', None),
                    temp_unit=self.temp_unit,
                )
                cv_write_all_path(cv_ir_export, dest_path, extension=self.file_format)

        # Use ThreadPoolExecutor to process images in parallel
        # Native 8K RGB decodes and DJI processes are memory-heavy. Bounded
        # concurrency avoids launching one per CPU on large mixed datasets.
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(process_image, i, img) for i, img in enumerate(self.img_objects)]
            for future in as_completed(futures):
                future.result()  # To raise any exceptions that occurred during processing

        # Generate legend in the last step
        legend_dest_path = os.path.join(self.dest_folder, 'plot_onlycbar_tight.png')
        if self.include_legend and self.custom_params is not None:
            legend_img = build_export_legend_image(
                self.custom_params,
                legend_type=self.legend_type,
                raw_data=getattr(self.ref_im, 'raw_data', None),
                temp_unit=self.temp_unit,
            )
            cv_write_all_path(legend_img, legend_dest_path, extension='PNG')

        self.signals.finished.emit()


class RunnerMiniature(QtCore.QRunnable):
    def __init__(
            self,
            list_rgb_paths,
            drone_model,
            scale_percent,
            dest_crop_folder,
            start,
            stop,
            img_objects=None,
            overwrite_existing=False,
            correct_rgb_distortion=False,
    ):
        super().__init__()
        self.signals = RunnerSignals()
        self.list_rgb_paths = list_rgb_paths
        self.scale_percent = scale_percent
        self.dest_crop_folder = dest_crop_folder
        self.start = start
        self.stop = stop
        self.drone_model = drone_model
        self.img_objects = img_objects
        self.overwrite_existing = overwrite_existing
        self.correct_rgb_distortion = bool(correct_rgb_distortion)

    def run(self):
        if self.img_objects is not None:
            items = list(self.img_objects)
        else:
            items = list(self.list_rgb_paths)

        nb_im = len(items)

        def process_image(i, item):
            iter_start_time = time.time()  # Track time for each iteration
            iter = i * (self.stop - self.start) / nb_im

            # update progress
            self.signals.progressed.emit(int(self.start + iter))
            self.signals.messaged.emit(f'Pre-processing image {i}/{nb_im}')

            # Step 1: Reading the image
            if self.img_objects is not None:
                rgb_path = item.rgb_path_original
                params = item
                correction_enabled = getattr(item, "correct_rgb_distortion", False)
                correction_model = item.drone_model
            else:
                rgb_path = item
                params = self.drone_model
                correction_enabled = self.correct_rgb_distortion
                correction_model = self.drone_model

            _, file = os.path.split(rgb_path)
            stem, _ = os.path.splitext(file)
            new_name = stem + 'crop.JPG'
            dest_path = item.rgb_path if self.img_objects is not None else os.path.join(self.dest_crop_folder, new_name)
            if not rgb_path:
                return
            if os.path.exists(dest_path) and not self.overwrite_existing:
                return

            reduction = 2
            cv_rgb_img = _cv_read_all_path_reduced(rgb_path, reduction=reduction)
            cv_rgb_img = correct_rgb_distortion(
                cv_rgb_img,
                correction_model,
                enabled=correction_enabled,
            )

            if reduction in (2, 4, 8) and cv_rgb_img is not None:
                scale = 1.0 / float(reduction)
                dim_undis_ir = getattr(params, 'dim_undis_ir', None)
                if dim_undis_ir is None and hasattr(params, 'drone_model'):
                    dim_undis_ir = getattr(params.drone_model, 'dim_undis_ir', None)

                if dim_undis_ir is not None:
                    params_for_crop = SimpleNamespace(
                        dim_undis_ir=dim_undis_ir,
                        zoom=getattr(params, 'zoom', 1.0),
                        x_offset=getattr(params, 'x_offset', 0.0) * scale,
                        y_offset=getattr(params, 'y_offset', 0.0) * scale,
                    )
                else:
                    params_for_crop = params
            else:
                params_for_crop = params

            # Step 3: Crop based on custom parameters
            crop = match_rgb_custom_parameters_zoom(cv_rgb_img, params_for_crop)

            # Step 4: Resize the image
            width = int(crop.shape[1] * self.scale_percent / 100)
            height = int(crop.shape[0] * self.scale_percent / 100)
            dim = (width, height)
            crop = cv2.resize(crop, dim, interpolation=cv2.INTER_AREA)

            # Step 5: Save the new cropped image
            cv_write_all_path(crop, dest_path, extension='JPG')

            # print(f"Iteration {i} - Total iteration time: {time.time() - iter_start_time} seconds")

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(process_image, i, item) for i, item in enumerate(items)]
            for future in as_completed(futures):
                future.result()

        self.signals.finished.emit()


# EXPORT FUNCTIONS __________________________________________________
def create_video(images, video_name, fps):
    if not images:
        raise ValueError('No images selected for the animation')
    images = sorted(images)
    frame = cv_read_all_path(images[0])
    if frame is None:
        raise ValueError(f'Could not read animation frame: {images[0]}')
    height, width = frame.shape[:2]
    # Codecs require one fixed (normally even) raster. Mixed cameras otherwise
    # silently lose frames when native thermal dimensions differ.
    width, height = width + width % 2, height + height % 2

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')  # For mp4 videos
    video = cv2.VideoWriter(video_name, fourcc, fps, (width, height))

    try:
        if not video.isOpened():
            raise RuntimeError(f'Could not create animation: {video_name}')
        for image in images:
            frame = cv_read_all_path(image)
            if frame is None:
                raise ValueError(f'Could not read animation frame: {image}')
            if frame.shape[:2] != (height, width):
                scale = min(width / frame.shape[1], height / frame.shape[0])
                dimensions = (max(1, min(width, round(frame.shape[1] * scale))),
                              max(1, min(height, round(frame.shape[0] * scale))))
                resized = cv2.resize(frame, dimensions, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                x, y = (width - dimensions[0]) // 2, (height - dimensions[1]) // 2
                frame[y:y + dimensions[1], x:x + dimensions[0]] = resized
            video.write(frame)
    finally:
        video.release()


# LENS RELATED METHODS (DRONE SPECIFIC) __________________________________________________
def map_rgb_points_to_ir(rgb_points, theta, rgb_shape, ir_shape):
    """Map full-resolution RGB points into the rendered IR coordinate system.

    ``theta`` follows the alignment-dialog convention:
    ``[zoom, y_offset, x_offset]``. The equations mirror
    :func:`match_rgb_custom_parameters_zoom` without raster rounding.
    """
    points = np.asarray(rgb_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("RGB points must be an Nx2 array")

    rgb_h, rgb_w = (float(rgb_shape[0]), float(rgb_shape[1]))
    ir_h, ir_w = (float(ir_shape[0]), float(ir_shape[1]))
    if min(rgb_h, rgb_w, ir_h, ir_w) <= 0:
        raise ValueError("RGB and IR dimensions must be positive")

    zoom_value, y_offset, x_offset = (float(v) for v in theta)
    if zoom_value <= 0:
        raise ValueError("Zoom must be positive")

    aspect_factor = (rgb_w / rgb_h) / (ir_w / ir_h)
    effective_rgb_h = rgb_h * aspect_factor

    predicted = np.empty_like(points, dtype=np.float64)
    predicted[:, 0] = (
        ir_w / 2.0
        + (points[:, 0] - rgb_w / 2.0 - x_offset) * ir_w * zoom_value / rgb_w
    )
    predicted[:, 1] = (
        ir_h / 2.0
        + (points[:, 1] - rgb_h / 2.0 - y_offset) * ir_h * zoom_value / effective_rgb_h
    )
    return predicted


def fit_rgb_to_ir_alignment(rgb_points, ir_points, rgb_shape, ir_shape, initial_theta=None):
    """Fit zoom and offsets from corresponding RGB/IR point pairs.

    A two-point RANSAC-style seed is used when at least four pairs are
    available, followed by bounded robust least squares. Returned residuals
    are expressed in IR pixels and include every supplied point.
    """
    rgb_points = np.asarray(rgb_points, dtype=np.float64)
    ir_points = np.asarray(ir_points, dtype=np.float64)
    if rgb_points.shape != ir_points.shape or rgb_points.ndim != 2 or rgb_points.shape[1] != 2:
        raise ValueError("RGB and IR points must be equally sized Nx2 arrays")
    if len(rgb_points) < 3:
        raise ValueError("At least three corresponding point pairs are required")
    if not np.isfinite(rgb_points).all() or not np.isfinite(ir_points).all():
        raise ValueError("Point coordinates must be finite")

    rgb_h, rgb_w = (float(rgb_shape[0]), float(rgb_shape[1]))
    ir_h, ir_w = (float(ir_shape[0]), float(ir_shape[1]))
    aspect_factor = (rgb_w / rgb_h) / (ir_w / ir_h)
    effective_rgb_h = rgb_h * aspect_factor

    lower = np.array([0.1, -2.0 * rgb_h, -2.0 * rgb_w], dtype=np.float64)
    upper = np.array([10.0, 2.0 * rgb_h, 2.0 * rgb_w], dtype=np.float64)

    def analytical_seed(indices):
        src = rgb_points[np.asarray(indices, dtype=int)]
        dst = ir_points[np.asarray(indices, dtype=int)]
        src_norm = np.column_stack((
            (src[:, 0] - rgb_w / 2.0) / rgb_w,
            (src[:, 1] - rgb_h / 2.0) / effective_rgb_h,
        ))
        dst_norm = np.column_stack((
            (dst[:, 0] - ir_w / 2.0) / ir_w,
            (dst[:, 1] - ir_h / 2.0) / ir_h,
        ))
        src_centered = src_norm - np.mean(src_norm, axis=0)
        dst_centered = dst_norm - np.mean(dst_norm, axis=0)
        denominator = float(np.sum(src_centered * src_centered))
        if denominator <= 1e-12:
            return None
        zoom_value = float(np.sum(src_centered * dst_centered) / denominator)
        if not np.isfinite(zoom_value) or zoom_value <= lower[0] or zoom_value >= upper[0]:
            return None
        translation = np.mean(dst_norm, axis=0) - zoom_value * np.mean(src_norm, axis=0)
        x_offset = -translation[0] * rgb_w / zoom_value
        y_offset = -translation[1] * effective_rgb_h / zoom_value
        theta = np.array([zoom_value, y_offset, x_offset], dtype=np.float64)
        return np.clip(theta, lower + 1e-9, upper - 1e-9)

    seed = analytical_seed(np.arange(len(rgb_points)))
    if seed is None and initial_theta is not None:
        seed = np.asarray(initial_theta, dtype=np.float64)
    if seed is None or seed.shape != (3,) or not np.isfinite(seed).all():
        seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    seed = np.clip(seed, lower + 1e-9, upper - 1e-9)

    # With enough pairs, search two-pair hypotheses to prevent one accidental
    # click from pulling the robust optimizer away from the useful solution.
    fit_indices = np.arange(len(rgb_points))
    if len(rgb_points) >= 4:
        best = None
        threshold_px = max(6.0, 0.006 * max(ir_w, ir_h))
        for pair in itertools.combinations(range(len(rgb_points)), 2):
            candidate = analytical_seed(pair)
            if candidate is None:
                continue
            predicted = map_rgb_points_to_ir(rgb_points, candidate, rgb_shape, ir_shape)
            errors = np.linalg.norm(predicted - ir_points, axis=1)
            inliers = errors <= threshold_px
            count = int(np.count_nonzero(inliers))
            if count < 3:
                continue
            median_error = float(np.median(errors[inliers]))
            score = (count, -median_error)
            if best is None or score > best[0]:
                best = (score, candidate, np.flatnonzero(inliers))
        if best is not None:
            _, seed, fit_indices = best

    def residuals(theta, indices):
        predicted = map_rgb_points_to_ir(rgb_points[indices], theta, rgb_shape, ir_shape)
        return (predicted - ir_points[indices]).reshape(-1)

    result = least_squares(
        residuals,
        seed,
        args=(fit_indices,),
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=3.0,
        max_nfev=1000,
    )

    theta = result.x.astype(float)
    predicted = map_rgb_points_to_ir(rgb_points, theta, rgb_shape, ir_shape)
    errors = np.linalg.norm(predicted - ir_points, axis=1)
    inlier_mask = np.zeros(len(rgb_points), dtype=bool)
    inlier_mask[fit_indices] = True
    rms = float(np.sqrt(np.mean(np.square(errors))))
    inlier_rms = float(np.sqrt(np.mean(np.square(errors[inlier_mask]))))
    return {
        "theta": theta,
        "predicted_ir_points": predicted,
        "errors": errors,
        "inlier_mask": inlier_mask,
        "rms": rms,
        "inlier_rms": inlier_rms,
        "max_error": float(np.max(errors)),
        "success": bool(result.success),
        "message": str(result.message),
    }


def match_rgb_custom_parameters_zoom(cv_img, drone_model):
    h2, w2 = cv_img.shape[:2]

    if hasattr(drone_model, 'dim_undis_ir'):
        w_ir, h_ir = drone_model.dim_undis_ir
    elif hasattr(drone_model, 'drone_model') and hasattr(drone_model.drone_model, 'dim_undis_ir'):
        w_ir, h_ir = drone_model.drone_model.dim_undis_ir
    else:
        raise AttributeError("No dim_undis_ir available for RGB matching")

    zoom = drone_model.zoom
    x_offset = drone_model.x_offset
    y_offset = drone_model.y_offset

    aspect_factor = (w2 / h2) / (
            w_ir / h_ir)  # Aspect ratio adjustment to fit RGB image to IR

    new_h = h2 * aspect_factor

    # Adjust crop size based on zoom factor
    ret_x = int((w2 / zoom) / 2)
    ret_y = int((new_h / zoom) / 2)

    # Calculate crop bounds
    x1 = int(w2 / 2 + x_offset) - ret_x
    x2 = int(w2 / 2 + x_offset) + ret_x
    y1 = int(h2 / 2 + y_offset) - ret_y
    y2 = int(h2 / 2 + y_offset) + ret_y

    # Check if crop bounds go beyond the image dimensions
    pad_top = max(0, -y1)
    pad_bottom = max(0, y2 - h2)
    pad_left = max(0, -x1)
    pad_right = max(0, x2 - w2)

    # Pad the image if necessary
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        cv_img = cv2.copyMakeBorder(
            cv_img,
            pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT,
            value=[0, 0, 0]  # Black padding
        )

    # Update bounds after padding
    x1 += pad_left
    x2 += pad_left
    y1 += pad_top
    y2 += pad_top

    rgb_dest = cv_img[y1:y2, x1:x2]

    # Handle zoom < 1: padding is needed to match the final size to the infrared image size
    if zoom < 1:
        new_h = int(new_h)

        # Calculate the new dimensions for the frame (hosting image) based on the zoom
        frame_w = int(w2 / zoom)
        frame_h = int(new_h / zoom)

        # Calculate the padding to center the original image within the new frame
        pad_x = int((frame_w - w2) // 2)
        pad_y = int((frame_h - new_h) // 2)

        # Create the larger frame (canvas) with the desired size, filled with black (or any other color you want)
        frame = cv2.copyMakeBorder(
            rgb_dest,
            pad_y, pad_y, pad_x, pad_x,
            cv2.BORDER_CONSTANT,
            value=[0, 0, 0]  # Black padding
        )

        # Set the new image to the frame
        return frame

    else:
        return rgb_dest


# LINES __________________________________________________
def rgb_in_thermal_coordinates(img_object, rgb, undis=True):
    """Map an aligned (undistorted) RGB crop back to raw IR when requested.

    Stretching the crop to the distorted sensor raster moves edges away from
    their temperatures. Invert the IR calibration instead, using precisely the
    same output matrix and cropped ROI as CameraUndistorter's ``undis``.
    """
    if undis or getattr(img_object, 'is_ortho', False):
        return rgb
    height, width = img_object.raw_data.shape
    camera = img_object.undistorder_ir
    matrix = camera.camera_matrix_for_size(width, height)
    new_matrix, (x, y, roi_width, roi_height) = cv2.getOptimalNewCameraMatrix(
        matrix, camera.d, (width, height), 1, (width, height))
    if roi_width <= 0 or roi_height <= 0:
        raise ValueError('IR calibration produced an empty valid-pixel ROI')
    yy, xx = np.indices((height, width), dtype=np.float32)
    points = np.dstack((xx, yy)).reshape(-1, 1, 2)
    mapped = cv2.undistortPoints(points, matrix, camera.d, P=new_matrix).reshape(height, width, 2)
    map_x = ((mapped[:, :, 0] - x + .5) * rgb.shape[1] / roi_width - .5).astype(np.float32)
    map_y = ((mapped[:, :, 1] - y + .5) * rgb.shape[0] / roi_height - .5).astype(np.float32)
    return cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def add_lines_from_rgb(path_ir, cv_match_rgb_img, drone_model, mode=1, color='white', bilateral=True, blur=True,
                       blur_size=3, opacity=0.7, reference_size=None):
    """
    Adds edge lines extracted from an RGB image to a thermal IR image.

    Args:
        path_ir (str): Path to the thermal IR image file.
        cv_match_rgb_img (numpy.ndarray): OpenCV image object of the matched RGB image.
        drone_model (str): The model of the drone (used for potential model-specific processing).
        mode (int): Edge detection mode (e.g., 0 for Canny, 1 for custom/laplacian-like). Defaults to 1.
        color (str): Color name for the edge lines (e.g., 'white', 'black', 'red'). Defaults to 'white'.
        bilateral (bool): Apply bilateral filter before edge detection. Defaults to True.
        blur (bool): Apply blur effect to the detected edges. Defaults to True.
        blur_size (int): Kernel size for blurring edges. Defaults to 3.
        opacity (float): Opacity of the overlaid edges (0.0 to 1.0). Defaults to 0.7.

    Returns:
        PIL.Image.Image: Thermal image with edge lines overlaid.

    Raises:
        FileOperationError: If the thermal image cannot be opened.
        ThermogramError: For general processing errors.
    """
    try:
        # 1) load IR image
        try:
            ir_img = Image.open(path_ir).convert('RGB')  # Ensure IR image is RGB for blending
        except FileNotFoundError:
            error(f"Thermal image file not found at {path_ir}")
            raise FileOperationError(f"Thermal image file not found at {path_ir}")
        except Exception as e:
            error(f"Error opening thermal image {path_ir}: {e}")
            raise FileOperationError(f"Could not open thermal image {path_ir}")

        # Ordinary Edge Mix is defined at native IR resolution. Upscaled exports
        # resize its mask rather than unexpectedly detecting finer RGB detail.
        output_ir_dim = ir_img.size
        target_dim = reference_size or output_ir_dim
        processed_rgb_img = cv2.resize(cv_match_rgb_img, target_dim, interpolation=cv2.INTER_AREA)

        # 2) get edges from the resized RGB image
        edges_img = create_lines(processed_rgb_img, bil=bilateral, mode=mode)
        if blur:
             # Ensure blur_size is odd
            blur_size = blur_size if blur_size % 2 != 0 else blur_size + 1
            info(f'Applying post-detection softening with kernel size {blur_size}')
            edges_img = cv2.GaussianBlur(edges_img, (blur_size, blur_size), 0)

        if target_dim != output_ir_dim:
            edges_img = cv2.resize(edges_img, output_ir_dim, interpolation=cv2.INTER_LINEAR)
        from .edge_fusion import EdgeFusionSettings, blend_edges
        settings = EdgeFusionSettings(color=color.lower(), opacity=opacity)
        base = cv2.cvtColor(np.asarray(ir_img), cv2.COLOR_RGB2BGR)
        # Constant-colour fusion does not need the RGB pixel values; avoid a
        # second large resized RGB buffer and float64 RGBA copies.
        blended = blend_edges(base, edges_img, base, settings)
        final_image = Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))

        debug(f"Edges overlaid with color {color}, opacity {opacity}, mode {mode}")
        return final_image

    except (FileOperationError, ThermogramError) as e:
        # Re-raise known errors
        raise e
    except Exception as e:
        error(f"Unexpected error in add_lines_from_rgb for {path_ir}: {str(e)}")
        import traceback
        traceback.print_exc() # Print stack trace for debugging
        # Attempt to return original IR image as fallback
        try:
            return Image.open(path_ir).convert('RGB')
        except Exception as fallback_e:
            error(f"Fallback failed: Could not return original image {path_ir}: {fallback_e}")
            raise ThermogramError(f"Failed to process edges or return original image for {path_ir}")


def create_lines(cv_img, bil=True, mode=1): # Added mode parameter
    """
    Creates edge lines from an image using specified method.

    Args:
        cv_img (numpy.ndarray): Input image (OpenCV format, assumed BGR or Grayscale).
        bil (bool): Apply bilateral filter before edge detection. Defaults to True.
        mode (int): 0 Canny, 1 Canny-L2, 2 Laplacian, 3 Sobel, 4 Roberts cross.

    Returns:
        numpy.ndarray: Grayscale image containing detected edges (0-255).
    """
    # Convert to grayscale if necessary
    if len(cv_img.shape) == 3 and cv_img.shape[2] == 3:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    elif len(cv_img.shape) == 2:
        gray = cv_img # Assume already grayscale
    else:
         error(f"Unsupported image format for edge detection: shape={cv_img.shape}")
         raise ThermogramError("Unsupported image format for edge detection.")

    # Apply bilateral filter for noise reduction while keeping edges sharp
    if bil:
        # Parameters might need tuning based on image characteristics
        gray = cv2.bilateralFilter(gray, d=3, sigmaColor=75, sigmaSpace=75)

    # Edge detection method
    if mode == 0: # Canny Edges
        # Canny thresholds might need adjustment. Lower thresholds detect more edges.
        edges = cv2.Canny(gray, threshold1=100, threshold2=200) # Returns binary image (0 or 255)
    elif mode == 1: # Canny with gradient
        edges = cv2.Canny(gray, 50, 100, L2gradient=True)
    elif mode == 2: # Laplacian Method
        # Using CV_16S to avoid overflow, then convert back
        laplacian = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
        edges = cv2.convertScaleAbs(laplacian) # Converts to CV_8U
        # Laplacian highlights regions of rapid intensity change.
        # It might not produce thin lines like Canny. Optional thresholding:
        # _, edges = cv2.threshold(edges, 30, 255, cv2.THRESH_BINARY)
    elif mode == 3:
        scale = 1
        delta = 0
        k_size = 3
        ddepth = cv2.CV_16S

        grad_x = cv2.Sobel(gray, ddepth, 1, 0, ksize=k_size, scale=scale, delta=delta,
                           borderType=cv2.BORDER_DEFAULT)
        grad_y = cv2.Sobel(gray, ddepth, 0, 1, ksize=k_size, scale=scale, delta=delta,
                           borderType=cv2.BORDER_DEFAULT)

        abs_grad_x = cv2.convertScaleAbs(grad_x)
        abs_grad_y = cv2.convertScaleAbs(grad_y)

        edges = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
    elif mode == 4:  # Cross Operator
        kernelx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        kernely = np.array([[0, 1], [-1, 0]], dtype=np.float32)
        grad_x = cv2.filter2D(gray, cv2.CV_16S, kernelx)
        grad_y = cv2.filter2D(gray, cv2.CV_16S, kernely)
        abs_grad_x = cv2.convertScaleAbs(grad_x)
        abs_grad_y = cv2.convertScaleAbs(grad_y)
        edges = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)

    else:
        info(f"Unrecognized edge detection mode: {mode}. Defaulting to mode 1 (Laplacian).")
        laplacian = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
        edges = cv2.convertScaleAbs(laplacian)

    # Ensure output is a single channel grayscale image (0-255)
    if len(edges.shape) == 3:
        edges = cv2.cvtColor(edges, cv2.COLOR_BGR2GRAY)

    return edges

# THERMAL PROCESSING __________________________________________________
def find_local_extrema(data, order=20, max_points=4):
    maxima = argrelextrema(data, np.greater, order=order)[0]
    minima = argrelextrema(data, np.less, order=order)[0]

    # Sort by intensity and keep top 2 of each
    sorted_maxima = sorted(maxima, key=lambda i: data[i], reverse=True)[:max_points // 2]
    sorted_minima = sorted(minima, key=lambda i: data[i])[:max_points // 2]

    return np.array(sorted_maxima), np.array(sorted_minima)

def compute_delta(img_path, thermal_param):
    raw_out = Path(img_path).with_suffix('.raw')
    read_dji_image(img_path, str(raw_out), thermal_param)

    try:
        rows, cols = infer_raw_dimensions(raw_out)
        with open(raw_out, 'rb') as fd:
            values = np.fromfile(fd, dtype='<f4', count=rows * cols)
        if values.size != rows * cols:
            raise ValueError(
                f"RAW read truncated: expected {rows * cols} float32 values, got {values.size}"
            )
        image = values.reshape((rows, cols))
        return np.amin(image), np.amax(image)
    finally:
        try:
            os.remove(raw_out)
        except OSError:
            pass


def process_raw_data(img_object, dest_path, edges=False, edge_params=[], radio_param=None, undis=True,
                     custom_params=None, custom_data=None, export_tif=False, zoom=1, change_shown=True):
    if custom_params is None:
        custom_params = {}
    if custom_data is not None:
        if custom_params:
            custom_params = {**custom_params, **custom_data}
        else:
            custom_params = dict(custom_data)

    if radio_param:
        img_object.update_data_from_param(radio_param, reset_shown_values=change_shown or
                                         img_object.tmin_shown is None or img_object.tmax_shown is None)

    if not img_object.has_data:
        if radio_param:
            img_object.update_data_from_param(radio_param, reset_shown_values=change_shown)
        else:
            img_object.update_data_from_param(img_object.thermal_param, reset_shown_values=change_shown or
                                             img_object.tmin_shown is None or img_object.tmax_shown is None)
    # data
    if undis:
        im = img_object.raw_data_undis
    else:
        im = img_object.raw_data
    exif = img_object.exif

    if export_tif:
        # Skip all visual processing; TIFF contains the original float values.
        dest_path_tif = os.path.splitext(dest_path)[0] + '.tiff'
        Image.fromarray(im).save(dest_path_tif)
        source = getattr(img_object, 'rgb_path_original', '') or getattr(img_object, 'path', '')
        if source and os.path.isfile(source):
            subprocess.run([res.find('exiftool/exiftool.exe'), '-overwrite_original',
                            '-TagsFromFile', source, dest_path_tif])
        return

    defaults = {
        "tmin": img_object.tmin_shown,
        "tmax": img_object.tmax_shown,
        "colormap": img_object.colormap,
        "n_colors": img_object.n_colors,
        "col_high": img_object.user_lim_col_high,
        "col_low": img_object.user_lim_col_low,
        "post_process": img_object.post_process,
    }

    if custom_params:
        merged = {**defaults, **custom_params}
        tmin = merged["tmin"]
        tmax = merged["tmax"]
        colormap = merged["colormap"]
        n_colors = merged["n_colors"]
        col_high = merged["col_high"]
        col_low = merged["col_low"]
        post_process = merged["post_process"]
    else:
        tmin = defaults["tmin"]
        tmax = defaults["tmax"]
        colormap = defaults["colormap"]
        n_colors = defaults["n_colors"]
        col_high = defaults["col_high"]
        col_low = defaults["col_low"]
        post_process = defaults["post_process"]

    # compute new normalized temperature
    thermal_normalized = (im - tmin) / (tmax - tmin)

    # get colormap
    custom_cmap = _legend_colormap({'colormap': colormap, 'n_colors': n_colors}).copy()
    if col_high != 'c':
        custom_cmap.set_over(col_high)
    if col_low != 'c':
        custom_cmap.set_under(col_low)

    thermal_cmap = custom_cmap(thermal_normalized)
    thermal_cmap = np.uint8(thermal_cmap * 255)

    img_thermal = Image.fromarray(thermal_cmap[:, :, [0, 1, 2]])

    if zoom != 1:
        original_width, original_height = img_thermal.size
        new_width = int(original_width * zoom)
        new_height = int(original_height * zoom)
        img_thermal = img_thermal.resize((new_width, new_height),
                                         Image.LANCZOS)  # Use LANCZOS interpolation for high-quality upscaling

    if post_process == 'none':
        if dest_path.endswith('JPG'):
            img_thermal.save(dest_path, exif=exif, quality=99)
        elif dest_path.endswith('PNG'):
            img_thermal.save(dest_path, exif=exif, compression_level=0)
    elif post_process in ['denoise - light', 'denoise - medium', 'denoise - strong']:
        if post_process == 'denoise - light':
            denoise_factor = 3
        elif post_process == 'denoise - medium':
            denoise_factor = 5
        else:
            denoise_factor = 10
        # Convert PIL image to OpenCV format (NumPy array, BGR)
        img_cv = np.array(img_thermal)[:, :, ::-1]  # RGB to BGR

        # Apply OpenCV's fast non-local means denoising
        denoised = cv2.fastNlMeansDenoisingColored(img_cv, None, h=denoise_factor, hColor=denoise_factor, templateWindowSize=7,
                                                   searchWindowSize=21)

        # Convert back to PIL (RGB)
        denoised_rgb = denoised[:, :, ::-1]  # BGR to RGB
        img_denoised = Image.fromarray(denoised_rgb)

        if dest_path.endswith('JPG'):
            img_denoised.save(dest_path, exif=exif, quality=99)
        elif dest_path.endswith('PNG'):
            img_denoised.save(dest_path, exif=exif, compression_level=0)
    elif post_process == 'sharpen'or post_process == 'sharpen + denoise':
        img_th_sharpened = img_thermal.filter(ImageFilter.SHARPEN)

        if post_process == 'sharpen + denoise':
            img_cv = np.array(img_th_sharpened)
            img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
            # Apply OpenCV's fast non-local means denoising
            denoised = cv2.fastNlMeansDenoisingColored(img_cv, None, h=5, hColor=5,
                                                       templateWindowSize=7,
                                                       searchWindowSize=21)

            # Convert back to PIL (RGB)
            denoised_rgb = denoised[:, :, ::-1]  # BGR to RGB
            img_th_sharpened = Image.fromarray(denoised_rgb)
        if dest_path.endswith('JPG'):
            img_th_sharpened.save(dest_path, exif=exif, quality=99)
        elif dest_path.endswith('PNG'):
            img_th_sharpened.save(dest_path, exif=exif, compression_level=0)
    elif post_process == 'sharpen strong':
        img_th_sharpened = img_thermal.filter(ImageFilter.SHARPEN)
        img_th_sharpened2 = img_th_sharpened.filter(ImageFilter.SHARPEN)

        if dest_path.endswith('JPG'):
            img_th_sharpened2.save(dest_path, exif=exif, quality=99)
        elif dest_path.endswith('PNG'):
            img_th_sharpened2.save(dest_path, exif=exif, compression_level=0)

    elif post_process == 'edge (simple)':
        img_th_smooth = img_thermal.filter(ImageFilter.SMOOTH)
        img_th_findedge = img_th_smooth.filter(ImageFilter.Kernel((3, 3), (-1, -1, -1, -1, 8,
                                                                 -1, -1, -1, -1), 1, 0))
        img_th_findedge = img_th_findedge.convert('RGBA')
        img_thermal = img_thermal.convert('RGBA')
        foreground = np.array(img_th_findedge)  # Inputs to blend_modes need to be numpy arrays.

        foreground_float = foreground.astype(float)  # Inputs to blend_modes need to be floats.
        background = np.array(img_thermal)
        background_float = background.astype(float)
        blended = dodge(background_float, foreground_float, 0.5)

        blended_img = np.uint8(blended)
        blended_img_raw = Image.fromarray(blended_img)
        blended_img_raw = blended_img_raw.convert('RGB')
        if dest_path.endswith('JPG'):
            blended_img_raw.save(dest_path, exif=exif, quality=99)
        elif dest_path.endswith('PNG'):
            blended_img_raw.save(dest_path, exif=exif, compression_level=0)
    elif post_process == 'smooth':
        img_th_smooth = img_thermal.filter(ImageFilter.SMOOTH)
        if dest_path.endswith('JPG'):
            img_th_smooth.save(dest_path, exif=exif, quality=99)
        elif dest_path.endswith('PNG'):
            img_th_smooth.save(dest_path, exif=exif, compression_level=0)
    elif post_process in ['contours', 'contours blended', 'contours soft']:
        print('go contours')
        thermal_normalized_clipped = np.clip(thermal_normalized, 0, 1)

        # Generate a blank canvas to draw contours on, in grayscale for thresholding
        height, width = thermal_normalized.shape[:2]
        # contour_canvas = np.zeros((height, width, 3), dtype=np.uint8)
        contour_canvas = np.full((height, width, 3), 255, dtype=np.uint8)

        # Define specific levels for the contour plot, scaled between 0 and 1
        levels = np.linspace(0, 1, num=img_object.n_colors)  # Adjust number of levels as needed

        # Convert thermal_normalized to a suitable format for finding contours
        thermal_for_contours = np.uint8(255 * thermal_normalized_clipped)  # Use clipped version

        # Iterate over levels to draw contours for each level
        if not post_process == 'contours soft':
            for level in levels:
                # Calculate the corresponding color from the colormap
                color = custom_cmap(level)[:3]  # Get RGB components, ignore alpha if present
                color = tuple(int(c * 255) for c in color)  # Convert to BGR for OpenCV, scale to 0-255

                # Threshold image at the current level
                _, thresh = cv2.threshold(thermal_for_contours, int(level * 255), 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

                # Draw contours on the blank canvas
                cv2.drawContours(contour_canvas, contours, -1, color, 2)  # Change thickness as needed
        else:
            for level in levels:
                color = custom_cmap(level)[:3]
                color = tuple(int(c * 255) for c in color)

                _, thresh = cv2.threshold(thermal_for_contours, int(level * 255), 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

                simplified_contours = []
                for cnt in contours:
                    epsilon = 0.01 * cv2.arcLength(cnt, True)  # Adjust 0.01 to control simplification
                    approx = cv2.approxPolyDP(cnt, epsilon, True)
                    simplified_contours.append(approx)

                cv2.drawContours(contour_canvas, simplified_contours, -1, color, 2)

        # Blend the contour canvas with the original thermal image
        blended_img = cv2.addWeighted(np.array(img_thermal), 0.3, contour_canvas, 0.7, 0)

        # Save the blended image
        if post_process == 'contours':
            img_with_contours = Image.fromarray(contour_canvas)
        else:
            img_with_contours = Image.fromarray(blended_img)
        if dest_path.endswith('JPG'):
            img_with_contours.save(dest_path, exif=exif, quality=99)
        elif dest_path.endswith('PNG'):
            img_with_contours.save(dest_path, exif=exif, compression_level=0)


    # check if edges need to be added (parameter 'edge' is a boolean)
    if edges and (getattr(img_object, 'rgb_path_original', '') or getattr(img_object, 'is_ortho', False)):
        ed_met, ed_col, ed_bil, ed_blur, ed_bl_sz, ed_op = edge_params
        drone_model = img_object.drone_model
        cv_match_rgb_img = cv_read_all_path(full_rgb_crop_path(img_object))
        cv_match_rgb_img = rgb_in_thermal_coordinates(img_object, cv_match_rgb_img, undis=undis)

        # Use the extracted mode directly
        edged_image = add_lines_from_rgb(dest_path, cv_match_rgb_img, drone_model, mode=ed_met, color=ed_col,
                                         bilateral=ed_bil, blur=ed_blur, blur_size=ed_bl_sz, opacity=ed_op,
                                         reference_size=(im.shape[1], im.shape[0]))

        if exif is None:
            if dest_path.endswith('JPG'):
                edged_image.save(dest_path, exif=exif, quality=99)
            elif dest_path.endswith('PNG'):
                edged_image.save(dest_path, exif=exif, compression_level=0)
        else:
            if dest_path.endswith('JPG'):
                edged_image.save(dest_path, exif=exif, quality=99)
            elif dest_path.endswith('PNG'):
                edged_image.save(dest_path, exif=exif, compression_level=0)


def resize_and_pad(img, target_size):
    target_w, target_h = target_size
    h, w = img.shape[:2]

    # Calculate scaling factor to maintain aspect ratio
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize image
    resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pad image to match target size
    delta_w = target_w - new_w
    delta_h = target_h - new_h
    top = delta_h // 2
    bottom = delta_h - top
    left = delta_w // 2
    right = delta_w - left

    padded_img = cv2.copyMakeBorder(resized_img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return padded_img


def prepare_alignment_ir(img_obj, out_folder, custom_data=None):
    if custom_data is None:
        temp_flat = img_obj.raw_data.flatten()
        tmin_opt = np.percentile(temp_flat, 2.5)
        tmax_opt = np.percentile(temp_flat, 97.5)
        custom_data = {
            'tmin': tmin_opt,
            'tmax': tmax_opt,
            'colormap': 'Greys_r'
        }

    ir_out_path = os.path.join(out_folder, 'IR.JPG')
    process_raw_data(img_obj, ir_out_path, edges=False, custom_data=custom_data)
    return ir_out_path


def process_th_image_with_zoom(
        img_obj,
        out_folder,
        theta,
        replace_rgb_with_th=False,
        prepare_ir=True,
        profile=False,
        cv_rgb=None,
        cv_ir=None,
        cached_lines_ir=None,
        write_files=True,
        return_arrays=False,
):
    t0 = time.perf_counter()
    def _stamp(label):
        if profile:
            print(f"[align profile] {label}: {(time.perf_counter() - t0) * 1000:.1f} ms")

    # read images
    if cv_rgb is None:
        cv_rgb = read_rgb_for_processing(img_obj)
    _stamp("read rgb")
    h_rgb, w_rgb = cv_rgb.shape[:2]

    if prepare_ir:
        prepare_alignment_ir(img_obj, out_folder)
        _stamp("prepare IR")
        cv_ir = None

    if cv_ir is None:
        cv_ir = cv_read_all_path(os.path.join(out_folder, 'IR.JPG'))
    _stamp("read IR")

    h_ir, w_ir = cv_ir.shape[:2]  # get resulting dimension of thermal image
    dim_undis_ir = (w_ir, h_ir)  # The size we need to match

    zoom = theta[0]  # zoom factor
    y_offset = theta[1]  # vertical shift
    x_offset = theta[2]  # horizontal shift

    if h_ir == 0:
        aspect_factor = 1
    else:
        aspect_factor = (w_rgb / h_rgb) / (
                w_ir / h_ir)  # Aspect ratio adjustment to fit RGB image to IR

    new_h = h_rgb * aspect_factor

    # Adjust crop size based on zoom factor
    ret_x = int((w_rgb / zoom) / 2)
    ret_y = int((new_h / zoom) / 2)

    # Calculate crop bounds
    x1 = int(w_rgb / 2 + x_offset) - ret_x
    x2 = int(w_rgb / 2 + x_offset) + ret_x
    y1 = int(h_rgb / 2 + y_offset) - ret_y
    y2 = int(h_rgb / 2 + y_offset) + ret_y

    # Check if crop bounds go beyond the image dimensions
    pad_top = max(0, -y1)
    pad_bottom = max(0, y2 - h_rgb)
    pad_left = max(0, -x1)
    pad_right = max(0, x2 - w_rgb)

    # Pad the image if necessary
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        cv_rgb = cv2.copyMakeBorder(
            cv_rgb,
            pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT,
            value=[0, 0, 0]  # Black padding
        )

    # Update bounds after padding
    x1 += pad_left
    x2 += pad_left
    y1 += pad_top
    y2 += pad_top

    rgb_crop = cv_rgb[y1:y2, x1:x2]
    _stamp("crop")

    if replace_rgb_with_th:
        cv_rgb_copy = copy.deepcopy(cv_rgb)
        # Get the dimensions of the RGB cropped region
        target_h, target_w = rgb_crop.shape[:2]

        # Resize the infrared image to match the cropped RGB region dimensions
        cv_ir_resized = cv2.resize(cv_ir, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # Replace the RGB crop with the resized infrared image
        cv_rgb_copy[y1:y2, x1:x2] = cv_ir_resized

    # Handle zoom < 1: padding is needed to match the final size to the infrared image size
    if zoom < 1:
        # Resize cropped region according to zoom
        rgb_crop_resized = cv2.resize(rgb_crop, (int(w_ir * zoom), int(h_ir * zoom)))

        # Calculate padding required to match IR image size
        pad_x = max(0, (dim_undis_ir[0] - rgb_crop_resized.shape[1]) // 2)
        pad_y = max(0, (dim_undis_ir[1] - rgb_crop_resized.shape[0]) // 2)

        # Pad the resized image to fit the infrared image size
        rgb_dest = cv2.copyMakeBorder(rgb_crop_resized, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT,
                                      value=[0, 0, 0])

        # Ensure the final padded image is exactly the size of the IR image
        rgb_dest = cv2.resize(rgb_dest, (w_ir, h_ir))  # Trim any excess padding to fit IR dimensions

    else:
        # Resize the cropped image directly to the IR dimensions if zoom >= 1 (no padding needed)
        rgb_dest = cv2.resize(rgb_crop, dim_undis_ir, interpolation=cv2.INTER_AREA)
    _stamp("resize/pad")

    # Save resized or padded image
    if write_files:
        cv_write_all_path(rgb_dest, os.path.join(out_folder, 'rescale.JPG'))
        _stamp("write rescale")
    else:
        _stamp("skip write rescale")

    # Create lines and save both the RGB and IR versions
    lines_rgb = create_lines(rgb_dest, mode=3)
    _stamp("create lines rgb")
    if write_files:
        cv_write_all_path(lines_rgb, os.path.join(out_folder, 'rgb_lines.JPG'))
        _stamp("write rgb lines")
    else:
        _stamp("skip write rgb lines")

    if cached_lines_ir is None:
        lines_ir = create_lines(cv_ir, mode=3)
        _stamp("create lines ir")
    else:
        lines_ir = cached_lines_ir
        _stamp("reuse lines ir")
    if write_files:
        cv_write_all_path(lines_ir, os.path.join(out_folder, 'ir_lines.JPG'))
        _stamp("write ir lines")
    else:
        _stamp("skip write ir lines")

    # Compute difference
    diff = cv2.subtract(lines_ir, lines_rgb)
    err = np.sum(diff ** 2)
    mse = err / (float(h_ir * w_ir))
    _stamp("mse")

    print(f'mse is {mse}')

    if profile:
        print(f"[align profile] total: {(time.perf_counter() - t0) * 1000:.1f} ms")

    if return_arrays:
        return mse, rgb_dest, lines_rgb, lines_ir
    return mse

def insert_th_in_rgb_fast(img_obj, ir_path, dest_path, drone_model, extension):
    # Read RGB and IR images
    cv_rgb = read_rgb_for_processing(img_obj)
    cv_ir = cv_read_all_path(ir_path)

    h_rgb, w_rgb = cv_rgb.shape[:2]
    h_ir, w_ir = cv_ir.shape[:2]

    if h_ir == 0:
        aspect_factor = 1
    else:
        aspect_factor = (w_rgb / h_rgb) / (w_ir / h_ir)

    new_h = h_rgb * aspect_factor

    # Zoom and offset params
    zoom = drone_model.zoom
    x_offset = drone_model.x_offset
    y_offset = drone_model.y_offset

    # Compute crop center and size
    ret_x = int((w_rgb / zoom) / 2)
    ret_y = int((new_h / zoom) / 2)
    center_x = int(w_rgb / 2 + x_offset)
    center_y = int(h_rgb / 2 + y_offset)

    # Determine crop bounds
    x1, x2 = center_x - ret_x, center_x + ret_x
    y1, y2 = center_y - ret_y, center_y + ret_y

    # Calculate required padding
    pad_left = max(0, -x1)
    pad_right = max(0, x2 - w_rgb)
    pad_top = max(0, -y1)
    pad_bottom = max(0, y2 - h_rgb)

    if pad_top or pad_bottom or pad_left or pad_right:
        cv_rgb = cv2.copyMakeBorder(cv_rgb, pad_top, pad_bottom, pad_left, pad_right,
                                    cv2.BORDER_CONSTANT, value=[0, 0, 0])
        center_x += pad_left
        center_y += pad_top
        x1, x2 = center_x - ret_x, center_x + ret_x
        y1, y2 = center_y - ret_y, center_y + ret_y

    # Crop region
    rgb_crop = cv_rgb[y1:y2, x1:x2]

    # Resize IR image to match the crop
    target_h, target_w = rgb_crop.shape[:2]
    cv_ir_resized = cv2.resize(cv_ir, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # Replace region in RGB image
    cv_rgb[y1:y2, x1:x2] = cv_ir_resized

    # Create and apply mask
    mask = np.zeros((cv_rgb.shape[0], cv_rgb.shape[1]), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255

    # Write outputs
    cv_write_all_path(cv_rgb, dest_path)
    mask_path = os.path.splitext(dest_path)[0] + "_mask." + extension
    cv_write_all_path(mask, mask_path)
    
def insert_th_in_rgb(img_obj, ir_path, dest_path, drone_model, extension):
    # read images
    cv_rgb = read_rgb_for_processing(img_obj)
    h_rgb, w_rgb = cv_rgb.shape[:2]
    cv_ir = cv_read_all_path(ir_path)

    h_ir, w_ir = cv_ir.shape[:2]  # get resulting dimension of thermal image

    zoom = drone_model.zoom  # zoom factor
    y_offset = drone_model.y_offset  # vertical shift
    x_offset = drone_model.x_offset  # horizontal shift

    if h_ir == 0:
        aspect_factor = 1
    else:
        aspect_factor = (w_rgb / h_rgb) / (
                w_ir / h_ir)  # Aspect ratio adjustment to fit RGB image to IR

    new_h = h_rgb * aspect_factor

    # Adjust crop size based on zoom factor
    ret_x = int((w_rgb / zoom) / 2)
    ret_y = int((new_h / zoom) / 2)

    # Calculate crop bounds
    x1 = int(w_rgb / 2 + x_offset) - ret_x
    x2 = int(w_rgb / 2 + x_offset) + ret_x
    y1 = int(h_rgb / 2 + y_offset) - ret_y
    y2 = int(h_rgb / 2 + y_offset) + ret_y

    mask = np.zeros((h_rgb, w_rgb), dtype=np.uint8)

    # Check if crop bounds go beyond the image dimensions
    pad_top = max(0, -y1)
    pad_bottom = max(0, y2 - h_rgb)
    pad_left = max(0, -x1)
    pad_right = max(0, x2 - w_rgb)

    # Pad the image if necessary
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        cv_rgb = cv2.copyMakeBorder(
            cv_rgb,
            pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT,
            value=[0, 0, 0]  # Black padding
        )
        mask = cv2.copyMakeBorder(
            mask,
            pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT,
            value=0  # Black padding
        )

    # Update bounds after padding
    x1 += pad_left
    x2 += pad_left
    y1 += pad_top
    y2 += pad_top

    rgb_crop = cv_rgb[y1:y2, x1:x2]

    # Get the dimensions of the RGB cropped region
    target_h, target_w = rgb_crop.shape[:2]

    # Resize the infrared image to match the cropped RGB region dimensions
    cv_ir_resized = cv2.resize(cv_ir, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # Replace the RGB crop with the resized infrared image
    cv_rgb[y1:y2, x1:x2] = cv_ir_resized

    # Update the mask: Set the inserted region to white (255)
    mask[y1:y2, x1:x2] = 255

    # Save resized or padded image
    cv_write_all_path(cv_rgb, dest_path)

    # Save the mask with a `_mask` suffix
    mask_path = os.path.splitext(dest_path)[0] + "_mask." + extension
    cv_write_all_path(mask, mask_path)


def generate_legend(legend_dest_path, custom_params):
    tmin = custom_params["tmin"]
    tmax = custom_params["tmax"]
    color_high = custom_params["col_high"]
    color_low = custom_params["col_low"]
    colormap = custom_params["colormap"]
    n_colors = custom_params["n_colors"]

    fig, ax = plt.subplots()
    data = np.clip(np.random.randn(10, 10) * 100, tmin, tmax)
    # print(data)

    if colormap in LIST_CUSTOM_NAMES:
        all_cmaps = get_all_custom_cmaps(n_colors)
        custom_cmap = all_cmaps[colormap]
    else:
        custom_cmap = cm.get_cmap(colormap, n_colors)

    if color_high != 'c':
        custom_cmap.set_over(color_high)
    if color_low != 'c':
        custom_cmap.set_under(color_low)

    cax = ax.imshow(data, cmap=custom_cmap)
    # Add colorbar, make sure to specify tick locations to match desired ticklabels
    if n_colors > 12:
        n_colors = 12
    ticks = np.linspace(tmin, tmax, n_colors + 1, endpoint=True)
    fig.colorbar(cax, ticks=ticks, extend='both')
    ax.remove()

    plt.savefig(legend_dest_path, bbox_inches='tight')


def create_vector_plot(img_obj):
    thermal_image = img_obj.raw_data_undis
    n_colors = img_obj.n_colors
    tmin = img_obj.tmin_shown
    tmax = img_obj.tmax_shown
    custom_cmap = cm.get_cmap('Greys_r', n_colors)

    """
    if colormap in LIST_CUSTOM_CMAPS:
        custom_cmap = get_custom_cmaps(colormap, n_colors)
    else:
        custom_cmap = cm.get_cmap(colormap, n_colors)
    """
    # Step 2: Calculate the gradients using Sobel filters.
    # Use OpenCV's Sobel function to get the x and y gradients.
    grad_x = cv2.Sobel(thermal_image, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(thermal_image, cv2.CV_64F, 0, 1, ksize=5)

    # Step 3: Normalize the gradients to keep the arrows at a consistent length.
    # Normalize grad_x and grad_y to a range between -1 and 1.
    grad_x_normalized = -grad_x / (np.max(np.abs(grad_x)) + 1e-5)
    grad_y_normalized = -grad_y / (np.max(np.abs(grad_y)) + 1e-5)

    # Step 4: Calculate the magnitude and direction of the gradients.
    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

    # Step 5: Downsample the gradients for easier visualization.
    # This helps reduce the number of arrows, making the visualization clearer.
    step = 5  # You can adjust this value to change arrow density
    X, Y = np.meshgrid(np.arange(0, thermal_image.shape[1], step),
                       np.arange(0, thermal_image.shape[0], step))

    U = grad_x_normalized[::step, ::step]  # Normalized gradient in x-direction
    V = grad_y_normalized[::step, ::step]  # Normalized gradient in y-direction
    scaling_factor = 30  # Adjust this factor to make arrows larger or smaller as needed
    U *= scaling_factor
    V *= scaling_factor

    M = magnitude[::step, ::step]  # Magnitude of gradients for visualization

    # Step 6: Plot the quiver plot.

    plt.imshow(thermal_image, cmap=custom_cmap, origin='upper', vmin=tmin, vmax=tmax)  # Display thermal image
    plt.colorbar(label='Temperature (°C)')  # Add a colorbar to indicate temperature

    # Plot the quiver plot (vector arrows representing gradient)
    # Use 'M' (magnitude) to color-code the arrows for better visualization of gradient strength.
    # Adjust the 'scale' parameter to make arrows larger.
    plt.quiver(X, Y, U, V, M, angles='xy', scale_units='xy', scale=1, cmap='cool', headwidth=3, headlength=5)

    plt.title('Temperature Gradient Analysis')
    plt.xlabel('X-axis')
    plt.ylabel('Y-axis')
    # plt.grid()
    plt.show()
