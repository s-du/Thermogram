"""Lazy SAM2 box inference and mask mapping. No Qt objects or temporary files."""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from tools.alignment import map_ir_points_to_rgb
from utils.config import config
from utils.native_runtime import load_torch


class SegmentationCancelled(Exception):
    pass


@dataclass(frozen=True)
class SegmentationResult:
    vertices: np.ndarray  # native undistorted thermal coordinates
    mask: np.ndarray  # tightly bounded native thermal mask, with holes intact
    origin: tuple
    thermal_shape: tuple
    metadata: dict


def prompt_region(shape, box, full_image=False, margin=150):
    """XYXY prompt and crop bounds in source pixels (not display pixels)."""
    height, width = shape[:2]
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError('Draw a finite rectangular prompt')
    x1, x2 = sorted(values[[0, 2]])
    y1, y2 = sorted(values[[1, 3]])
    x1, x2 = np.clip([x1, x2], 0, width)
    y1, y2 = np.clip([y1, y2], 0, height)
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError('Draw a box at least two source pixels wide and high')
    bounds = (0, 0, width, height) if full_image else (
        max(0, int(np.floor(x1)) - margin), max(0, int(np.floor(y1)) - margin),
        min(width, int(np.ceil(x2)) + margin), min(height, int(np.ceil(y2)) + margin),
    )
    return bounds, np.asarray([x1 - bounds[0], y1 - bounds[1],
                               x2 - bounds[0], y2 - bounds[1]], dtype=np.float32)


def largest_mask(masks, shape):
    values = np.asarray(masks)
    if values.ndim == 2:
        values = values[None]
    if values.ndim != 3 or values.shape[1:] != tuple(shape) or not len(values):
        raise ValueError('SAM2 returned invalid mask dimensions')
    if not np.isfinite(values).all():
        raise ValueError('SAM2 returned non-finite mask values')
    binary = values > 0
    index = int(np.argmax(np.count_nonzero(binary, axis=(1, 2))))
    if not binary[index].any():
        raise ValueError('SAM2 found no object. Try a tighter box or the full image.')
    return binary[index].astype(np.uint8), index


def mask_on_thermal_grid(mask, crop_bounds, source_shape, thermal_shape, source, theta=None):
    """Inverse sample RGB masks, using exactly the alignment used by RGB crops."""
    height, width = map(int, thermal_shape[:2])
    result = np.zeros((height, width), np.uint8)
    x0, y0 = crop_bounds[:2]
    sh, sw = source_shape[:2]
    if source not in ('IR', 'RGB'):
        raise ValueError('Segmentation source must be IR or RGB')
    xx = np.arange(width, dtype=float)
    for start in range(0, height, 128):
        stop = min(height, start + 128)
        grid_x, grid_y = np.meshgrid(xx, np.arange(start, stop, dtype=float))
        points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        if source == 'RGB':
            points = map_ir_points_to_rgb(points, theta, source_shape, thermal_shape)
        else:
            points = (points + .5) * [sw / width, sh / height] - .5
        points -= [x0, y0]
        maps = points.reshape(stop - start, width, 2).astype(np.float32)
        result[start:stop] = cv2.remap(mask, maps[..., 0], maps[..., 1], cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return result


def mask_geometry(mask, tolerance=.75):
    """One connected object, simplified outline, exact retained measurement mask."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if count <= 1:
        raise ValueError('The selected object does not overlap the thermal image')
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, area = map(int, stats[label])
    if area < 3:
        raise ValueError('The mapped object is too small for an area measurement')
    roi = np.ascontiguousarray(labels[y:y + height, x:x + width] == label)
    # Padded, doubled sampling produces stable contours even for narrow objects.
    doubled = cv2.resize(np.pad(roi.astype(np.uint8), 1), None, fx=2, fy=2,
                         interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(doubled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea).astype(np.float32) / 2 - .75
    contour += np.array([x, y], np.float32)
    from tools.polygon_geometry import validate_polygon
    for epsilon in (tolerance, .25, 0):
        points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        # Bound graphics/validation costs; the exact mask is never simplified.
        effective = max(.05, epsilon)
        while len(points) > 192:
            effective *= 1.4
            points = cv2.approxPolyDP(contour, effective, True).reshape(-1, 2)
        points[:, 0] = np.clip(points[:, 0], 0, mask.shape[1])
        points[:, 1] = np.clip(points[:, 1], 0, mask.shape[0])
        try:
            vertices = validate_polygon(points)
            break
        except ValueError:
            continue
    else:
        raise ValueError('Could not form a valid polygon; try another prompt')
    if len(vertices) > 10000:
        raise ValueError('The object boundary is too complex; increase outline simplification')
    return vertices, roi, (x, y)


class Sam2Service:
    """One reusable model/embedding, serialized across dialogs; lazy optional imports."""
    def __init__(self, models_dir=None):
        self.models_dir = Path(models_dir or config.BASE_DIR / 'models')
        self._lock = RLock()
        self._predictor = self._torch = self._image = None
        self.device = self.checkpoint = ''

    def _load(self, device):
        try:
            torch = load_torch()
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError('SAM2 is unavailable. Install the optional SAM2 dependencies '
                               'described in docs/SMART_SEGMENTATION.md.') from exc
        device = 'cuda' if device == 'auto' and torch.cuda.is_available() else 'cpu' if device == 'auto' else device
        if self._predictor is not None and self.device == device:
            return
        checkpoint = self.models_dir / 'sam2_hiera_base_plus.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError(f'SAM2 checkpoint is missing: {checkpoint}')
        model = build_sam2('configs/sam2/sam2_hiera_b+.yaml', str(checkpoint), device=device)
        self._predictor = SAM2ImagePredictor(model)
        self._torch, self.device, self.checkpoint = torch, device, checkpoint.name
        self._image = None

    def predict(self, bgr, box, device='auto'):
        with self._lock:
            self._load(device)
            torch = self._torch
            precision = (torch.autocast('cuda', dtype=torch.bfloat16)
                         if self.device == 'cuda' and torch.cuda.is_bf16_supported() else nullcontext())
            try:
                with torch.inference_mode(), precision:
                    if self._image is not bgr:
                        self._predictor.set_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                        self._image = bgr
                    masks, scores, _ = self._predictor.predict(box=box, multimask_output=True)
                return masks, scores
            except RuntimeError as exc:
                self._image = None
                raise RuntimeError(f'SAM2 inference failed: {exc}. On GPU memory errors, select CPU '
                                   'or use the 150 px context crop.') from exc


SERVICE = Sam2Service()


def segment_image(image, box, thermal_shape, source='IR', theta=None, full_image=False,
                  tolerance=.75, device='auto', cancelled=lambda: False, service=None):
    if cancelled():
        raise SegmentationCancelled()
    bounds, prompt = prompt_region(image.shape, box, full_image)
    x1, y1, x2, y2 = bounds
    input_image = image if full_image else np.ascontiguousarray(image[y1:y2, x1:x2]).copy()
    backend = service or SERVICE
    masks, scores = backend.predict(input_image, prompt, device=device)
    if cancelled():
        raise SegmentationCancelled()
    mask, candidate = largest_mask(masks, input_image.shape[:2])
    thermal = mask_on_thermal_grid(mask, bounds, image.shape, thermal_shape, source, theta)
    vertices, roi, origin = mask_geometry(thermal, tolerance)
    metadata = {'source': source, 'box': list(map(float, box)), 'full_image': bool(full_image),
                'margin': 0 if full_image else 150, 'source_shape': list(image.shape[:2]),
                'alignment': list(map(float, theta)) if theta is not None else None,
                'checkpoint': getattr(backend, 'checkpoint', 'SAM2'),
                'device': getattr(backend, 'device', device), 'candidate': candidate,
                'score': float(scores[candidate]), 'tolerance': float(tolerance)}
    return SegmentationResult(vertices, roi, origin, tuple(thermal_shape[:2]), metadata)
