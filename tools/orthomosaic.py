"""Orthomosaic temperature rasters: preserve NoData through import and resampling."""
import cv2
import numpy as np
from PIL import Image


def load_temperature_raster(path, thermal_type, tmin=None, tmax=None):
    """Read raw temperatures or white-hot intensities; transparent pixels are NaN.

    Black/white pixels are valid measurements unless explicitly transparent or
    tagged as NoData. Never infer missing data from a palette colour.
    """
    if thermal_type not in ('white_hot', 'raw_tiff'):
        raise ValueError('Unknown thermal orthomosaic source type')
    with Image.open(path) as image:
        alpha = None
        if 'A' in image.getbands():
            alpha = np.asarray(image.getchannel('A'))
        elif 'transparency' in image.info:
            # Includes indexed PNG palettes, grayscale/RGB colour-key transparency.
            alpha = np.asarray(image.convert('RGBA').getchannel('A'))
        arr = np.asarray(image)
        if thermal_type == 'white_hot' and image.mode == 'P':
            arr = np.asarray(image.convert('L'))  # Palette indices are not intensities.
        if arr.ndim == 3:
            if thermal_type == 'white_hot' and arr.shape[2] >= 3:
                arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY)
            else:
                arr = arr[..., 0]  # Raw TIFF band, or grayscale + alpha.
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError('Thermal orthomosaic must contain a nonempty 2D raster')
        values = np.array(arr, dtype=np.float32, copy=True)
        valid = np.isfinite(values)
        if alpha is not None:
            valid &= alpha > 0
        # Respect the common GDAL NoData TIFF tag without requiring a GIS runtime.
        nodata = getattr(image, 'tag_v2', {}).get(42113)
        if nodata is not None:
            try:
                valid &= values != float(str(nodata).rstrip('\x00'))
            except (ValueError, TypeError):
                pass
    if not valid.any():
        raise ValueError('Thermal orthomosaic has no valid, non-transparent pixels')
    if thermal_type == 'white_hot':
        if tmin is None or tmax is None or not np.isfinite([tmin, tmax]).all() or tmax <= tmin:
            raise ValueError('White-hot image requires finite temperature bounds with max greater than min')
        finite = values[valid]
        low, high = float(finite.min()), float(finite.max())
        if high > low:
            values -= low
            values /= high - low
            np.clip(values, 0, 1, out=values)
        else:
            values.fill(0)
        values *= tmax - tmin
        values += tmin
    values[~valid] = np.nan
    return values


def resample_temperature(temp_matrix, target_hw, *, affine=None, interpolation=cv2.INTER_LINEAR):
    """Resize/warp a temperature raster without inventing values inside NoData.

    Interpolate values and coverage separately so missing neighbours do not
    dilute temperatures or spread NaN into valid pixels. Nearest-neighbour
    validity preserves the original footprint and holes in the output.
    """
    temp = np.asarray(temp_matrix, dtype=np.float32)
    height, width = map(int, target_hw)
    if temp.ndim != 2 or temp.size == 0 or min(height, width) < 1:
        raise ValueError('Invalid orthomosaic raster dimensions')
    if affine is not None:
        affine = np.asarray(affine, dtype=np.float64)
        if affine.shape != (2, 3) or not np.isfinite(affine).all():
            raise ValueError('Missing or invalid affine_matrix in alignment params')
    elif temp.shape == (height, width):
        return temp

    def sample(array, method):
        if affine is None:
            return cv2.resize(array, (width, height), interpolation=method)
        return cv2.warpAffine(array, affine, (width, height), flags=method,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    valid = np.isfinite(temp)
    if affine is None and valid.all():
        return sample(temp, interpolation)
    values = sample(np.where(valid, temp, 0), interpolation)
    weights = sample(valid.astype(np.float32), interpolation)
    support = sample(valid.astype(np.uint8), cv2.INTER_NEAREST) > 0
    np.divide(values, weights, out=values, where=weights > 1e-6)
    values[~support | (weights <= 1e-6)] = np.nan
    return values
