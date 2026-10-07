"""Resolution-independent residual lens geometry, after the XML IR calibration.

The forward mapping bends IR into RGB; its inverse samples RGB on the native
IR grid so neither radiometric data nor annotation coordinates are resampled.
The coefficient is a fractional radial displacement at the IR frame corners.
"""
import numpy as np
import cv2
import itertools
from scipy.optimize import least_squares


RADIAL_LIMIT = 0.25


def alignment_theta(params):
    return normalize_theta([params.zoom, params.y_offset, params.x_offset,
                            getattr(params, 'lens_deformation', 0.0)])


def normalize_theta(theta, default_lens=0.0):
    values = np.asarray(theta, dtype=np.float64)
    if values.shape == (3,):
        values = np.append(values, default_lens)
    if values.shape != (4,) or not np.isfinite(values).all() or values[0] <= 0:
        raise ValueError('Alignment needs a positive zoom and finite offsets/lens deformation')
    if abs(values[3]) > RADIAL_LIMIT:
        raise ValueError(f'Lens deformation must be between {-RADIAL_LIMIT} and {RADIAL_LIMIT}')
    return values.copy()


def _geometry(rgb_shape, ir_shape):
    rh, rw = map(float, rgb_shape[:2])
    ih, iw = map(float, ir_shape[:2])
    if not np.isfinite([rh, rw, ih, iw]).all() or min(rh, rw, ih, iw) <= 0:
        raise ValueError('RGB and IR dimensions must be positive')
    return np.array([rw / 2, rh / 2]), np.array([iw / 2, ih / 2]), np.hypot(iw, ih) / 2, rw / iw


def _points(points):
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError('Point coordinates must be a finite Nx2 array')
    return values


def radial_warp(points, ir_shape, coefficient, inverse=False):
    """Signed first-order radial warp; monotonic throughout the IR frame.

    Outside its half-diagonal, continue linearly instead of allowing the cubic
    to fold. This also gives finite predictions for incorrectly clicked pairs.
    """
    k = float(coefficient)
    normalize_theta([1, 0, 0, k])
    points = _points(points)
    ih, iw = map(float, ir_shape[:2])
    center = np.array([iw / 2, ih / 2])
    radius_scale = np.hypot(iw, ih) / 2
    delta = points - center
    if k == 0:
        return points.copy()
    radius = np.linalg.norm(delta, axis=1) / radius_scale
    if not inverse:
        factor = 1 + k * np.minimum(radius ** 2, 1)
    else:
        outside = radius > 1 + k
        target = np.minimum(radius, 1 + k)
        root = target / (1 + k)
        for _ in range(10):
            root -= (root * (1 + k * root ** 2) - target) / (1 + 3 * k * root ** 2)
            root = np.clip(root, 0, 1)
        root = np.where(outside, radius / (1 + k), root)
        factor = np.divide(root, radius, out=np.ones_like(root), where=radius > 1e-12)
    return center + delta * factor[:, None]


def map_ir_points_to_rgb(ir_points, theta, rgb_shape, ir_shape):
    z, y, x, k = normalize_theta(theta)
    rgb_center, ir_center, _radius, scale = _geometry(rgb_shape, ir_shape)
    bent = radial_warp(ir_points, ir_shape, k)
    return rgb_center + np.array([x, y]) + (bent - ir_center) * scale / z


def map_rgb_points_to_ir(rgb_points, theta, rgb_shape, ir_shape):
    z, y, x, k = normalize_theta(theta)
    rgb_center, ir_center, _radius, scale = _geometry(rgb_shape, ir_shape)
    bent = ir_center + (_points(rgb_points) - rgb_center - np.array([x, y])) * z / scale
    return radial_warp(bent, ir_shape, k, inverse=True)


def rgb_on_ir_grid(rgb, theta, ir_shape, output_size):
    """Sample the full RGB source at the IR grid's native or export resolution.

    Chunk map construction to bound transient memory even for large RGB crops.
    Half-pixel coordinates keep resize/preview and full-resolution crops aligned.
    """
    theta = normalize_theta(theta)
    width, height = map(int, output_size)
    if min(width, height) <= 0 or max(width, height) >= 32767:
        raise ValueError('Alignment output dimensions are out of range')
    rc, ic, radius, source_scale = _geometry(rgb.shape, ir_shape)
    ih, iw = map(float, ir_shape[:2])
    zoom, y_offset, x_offset, k = theta
    scale = np.float32(source_scale / zoom)
    map_x = np.empty((height, width), np.float32)
    map_y = np.empty_like(map_x)
    xx = (np.arange(width, dtype=np.float32) + .5) * np.float32(iw / width) - np.float32(.5 + ic[0])
    x_squared = xx ** 2
    for start in range(0, height, 128):
        stop = min(height, start + 128)
        yy = (np.arange(start, stop, dtype=np.float32) + .5) * np.float32(ih / height) - np.float32(.5 + ic[1])
        factor = 1 + np.float32(k) * np.minimum((x_squared[None, :] + yy[:, None] ** 2) /
                                               np.float32(radius ** 2), 1)
        map_x[start:stop] = np.float32(rc[0] + x_offset) + xx[None, :] * factor * scale
        map_y[start:stop] = np.float32(rc[1] + y_offset) + yy[:, None] * factor * scale
    return cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def fit_lens_alignment(rgb_points, ir_points, rgb_shape, ir_shape, initial_theta, optimize_lens=True):
    """Robust four-parameter fit with a linear radial-aware RANSAC initializer."""
    rgb, ir = _points(rgb_points), _points(ir_points)
    minimum = 4 if optimize_lens else 3
    if rgb.shape != ir.shape or len(ir) < minimum:
        raise ValueError(f'Add at least {minimum} complete point pairs')
    initial = normalize_theta(initial_theta)
    rc, ic, radius, scale = _geometry(rgb_shape, ir_shape)
    iw, rw = float(ir_shape[1]), float(rgb_shape[1])
    src, dst = (ir - ic) / iw, (rgb - rc) / rw
    r2 = np.minimum(np.sum((ir - ic) ** 2, axis=1) / radius ** 2, 1)
    fixed_k = initial[3]

    def seed(indices):
        p, q = src[indices], dst[indices]
        if optimize_lens:
            matrix = np.zeros((2 * len(indices), 4))
            matrix[:, 0] = p.ravel()
            matrix[:, 1] = (p * r2[indices, None]).ravel()
        else:
            matrix = np.zeros((2 * len(indices), 3))
            matrix[:, 0] = (p * (1 + fixed_k * r2[indices, None])).ravel()
        matrix[::2, -2], matrix[1::2, -1] = 1, 1
        solution, _, rank, singular = np.linalg.lstsq(matrix, q.ravel(), rcond=None)
        if rank < matrix.shape[1] or singular[-1] < singular[0] * 1e-5 or solution[0] <= 0:
            return None
        z = 1 / solution[0]
        k = solution[1] / solution[0] if optimize_lens else fixed_k
        if not .1 < z < 10 or abs(k) > RADIAL_LIMIT:
            return None
        return np.array([z, solution[-1] * rw, solution[-2] * rw, k])

    indices = np.arange(len(ir))
    if optimize_lens:
        # Test identifiability independently of whether an outlier corrupts the
        # coefficient: points all on one radius cannot separate zoom from k.
        design = np.column_stack((src.ravel(), (src * r2[:, None]).ravel(),
                                  np.tile([1, 0], len(ir)), np.tile([0, 1], len(ir))))
        singular = np.linalg.svd(design, compute_uv=False)
        if singular[-1] < singular[0] * 1e-5:
            raise ValueError('Lens deformation is ambiguous. Add points near the centre and edges, '
                             'or disable lens optimization to keep its manual value.')
    threshold = max(6.0, .006 * max(ir_shape[:2]))
    best = None
    sample_size = 3 if optimize_lens else 2
    # Deterministic bounded hypotheses; do not enumerate every triple for large sets.
    count = len(ir)
    if count <= 10:
        subsets = itertools.combinations(range(count), sample_size)
    else:
        rng = np.random.default_rng(0)
        subsets = [rng.choice(count, sample_size, replace=False) for _ in range(160)]
    for subset in subsets:
        candidate = seed(np.asarray(subset))
        if candidate is None:
            continue
        errors = np.linalg.norm(map_rgb_points_to_ir(rgb, candidate, rgb_shape, ir_shape) - ir, axis=1)
        inliers = errors <= threshold
        if np.count_nonzero(inliers) < 3:
            continue
        score = (int(inliers.sum()), -float(np.median(errors[inliers])))
        if best is None or score > best[0]:
            best = score, candidate, np.flatnonzero(inliers)
    fitted_indices = best[2] if best is not None else indices
    start = seed(fitted_indices)
    if start is None:
        start = best[1] if best is not None else initial
    lower = np.array([.1, -2 * rgb_shape[0], -2 * rgb_shape[1], -RADIAL_LIMIT])
    upper = np.array([10., 2 * rgb_shape[0], 2 * rgb_shape[1], RADIAL_LIMIT])

    def unpack(values):
        return values if optimize_lens else np.append(values, fixed_k)

    def residuals(values):
        theta = unpack(values)
        predicted = map_ir_points_to_rgb(ir[fitted_indices], theta, rgb_shape, ir_shape)
        return ((predicted - rgb[fitted_indices]) * theta[0] / scale).ravel()

    size = 4 if optimize_lens else 3
    result = least_squares(residuals, np.clip(start[:size], lower[:size] + 1e-10, upper[:size] - 1e-10),
                           bounds=(lower[:size], upper[:size]), loss='soft_l1', f_scale=3, max_nfev=200)
    theta = unpack(result.x)
    predicted = map_rgb_points_to_ir(rgb, theta, rgb_shape, ir_shape)
    errors = np.linalg.norm(predicted - ir, axis=1)
    inliers = np.zeros(len(ir), dtype=bool)
    inliers[fitted_indices] = True
    return dict(theta=theta, predicted_ir_points=predicted, errors=errors, inlier_mask=inliers,
                rms=float(np.sqrt(np.mean(errors ** 2))),
                inlier_rms=float(np.sqrt(np.mean(errors[inliers] ** 2))), max_error=float(errors.max()),
                success=bool(result.success), message=str(result.message),
                lens_at_limit=bool(optimize_lens and abs(theta[3]) > RADIAL_LIMIT - .001))
