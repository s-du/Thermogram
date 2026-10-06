"""Simple polygon validation and pixel-centre masks, independent of Qt items."""
import numpy as np


def validate_polygon(vertices):
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError('Polygon vertices must be finite image coordinates')
    if len(points) > 1 and np.linalg.norm(points[0] - points[-1]) < 1e-8:
        points = points[:-1]
    if len(points) < 3:
        raise ValueError('A polygon needs at least three different vertices')
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError('Polygon vertices must be different')

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def intersects(a, b, c, d):
        values = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
        if values[0] * values[1] < 0 and values[2] * values[3] < 0:
            return True
        for value, point, start, end in ((values[0], c, a, b), (values[1], d, a, b),
                                         (values[2], a, c, d), (values[3], b, c, d)):
            if abs(value) <= 1e-8 and np.all(point >= np.minimum(start, end) - 1e-8) and np.all(point <= np.maximum(start, end) + 1e-8):
                return True
        return False

    count = len(points)
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        previous = points[(i - 1) % count]
        if abs(cross(previous, a, b)) <= 1e-8 and np.dot(previous - a, b - a) > 0:
            raise ValueError('Polygon edges must not overlap or double back')
        for j in range(i + 1, count):
            if j == i + 1 or (i == 0 and j == count - 1):
                continue
            if intersects(a, b, points[j], points[(j + 1) % count]):
                raise ValueError('Polygon edges must not cross; use Backspace to undo a vertex')
    area = abs(np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1))) / 2
    if area <= 1e-8:
        raise ValueError('The polygon must enclose an area (vertices cannot all be on one line)')
    return points.copy()


def polygon_roi(vertices, width, height):
    """Return clipped (x1,y1,x2,y2) and an owning Boolean mask of pixel centres.

    Edges are included, concave shapes work in either winding order, and only
    the bounding ROI is allocated, never a second full-image raster.
    """
    points = validate_polygon(vertices)
    if np.any(points < 0) or np.any(points[:, 0] > width) or np.any(points[:, 1] > height):
        raise ValueError('Polygon vertices must be inside the thermal image')
    x1, y1 = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
    x2, y2 = np.minimum([width, height], np.ceil(points.max(axis=0)).astype(int))
    xs = np.arange(x1, x2, dtype=float)[None, :] + .5
    ys = np.arange(y1, y2, dtype=float)[:, None] + .5
    mask = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    boundary = np.zeros_like(mask)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        dx, dy = b - a
        if abs(dy) > 1e-12:
            mask ^= ((a[1] > ys) != (b[1] > ys)) & (xs < a[0] + (ys - a[1]) * dx / dy)
        boundary |= ((np.abs((xs - a[0]) * dy - (ys - a[1]) * dx) <= 1e-8)
                     & (xs >= min(a[0], b[0]) - 1e-8) & (xs <= max(a[0], b[0]) + 1e-8)
                     & (ys >= min(a[1], b[1]) - 1e-8) & (ys <= max(a[1], b[1]) + 1e-8))
    return (int(x1), int(y1), int(x2), int(y2)), mask | boundary
