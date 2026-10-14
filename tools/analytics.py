"""Read-only project measurement snapshots, statistics and CSV distributions.

Temperatures are stored in Celsius. No SDK call, RGB decoding, or annotation
mutation is needed; use current loaded thermal data when it is available.
"""
from copy import copy
from dataclasses import dataclass, replace
import csv
from pathlib import Path

import numpy as np


MEASUREMENT_TYPES = (
    ('Spot', 'meas_point_list'), ('Line', 'meas_line_list'),
    ('Polyline', 'meas_polyline_list'), ('Rectangle', 'meas_rect_list'),
    ('Polygon', 'meas_polygon_list'),
    ('Segmentation', 'meas_segmentation_list'),
)


def display_temperature(value, unit='C', *, difference=False):
    if value is None:
        return None
    return value * 1.8 + (0 if difference else 32) if unit == 'F' else value


@dataclass(eq=False)
class MeasurementRecord:
    image_index: int
    picture: str
    path: str
    annotation: object
    name: str
    kind: str
    samples: np.ndarray
    issue: str = ''
    valid_count: int = 0
    mean: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    std: float | None = None
    region_mask: np.ndarray | None = None

    @property
    def pixels(self):
        return int(np.count_nonzero(self.region_mask)) if self.region_mask is not None else int(self.samples.size)

    @property
    def shape_text(self):
        if self.samples.ndim == 2:
            height, width = self.samples.shape
            return f'{width:,} × {height:,} ' + ('masked matrix' if self.region_mask is not None else 'matrix')
        return f'{self.pixels:,} array'

    @property
    def comparable(self):
        return self.kind != 'Spot' and self.valid_count > 0

    @property
    def label(self):
        return f'{self.picture} · {self.name}'


def _current_samples(image, annotation, kind):
    # Snapshotting geometry must happen on the GUI thread. Only NumPy arrays
    # and scalar metadata are consumed later by the statistics worker.
    raw = getattr(image, 'raw_data_undis', None)
    if raw is not None and np.ndim(raw) == 2 and np.size(raw):
        if kind == 'Spot':
            snapshot = copy(annotation)
            snapshot.compute_data(raw)
            return np.asarray([snapshot.temp])
        # Copy the measurement shell, never its graphics items or full image.
        # These sampling methods replace data arrays without modifying items.
        snapshot = copy(annotation)
        if kind in ('Rectangle', 'Polygon', 'Segmentation'):
            snapshot.compute_temp_data(snapshot.get_coord_from_item(snapshot.main_item), raw)
        else:
            snapshot.compute_data(raw)
        if kind in ('Polygon', 'Segmentation'):
            return np.asarray(snapshot.data_roi), snapshot.region_mask
        return np.asarray(snapshot.data_roi)
    return _stored_samples(annotation, kind)


def _stored_samples(annotation, kind):
    if kind == 'Spot':
        return np.asarray([annotation.temp])
    if kind in ('Polygon', 'Segmentation'):
        return np.asarray(annotation.data_roi), annotation.region_mask
    return np.asarray(annotation.data_roi)


def snapshot_measurements(images, picture_names=None, *, annotations=None, resample=True):
    """Collect measurements without lazy loads; optionally restrict to a selection.

    The live inspector uses already-refreshed stored samples, avoiding geometry
    rasterization on the GUI thread. Project Analytics keeps resampling current
    loaded data by default for backwards compatibility.
    """
    records = []
    selected = None if annotations is None else {id(annotation) for annotation in annotations}
    names = picture_names or []
    paths = [str(getattr(image, 'path', '')) for image in images]
    # Disambiguate identical flight filenames even without the main UI labels.
    counts = {}
    for path in paths:
        basename = Path(path).name.casefold()
        counts[basename] = counts.get(basename, 0) + 1
    for image_index, image in enumerate(images):
        path = paths[image_index]
        picture = str(names[image_index]) if image_index < len(names) else Path(path).name
        if not names and counts[Path(path).name.casefold()] > 1:
            picture = path
        picture = picture or f'Picture {image_index + 1}'
        for kind, field in MEASUREMENT_TYPES:
            for number, annotation in enumerate(getattr(image, field, []), 1):
                if selected is not None and id(annotation) not in selected:
                    continue
                issue = ''
                region_mask = None
                try:
                    samples = (_current_samples(image, annotation, kind) if resample else
                               _stored_samples(annotation, kind))
                    if kind in ('Polygon', 'Segmentation'):
                        samples, region_mask = samples
                        region_mask = np.asarray(region_mask, dtype=bool).view()
                        if region_mask.shape != samples.shape:
                            raise ValueError('Polygon mask and temperature matrix dimensions differ')
                        region_mask.setflags(write=False)
                    if not np.issubdtype(samples.dtype, np.number):
                        samples = np.asarray(samples, dtype=float)
                    if kind not in ('Rectangle', 'Polygon', 'Segmentation'):
                        samples = samples.reshape(-1)
                    elif samples.ndim != 2:
                        raise ValueError('Area temperature data must be a matrix')
                except Exception as exc:
                    # A legacy/broken measurement must not hide the rest.
                    samples = np.empty((0, 0) if kind in ('Rectangle', 'Polygon', 'Segmentation') else (0,))
                    region_mask = None
                    issue = str(exc)
                samples = samples.view()
                samples.setflags(write=False)
                records.append(MeasurementRecord(image_index, picture, path, annotation,
                    str(getattr(annotation, 'name', '') or f'{kind} {number}'), kind, samples, issue,
                    region_mask=region_mask))
    return records


def sample_chunks(samples, size=262_144):
    """Traverse large/non-contiguous ROI matrices with bounded temporary memory."""
    if samples.size:
        with np.nditer(samples, flags=['external_loop', 'buffered'],
                       op_flags=['readonly'], order='C', buffersize=size) as iterator:
            for chunk in iterator:
                yield chunk


def calculate_statistics(records, cancelled=lambda: False, progress=lambda *_: None):
    """Stable population variance, excluding NaN/Inf/NoData, in bounded chunks."""
    result = []
    for index, record in enumerate(records):
        count, mean, m2, minimum, maximum = 0, 0., 0., np.inf, -np.inf
        for chunk in sample_chunks(record.samples):
            if cancelled():
                return None
            finite = np.asarray(chunk[np.isfinite(chunk)], dtype=np.float64)
            if not finite.size:
                continue
            n = int(finite.size)
            chunk_mean = float(np.mean(finite))
            delta = chunk_mean - mean
            total = count + n
            m2 += float(np.sum((finite - chunk_mean) ** 2)) + delta ** 2 * count * n / total
            mean += delta * n / total
            count = total
            minimum, maximum = min(minimum, float(finite.min())), max(maximum, float(finite.max()))
        if cancelled():
            return None
        result.append(replace(record, valid_count=count,
            mean=mean if count else None, minimum=minimum if count else None,
            maximum=maximum if count else None,
            std=float(np.sqrt(max(0., m2 / count))) if count else None))
        progress(index + 1, len(records))
    return result


def combined_statistics(records):
    """Pool selected measurements by sample count, without concatenating ROIs.

    An overlapping pixel contributes once for each selected measurement, just
    as it does in the individual distributions. Non-finite samples are excluded.
    """
    count, mean, m2 = 0, 0., 0.
    valid = [record for record in records if record.valid_count]
    for record in valid:
        n = record.valid_count
        total = count + n
        delta = record.mean - mean
        m2 += record.std ** 2 * n + delta ** 2 * count * n / total
        mean += delta * n / total
        count = total
    return dict(valid_count=count, pixels=sum(record.pixels for record in records),
                mean=mean if count else None,
                minimum=min((record.minimum for record in valid), default=None),
                maximum=max((record.maximum for record in valid), default=None),
                std=float(np.sqrt(max(0., m2 / count))) if count else None)


@dataclass
class HistogramDistribution:
    records: list
    edges: np.ndarray
    counts: list
    unit: str

    def percentages(self, index):
        count = self.counts[index]
        return count.astype(float) * 100 / max(1, int(count.sum()))


def histogram_distribution(records, bins=40, unit='C', cancelled=lambda: False):
    """Exact counts in shared bin edges (spots never enter comparisons)."""
    records = [record for record in records if record.comparable]
    if not records:
        raise ValueError('Select a line, polyline, rectangle or polygon with valid temperatures.')
    low = display_temperature(min(record.minimum for record in records), unit)
    high = display_temperature(max(record.maximum for record in records), unit)
    if high <= low:
        low, high = low - .5, high + .5
    edges = np.linspace(low, high, max(1, min(500, int(bins))) + 1)
    counts = []
    for record in records:
        count = np.zeros(len(edges) - 1, dtype=np.int64)
        for chunk in sample_chunks(record.samples):
            if cancelled():
                return None
            values = chunk[np.isfinite(chunk)]
            if unit == 'F':
                values = np.asarray(values, dtype=np.float64) * 1.8 + 32
            count += np.histogram(values, bins=edges)[0]
        counts.append(count)
    return HistogramDistribution(records, edges, counts, unit)


def safe_csv_text(value):
    """Keep user/source names literal when the CSV is opened in Excel."""
    value = str(value)
    if value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t', '\r', '\n')):
        return "'" + value
    return value


def write_statistics_csv(stream, records, unit='C'):
    writer = csv.writer(stream)
    writer.writerow(['Picture', 'Picture path', 'Annotation', 'Type', 'Measurement pixels',
                     'Sample shape', 'Valid samples', f'Average [°{unit}]', f'Minimum [°{unit}]',
                     f'Maximum [°{unit}]', f'Std. deviation [°{unit}]'])
    for record in records:
        temps = [display_temperature(value, unit, difference=index == 3)
                 for index, value in enumerate((record.mean, record.minimum, record.maximum, record.std))]
        writer.writerow([safe_csv_text(value) for value in
                         (record.picture, record.path, record.name, record.kind)] +
                        [record.pixels, record.shape_text, record.valid_count] +
                        ['' if value is None else value for value in temps])


def write_histogram_csv(stream, distribution):
    writer = csv.writer(stream)
    writer.writerow(['Picture', 'Picture path', 'Annotation', 'Type',
                     f'Bin lower [°{distribution.unit}]', f'Bin upper [°{distribution.unit}]',
                     'Count', 'Percentage', 'Valid samples'])
    for record, counts in zip(distribution.records, distribution.counts):
        identity = [safe_csv_text(value) for value in (record.picture, record.path, record.name, record.kind)]
        for lower, upper, count in zip(distribution.edges[:-1], distribution.edges[1:], counts):
            writer.writerow(identity + [lower, upper, int(count),
                                        float(count) * 100 / max(1, record.valid_count), record.valid_count])


def write_samples_csv(stream, records, unit='C'):
    """Long-format raw temperatures; matrix entries retain their row/column."""
    writer = csv.writer(stream)
    writer.writerow(['Picture', 'Picture path', 'Annotation', 'Type', 'Sample index (0-based)',
                     'Matrix row (0-based)', 'Matrix column (0-based)', f'Temperature [°{unit}]', 'Valid'])
    for record in records:
        identity = [safe_csv_text(value) for value in (record.picture, record.path, record.name, record.kind)]
        start = 0
        for chunk in sample_chunks(record.samples):
            for offset, value in enumerate(chunk):
                index = start + offset
                if record.region_mask is not None and not record.region_mask.flat[index]:
                    continue  # Exterior bounding-box pixels are not polygon samples.
                row, col = divmod(index, record.samples.shape[1]) if record.samples.ndim == 2 else ('', '')
                valid = bool(np.isfinite(value))
                writer.writerow(identity + [index, row, col,
                    display_temperature(float(value), unit) if valid else '', int(valid)])
            start += len(chunk)
