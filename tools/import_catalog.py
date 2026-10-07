"""Header-only DJI capture catalog. No SDK, pixel decoding, or source writes."""
from collections import defaultdict
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, field
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from PIL import Image

from utils.config import config


NATIVE_IR = {'M2EA': (640, 512), 'M3T': (640, 512), 'M4T': (640, 512),
             'M30T': (640, 512), 'M5T': (1280, 1024), 'H30T': (1280, 1024)}
MODEL_NAMES = {'M2EA': 'MAVIC2-ENTERPRISE-ADVANCED', **{key: key for key in NATIVE_IR if key != 'M2EA'}}
ROLE_SUFFIX = re.compile(r'_(IR|RGB|T|W|V|R|Z\d*)$', re.IGNORECASE)
CAPTURE_NUMBER = re.compile(r'^(?P<prefix>.+?)_(?:(?P<timestamp>20\d{12})_)?(?P<number>\d{4,})$', re.IGNORECASE)
PAIR_TIME_TOLERANCE = 5.0


def filename_identity(path):
    """Keep the shared counter; per-camera filename timestamps can differ."""
    stem = Path(path).stem
    suffix = ROLE_SUFFIX.search(stem)
    base = stem[:suffix.start()] if suffix else stem
    match = CAPTURE_NUMBER.fullmatch(base)
    stamp = ''
    if match:
        if match['timestamp']:
            try:
                stamp = datetime.strptime(match['timestamp'], '%Y%m%d%H%M%S').isoformat()
            except ValueError:
                pass
        return f"{match['prefix'].casefold()}_{int(match['number'])}", match['number'], stamp
    return base.casefold(), '', ''


@dataclass(frozen=True)
class ImportSources:
    layout: str = 'original'
    folder: str = ''
    ir_folder: str = ''
    rgb_folder: str = ''
    zoom_folder: str = ''
    include_subfolders: bool = False

    @property
    def project_folder(self):
        return self.folder if self.layout == 'original' else self.ir_folder

    @property
    def roots(self):
        if self.layout == 'original':
            return (('', self.folder),)
        return tuple((role, path) for role, path in
                     (('IR', self.ir_folder), ('RGB', self.rgb_folder), ('Zoom', self.zoom_folder)) if path)

    def validate(self):
        if self.layout not in ('original', 'organized'):
            raise ValueError('Choose an original DJI folder or separate image folders.')
        if not self.project_folder:
            raise ValueError('Choose the DJI folder.' if self.layout == 'original' else 'Choose the thermal (IR) folder.')
        resolved = []
        for role, path in self.roots:
            if not Path(path).is_dir():
                raise ValueError(f'{role or "DJI"} folder does not exist: {path}')
            resolved.append(str(Path(path).resolve()).casefold())
        if len(set(resolved)) != len(resolved):
            raise ValueError('Use different folders for IR, RGB and zoom. For a mixed folder, choose Original DJI folders.')


def canonical_model(name):
    compact = re.sub(r'[^A-Z0-9]', '', str(name or '').upper())
    aliases = {'M2EA': 'M2EA', 'MAVIC2ENTERPRISEADVANCED': 'M2EA', 'M5TS': 'M5T',
               'DJIMAVIC2ENTERPRISEADVANCED': 'M2EA'}
    for model in NATIVE_IR:
        aliases[model] = model
        aliases['DJI' + model] = model
    aliases.update({'MAVIC3T': 'M3T', 'DJIMAVIC3T': 'M3T', 'MATRICE4T': 'M4T',
                    'DJIMATRICE4T': 'M4T', 'MATRICE30T': 'M30T', 'DJIMATRICE30T': 'M30T',
                    'ZENMUSEH30T': 'H30T', 'DJIZENMUSEH30T': 'H30T', 'MATRICE5T': 'M5T'})
    return aliases.get(compact, str(name or 'Unknown').strip())


def dimensions_text(size):
    return f'{size[0]}×{size[1]}' if size and all(size) else 'Unknown'


def rgb_resolution_tag(size):
    if not size or not all(size):
        return 'RGB unknown'
    width = max(size)
    if 3800 <= width <= 4300:
        return 'RGB 4K'
    if 7600 <= width <= 8500:
        return 'RGB 8K'
    return 'RGB ' + dimensions_text(size)


def ir_resolution_tag(model, size):
    native = NATIVE_IR.get(model)
    if native and tuple(size) == native:
        return 'IR standard'
    if native and model != 'M2EA' and tuple(size) == tuple(2 * value for value in native):
        return 'IR UHD'
    return 'IR ' + dimensions_text(size)


def allowed_ir_sizes(model):
    native = NATIVE_IR.get(model)
    return (native,) if model == 'M2EA' else (native, tuple(2 * x for x in native)) if native else ()


def _number(value):
    try:
        return float(value)
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def _gps(exif, xmp):
    try:
        gps = exif.get_ifd(34853)
        def degrees(values):
            return sum(float(value) / divisor for value, divisor in zip(values, (1, 60, 3600)))
        lat, lon = degrees(gps[2]), degrees(gps[4])
        if gps.get(1) in ('S', b'S'):
            lat = -lat
        if gps.get(3) in ('W', b'W'):
            lon = -lon
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        lat, lon = _number(xmp.get('GpsLatitude')), _number(xmp.get('GpsLongitude') or xmp.get('GpsLongtitude'))
    if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon
    return None


def _xmp(packets):
    values = {}
    for marker, packet in packets:
        if marker != 'APP1' or not packet.startswith(b'http://ns.adobe.com/xap/1.0/\0'):
            continue
        try:
            root = ET.fromstring(packet.split(b'\0', 1)[1])
            for element in root.iter():
                values.update({key.rsplit('}', 1)[-1]: value for key, value in element.attrib.items()})
                if element.text and element.text.strip():
                    values[element.tag.rsplit('}', 1)[-1]] = element.text.strip()
        except ET.ParseError:
            pass
    return values


def jpeg_metadata_header(path):
    """Seek over DJI APP3/4/5 payloads instead of reading entire raw rasters.

    Pillow's JPEG header reader retains every APP block, including multi-MB
    radiometric data. We keep only APP1 EXIF/XMP and the frame dimensions;
    Pillow still handles TIFF/EXIF parsing (both byte orders and GPS sub-IFDs).
    """
    packets, exif_bytes, size = [], b'', None
    frame_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                     0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF, 0xDE}
    with open(path, 'rb') as stream:
        file_size = os.fstat(stream.fileno()).st_size
        if stream.read(2) != b'\xff\xd8':
            raise ValueError('Not a JPEG file')
        while True:
            if stream.read(1) != b'\xff':
                raise ValueError('Malformed JPEG marker')
            code = stream.read(1)
            while code == b'\xff':
                code = stream.read(1)
            if not code:
                raise ValueError('Truncated JPEG header')
            marker = code[0]
            if marker in (0xDA, 0xD9):  # SOS: no pixel/entropy decoding
                break
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            length_bytes = stream.read(2)
            if len(length_bytes) != 2:
                raise ValueError('Truncated JPEG segment length')
            length = int.from_bytes(length_bytes, 'big') - 2
            end = stream.tell() + length
            if length < 0 or end > file_size:
                raise ValueError('Truncated JPEG segment')
            if marker == 0xE1:
                packet = stream.read(length)
                packets.append(('APP1', packet))
                if packet.startswith(b'Exif\0\0'):
                    exif_bytes += packet[6:] if exif_bytes else packet
            elif marker in frame_markers:
                if length < 5:
                    raise ValueError('Invalid JPEG frame dimensions')
                frame = stream.read(5)
                size = (int.from_bytes(frame[3:5], 'big'), int.from_bytes(frame[1:3], 'big'))
            stream.seek(end)
    if not size or not all(size):
        raise ValueError('JPEG has no valid frame dimensions')
    exif = Image.Exif()
    if exif_bytes:
        exif.load(exif_bytes)
    return size, exif, _xmp(packets)


def _capture_time(exif, xmp, stem):
    try:
        sub = exif.get_ifd(34665)
    except (KeyError, TypeError):
        sub = {}
    for value in (sub.get(36867), exif.get(36867), xmp.get('DateTimeOriginal'),
                  xmp.get('CreateDate'), exif.get(306)):
        if not value:
            continue
        value = str(value).strip('\0 ')
        try:
            if re.match(r'^\d{4}:\d{2}:\d{2}', value):
                return datetime.strptime(value[:19], '%Y:%m:%d %H:%M:%S').isoformat(), 'EXIF'
            return datetime.fromisoformat(value.replace('Z', '+00:00')).isoformat(), 'Metadata'
        except ValueError:
            pass
    match = re.search(r'(20\d{6})[_-]?(\d{6})', stem)
    if match:
        try:
            return datetime.strptime(''.join(match.groups()), '%Y%m%d%H%M%S').isoformat(), 'Filename'
        except ValueError:
            pass
    return '', 'Unknown'


@dataclass
class PhotoFile:
    path: str
    relative_path: str = ''
    model: str = 'Unknown'
    role: str = 'Other'
    size: tuple = (0, 0)
    capture_time: str = ''
    time_source: str = 'Unknown'
    gps: tuple | None = None
    altitude: float | None = None
    serial: str = ''
    issue: str = ''
    capture_key: str = ''


def read_photo_header(path, folder, role_hint=''):
    path = str(Path(path).resolve())
    stem = Path(path).stem
    match = ROLE_SUFFIX.search(stem)
    capture_key, _, _ = filename_identity(path)
    record = PhotoFile(path, os.path.relpath(path, folder), capture_key=capture_key.casefold())
    try:
        record.size, exif, xmp = jpeg_metadata_header(path)
        record.model = canonical_model(exif.get(272) or xmp.get('Model'))
        record.capture_time, record.time_source = _capture_time(exif, xmp, stem)
        record.gps = _gps(exif, xmp)
        record.altitude = _number(xmp.get('AbsoluteAltitude'))
        record.serial = str(xmp.get('DroneSerialNumber') or exif.get(42033) or '')
        suffix = match.group(1).upper() if match else ''
        source = str(xmp.get('ImageSource', '')).lower()
        if suffix in ('T', 'IR'):
            record.role = 'IR'
        elif suffix in ('W', 'V', 'RGB', 'R'):
            record.role = 'RGB'
        elif suffix.startswith('Z'):
            record.role = 'Zoom'
        elif source in ('infrared', 'thermal', 'wide', 'wideangle', 'zoom', 'tele', 'telephoto'):
            record.role = 'IR' if source in ('infrared', 'thermal') else 'RGB' if source in ('wide', 'wideangle') else 'Zoom'
        elif role_hint in ('IR', 'RGB', 'Zoom'):
            record.role = role_hint
        elif record.size in ((640, 512), (1280, 1024), (2560, 2048)):
            record.role = 'IR'
        if record.role == 'IR' and record.model not in NATIVE_IR:
            record.issue = f'Unsupported or missing camera model: {record.model}'
        elif record.role == 'IR' and record.size not in allowed_ir_sizes(record.model):
            record.issue = f'Unsupported IR JPEG dimensions: {dimensions_text(record.size)}'
    except Exception as exc:
        record.issue = f'Cannot read photo header: {exc}'
    return record


@dataclass
class ImportCapture:
    ir: PhotoFile | None = None
    rgb: PhotoFile | None = None
    zoom: tuple = ()
    other: PhotoFile | None = None
    warnings: tuple = ()
    pairing_method: str = 'Filename'

    @property
    def primary(self):
        return self.ir or self.rgb or (self.zoom[0] if self.zoom else self.other)

    @property
    def path(self):
        return self.primary.path

    @property
    def rgb_path(self):
        return self.rgb.path if self.rgb else ''

    @property
    def files(self):
        return tuple(file for file in (self.ir, self.rgb, *self.zoom, self.other) if file is not None)

    @property
    def importable(self):
        return bool(self.ir and self.ir.model in NATIVE_IR and not self.ir.issue
                    and self.ir.size in allowed_ir_sizes(self.ir.model))

    @property
    def model(self):
        return self.primary.model

    @property
    def date(self):
        return self.primary.capture_time[:10] or 'Unknown date'

    @property
    def stack_tag(self):
        if not self.ir:
            return 'No thermal image'
        return ' + '.join(('IR', *(['RGB'] if self.rgb else []), *(['Zoom'] if self.zoom else [])))

    @property
    def resolution_tags(self):
        return tuple([*([rgb_resolution_tag(self.rgb.size)] if self.rgb else []),
                      *([ir_resolution_tag(self.model, self.ir.size)] if self.ir else [])])

    def metadata(self):
        return {'model': self.model, 'capture_time': self.primary.capture_time,
                'time_source': self.primary.time_source, 'gps': self.primary.gps,
                'altitude': self.primary.altitude, 'serial': self.primary.serial,
                'ir_size': self.ir.size if self.ir else None, 'rgb_size': self.rgb.size if self.rgb else None,
                'native_ir_size': NATIVE_IR.get(self.model), 'stack': self.stack_tag,
                'resolution_tags': self.resolution_tags, 'files': [asdict(file) for file in self.files],
                'warnings': list(self.warnings), 'pairing_method': self.pairing_method}


@dataclass
class ScanResult:
    folder: str
    captures: list = field(default_factory=list)
    file_count: int = 0
    ignored_count: int = 0


def pair_captures(files, *, cross_folders=False, metadata_fallback=False, cancelled=lambda: False):
    """Counter/stem first, guarded by camera/time/serial; never sorted-list zip.

    M2EA can increment its counter per file (W n, T n+1). This secondary
    rule requires original role suffixes and capture times on both files.
    Original folders retain directory boundaries. Explicit organized sources
    allow cross-directory matching and unique metadata matches for renamed files.
    """
    files = sorted(files, key=lambda file: file.path.casefold())
    infrared = [file for file in files if file.role == 'IR']
    companions = [file for file in files if file.role in ('RGB', 'Zoom') and not file.issue]
    identities = {file.path: filename_identity(file.path) for file in files}
    scopes = {file.path: '' if cross_folders else os.path.dirname(file.path).casefold() for file in files}
    times = {}
    for file in files:
        stamp = identities[file.path][2] or file.capture_time
        try:
            # Naive DJI times have no timezone. Treat those consistently as
            # wall-clock seconds, never according to the host's DST/timezone.
            value = datetime.fromisoformat(stamp)
            times[file.path] = value.timestamp() if value.tzinfo else (value - datetime(1970, 1, 1)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            times[file.path] = None
    groups, timed_groups = defaultdict(list), defaultdict(list)
    warnings, links, methods = defaultdict(list), defaultdict(lambda: defaultdict(list)), defaultdict(set)
    def capture_key(file):
        key, number, _ = identities[file.path]
        # Users may add IR/RGB-specific prefixes when organizing pictures.
        # Explicit source folders establish their role; the shared counter is
        # still authoritative even when those prefixes no longer match.
        return f'capture:{int(number)}' if cross_folders and number else key or file.capture_key
    for ir in infrared:
        key = capture_key(ir)
        groups[(scopes[ir.path], key)].append(ir)
        if times[ir.path] is not None:
            timed_groups[(scopes[ir.path], ir.model)].append(ir)
    timed_indices = {}
    for key, group in timed_groups.items():
        group.sort(key=lambda ir: times[ir.path])
        timed_indices[key] = [times[ir.path] for ir in group]

    def compatible(ir, companion, *, fallback=False, sequential=False):
        if ir.model != companion.model:
            # In explicit source folders, a unique filename match can recover
            # an RGB file whose model EXIF was stripped. Never guess its model
            # from time alone, or pair two different known camera models.
            if fallback or sequential or not cross_folders or companion.model != 'Unknown':
                return False
        if ir.serial and companion.serial and ir.serial != companion.serial:
            return False
        a, b = times[ir.path], times[companion.path]
        if (fallback or sequential) and (a is None or b is None):
            return False
        if a is not None and b is not None and abs(a - b) > PAIR_TIME_TOLERANCE:
            return False
        if fallback:
            _, ir_number, _ = identities[ir.path]
            _, rgb_number, _ = identities[companion.path]
            # Conflicting explicit counters are not repaired by nearby times.
            if ir_number and rgb_number and int(ir_number) != int(rgb_number):
                return False
        return True

    def link(companion, candidates, method):
        valid = [ir for ir in candidates if compatible(ir, companion, fallback=method == 'Capture metadata',
                                                      sequential=method == 'M2EA consecutive counters')]
        if len(valid) > 1:
            # An exact time may disambiguate a counter reused on another
            # flight. Do not select the merely "nearest" ambiguous capture.
            exact = [ir for ir in valid if times[ir.path] is not None and times[ir.path] == times[companion.path]]
            if len(exact) == 1:
                valid = exact
        if len(valid) == 1:
            ir = valid[0]
            links[ir.path][companion.role].append(companion)
            methods[ir.path].add(method)
            if ir.model != companion.model:
                warnings[ir.path].append(f'{Path(companion.path).name}: camera model missing; matched by filename')
            return True
        message = ('Ambiguous companions: no guessed pairing' if len(valid) > 1 else
                   'M2EA consecutive counters: missing or conflicting capture/aircraft metadata; companion not paired'
                   if method == 'M2EA consecutive counters' else 'Conflicting metadata: companion not paired')
        for ir in valid or candidates:
            warnings[ir.path].append(message)
        return False

    pending, sequential_pending = [], []
    for companion in companions:
        if cancelled():
            return None
        _, number, _ = identities[companion.path]
        candidates = groups.get((scopes[companion.path], capture_key(companion)), [])
        if candidates:
            link(companion, candidates, 'Capture number' if number else 'Filename')
        else:
            # Metadata fallback is for missing filename matches, not for
            # bypassing a conflicting/ambiguous stronger filename match.
            pending.append(companion)
        if (companion.model == 'M2EA' and companion.role == 'RGB' and number
                and not any(ir.model == 'M2EA' for ir in candidates)):
            # Do not bypass an ambiguous/conflicting same-model shared-counter
            # match. A different model using that number is not an M2EA match.
            suffix = ROLE_SUFFIX.search(Path(companion.path).stem)
            if suffix and suffix.group(1).upper() in ('W', 'V'):
                sequential_pending.append(companion)
    sequential_targets = {ir.path for ir in infrared if ir.model == 'M2EA' and not links[ir.path]['RGB']}
    sequential_attempted = set()
    for companion in sequential_pending:
        if cancelled():
            return None
        key, number, _ = identities[companion.path]
        next_key = (f'capture:{int(number) + 1}' if cross_folders else
                    f'{key.rsplit("_", 1)[0]}_{int(number) + 1}')
        candidates = []
        for ir in groups.get((scopes[companion.path], next_key), []):
            suffix = ROLE_SUFFIX.search(Path(ir.path).stem)
            if (ir.model == 'M2EA' and not ir.issue and suffix and suffix.group(1).upper() == 'T'
                    and ir.path in sequential_targets):
                candidates.append(ir)
        if candidates:
            link(companion, candidates, 'M2EA consecutive counters')
            sequential_attempted.add(companion.path)
    # A successful, conflicting or ambiguous consecutive-counter match is
    # stronger than renamed-file metadata. Never reuse that RGB in fallback.
    pending = [companion for companion in pending if companion.path not in sequential_attempted]
    if metadata_fallback:
        # Timestamp-indexed lookup avoids quadratic scans of large projects.
        fallback_links = defaultdict(lambda: defaultdict(list))
        for companion in pending:
            if cancelled():
                return None
            stamp = times[companion.path]
            if stamp is None:
                continue
            key = scopes[companion.path], companion.model
            group, seconds = timed_groups.get(key, []), timed_indices.get(key, [])
            start, end = bisect_left(seconds, stamp - PAIR_TIME_TOLERANCE), bisect_right(seconds, stamp + PAIR_TIME_TOLERANCE)
            # A stronger filename match must never be displaced by fallback.
            candidates = [ir for ir in group[start:end]
                          if companion.role == 'Zoom' or not links[ir.path][companion.role]]
            valid = [ir for ir in candidates if compatible(ir, companion, fallback=True)]
            exact = [ir for ir in valid if times[ir.path] == stamp]
            if len(exact) == 1:
                valid = exact
            if len(valid) == 1:
                fallback_links[valid[0].path][companion.role].append(companion)
            elif len(valid) > 1:
                for ir in valid:
                    warnings[ir.path].append('Ambiguous capture metadata: no guessed pairing')
        for ir_path, roles in fallback_links.items():
            for role, matched in roles.items():
                links[ir_path][role].extend(matched)
                methods[ir_path].add('Capture metadata')
    captures, used = [], set()
    for ir in infrared:
        wide = links[ir.path]['RGB']
        rgb = wide[0] if len(wide) == 1 else None
        if len(wide) > 1:
            warnings[ir.path].append('Ambiguous RGB companions: no guessed pairing')
        zoom = tuple(sorted(links[ir.path]['Zoom'], key=lambda file: file.path.casefold()))
        used.update(file.path for file in (ir, rgb, *zoom) if file is not None)
        captures.append(ImportCapture(ir, rgb, zoom, warnings=tuple(dict.fromkeys(warnings[ir.path])),
                                      pairing_method=' + '.join(sorted(methods[ir.path])) or 'IR only'))
    for file in files:
        if file.path not in used:
            reason = ('No unique thermal companion with matching filename/capture number '
                      '(or M2EA consecutive counters) and camera metadata.',)
            captures.append(ImportCapture(rgb=file, warnings=reason, pairing_method='Unmatched') if file.role == 'RGB' else
                            ImportCapture(zoom=(file,), warnings=reason, pairing_method='Unmatched') if file.role == 'Zoom' else
                            ImportCapture(other=file, pairing_method='Unmatched'))
    return sorted(captures, key=lambda capture: (capture.primary.capture_time, capture.path.casefold()))


def scan_folder(folder, recursive=False, cancelled=lambda: False, progress=lambda *_: None):
    return scan_sources(ImportSources(folder=str(folder)), recursive, cancelled, progress)


def scan_sources(sources, recursive=None, cancelled=lambda: False, progress=lambda *_: None):
    sources.validate()
    recursive = sources.include_subfolders if recursive is None else bool(recursive)
    folder = str(Path(sources.project_folder).resolve())
    paths, ignored = {}, set()
    for role, source in sources.roots:
        root = str(Path(source).resolve())
        for directory, dirs, names in os.walk(root, followlinks=False):
            if cancelled():
                return None
            dirs[:] = sorted(name for name in dirs if not name.startswith('.')
                             and not name.casefold().startswith(config.APP_FOLDER.casefold())
                             and not Path(directory, name).is_symlink()) if recursive else []
            for name in sorted(names):
                path = Path(directory, name)
                if path.is_symlink():
                    continue
                key = str(path).casefold()
                if path.suffix.lower() in ('.jpg', '.jpeg'):
                    # With nested selected roots, the most specific root is
                    # the better role hint. Read each header only once.
                    if key not in paths or len(root) > len(paths[key][1]):
                        paths[key] = (str(path), root, role)
                else:
                    ignored.add(key)
    records = []
    for index, (path, root, role) in enumerate(sorted(paths.values())):
        if cancelled():
            return None
        record = read_photo_header(path, root, role)
        if sources.layout == 'organized':
            record.relative_path = f'{role}/{record.relative_path}'
        records.append(record)
        if index % 25 == 0 or index == len(paths) - 1:
            progress(index + 1, len(paths))
    captures = pair_captures(records, cross_folders=sources.layout == 'organized',
                             metadata_fallback=sources.layout == 'organized', cancelled=cancelled)
    return None if captures is None or cancelled() else ScanResult(folder, captures, len(paths), len(ignored))


def build_processed_images(captures, crop_folder, correct_rgb=False, cancelled=lambda: False):
    """One lightweight image per selected capture; calibrations shared per model."""
    from tools.core import CameraUndistorter, DroneModel, ProcessedIm
    from tools.processing_cache import ProcessingCache
    cache = ProcessingCache()
    models, undistorters, images = {}, {}, []
    for capture in captures:
        if cancelled():
            return None
        if not capture.importable:
            continue
        model_name = MODEL_NAMES[capture.model]
        if model_name not in models:
            models[model_name] = DroneModel(model_name)
            undistorters[model_name] = CameraUndistorter(models[model_name].ir_xml_path)
            undistorters[model_name].processing_cache = cache
            models[model_name].rgb_undistorder.processing_cache = cache
        # Capture-path hashes prevent collisions between flights/subfolders.
        key = hashlib.sha256(capture.path.encode('utf-8')).hexdigest()[:12]
        crop_path = str(Path(crop_folder, f'{Path(capture.path).stem}_{key}_crop.JPG')) if capture.rgb else ''
        image = ProcessedIm(capture.path, crop_path, capture.rgb_path, undistorters[model_name],
                            models[model_name], delayed_compute=True, correct_rgb_distortion=correct_rgb,
                            processing_cache=cache)
        reference = getattr(models[model_name], 'alignment_reference_size', None)
        if capture.rgb and reference:
            image.x_offset *= capture.rgb.size[0] / reference[0]
            image.y_offset *= capture.rgb.size[1] / reference[1]
        image.source_metadata = capture.metadata()
        image._gps_latlon = capture.primary.gps
        image.zoom_paths = [file.path for file in capture.zoom]
        image.rgb_preview_ready = False
        images.append(image)
    return images


def metadata_for_image(image):
    """Never force lazy EXIF/SDK loading while browsing thousands of thumbnails."""
    if isinstance(image, ImportCapture):
        return image.metadata()
    cached = getattr(image, 'source_metadata', None)
    if cached:
        return cached
    model = canonical_model(getattr(getattr(image, 'drone_model', None), 'name', 'Unknown'))
    if getattr(image, 'is_ortho', False):
        model = 'Orthomosaic'
    raw = getattr(image, '__dict__', {}).get('raw_data')
    return {'model': model, 'ir_size': (raw.shape[1], raw.shape[0]) if raw is not None else None}


def compact_image_metadata(image):
    data = metadata_for_image(image)
    # A compact, screen-font-sized line fits even the small navigation cards;
    # exact two-dimensional rasters remain available in Summary / tooltips.
    rgb_size, ir_size = data.get('rgb_size'), data.get('ir_size')
    resolutions = []
    if rgb_size:
        resolutions.append(rgb_resolution_tag(rgb_size).removeprefix('RGB '))
    if ir_size:
        label = ('' if rgb_size else 'IR') + str(ir_size[0])
        if ir_resolution_tag(data['model'], ir_size) == 'IR UHD':
            label += 'UHD'
        resolutions.append(label)
    return data['model'] + (' · ' + ' / '.join(resolutions) if resolutions else '')


def image_summary_rows(image):
    data = image.metadata() if isinstance(image, ImportCapture) else metadata_for_image(image)
    rows = [('Camera / drone', data.get('model', 'Unknown')),
            ('Capture', data.get('capture_time', '').replace('T', ' ') or 'Not recorded'),
            ('Time source', data.get('time_source', 'Unknown')),
            ('Stack', data.get('stack', 'IR' if not getattr(image, 'rgb_path_original', '') else 'IR + RGB')),
            ('IR JPEG', dimensions_text(data.get('ir_size'))),
            ('IR sensor / raw', dimensions_text(data.get('native_ir_size'))),
            ('RGB wide', dimensions_text(data.get('rgb_size')))]
    if data.get('pairing_method'):
        rows.append(('Pairing', data['pairing_method']))
    gps = data.get('gps')
    rows.append(('Location', f'{gps[0]:.6f}, {gps[1]:.6f}' if gps else 'Not recorded'))
    if data.get('altitude') is not None:
        rows.append(('Altitude (absolute)', f"{data['altitude']:.1f} m"))
    if data.get('serial'):
        rows.append(('Aircraft serial', data['serial']))
    rows.append(('File', str(getattr(image, 'path', ''))))
    return rows
