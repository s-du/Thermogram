"""Versioned JSON sessions and numeric/assets storage, never Python pickles.

The .tgp file is an atomic ZIP container. Source DJI photos are referenced;
measurements, camera calibrations, custom overlays and ortho work data belong
to the project, not the disposable processing cache.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath
import tempfile
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np
from tools.alignment import RADIAL_LIMIT

FORMAT = 'Thermogram project'
VERSION = 1
EXTENSION = '.tgp'
IMAGE_FIELDS = ('colormap', 'n_colors', 'user_lim_col_low', 'user_lim_col_high', 'post_process',
                'thermal_param', 'zoom', 'x_offset', 'y_offset', 'lens_deformation', 'extend', 'correct_rgb_distortion',
                'dim_undis_ir', 'tmin', 'tmax', 'tmin_shown', 'tmax_shown', 'include_in_report',
                'remarks', 'measurement_category_visibility', 'source_metadata', 'nb_custom_imgs',
                'nb_meas_point', 'nb_meas_line', 'nb_meas_polyline', 'nb_meas_rect', 'nb_meas_polygon', 'nb_meas_segmentation')
ANNOTATIONS = {'Spot': 'meas_point_list', 'Line': 'meas_line_list', 'Polyline': 'meas_polyline_list',
               'Rectangle': 'meas_rect_list', 'Polygon': 'meas_polygon_list', 'Segmentation': 'meas_segmentation_list'}
ANNOTATION_FIELDS = ('name', 'visible', 'temp', 'tmin', 'tmax', 'tmean', 'tstd', 'area',
                     '_scale_x', '_scale_y', '_scene_scale', '_raw_roi_origin', 'has_rgb',
                     'total_length', 'vertex_count', 'segmentation_origin', 'segmentation_shape', 'segmentation_metadata')
ANNOTATION_ARRAYS = ('data_roi', 'sample_points', 'sample_distances', 'vertex_indices', 'raw_vertices',
                     'vertex_distances', 'local_maxima', 'local_minima', 'region_mask', 'segmentation_mask')
CAMERA_FIELDS = ('name', 'zoom', 'x_offset', 'y_offset', 'lens_deformation', 'extend', 'dim_undis_ir', 'aspect_factor',
                 'alignment_reference_size', 'K_ir', 'd_ir')
MAX_MEMBER = 2 * 1024 ** 3
MAX_TOTAL = 8 * 1024 ** 3


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError(f'Unsupported project value: {type(value).__name__}')


def path_reference(path, destination):
    if not path:
        return None
    absolute = os.path.abspath(path)
    try:
        relative = os.path.relpath(absolute, Path(destination).resolve().parent)
    except ValueError:  # Different Windows drives.
        relative = None
    return {'absolute': absolute, 'relative': relative}


def resolve_reference(reference, project_path, overrides=None):
    if not reference:
        return ''
    absolute = reference['absolute']
    if overrides and absolute in overrides:
        candidates = [overrides[absolute]]
    else:
        relative = reference.get('relative')
        candidates = ([str(Path(project_path).resolve().parent / relative)] if relative else []) + [absolute]
    return next((str(Path(path).resolve()) for path in candidates if Path(path).is_file()), '')


def source_references(manifest):
    for image in manifest['images']:
        for role in ('thermal', 'rgb', 'zoom'):
            references = image['sources'].get(role)
            for reference in (references or []) if role == 'zoom' else [references]:
                if reference:
                    yield role, reference


def missing_sources(manifest, project_path, overrides=None):
    return {reference['absolute']: role for role, reference in source_references(manifest)
            if not resolve_reference(reference, project_path, overrides)}


@dataclass
class ProjectSnapshot:
    manifest: dict
    arrays: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)

    def array(self, name, data):
        array = np.asarray(data)
        if array.dtype.kind not in 'buif':
            raise ValueError('Project arrays must contain numbers, never Python objects')
        # References are safe: sampling replaces owning arrays, not their data.
        # Save runs while its window is modal-blocked; it never mutates arrays.
        self.arrays[name] = array
        return name

    def file(self, name, path):
        if not Path(path).is_file():
            raise FileNotFoundError(f'Project work file is missing: {path}')
        self.files[name] = str(path)
        return name


def snapshot_images(images, destination, session=None):
    """GUI-thread geometry snapshot; no SDK, RGB decode or Qt serialization."""
    snapshot = ProjectSnapshot({'format': FORMAT, 'version': VERSION,
                                'session': json_value(session or {}), 'cameras': {}, 'images': []})
    for number, image in enumerate(images):
        if getattr(image, '_measurement_data_dirty', False):
            from tools.measurement_refresh import refresh_measurement_data
            refresh_measurement_data(image)
        prefix = f'assets/image-{number}'
        ortho = bool(getattr(image, 'is_ortho', False))
        sources = {'thermal': None if ortho else path_reference(image.path, destination),
                   'rgb': None if ortho else path_reference(getattr(image, 'rgb_path_original', ''), destination),
                   'zoom': [path_reference(path, destination) for path in getattr(image, 'zoom_paths', [])]}
        state = {key: json_value(getattr(image, key)) for key in IMAGE_FIELDS if hasattr(image, key)}
        entry = {'ortho': ortho, 'sources': sources, 'state': state, 'annotations': [], 'custom': [],
                 'original_name': getattr(image, 'project_display_name', Path(image.path).name)}
        if ortho:
            entry['thermal_data'] = snapshot.array(prefix + '/ortho.npy', image.raw_data_undis)
            entry['valid_mask'] = snapshot.array(prefix + '/valid.npy', image.ortho_valid_mask)
            entry['georeferenced'] = bool(getattr(image, 'ortho_georeferenced', False))
            if getattr(image, 'rgb_path', ''):
                entry['rgb_asset'] = snapshot.file(prefix + '/ortho-rgb' + Path(image.rgb_path).suffix, image.rgb_path)
        else:
            model = image.drone_model
            entry['camera'] = model.name
            if model.name not in snapshot.manifest['cameras']:
                camera = {key: json_value(getattr(model, key)) for key in CAMERA_FIELDS if hasattr(model, key)}
                camera_prefix = f'assets/camera-{len(snapshot.manifest["cameras"])}'
                camera['ir_xml'] = snapshot.file(camera_prefix + '-ir.xml', model.ir_xml_path)
                camera['rgb_xml'] = snapshot.file(camera_prefix + '-rgb.xml', model.rgb_xml_path)
                snapshot.manifest['cameras'][model.name] = camera
        for kind, field_name in ANNOTATIONS.items():
            for index, annotation in enumerate(getattr(image, field_name, [])):
                info = {'kind': kind, 'state': {key: json_value(getattr(annotation, key))
                                              for key in ANNOTATION_FIELDS if hasattr(annotation, key)}, 'arrays': {}}
                if kind == 'Spot':
                    points = [annotation.qpoint]
                elif kind in ('Polyline', 'Polygon', 'Segmentation'):
                    points = annotation.vertices
                elif kind == 'Line':
                    points = [annotation.main_item.line().p1(), annotation.main_item.line().p2()]
                else:
                    rect = annotation.main_item.rect()
                    points = [rect.topLeft(), rect.bottomRight()]
                info['points'] = [[point.x(), point.y()] for point in points]
                for key in ANNOTATION_ARRAYS:
                    if hasattr(annotation, key):
                        data = np.asarray(getattr(annotation, key))
                        if data.size:
                            info['arrays'][key] = snapshot.array(f'{prefix}/{kind}-{index}-{key}.npy', data)
                entry['annotations'].append(info)
        legends = getattr(image, 'custom_image_legend_params', [])
        for index, path in enumerate(getattr(image, 'custom_images', [])):
            entry['custom'].append({'asset': snapshot.file(f'{prefix}/custom-{index}' + Path(path).suffix, path),
                                    'legend': json_value(legends[index]) if index < len(legends) else None})
        snapshot.manifest['images'].append(entry)
    return snapshot


def write_project(destination, snapshot, cancelled=lambda: False, progress=lambda *_: None):
    """Stage beside the destination; failed/cancelled saves preserve the old file."""
    destination = Path(destination).resolve()
    if not snapshot.manifest['images']:
        raise ValueError('Import pictures before saving a project')
    _validate_manifest(snapshot.manifest)
    manifest = dict(snapshot.manifest, saved_at=datetime.now(timezone.utc).isoformat())
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    sizes = [array.nbytes + 512 for array in snapshot.arrays.values()] + [Path(path).stat().st_size for path in snapshot.files.values()]
    if (len(manifest_bytes) > 16 * 1024 ** 2 or len(sizes) + 1 > 100000
            or any(size > MAX_MEMBER for size in sizes) or sum(sizes) + len(manifest_bytes) > MAX_TOTAL):
        raise ValueError('Project work data exceeds the supported archive size')
    temporary = None
    def check():
        if cancelled():
            raise InterruptedError('Project save cancelled')
    try:
        check()
        with tempfile.NamedTemporaryFile(prefix='.thermogram-', suffix='.tmp', dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
                archive.writestr('manifest.json', manifest_bytes)
                entries = [*snapshot.arrays.items(), *snapshot.files.items()]
                for index, (name, value) in enumerate(entries):
                    check()
                    if name in snapshot.arrays:
                        with archive.open(name, 'w', force_zip64=True) as member:
                            np.save(member, value, allow_pickle=False)
                    else:
                        archive.write(value, name)
                    progress(index + 1, len(entries))
            check()
            stream.flush()
            os.fsync(stream.fileno())
        check()
        os.replace(temporary, destination)
        temporary = None
        return str(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get('format') != FORMAT:
        raise ValueError('This is not a Thermogram project file')
    if manifest.get('version') != VERSION:
        raise ValueError('Unsupported project version. Open it with a compatible Thermogram version.')
    images = manifest.get('images')
    if not isinstance(images, list) or not images or len(images) > 100_000:
        raise ValueError('Invalid project picture list')
    if not isinstance(manifest.get('session'), dict) or not isinstance(manifest.get('cameras'), dict):
        raise ValueError('Invalid project settings')
    session = manifest['session']
    active = session.get('active_image', 0)
    if type(active) is not int or not 0 <= active < len(images):
        raise ValueError('Project active picture is out of range')
    if session.get('temp_unit', 'C') not in ('C', 'F'):
        raise ValueError('Invalid temperature unit')
    for key in ('checkboxes', 'comboboxes', 'global', 'single_view', 'dual_view'):
        if key in session and not isinstance(session[key], dict):
            raise ValueError('Invalid session controls')
    for view in ('single_view', 'dual_view'):
        state = session.get(view, {})
        if state:
            focus = np.asarray(state.get('focus'), dtype=float)
            zoom = state.get('zoom', 1.)
            if (focus.shape != (2,) or not np.isfinite(focus).all() or np.any(np.abs(focus) > 100)
                    or not isinstance(zoom, (int, float)) or not .01 <= zoom <= 100):
                raise ValueError('Invalid saved viewer position')
    from tools import thermal_tools as tt
    for camera in manifest['cameras'].values():
        if not isinstance(camera, dict):
            raise ValueError('Invalid camera settings')
        lens = camera.get('lens_deformation', 0.)
        if type(lens) not in (int, float) or not math.isfinite(lens) or abs(lens) > RADIAL_LIMIT:
            raise ValueError('Invalid camera lens deformation')
    for image in images:
        if not isinstance(image, dict) or not isinstance(image.get('state'), dict) or not isinstance(image.get('sources'), dict):
            raise ValueError('Invalid picture settings')
        state = image['state']
        if type(state.get('n_colors', 256)) is not int or state.get('n_colors', 256) not in range(2, 10001):
            raise ValueError('Invalid palette size')
        for key, choices in (('colormap', tt.COLORMAPS), ('post_process', tt.POST_PROCESS),
                             ('user_lim_col_low', tt.OUT_LIM_MATPLOT), ('user_lim_col_high', tt.OUT_LIM_MATPLOT)):
            if key in state and state[key] not in choices:
                raise ValueError('Unsupported image palette or processing option')
        for key in ('tmin_shown', 'tmax_shown'):
            if key in state and state[key] is not None and (not isinstance(state[key], (int, float)) or not math.isfinite(state[key])):
                raise ValueError('Invalid temperature range')
        params = state.get('thermal_param', {})
        if not isinstance(params, dict) or any(not isinstance(v, (int, float)) or not math.isfinite(v)
                                               for v in params.values()):
            raise ValueError('Invalid radiometric settings')
        if params and not {'emissivity', 'distance', 'humidity', 'reflection'} <= params.keys():
            raise ValueError('Radiometric parameters are incomplete')
        for key in ('source_metadata', 'measurement_category_visibility'):
            if key in state and not isinstance(state[key], dict):
                raise ValueError('Invalid image metadata or visibility settings')
        if not isinstance(state.get('remarks', ''), str):
            raise ValueError('Invalid image remarks')
        for key in ('annotations', 'custom'):
            if not isinstance(image.get(key, []), list):
                raise ValueError('Invalid picture work data')
        for name in ('zoom', 'x_offset', 'y_offset', 'lens_deformation'):
            value = state.get(name, 1. if name == 'zoom' else 0.)
            if (type(value) not in (int, float) or not math.isfinite(value) or (name == 'zoom' and value <= 0)
                    or name == 'lens_deformation' and abs(value) > RADIAL_LIMIT):
                raise ValueError('Invalid alignment parameters')
        for role in ('thermal', 'rgb', 'zoom'):
            refs = image['sources'].get(role, [] if role == 'zoom' else None)
            if role == 'zoom' and not isinstance(refs, list):
                raise ValueError('Invalid zoom picture list')
            for ref in refs if role == 'zoom' else [refs]:
                if ref is not None and (not isinstance(ref, dict) or not isinstance(ref.get('absolute'), str)
                                        or ref.get('relative') is not None and not isinstance(ref['relative'], str)):
                    raise ValueError('Invalid source reference')
        for annotation in image.get('annotations', []):
            if (not isinstance(annotation, dict) or annotation.get('kind') not in ANNOTATIONS
                    or not isinstance(annotation.get('state'), dict) or not isinstance(annotation.get('arrays'), dict)
                    or set(annotation['arrays']) - set(ANNOTATION_ARRAYS)):
                raise ValueError('Unsupported measurement type')
            for key in ('_scale_x', '_scale_y'):
                value = annotation['state'].get(key, 1.)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError('Invalid measurement scale')
            for key in ('temp', 'tmin', 'tmax', 'tmean', 'tstd', 'area', 'total_length'):
                value = annotation['state'].get(key)
                if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
                    raise ValueError('Invalid measurement statistics')
            if not isinstance(annotation['state'].get('name', ''), str):
                raise ValueError('Invalid measurement name')
            for key in ('_scene_scale', '_raw_roi_origin'):
                if key in annotation['state']:
                    values = np.asarray(annotation['state'][key], dtype=float)
                    if values.shape != (2,) or not np.isfinite(values).all() or (key == '_scene_scale' and np.any(values <= 0)):
                        raise ValueError('Invalid measurement coordinates')
            points = np.asarray(annotation.get('points'), dtype=float)
            expected = {'Spot': 1, 'Line': 2, 'Rectangle': 2}.get(annotation['kind'])
            if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or np.any(points < 0)
                    or len(points) > 10000 or expected is not None and len(points) != expected
                    or annotation['kind'] == 'Polyline' and len(points) < 2):
                raise ValueError('Invalid measurement geometry')
            if annotation['kind'] in ('Polygon', 'Segmentation'):
                from tools.polygon_geometry import validate_polygon
                validate_polygon(points)
    if len({bool(image.get('ortho')) for image in images}) != 1:
        raise ValueError('Drone pictures and orthomosaics cannot share the same project')
    if images[active]['state'].get('tmin_shown') is None or images[active]['state'].get('tmax_shown') is None:
        raise ValueError('Active picture temperature range is missing')


@dataclass
class ProjectContents:
    manifest: dict
    arrays: dict
    assets: dict
    directory: object

    def close(self):
        self.directory.cleanup()


def read_project(path, cancelled=lambda: False, progress=lambda *_: None):
    """Validate the complete archive before changing any current session."""
    directory = tempfile.TemporaryDirectory(prefix='thermogram-project-')
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if len(names) != len(set(names)) or len(entries) > 100000 or sum(entry.file_size for entry in entries) > MAX_TOTAL:
                raise ValueError('Invalid or oversized project archive')
            for entry in entries:
                parts = PurePosixPath(entry.filename).parts
                if (entry.file_size > MAX_MEMBER or not parts or '..' in parts or '\\' in entry.filename
                        or ':' in entry.filename or entry.filename.startswith('/')
                        or entry.filename != 'manifest.json' and parts[0] != 'assets'):
                    raise ValueError('Invalid project asset path or size')
            if archive.getinfo('manifest.json').file_size > 16 * 1024 ** 2:
                raise ValueError('Project manifest is too large')
            manifest = json.loads(archive.read('manifest.json'), parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError('Non-finite JSON number: ' + value)))
            _validate_manifest(manifest)
            arrays, assets = {}, {}
            for index, entry in enumerate(entries):
                if cancelled():
                    raise InterruptedError('Project load cancelled')
                name = entry.filename
                if name == 'manifest.json':
                    continue
                if name.endswith('.npy'):
                    with archive.open(name) as member:
                        version = np.lib.format.read_magic(member)
                        if version not in ((1, 0), (2, 0)):
                            raise ValueError('Unsupported project array format')
                        shape, _, dtype = (np.lib.format.read_array_header_1_0(member) if version == (1, 0)
                                           else np.lib.format.read_array_header_2_0(member))
                        if dtype.kind not in 'buif' or len(shape) > 3 or math.prod(shape) * dtype.itemsize != entry.file_size - member.tell():
                            raise ValueError('Invalid numeric project array')
                        member.seek(0)
                        data = np.load(member, allow_pickle=False)
                        data.setflags(write=False)
                        arrays[name] = data
                else:
                    # Never extract untrusted paths: generated flat names only.
                    target = Path(directory.name, f'asset-{index}' + Path(name).suffix)
                    with archive.open(name) as source, target.open('wb') as output:
                        while block := source.read(1024 * 1024):
                            if cancelled():
                                raise InterruptedError('Project load cancelled')
                            output.write(block)
                    assets[name] = str(target)
                progress(index + 1, len(entries))
            _validate_assets(manifest, arrays, assets)
            return ProjectContents(manifest, arrays, assets, directory)
    except Exception:
        directory.cleanup()
        raise


def _validate_assets(manifest, arrays, assets):
    for camera in manifest['cameras'].values():
        if not isinstance(camera, dict) or camera.get('ir_xml') not in assets or camera.get('rgb_xml') not in assets:
            raise ValueError('Project camera calibration is missing')
    for image in manifest['images']:
        if image.get('ortho'):
            data = arrays.get(image.get('thermal_data'))
            mask = arrays.get(image.get('valid_mask'))
            if data is None or mask is None or data.ndim != 2 or mask.shape != data.shape or not np.isfinite(data).any():
                raise ValueError('Invalid orthomosaic work data')
            if image.get('rgb_asset') and image['rgb_asset'] not in assets:
                raise ValueError('Orthomosaic RGB image is missing')
        elif image.get('camera') not in manifest['cameras'] or not image['sources'].get('thermal'):
            raise ValueError('Picture camera or thermal source is missing')
        for custom in image.get('custom', []):
            if not isinstance(custom, dict) or custom.get('asset') not in assets:
                raise ValueError('Custom overlay image is missing')
        for annotation in image.get('annotations', []):
            for name in annotation.get('arrays', {}).values():
                if name not in arrays:
                    raise ValueError('Measurement samples are missing')
            samples = arrays.get(annotation.get('arrays', {}).get('data_roi'))
            if annotation['kind'] != 'Spot' and (samples is None or not samples.size):
                raise ValueError('Measurement temperature samples are missing')
            if samples is not None and samples.ndim != (2 if annotation['kind'] in ('Polygon', 'Rectangle', 'Segmentation') else 1):
                raise ValueError('Invalid measurement sample dimensions')
            if annotation['kind'] in ('Line', 'Polyline'):
                for key in ('local_maxima', 'local_minima', 'vertex_indices'):
                    indices = arrays.get(annotation['arrays'].get(key))
                    if indices is not None and (indices.ndim != 1 or indices.dtype.kind not in 'iu'
                                                or np.any(indices < 0) or np.any(indices >= samples.size)):
                        raise ValueError('Invalid profile sample index')
                points = arrays.get(annotation['arrays'].get('sample_points'))
                if points is not None and (points.shape != (samples.size, 2) or not np.isfinite(points).all()):
                    raise ValueError('Invalid profile sample coordinates')
                if annotation['kind'] == 'Polyline' and points is None:
                    raise ValueError('Polyline sample coordinates are missing')
            if annotation['kind'] in ('Polygon', 'Segmentation'):
                mask = arrays.get(annotation['arrays'].get('region_mask'))
                if mask is None or mask.shape != samples.shape:
                    raise ValueError('Invalid polygon region mask')
            if annotation['kind'] == 'Segmentation':
                mask = arrays.get(annotation['arrays'].get('segmentation_mask'))
                state = annotation['state']
                origin = np.asarray(state.get('segmentation_origin'), dtype=float)
                shape = np.asarray(state.get('segmentation_shape'), dtype=float)
                if (mask is None or mask.dtype.kind != 'b' or mask.ndim != 2 or not mask.any()
                        or mask.shape != samples.shape or not np.array_equal(mask, arrays[annotation['arrays']['region_mask']])
                        or origin.shape != (2,) or shape.shape != (2,) or not np.isfinite(origin).all()
                        or not np.isfinite(shape).all() or np.any(origin < 0) or np.any(shape <= 0)
                        or np.any(origin != np.floor(origin)) or np.any(shape != np.floor(shape))
                        or origin[0] + mask.shape[1] > shape[1] or origin[1] + mask.shape[0] > shape[0]
                        or not isinstance(state.get('segmentation_metadata', {}), dict)):
                    raise ValueError('Invalid native segmentation mask')


def prepare_images(contents, project_path, overrides=None, cancelled=lambda: False):
    """Background preparation, with one SDK load only; no graphics/UI objects."""
    from tools.core import CameraUndistorter, ProcessedIm, OrthoProcessedIm
    from tools.processing_cache import ProcessingCache
    if missing_sources(contents.manifest, project_path, overrides):
        raise FileNotFoundError('Some source pictures are missing. Locate them before opening the project.')
    cache = ProcessingCache()
    try:
        cameras, result = {}, []
        for name, state in contents.manifest['cameras'].items():
            model = SimpleNamespace(**{key: state[key] for key in CAMERA_FIELDS if key in state})
            model.lens_deformation = state.get('lens_deformation', 0.0)
            model.ir_xml_path, model.rgb_xml_path = contents.assets[state['ir_xml']], contents.assets[state['rgb_xml']]
            model.rgb_undistorder = CameraUndistorter(model.rgb_xml_path)
            ir = CameraUndistorter(model.ir_xml_path)
            ir.processing_cache = model.rgb_undistorder.processing_cache = cache
            for key in ('K_ir', 'd_ir'):
                if hasattr(model, key):
                    setattr(model, key, np.asarray(getattr(model, key)))
            cameras[name] = model, ir
        for number, entry in enumerate(contents.manifest['images']):
            if cancelled():
                raise InterruptedError('Project load cancelled')
            if entry.get('ortho'):
                matrix = contents.arrays[entry['thermal_data']]
                # Recreate a small thumbnail bridge, never rely on the old ortho
                # import folder. The actual temperatures remain exact in RAM.
                finite = matrix[np.isfinite(matrix)]
                low, high = float(finite.min()), float(finite.max())
                stride = max(1, math.ceil(max(matrix.shape) / 2048))
                preview = np.nan_to_num((matrix[::stride, ::stride] - low) / max(1e-9, high - low), nan=0)
                preview = (np.clip(preview, 0, 1) * 255).astype(np.uint8)
                thumbnail = str(Path(contents.directory.name, f'ortho-{number}.png'))
                if not cv2.imwrite(thumbnail, preview):
                    raise OSError('Cannot prepare orthomosaic thumbnail')
                image = OrthoProcessedIm(thumbnail, contents.assets.get(entry.get('rgb_asset'), ''), matrix,
                                         entry.get('georeferenced', False), contents.arrays[entry['valid_mask']])
                image.processing_cache = cache
            else:
                model, ir = cameras[entry['camera']]
                thermal = resolve_reference(entry['sources']['thermal'], project_path, overrides)
                rgb = resolve_reference(entry['sources'].get('rgb'), project_path, overrides)
                image = ProcessedIm(thermal, '', rgb, ir, model, delayed_compute=True, processing_cache=cache)
            for key in IMAGE_FIELDS:
                if key in entry['state']:
                    setattr(image, key, entry['state'][key])
            image.custom_images = [contents.assets[custom['asset']] for custom in entry.get('custom', [])]
            image.custom_image_legend_params = [custom.get('legend') for custom in entry.get('custom', [])]
            image.nb_custom_imgs = len(image.custom_images)
            image.zoom_paths = [resolve_reference(ref, project_path, overrides) for ref in entry['sources'].get('zoom', [])]
            metadata = getattr(image, 'source_metadata', None)
            if isinstance(metadata, dict):
                for key, path in (('ir_path', image.path), ('rgb_path', image.rgb_path_original)):
                    if key in metadata:
                        metadata[key] = path
            result.append(image)
            image.project_display_name = entry.get('original_name', Path(image.path).name)
        active = int(contents.manifest['session'].get('active_image', 0))
        if not 0 <= active < len(result):
            raise ValueError('Project active picture is out of range')
        result[active].ensure_data_loaded(reset_shown_values=False)
        result[active].exif  # Only source headers, on the background worker.
        return result
    except Exception:
        cache.close()
        raise


def restore_annotations(image, entry, arrays):
    """GUI-thread reconstruction of geometry. Inactive callouts stay lazy."""
    from PyQt6.QtCore import QLineF, QPointF, QRectF
    from PyQt6.QtGui import QPainterPath
    from PyQt6.QtWidgets import QGraphicsLineItem, QGraphicsPathItem, QGraphicsRectItem
    from tools.core import PointMeas, LineMeas, PolylineMeas, RectMeas, PolygonMeas, SmartSegMeas
    for item in entry.get('annotations', []):
        points = [QPointF(*point) for point in item['points']]
        kind = item['kind']
        if kind == 'Spot':
            annotation = PointMeas(points[0])
        elif kind == 'Rectangle':
            annotation = RectMeas(QGraphicsRectItem(QRectF(points[0], points[1])))
        elif kind == 'Line':
            annotation = LineMeas(QGraphicsLineItem(QLineF(*points)))
        else:
            path = QPainterPath(points[0])
            for point in points[1:]:
                path.lineTo(point)
            cls = SmartSegMeas if kind == 'Segmentation' else PolygonMeas if kind == 'Polygon' else PolylineMeas
            annotation = cls(QGraphicsPathItem(path), points)
        for key in ANNOTATION_FIELDS:
            if key in item['state']:
                value = item['state'][key]
                setattr(annotation, key, np.nan if value is None and key in ('temp', 'tmin', 'tmax', 'tmean', 'tstd') else value)
        for key in ANNOTATION_ARRAYS:
            if key in item['arrays']:
                setattr(annotation, key, arrays[item['arrays'][key]])
        if kind in ('Line', 'Polyline'):
            for key in ('local_maxima', 'local_minima'):
                if not hasattr(annotation, key):
                    setattr(annotation, key, np.empty(0, dtype=int))
        getattr(image, ANNOTATIONS[kind]).append(annotation)
    image._project_items_pending = True


def ensure_annotation_items(image, temp_unit='C'):
    if not (getattr(image, '_project_items_pending', False) or
            getattr(image, '_measurement_items_dirty', False)):
        return
    for field_name in ANNOTATIONS.values():
        for annotation in getattr(image, field_name, []):
            annotation.create_items(temp_unit=temp_unit)
    image._project_items_pending = False
    image._measurement_items_dirty = False
