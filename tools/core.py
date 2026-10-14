"""Core classes for thermal image processing.

Path processing, raw data extraction, measurements
"""
# Imports
import cv2
import os
import time
import resources as res
from pathlib import Path
import numpy as np
from shutil import copyfile
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtWidgets import QGraphicsEllipseItem, QGraphicsTextItem
from PyQt6.QtGui import QImage, QPainter, QPixmap, QPainterPath, QBrush
import subprocess
from types import SimpleNamespace
from threading import Lock
import hashlib
import tempfile
import uuid
from tools.processing_cache import cache_for_image, file_signature
from tools.drone_catalogue import drone_entry
from utils.ui import AnnotationLabel, annotation_marker, configure_annotation_item


# Paths
sdk_tool_path = Path(res.find('dji/dji_irp.exe'))
m2t_ir_xml_path = res.find('other/cam_calib_m2t_opencv.xml')
m2t_rgb_xml_path = res.find('other/rgb_cam_calib_m2t_opencv.xml')

m3t_ir_xml_path = res.find('other/cam_calib_m3t_opencv.xml')
m3t_rgb_xml_path = res.find('other/rgb_cam_calib_m3t_opencv.xml')

m30t_ir_xml_path = res.find('other/cam_calib_m30t_opencv.xml')
m30t_rgb_xml_path = res.find('other/rgb_cam_calib_m30t_opencv.xml')

m4t_ir_xml_path = res.find('other/cam_calib_m4t_opencv.xml')
m4t_rgb_xml_path = res.find('other/rgb_cam_calib_m4t_opencv.xml')

h30t_ir_xml_path = res.find('other/cam_calib_h30t_opencv.xml')
h30t_rgb_xml_path = res.find('other/rgb_cam_calib_h30t_opencv.xml')

m5t_ir_xml_path = res.find('other/cam_calib_m5t_opencv.xml')
m5t_rgb_xml_path = res.find('other/rgb_cam_calib_m5t_opencv.xml')


THERMAL_JPEG_RESOLUTIONS = {
    (640, 512),
    (1280, 1024),
    (2560, 2048),
}


#  PATH FUNCTIONS __________________________________________________
def cv_read_all_path(path):
    """
    Allows reading image from any kind of unicode character (useful for french accents, for example)
    """
    if not path:
        return None
    try:
        if not os.path.exists(path):
            return None
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        return img
    except Exception:
        return None


def cv_write_all_path(img, path, extension='PNG'):
    if img is None or getattr(img, "size", 0) == 0:
        raise ValueError(f"Cannot write empty image to '{path}'")
    is_success, im_buf_arr = cv2.imencode('.' + extension, img)
    if not is_success:
        raise ValueError(f"Could not encode image for '{path}' with extension '{extension}'")
    im_buf_arr.tofile(path)


def list_th_rgb_images_from_res(img_folder):
    list_rgb_paths = []
    list_ir_paths = []
    list_z_paths = []
    for file in os.listdir(img_folder):
        path = os.path.join(img_folder, file)

        if file.lower().endswith(('.jpg', '.jpeg')):
            with Image.open(path) as im:
                w, h = im.size

            upper_name = file.upper()
            # DJI may save a digitally upscaled presentation JPEG, while the
            # radiometric data exposed by the SDK remains at sensor resolution.
            # Accept every supported presentation size here; raw dimensions are
            # determined independently after SDK extraction.
            if ('_W' in upper_name) or ('_V' in upper_name):
                list_rgb_paths.append(path)
            elif '_Z' in upper_name:
                list_z_paths.append(path)
            elif (w, h) in THERMAL_JPEG_RESOLUTIONS:
                list_ir_paths.append(path)
            else:
                continue

    list_ir_paths.sort()
    list_rgb_paths.sort()
    list_z_paths.sort()

    return list_rgb_paths, list_ir_paths, list_z_paths


def list_th_rgb_images(img_folder, string_to_search):
    list_rgb_paths = []
    list_ir_paths = []
    for file in os.listdir(img_folder):
        path = os.path.join(img_folder, file)
        if file.endswith('.jpg') or file.endswith('.JPG'):
            if string_to_search in str(file):
                path = os.path.join(img_folder, file)
                list_ir_paths.append(path)
            else:
                list_rgb_paths.append(path)

    return list_rgb_paths, list_ir_paths


def copy_list_dest(list_paths, dest_folder):
    for path in list_paths:
        _, file = os.path.split(path)
        copyfile(path, os.path.join(dest_folder, file))


_TIMING_ENABLED = str(os.environ.get("THERMOGRAM_TIMING", "")).strip().lower() in {"1", "true", "yes", "on"}


def _tlog(message: str):
    if _TIMING_ENABLED:
        print(f"[timing] {message}")


# EXIF FUNCTIONS _____________________________________
def print_exif(img_path):
    img = Image.open(img_path)
    infos = img.getexif()
    print(infos)


def extract_exif(img_path):
    with Image.open(img_path) as img:
        # Ensure nested metadata is parsed before closing the file handle.
        infos = img.getexif()
        for tag in (34665, 34853):
            if tag in infos:
                infos.get_ifd(tag)
        return infos


def get_drone_model(img_path):
    img = Image.open(img_path)
    infos = img.getexif()
    model = infos[272]
    return model


def get_drone_model_from_exif(exifs):
    model = exifs[272]
    return model


def get_resolution(img_path):
    img = Image.open(img_path)
    infos = img.getexif()
    res = infos[256]
    return res


def rename_from_exif(img_folder):
    pass

def get_gps_data(image):
    """Extract EXIF data from an image and return it as a dictionary."""
    exif_data = {}
    try:
        info = image._getexif()
        if info is not None:
            for tag, value in info.items():
                tag_name = TAGS.get(tag, tag)
                if tag_name == "GPSInfo":
                    gps_data = {}
                    for t in value:
                        sub_tag = GPSTAGS.get(t, t)
                        gps_data[sub_tag] = value[t]
                    exif_data[tag_name] = gps_data
                else:
                    exif_data[tag_name] = value

                gps_info = exif_data.get("GPSInfo")
    except AttributeError:
        pass
    return gps_info

def get_coordinates(gps_info):
    """Convert GPS information from EXIF data to latitude and longitude."""
    def _to_float(v):
        if v is None:
            return None
        if hasattr(v, "numerator") and hasattr(v, "denominator"):
            try:
                return float(v.numerator) / float(v.denominator)
            except Exception:
                return float(v)
        if isinstance(v, tuple) and len(v) == 2:
            try:
                return float(v[0]) / float(v[1])
            except Exception:
                return float(v[0])
        return float(v)

    def convert_to_degrees(value):
        d, m, s = value
        d = _to_float(d)
        m = _to_float(m)
        s = _to_float(s)
        if d is None or m is None or s is None:
            return None
        return d + (m / 60.0) + (s / 3600.0)

    if not gps_info:
        return None

    if "GPSLatitude" in gps_info and "GPSLongitude" in gps_info:
        lat = convert_to_degrees(gps_info["GPSLatitude"])
        lon = convert_to_degrees(gps_info["GPSLongitude"])
        if lat is None or lon is None:
            return None

        if gps_info.get("GPSLatitudeRef") == "S":
            lat = -lat
        if gps_info.get("GPSLongitudeRef") == "W":
            lon = -lon

        return lat, lon
    return None


def extract_gps_latlon_from_exif(exif):
    if exif is None:
        return None

    gps_raw = None
    try:
        if hasattr(exif, "get_ifd"):
            gps_raw = exif.get_ifd(34853)
    except Exception:
        gps_raw = None

    if gps_raw is None:
        try:
            gps_raw = exif.get(34853)
        except Exception:
            gps_raw = None

    if not gps_raw:
        return None

    gps_info = {}
    try:
        for t, value in gps_raw.items():
            sub_tag = GPSTAGS.get(t, t)
            gps_info[sub_tag] = value
    except Exception:
        return None

    return get_coordinates(gps_info)


# BASIC PROCESSING __________________________________
def save_with_white_background(image, path):
    bg_image = QImage(image.size(), QImage.Format.Format_ARGB32_Premultiplied)
    bg_image.fill(Qt.GlobalColor.white)
    painter = QPainter(bg_image)
    painter.drawImage(0, 0, image)
    painter.end()
    bg_image.save(path, 'JPEG', 100)

def read_dji_image(img_in, raw_out, param={'emissivity': 0.95, 'distance': 5, 'humidity': 50, 'reflection': 25}):
    dist = param['distance']
    rh = param['humidity']
    refl_temp = param['reflection']
    em = param['emissivity']

    try:
        t0 = time.perf_counter()
        result = subprocess.run(
            [str(sdk_tool_path), "-s", f"{img_in}", "-a", "measure", "-o", f"{raw_out}", "--measurefmt",
             "float32", "--distance", f"{dist}", "--humidity", f"{rh}", "--reflection", f"{refl_temp}",
             "--emissivity", f"{em}"],
            universal_newlines=True,
            stdout=subprocess.PIPE,  # Capture standard output
            stderr=subprocess.PIPE,  # Capture standard error
            # Execute the native SDK directly: spaces, Unicode and '&' in
            # flight-folder names must remain literal paths, not cmd syntax.
            shell=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            timeout=60,
        )

        _tlog(f"dji_irp.exe: {(time.perf_counter() - t0) * 1000:.1f} ms ({os.path.basename(str(img_in))})")

        # Always print stdout and stderr for debugging
        """print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)"""

    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f'Could not run DJI SDK for {os.path.basename(str(img_in))}: {exc}') from exc
    if result.returncode != 0:
        detail = ((result.stderr or '') + '\n' + (result.stdout or '')).strip()
        exit_code = result.returncode - 2 ** 32 if result.returncode >= 2 ** 31 else result.returncode
        raise RuntimeError(f'DJI SDK rejected {os.path.basename(str(img_in))} '
                           f'(exit {exit_code}): {detail[-1500:]}')
    with Image.open(img_in) as image:
        exif = image.info.get('exif')

    return exif


def infer_raw_dimensions(raw_path: Path) -> tuple[int, int]:
    """Infer ``(rows, columns)`` from a DJI float32 RAW output file."""
    size_bytes = os.path.getsize(raw_path)
    if size_bytes % 4 != 0:
        raise ValueError(f"Unexpected RAW byte size (not float32-aligned): {size_bytes} bytes")

    n_pixels = size_bytes // 4

    known = [
        (512, 640),
        (1024, 1280),
    ]
    for rows, cols in known:
        if rows * cols == n_pixels:
            return rows, cols

    root = int(np.sqrt(n_pixels))
    candidates = []
    for rows in range(max(1, root), 0, -1):
        if n_pixels % rows != 0:
            continue
        cols = n_pixels // rows
        candidates.append((rows, cols))

    if not candidates:
        raise ValueError(f"Could not infer RAW dimensions from pixel count: {n_pixels}")

    def score(pair: tuple[int, int]) -> float:
        rows, cols = pair
        if rows <= 0 or cols <= 0:
            return float('inf')
        aspect = cols / rows
        aspect_penalty = abs(aspect - 1.25)
        mult_penalty = ((rows % 16) != 0) + ((cols % 16) != 0)
        orientation_penalty = 1 if cols < rows else 0
        return aspect_penalty * 10 + mult_penalty + orientation_penalty

    best_rows, best_cols = min(candidates, key=score)
    return int(best_rows), int(best_cols)


_RAW_EXTRACTION_LOCKS = tuple(Lock() for _ in range(32))


def extract_raw_data(param, ir_img_path, undistorder_ir):
    # Unique SDK output lives in the system temp folder, never beside source
    # photographs (the bundled SDK honors its explicit -o argument).
    key = hashlib.sha256(os.path.normcase(os.path.abspath(ir_img_path)).encode()).digest()[0]
    with _RAW_EXTRACTION_LOCKS[key % len(_RAW_EXTRACTION_LOCKS)]:
        return _extract_raw_data(param, ir_img_path, undistorder_ir)


def _extract_raw_data(param, ir_img_path, undistorder_ir):
    with tempfile.TemporaryDirectory(prefix='thermogram-sdk-') as directory:
        return _extract_raw_to_path(param, ir_img_path, undistorder_ir, Path(directory, 'temperatures.raw'))


def _extract_raw_to_path(param, ir_img_path, undistorder_ir, new_raw_path):
    _, filename = os.path.split(str(ir_img_path))
    _ = read_dji_image(str(ir_img_path), str(new_raw_path), param=param)

    try:
        t0 = time.perf_counter()
        rows, cols = infer_raw_dimensions(new_raw_path)
        _tlog(f"infer raw dims: {(time.perf_counter() - t0) * 1000:.1f} ms ({filename})")

        t1 = time.perf_counter()
        with open(new_raw_path, 'rb') as fd:
            f = np.fromfile(fd, dtype='<f4', count=rows * cols)
        _tlog(f"read raw file: {(time.perf_counter() - t1) * 1000:.1f} ms ({filename})")
        if f.size != rows * cols:
            raise ValueError(
                f"RAW read truncated for {filename}: expected {rows * cols} float32 values, got {f.size}"
            )
        im = f.reshape((rows, cols))

        t2 = time.perf_counter()
        undis_im, _ = undistorder_ir.undis(im)
        _tlog(f"undistort raw: {(time.perf_counter() - t2) * 1000:.1f} ms ({filename})")
        return im, undis_im
    finally:
        try:
            os.remove(new_raw_path)
        except OSError:
            pass


# CORE CLASSES _____________________________________
class CameraUndistorter:
    def __init__(self, xml_path):
        self.xml_path = str(xml_path)
        self.K, self.d, self.calibration_size = self.read_matrices(xml_path)

    def read_matrices(self, xml_path):
        cv_file = cv2.FileStorage(xml_path, cv2.FILE_STORAGE_READ)
        try:
            K = cv_file.getNode("Camera_Matrix").mat()
            d = cv_file.getNode("Distortion_Coefficients").mat()
            calibration_width = int(cv_file.getNode("image_Width").real())
            calibration_height = int(cv_file.getNode("image_Height").real())
        finally:
            cv_file.release()

        if K is None or d is None:
            raise ValueError(f"Invalid OpenCV calibration file: {xml_path}")

        calibration_size = None
        if calibration_width > 0 and calibration_height > 0:
            calibration_size = (calibration_width, calibration_height)

        return K, d, calibration_size

    def camera_matrix_for_size(self, width, height):
        """Return intrinsics scaled from the XML size to ``width`` x ``height``."""
        if self.calibration_size is None:
            return self.K

        calibration_width, calibration_height = self.calibration_size
        if (width, height) == self.calibration_size:
            return self.K

        scale_x = float(width) / float(calibration_width)
        scale_y = float(height) / float(calibration_height)
        source_aspect = float(calibration_width) / float(calibration_height)
        target_aspect = float(width) / float(height)
        if not np.isclose(source_aspect, target_aspect, rtol=0.0, atol=1e-3):
            raise ValueError(
                "Calibration and input image aspect ratios differ: "
                f"{calibration_width}x{calibration_height} vs {width}x{height}"
            )

        scaled = self.K.copy()
        scaled[0, 0] *= scale_x
        scaled[0, 1] *= scale_x
        scaled[0, 2] *= scale_x
        scaled[1, 0] *= scale_y
        scaled[1, 1] *= scale_y
        scaled[1, 2] *= scale_y
        return scaled

    def undis(self, cv_img):
        h, w = cv_img.shape[:2]

        cache_key = ('ir-remap', file_signature(self.xml_path), w, h)
        def create_maps():
            camera_matrix = self.camera_matrix_for_size(w, h)
            newcam, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, self.d, (w, h), 1, (w, h))
            maps = cv2.initUndistortRectifyMap(camera_matrix, self.d, None, newcam, (w, h), cv2.CV_16SC2)
            return (*maps, roi)
        map_x, map_y, roi = cache_for_image(self).get_or_create(cache_key, create_maps)
        dest = cv2.remap(cv_img, map_x, map_y, cv2.INTER_LINEAR)

        # Crop the image based on the region of interest (ROI)
        x, y, w_roi, h_roi = roi
        dest = dest[y:y + h_roi, x:x + w_roi].copy()

        # Get dimensions
        height, width = dest.shape[:2]
        dim = (width, height)

        return dest, dim

    def undis_preserve_size(self, cv_img):
        """Undistort an image without changing its raster dimensions.

        RGB alignment offsets are expressed in source-image pixels.  Keeping
        the original camera matrix as the output matrix preserves that pixel
        coordinate system as closely as possible and, unlike :meth:`undis`,
        deliberately does not crop OpenCV's valid-pixel ROI.
        """
        if cv_img is None or cv_img.size == 0:
            raise ValueError("Cannot undistort an empty image")

        height, width = cv_img.shape[:2]
        cache_key = ('rgb-remap', file_signature(self.xml_path), width, height)
        def create_maps():
            camera_matrix = self.camera_matrix_for_size(width, height)
            map_x, map_y = cv2.initUndistortRectifyMap(
                camera_matrix,
                self.d,
                None,
                camera_matrix,
                (width, height),
                cv2.CV_16SC2,
            )
            return map_x, map_y
        map_x, map_y = cache_for_image(self).get_or_create(cache_key, create_maps)
        dest = cv2.remap(
            cv_img,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        return dest, (width, height)


class DroneModel:
    def __init__(self, name):
        self.name = name
        # Shared with the read-only catalogue; residual lens correction is
        # separate from XML calibration and can be overridden per image.
        defaults = drone_entry(name).alignment
        self.zoom = defaults.zoom
        self.x_offset = defaults.x_offset
        self.y_offset = defaults.y_offset
        self.lens_deformation = defaults.lens_deformation
        if name == 'MAVIC2-ENTERPRISE-ADVANCED':
            self.ir_xml_path = m2t_ir_xml_path
            self.rgb_xml_path = m2t_rgb_xml_path
            undistorder_ir = CameraUndistorter(self.ir_xml_path)
            sample_ir_path = res.find('img/M2EA_IR.JPG')
            cv_ir = cv_read_all_path(sample_ir_path)
            _, self.dim_undis_ir = undistorder_ir.undis(cv_ir)

            self.aspect_factor = (8000 / 6000) / (
                    self.dim_undis_ir[0] / self.dim_undis_ir[1])

            # read focal parameters
            cv_file = cv2.FileStorage(m2t_ir_xml_path, cv2.FILE_STORAGE_READ)
            self.K_ir = cv_file.getNode("Camera_Matrix").mat()
            self.d_ir = cv_file.getNode("Distortion_Coefficients").mat()
            self.extend = 0.332

        elif name == 'M3T':
            self.ir_xml_path = m3t_ir_xml_path
            self.rgb_xml_path = m3t_rgb_xml_path
            undistorder_ir = CameraUndistorter(self.ir_xml_path)
            sample_ir_path = res.find('img/M3T_IR.JPG')
            cv_ir = cv_read_all_path(sample_ir_path)
            _, self.dim_undis_ir = undistorder_ir.undis(cv_ir)
            self.aspect_factor = (4000 / 3000) / (
                    self.dim_undis_ir[0] / self.dim_undis_ir[1])
            # read focal parameters
            cv_file = cv2.FileStorage(m3t_ir_xml_path, cv2.FILE_STORAGE_READ)
            self.K_ir = cv_file.getNode("Camera_Matrix").mat()
            self.d_ir = cv_file.getNode("Distortion_Coefficients").mat()
            self.extend = 0.3504

        elif name == 'M30T':
            self.ir_xml_path = m30t_ir_xml_path
            self.rgb_xml_path = m30t_rgb_xml_path
            undistorder_ir = CameraUndistorter(self.ir_xml_path)
            sample_ir_path = res.find('img/M30T_IR.JPG')
            cv_ir = cv_read_all_path(sample_ir_path)
            _, self.dim_undis_ir = undistorder_ir.undis(cv_ir)
            self.aspect_factor = (4000 / 3000) / (
                    self.dim_undis_ir[0] / self.dim_undis_ir[1])
            # read focal parameters
            cv_file = cv2.FileStorage(m30t_ir_xml_path, cv2.FILE_STORAGE_READ)
            self.K_ir = cv_file.getNode("Camera_Matrix").mat()
            self.d_ir = cv_file.getNode("Distortion_Coefficients").mat()
            self.extend = 0.3504

        elif name == 'M4T':
            self.ir_xml_path = m4t_ir_xml_path
            self.rgb_xml_path = m4t_rgb_xml_path
            undistorder_ir = CameraUndistorter(self.ir_xml_path)
            sample_ir_path = res.find('img/M4T_IR.JPG')
            cv_ir = cv_read_all_path(sample_ir_path)

            # add some control for upscaled IR images


            _, self.dim_undis_ir = undistorder_ir.undis(cv_ir)
            self.aspect_factor = (4000 / 3000) / (
                    self.dim_undis_ir[0] / self.dim_undis_ir[1])
            # read focal parameters
            cv_file = cv2.FileStorage(m4t_ir_xml_path, cv2.FILE_STORAGE_READ)
            self.K_ir = cv_file.getNode("Camera_Matrix").mat()
            self.d_ir = cv_file.getNode("Distortion_Coefficients").mat()
            self.extend = 0.3504

        elif name == 'H30T':
            self.ir_xml_path = h30t_ir_xml_path
            self.rgb_xml_path = h30t_rgb_xml_path
            undistorder_ir = CameraUndistorter(self.ir_xml_path)
            sample_ir_path = res.find('img/H30T_IR.JPG')
            cv_ir = cv_read_all_path(sample_ir_path)

            # add some control for upscaled IR images


            _, self.dim_undis_ir = undistorder_ir.undis(cv_ir)
            self.aspect_factor = (4000 / 3000) / (
                    self.dim_undis_ir[0] / self.dim_undis_ir[1])
            # read focal parameters
            cv_file = cv2.FileStorage(h30t_ir_xml_path, cv2.FILE_STORAGE_READ)
            self.K_ir = cv_file.getNode("Camera_Matrix").mat()
            self.d_ir = cv_file.getNode("Distortion_Coefficients").mat()
            self.extend = 2.23

        elif name in ('M5T', 'M5TS'):
            self.ir_xml_path = m5t_ir_xml_path
            self.rgb_xml_path = m5t_rgb_xml_path
            undistorder_ir = CameraUndistorter(self.ir_xml_path)
            sample_ir_path = res.find('img/M5T_IR.JPG')
            cv_ir = cv_read_all_path(sample_ir_path)
            if cv_ir is None:
                raise FileNotFoundError(f"Could not read M5T sample image: {sample_ir_path}")

            _, self.dim_undis_ir = undistorder_ir.undis(cv_ir)
            self.aspect_factor = (4096 / 3072) / (
                    self.dim_undis_ir[0] / self.dim_undis_ir[1])
            cv_file = cv2.FileStorage(m5t_ir_xml_path, cv2.FILE_STORAGE_READ)
            self.K_ir = cv_file.getNode("Camera_Matrix").mat()
            self.d_ir = cv_file.getNode("Distortion_Coefficients").mat()
            cv_file.release()
            self.extend = 0.3504

        else:
            raise ValueError(f"Unsupported DJI thermal camera model: {name!r}")

        self.rgb_undistorder = CameraUndistorter(self.rgb_xml_path)
        # Default offsets were measured on the bundled wide reference photo,
        # which may differ from the RGB lens XML's calibration resolution.
        sample_name = 'M2EA' if name == 'MAVIC2-ENTERPRISE-ADVANCED' else 'M5T' if name == 'M5TS' else name
        reference = res.find(f'img/{sample_name}_RGB.JPG')
        if os.path.isfile(reference):
            with Image.open(reference) as sample:
                self.alignment_reference_size = tuple(sample.size)
        else:
            self.alignment_reference_size = self.rgb_undistorder.calibration_size


class ProcessedIm:
    def __init__(
            self,
            path,
            rgb_path,
            original_path,
            undistorder_ir,
            drone_model,
            delayed_compute=False,
            zoom=None,
            x_offset=None,
            y_offset=None,
            extend=None,
            correct_rgb_distortion=False,
            processing_cache=None,
            lens_deformation=None,
    ):
        # General infos
        self.path = path
        self.rgb_path = rgb_path
        self.rgb_path_original = original_path
        self.preview_path = ''
        self.undistorder_ir = undistorder_ir
        self.processing_cache = processing_cache
        self._raw_key = None
        self._data_cache_identity = uuid.uuid4().hex

        # Colormap infos
        self.colormap = 'Greys_r'
        self.n_colors = 256

        # Data
        self._exif = None
        self._gps_latlon = None
        self.has_data = False
        self.drone_model = drone_model

        # Alignment / RGB matching parameters (per-image)
        self.zoom = drone_model.zoom if zoom is None else zoom
        self.x_offset = drone_model.x_offset if x_offset is None else x_offset
        self.y_offset = drone_model.y_offset if y_offset is None else y_offset
        self.lens_deformation = (getattr(drone_model, 'lens_deformation', 0.0)
                                 if lens_deformation is None else float(lens_deformation))
        self.extend = getattr(drone_model, "extend", None) if extend is None else extend
        self.dim_undis_ir = getattr(drone_model, 'dim_undis_ir', None)
        self.correct_rgb_distortion = bool(correct_rgb_distortion)

        # IR infos
        self.thermal_param = {'emissivity': 0.95, 'distance': 5, 'humidity': 50, 'reflection': 25}
        self.raw_data = None
        self.raw_data_undis = None
        self.tmin = None
        self.tmax = None
        self.tmin_shown = None
        self.tmax_shown = None

        if not delayed_compute:
            self.update_data_from_param(self.thermal_param, reset_shown_values=True)

        self.user_lim_col_low = 'c'
        self.user_lim_col_high = 'c'
        self.post_process = 'none'

        # for annotations
        self.annot_rect_items = []
        self.corresp_cat = []

        # for measurements
        self.nb_meas_rect = 0  # number of rect measurements (classes)
        self.meas_rect_list = []
        self.nb_meas_point = 0  # number of spot measurements (classes)
        self.meas_point_list = []
        self.nb_meas_line = 0  # number of line measurements (classes)
        self.meas_line_list = []
        self.nb_meas_polyline = 0
        self.meas_polyline_list = []
        self.nb_meas_polygon = 0
        self.meas_polygon_list = []
        self.nb_meas_segmentation = 0
        self.meas_segmentation_list = []

        # for custom images
        self.nb_custom_imgs = 0
        self.custom_images = []
        self.custom_image_legend_params = []
        
        # for report inclusion
        self.include_in_report = True
        
        # for user remarks
        self.remarks = ""

    @property
    def exif(self):
        # Lazy load the EXIF data
        if self._exif is None:
            self._exif = extract_exif(self.path)
        return self._exif

    @property
    def gps_latlon(self):
        metadata = getattr(self, 'source_metadata', None)
        if metadata is not None and 'gps' in metadata:
            return metadata['gps']
        if self._gps_latlon is None:
            self._gps_latlon = extract_gps_latlon_from_exif(self.exif)
        return self._gps_latlon

    def ensure_data_loaded(self, reset_shown_values=True):
        if (not self.has_data or self.raw_data is None or self.raw_data_undis is None or
                (self._raw_key is not None and self._raw_key != self.raw_cache_key(self.thermal_param))):
            self.update_data_from_param(self.thermal_param, reset_shown_values=reset_shown_values)

    def raw_cache_key(self, params):
        return ('thermal-v2', file_signature(self.path),
                file_signature(getattr(self.undistorder_ir, 'xml_path', '')),
                id(self.undistorder_ir), tuple(sorted(dict(params).items())))

    def release_data(self):
        """Release this image's raw references, not its measurements/settings."""
        if getattr(self, 'is_ortho', False):
            return  # Orthomosaic matrices are imported work data, not SDK-derived caches.
        self.raw_data = self.raw_data_undis = None
        self.has_data = False

    def update_data_from_param(self, new_params, reset_shown_values=True):
        params = dict(new_params)
        key = self.raw_cache_key(params)
        # Extract transactionally. A rejected SDK call must not change the
        # image's previous parameters or replace valid measurement data.
        raw, undistorted = cache_for_image(self).get_or_create(
            key, lambda: extract_raw_data(params, self.path, self.undistorder_ir))
        if params != self.thermal_param or (self._raw_key is not None and self._raw_key != key):
            self._measurement_data_dirty = True
        self.thermal_param = params
        self.raw_data, self.raw_data_undis = raw, undistorted
        self._raw_key = key

        if self.raw_data_undis is not None and self.raw_data_undis.ndim >= 2:
            output_dim_undis_ir = (int(self.raw_data_undis.shape[1]), int(self.raw_data_undis.shape[0]))
            reference_dim_undis_ir = getattr(self.drone_model, 'dim_undis_ir', None)

            if reference_dim_undis_ir is None or tuple(reference_dim_undis_ir) != output_dim_undis_ir:
                self.dim_undis_ir = output_dim_undis_ir
            else:
                self.dim_undis_ir = tuple(reference_dim_undis_ir)

        self.tmin = np.amin(self.raw_data)
        self.tmax = np.amax(self.raw_data)
        if reset_shown_values or self.tmin_shown is None or self.tmax_shown is None:
            self.tmin_shown = self.tmin
            self.tmax_shown = self.tmax

        self.has_data = True

    def find_matching_refl_temp(self, ref_raw_data, refl_bounds=(-30, 100)):
        """Find the reflective temperature that makes this image's temperature
        distribution best match *ref_raw_data* (e.g. the previous image).

        The optimisation minimises the squared difference of the mean
        temperatures.  A bounded scalar search is used so that only a handful
        of DJI SDK calls are needed.

        Parameters
        ----------
        ref_raw_data : np.ndarray
            Raw temperature matrix of the reference image.
        refl_bounds : tuple
            (min, max) search range for the reflective temperature.

        Returns
        -------
        float
            The optimal reflective temperature value.
        """
        from scipy.optimize import minimize_scalar

        ref_mean = float(np.mean(ref_raw_data))
        ref_std = float(np.std(ref_raw_data))

        def cost(refl_temp):
            trial_param = dict(self.thermal_param)
            trial_param['reflection'] = float(refl_temp)
            raw, _ = extract_raw_data(trial_param, self.path, self.undistorder_ir)
            trial_mean = float(np.mean(raw))
            trial_std = float(np.std(raw))
            return (trial_mean - ref_mean) ** 2 + 0.25 * (trial_std - ref_std) ** 2

        result = minimize_scalar(cost, bounds=refl_bounds, method='bounded',
                                 options={'xatol': 0.05, 'maxiter': 30})
        return float(result.x)

    def update_colormap_data(self, colormap, n_colors, user_lim_col_high, user_lim_col_low, post_process, tmin, tmax):
        self.colormap = colormap
        self.n_colors = n_colors
        self.user_lim_col_high = user_lim_col_high
        self.user_lim_col_low = user_lim_col_low
        self.tmin = tmin
        self.tmax = tmax
        self.post_process = post_process

    def get_colormap_data(self):
        return (self.colormap,
                self.n_colors,
                self.user_lim_col_high,
                self.user_lim_col_low,
                self.post_process)

    def get_temp_data(self):
        self.ensure_data_loaded(reset_shown_values=True)
        return (self.tmin,
                self.tmax,
                self.tmin_shown,
                self.tmax_shown)

    def get_thermal_param(self):
        return self.thermal_param

    def compute_optimal_temp_range(self, lower_percentile=2.5, upper_percentile=97.5):
        self.ensure_data_loaded(reset_shown_values=True)
        temp_flat = self.raw_data.flatten()
        tmin_opt = np.percentile(temp_flat, lower_percentile)
        tmax_opt = np.percentile(temp_flat, upper_percentile)
        return tmin_opt, tmax_opt

    def create_temperature_histogram_canvas(self):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.figure import Figure

        fig = Figure(figsize=(2.5, 1.5), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvas(fig)
        canvas.setFixedSize(250, 150)

        # Attach ax for later use
        canvas.ax = ax

        # Make canvas background transparent
        canvas.setStyleSheet("background-color: transparent;")
        canvas.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        canvas.setAutoFillBackground(False)

        return canvas

    def update_temperature_histogram(self, canvas, bins=50, temp_unit='C'):
        # Local import avoids core <-> thermal_tools initialization cycles.
        from tools import thermal_tools as tt
        if canvas is None or not hasattr(canvas, 'ax'):
            print("Warning: Tried to update histogram, but canvas is None or incomplete.")
            return

        self.ensure_data_loaded(reset_shown_values=True)

        import numpy as np
        from matplotlib import cm
        import matplotlib.ticker as mticker

        ax = canvas.ax
        fig = ax.figure
        ax.clear()  # Clear previous content

        temp_clipped = np.clip(self.raw_data, self.tmin_shown, self.tmax_shown).flatten()

        # Get colormap
        if self.colormap in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(self.n_colors)
            cmap = all_cmaps[self.colormap]
        else:
            cmap = cm.get_cmap(self.colormap, self.n_colors)

        # Plot histogram
        counts, bin_edges, patches = ax.hist(temp_clipped, bins=bins, edgecolor='none')

        # Color bars
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        normed = (bin_centers - self.tmin_shown) / (self.tmax_shown - self.tmin_shown)
        normed = np.clip(normed, 0, 1)
        for patch, color_value in zip(patches, normed):
            patch.set_facecolor(cmap(color_value))

        # Transparent background
        ax.set_facecolor("none")
        fig.patch.set_alpha(0.0)

        # Enable x-axis with temperature ticks (convert to display unit)
        if temp_unit == 'F':
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                lambda x, _: f"{x * 9.0 / 5.0 + 32.0:.0f}"))
        ax.tick_params(axis='x', labelsize=7)
        ax.yaxis.set_visible(False)

        # Light grid if you like
        ax.grid(True, linestyle='--', linewidth=0.3, alpha=0.4)

        fig.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])  # adds breathing room
        canvas.draw_idle()


class OrthoProcessedIm(ProcessedIm):
    """Processed image model for orthomosaic imports without DJI radiometric parsing."""

    def __init__(self, thermal_path, rgb_path, temp_matrix_c, georeferenced=False, valid_mask=None):
        temp_matrix_c = np.asarray(temp_matrix_c, dtype=np.float32)
        if temp_matrix_c.ndim != 2:
            raise ValueError("Ortho temperature matrix must be 2D")

        h, w = temp_matrix_c.shape[:2]
        if min(h, w) < 1:
            raise ValueError('Ortho temperature matrix must not be empty')
        valid = np.isfinite(temp_matrix_c)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=np.uint8)
            if vm.ndim != 2:
                raise ValueError('Ortho validity mask must be 2D')
            if vm.shape != (h, w):
                vm = cv2.resize(vm, (w, h), interpolation=cv2.INTER_NEAREST)
            valid &= vm > 0
        if not valid.any():
            raise ValueError('Ortho image has no valid thermal pixels')
        # All measurements consume raw arrays, not a separate display mask.
        # Canonical NaN gaps keep every annotation/analytics/3D path consistent.
        # Copy only if needed; preserve caller data and readonly project arrays.
        if np.any(~valid & ~np.isnan(temp_matrix_c)):
            temp_matrix_c = temp_matrix_c.copy()
            temp_matrix_c[~valid] = np.nan
        dummy_model = SimpleNamespace(
            zoom=1.0,
            x_offset=0.0,
            y_offset=0.0,
            extend=1.0,
            dim_undis_ir=(w, h),
        )

        super().__init__(
            thermal_path,
            rgb_path,
            rgb_path,
            undistorder_ir=None,
            drone_model=dummy_model,
            delayed_compute=True,
            zoom=1.0,
            x_offset=0.0,
            y_offset=0.0,
            extend=1.0,
        )

        self.is_ortho = True
        self.ortho_georeferenced = bool(georeferenced)
        self.raw_data = temp_matrix_c
        self.raw_data_undis = temp_matrix_c
        self.ortho_valid_mask = valid.astype(np.uint8)
        self.dim_undis_ir = (w, h)
        self.tmin = float(np.nanmin(temp_matrix_c))
        self.tmax = float(np.nanmax(temp_matrix_c))
        self.tmin_shown = self.tmin
        self.tmax_shown = self.tmax
        self.has_data = True

    def ensure_data_loaded(self, reset_shown_values=True):
        if self.raw_data is None:
            raise ValueError("Ortho image has no thermal data")
        # Keep behavior close to ProcessedIm: avoid recomputing global extrema
        # on every call for very large orthomosaics.
        if not self.has_data:
            self.tmin = float(np.nanmin(self.raw_data))
            self.tmax = float(np.nanmax(self.raw_data))
            if reset_shown_values:
                self.tmin_shown = self.tmin
                self.tmax_shown = self.tmax
        self.has_data = True

    def update_data_from_param(self, new_params, reset_shown_values=True):
        # Orthomosaic mode has no DJI radiometric recomputation.
        self.thermal_param = new_params
        self.ensure_data_loaded(reset_shown_values=reset_shown_values)

    def update_temperature_histogram(self, canvas, bins=50, temp_unit='C'):
        if canvas is None or not hasattr(canvas, 'ax'):
            return

        ax = canvas.ax
        fig = ax.figure
        ax.clear()

        data = np.asarray(self.raw_data, dtype=np.float32)
        if data.size == 0:
            canvas.draw()
            return

        # Downsample strongly for huge orthomosaics to keep UI responsive.
        max_samples = 1_000_000
        stride = max(1, int(np.sqrt(data.size / max_samples)))
        data_view = data[::stride, ::stride]
        finite_mask = np.isfinite(data_view)
        vm = getattr(self, "ortho_valid_mask", None)
        if vm is not None:
            vm = np.asarray(vm)
            if vm.shape[:2] != self.raw_data.shape[:2]:
                vm = cv2.resize(vm.astype(np.uint8), (self.raw_data.shape[1], self.raw_data.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
            vm_view = vm[::stride, ::stride] > 0
            finite_mask = finite_mask & vm_view

        finite = data_view[finite_mask]
        if finite.size == 0:
            canvas.draw()
            return

        tmin = float(self.tmin_shown)
        tmax = float(self.tmax_shown)
        if not np.isfinite(tmin):
            tmin = float(np.nanmin(finite))
        if not np.isfinite(tmax):
            tmax = float(np.nanmax(finite))
        if tmax <= tmin:
            # Keep histogram robust for constant or nearly constant orthos.
            eps = max(1e-6, abs(tmin) * 1e-6)
            tmax = tmin + eps
        temp_clipped = np.clip(finite, tmin, tmax).flatten()

        from matplotlib import cm
        import matplotlib.ticker as mticker
        from tools import thermal_tools as tt
        if self.colormap in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(self.n_colors)
            cmap = all_cmaps[self.colormap]
        else:
            cmap = cm.get_cmap(self.colormap, self.n_colors)

        # Match DJI histogram style (vertical bars, temperature axis at bottom).
        counts, bin_edges, patches = ax.hist(temp_clipped, bins=bins, edgecolor='none')
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        normed = (bin_centers - tmin) / max(1e-9, (tmax - tmin))
        normed = np.clip(normed, 0, 1)
        for patch, color_value in zip(patches, normed):
            patch.set_facecolor(cmap(color_value))

        ax.set_facecolor("none")
        fig.patch.set_alpha(0.0)
        if temp_unit == 'F':
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(
                lambda x, _: f"{x * 9.0 / 5.0 + 32.0:.0f}"))
        ax.tick_params(axis='x', labelsize=7)
        ax.yaxis.set_visible(False)
        ax.grid(True, linestyle='--', linewidth=0.3, alpha=0.4)
        fig.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
        canvas.draw()


# MEASUREMENTS CLASSES _____________________________________
class PointMeas:
    def __init__(self, qpoint):
        self.name = ''
        self.visible = True
        self.qpoint = qpoint
        self.ellipse_item = None
        self.text_item = None
        self.temp = 0
        self.all_items = []
        self._scene_scale = (1., 1.)

    def compute_data(self, raw_data, scale_x=None, scale_y=None):
        """Use the same native pixel on creation, refresh and analytics."""
        sx, sy = self._scene_scale
        self._scene_scale = (sx if scale_x is None else float(scale_x),
                             sy if scale_y is None else float(scale_y))
        sx, sy = self._scene_scale
        height, width = raw_data.shape[:2]
        x = int(np.clip(round(self.qpoint.x() * sx), 0, width - 1))
        y = int(np.clip(round(self.qpoint.y() * sy), 0, height - 1))
        self.temp = raw_data[y, x]

    @staticmethod
    def _display_temp(t, unit='C'):
        if unit == 'F':
            return t * 9.0 / 5.0 + 32.0
        return t

    @staticmethod
    def _unit_suffix(unit='C'):
        return '°F' if unit == 'F' else '°C'

    def create_items(self, temp_unit='C'):
        self.ellipse_item = annotation_marker(self.qpoint)

        temp = float(self._display_temp(self.temp, temp_unit))
        suffix = self._unit_suffix(temp_unit)
        self.text_item = AnnotationLabel(f'{temp:.2f}{suffix}', self.qpoint)


class LineMeas:
    def __init__(self, item):
        self.name = ''
        self.visible = True
        self.main_item = item
        self.spot_items = []
        self.text_items = []
        self.coords = []
        self.data_roi = []
        self.sample_points = np.empty((0, 2))
        self._scale_x = self._scale_y = 1.0

        self.tmin = 0
        self.tmax = 0
        self.tmean = 0
        self.tstd = 0

    def compute_data(self, raw_data, scale_x=None, scale_y=None):
        if scale_x is not None:
            self._scale_x = float(scale_x)
        if scale_y is not None:
            self._scale_y = float(scale_y)
        scale_x, scale_y = self._scale_x, self._scale_y
        start_point = self.main_item.line().p1()
        end_point = self.main_item.line().p2()
        P1 = np.array([start_point.x() * scale_x, start_point.y() * scale_y])
        P2 = np.array([end_point.x() * scale_x, end_point.y() * scale_y])

        imageH, imageW = raw_data.shape
        P1X, P1Y = P1
        P2X, P2Y = P2

        # Calculate differences
        dX, dY = P2X - P1X, P2Y - P1Y
        dXa, dYa = np.abs(dX), np.abs(dY)

        # Determine the number of steps
        num_steps = max(1, int(np.maximum(dXa, dYa)))

        # Initialize the buffer
        itbuffer = np.empty((num_steps, 3), dtype=np.float32)
        itbuffer.fill(np.nan)

        # Calculate the points along the line
        if P1X == P2X:  # Vertical line
            itbuffer[:, 0] = P1X
            itbuffer[:, 1] = np.linspace(P1Y, P2Y, num=num_steps, endpoint=False)
        elif P1Y == P2Y:  # Horizontal line
            itbuffer[:, 1] = P1Y
            itbuffer[:, 0] = np.linspace(P1X, P2X, num=num_steps, endpoint=False)
        else:  # Diagonal line
            itbuffer[:, 0] = np.linspace(P1X, P2X, num=num_steps, endpoint=False)
            itbuffer[:, 1] = np.linspace(P1Y, P2Y, num=num_steps, endpoint=False)

        # Remove points outside the image bounds
        valid = (itbuffer[:, 0] >= 0) & (itbuffer[:, 1] >= 0) & (itbuffer[:, 0] < imageW) & (itbuffer[:, 1] < imageH)
        itbuffer = itbuffer[valid]

        # Get intensities from the image
        itbuffer[:, 2] = raw_data[itbuffer[:, 1].astype(int), itbuffer[:, 0].astype(int)]
        self.data_roi = itbuffer[:, 2]
        self.sample_points = itbuffer[:, :2] / np.array([scale_x, scale_y])

    def compute_highlights(self):
        from tools import thermal_tools as tt
        data = np.asarray(self.data_roi)
        finite = data[np.isfinite(data)]
        if finite.size:
            self.tmax = float(finite.max())
            self.tmin = float(finite.min())
            self.tmean = float(finite.mean())
            self.tstd = float(finite.std())
        else:
            self.tmin = self.tmax = self.tmean = self.tstd = float('nan')

        maxima_idx, minima_idx = tt.find_local_extrema(self.data_roi, order=10)
        self.local_maxima = maxima_idx
        self.local_minima = minima_idx

    @staticmethod
    def _display_temp(t, unit='C'):
        if unit == 'F':
            return t * 9.0 / 5.0 + 32.0
        return t

    @staticmethod
    def _unit_suffix(unit='C'):
        return '°F' if unit == 'F' else '°C'

    def create_items(self, temp_unit='C'):
        self.spot_items.clear()
        self.text_items.clear()

        start_point = self.main_item.line().p1()
        end_point = self.main_item.line().p2()

        P1 = np.array([start_point.x(), start_point.y()])
        P2 = np.array([end_point.x(), end_point.y()])
        num_points = len(self.data_roi)

        points = self.sample_points if len(self.sample_points) == num_points else np.column_stack((
            np.linspace(P1[0], P2[0], num_points, endpoint=False),
            np.linspace(P1[1], P2[1], num_points, endpoint=False)))

        suffix = self._unit_suffix(temp_unit)
        for i, idx in enumerate(np.concatenate((self.local_maxima, self.local_minima))):
            x, y = points[idx]
            temp = self._display_temp(self.data_roi[idx], temp_unit)
            temp_str = f"{temp:.2f}{suffix}"

            anchor = QPointF(x, y)
            ellipse = annotation_marker(anchor)
            text = AnnotationLabel(temp_str, anchor, placement='above' if i % 2 == 0 else 'below')

            self.spot_items.append(ellipse)
            self.text_items.append(text)


class PolylineMeas(LineMeas):
    """An open, piecewise linear profile sampled in native thermal coordinates."""
    def __init__(self, item, vertices):
        super().__init__(item)
        self.vertices = [QPointF(point) for point in vertices]
        self._scale_x = self._scale_y = 1.0
        self.sample_points = np.empty((0, 2))
        self.sample_distances = np.empty(0)
        self.vertex_indices = np.empty(0, dtype=int)
        self.raw_vertices = np.empty((0, 2))
        self.vertex_distances = np.empty(0)
        self.total_length = 0.0
        self.vertex_count = len(self.vertices)

    def compute_data(self, raw_data, scale_x=None, scale_y=None):
        if raw_data is None or raw_data.ndim != 2 or not raw_data.size:
            raise ValueError('No thermal data is available for this polyline')
        if scale_x is not None:
            self._scale_x = float(scale_x)
        if scale_y is not None:
            self._scale_y = float(scale_y)
        scale = np.array([self._scale_x, self._scale_y])
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError('Invalid scene-to-thermal scale')
        scene_vertices = np.array([[point.x(), point.y()] for point in self.vertices], dtype=float)
        if len(scene_vertices) < 2 or not np.all(np.isfinite(scene_vertices)):
            raise ValueError('A polyline needs at least two valid vertices')
        raw_vertices = scene_vertices * scale
        height, width = raw_data.shape
        if (np.any(raw_vertices < 0) or np.any(raw_vertices[:, 0] >= width)
                or np.any(raw_vertices[:, 1] >= height)):
            raise ValueError('Polyline vertices must be inside the thermal image')
        lengths = np.linalg.norm(np.diff(raw_vertices, axis=0), axis=1)
        if np.any(lengths <= 1e-8):
            raise ValueError('Consecutive polyline vertices must be different')
        self.raw_vertices = raw_vertices
        self.vertex_distances = np.r_[0., np.cumsum(lengths)]
        self.total_length = float(self.vertex_distances[-1])
        point_parts, distance_parts, indices = [], [], [0]
        sample_count = 0
        for segment, length in enumerate(lengths):
            # Include every endpoint exactly once, with <= 1 native IR pixel
            # between samples. No shortcut is taken across a bend.
            intervals = max(1, int(np.ceil(length)))
            fractions = np.linspace(0., 1., intervals + 1)
            if segment:
                fractions = fractions[1:]
            points = (scene_vertices[segment] + fractions[:, None]
                      * (scene_vertices[segment + 1] - scene_vertices[segment]))
            point_parts.append(points)
            distance_parts.append(self.vertex_distances[segment] + fractions * length)
            sample_count += len(points)
            indices.append(sample_count - 1)
        self.sample_points = np.concatenate(point_parts)
        self.sample_distances = np.concatenate(distance_parts)
        self.vertex_indices = np.array(indices, dtype=int)
        raw_points = self.sample_points * scale
        xs = np.clip(np.rint(raw_points[:, 0]).astype(int), 0, width - 1)
        ys = np.clip(np.rint(raw_points[:, 1]).astype(int), 0, height - 1)
        self.data_roi = np.asarray(raw_data[ys, xs], dtype=float)
        # Orthomosaics may contain NoData pixels. Preserve gaps in the plot,
        # but never let NaN/Inf poison the measurement statistics.
        self.data_roi[~np.isfinite(self.data_roi)] = np.nan
        if not np.any(np.isfinite(self.data_roi)):
            raise ValueError('The polyline contains no valid temperature samples')

    def compute_highlights(self):
        super().compute_highlights()

    def create_items(self, temp_unit='C'):
        self.spot_items.clear()
        self.text_items.clear()
        configure_annotation_item(self.main_item)

        def marker(point, label, radius):
            ellipse = annotation_marker(point, radius)
            text = AnnotationLabel(label, point, vertex=radius == 4)
            self.spot_items.append(ellipse)
            self.text_items.append(text)

        for number, point in enumerate(self.vertices, 1):
            marker(point, f'P{number}', 4)
        vertex_samples = set(self.vertex_indices)
        for index in np.concatenate((self.local_maxima, self.local_minima)):
            if index in vertex_samples:
                continue
            x, y = self.sample_points[index]
            temp = self._display_temp(self.data_roi[index], temp_unit)
            marker(QPointF(x, y), f'{temp:.2f}{self._unit_suffix(temp_unit)}', 2)


class RectMeas:
    def __init__(self, item):
        self.name = ''
        self.visible = True
        self.main_item = item
        self.ellipse_items = []
        self.text_items = []
        self.coords = []
        self.data_roi = []
        self.th_norm = []
        self.roi_rgb = None
        self.has_rgb = True

        self.tmin = 0
        self.tmax = 0

    def get_coord_from_item(self, QGraphicsRect):
        self.rect = QGraphicsRect
        rect = QGraphicsRect.rect()
        coord = [rect.topLeft(), rect.bottomRight()]

        return coord

    def compute_temp_data(self, coords, raw_data):
        sx, sy = getattr(self, '_scene_scale', (1., 1.))
        p1 = QPointF(coords[0].x() * sx, coords[0].y() * sy)
        p2 = QPointF(coords[1].x() * sx, coords[1].y() * sy)

        x1, y1, x2, y2 = self._normalized_clipped_rect(p1, p2, raw_data.shape[1], raw_data.shape[0])
        self._raw_roi_origin = x1, y1

        # crop data to last rectangle
        if x2 <= x1 or y2 <= y1:
            self.data_roi = np.empty((0, 0), dtype=raw_data.dtype)
            return
        self.data_roi = raw_data[y1:y2, x1:x2].copy()

    @staticmethod
    def _normalized_clipped_rect(p1, p2, width, height):
        x1 = int(min(p1.x(), p2.x()))
        y1 = int(min(p1.y(), p2.y()))
        x2 = int(max(p1.x(), p2.x()))
        y2 = int(max(p1.y(), p2.y()))

        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))
        return x1, y1, x2, y2

    def compute_data(self, coords, raw_data, rgb_path, ir_path):
        self.roi_rgb = None
        p1 = coords[0]
        p2 = coords[1]

        cv_ir = ir_path if isinstance(ir_path, np.ndarray) else cv_read_all_path(ir_path)
        if cv_ir is None or cv_ir.size == 0:
            return np.empty((0, 0, 3), dtype=np.uint8), None
        h_ir, w_ir = cv_ir.shape[:2]

        raw_h, raw_w = raw_data.shape[:2]
        sx = float(raw_w) / float(max(1, w_ir))
        sy = float(raw_h) / float(max(1, h_ir))
        self._scene_scale = sx, sy
        p1_raw = QPointF(p1.x() * sx, p1.y() * sy)
        p2_raw = QPointF(p2.x() * sx, p2.y() * sy)
        x1, y1, x2, y2 = self._normalized_clipped_rect(p1_raw, p2_raw, raw_w, raw_h)
        self._raw_roi_origin = x1, y1

        # crop thermal raw ROI
        if x2 <= x1 or y2 <= y1:
            self.data_roi = np.empty((0, 0), dtype=raw_data.dtype)
            return np.empty((0, 0, 3), dtype=np.uint8), None
        self.data_roi = raw_data[y1:y2, x1:x2].copy()

        ir_x1, ir_y1, ir_x2, ir_y2 = self._normalized_clipped_rect(p1, p2, w_ir, h_ir)
        roi_ir = cv_ir[ir_y1:ir_y2, ir_x1:ir_x2]

        p1 = (p1.x(), p1.y())
        p2 = (p2.x(), p2.y())

        if self.has_rgb:
            if not isinstance(rgb_path, np.ndarray) and (not rgb_path or not os.path.isabs(rgb_path) or not os.path.exists(rgb_path)):
                roi_rgb = np.empty((0, 0, 3), dtype=np.uint8)
                return roi_ir, roi_rgb
            cv_rgb = rgb_path if isinstance(rgb_path, np.ndarray) else cv_read_all_path(rgb_path)
            if cv_rgb is None or cv_rgb.size == 0:
                roi_rgb = np.empty((0, 0, 3), dtype=np.uint8)
                return roi_ir, roi_rgb
            h_rgb, w_rgb = cv_rgb.shape[:2]
            scale_x = w_rgb / w_ir
            scale_y = h_rgb / h_ir
            rgb_x1, rgb_y1, rgb_x2, rgb_y2 = self._normalized_clipped_rect(
                QPointF(p1[0] * scale_x, p1[1] * scale_y),
                QPointF(p2[0] * scale_x, p2[1] * scale_y),
                w_rgb,
                h_rgb
            )
            # Keep only the selected native-resolution area on the annotation;
            # a NumPy view would retain the entire large RGB crop in memory.
            roi_rgb = cv_rgb[rgb_y1:rgb_y2, rgb_x1:rgb_x2].copy()
        else:
            roi_rgb = None

        self.roi_rgb = roi_rgb
        return roi_ir, roi_rgb

    @staticmethod
    def _display_temp(t, unit='C'):
        if unit == 'F':
            return t * 9.0 / 5.0 + 32.0
        return t

    @staticmethod
    def _unit_suffix(unit='C'):
        return '°F' if unit == 'F' else '°C'

    def compute_highlights(self, temp_unit='C'):
        data = np.asarray(self.data_roi, dtype=np.float32)
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            self.tmin = 0.0
            self.tmax = 0.0
            self.tmean = 0.0
            self.tstd = 0.0
        else:
            self.tmax = float(np.max(finite))
            self.tmin = float(np.min(finite))
            self.tmean = float(np.mean(finite))
            self.tstd = float(np.std(finite))

        self.area = self.data_roi.shape[0] * self.data_roi.shape[1]

        # normalized data
        denom = self.tmax - self.tmin
        if denom <= 0:
            self.th_norm = np.zeros_like(data, dtype=np.float32)
        else:
            self.th_norm = (data - self.tmin) / denom

        suffix = self._unit_suffix(temp_unit)
        highlights = [
            ['Size [pxl²]', self.area],
            [f'Max. Temp. [{suffix}]', str(self._display_temp(self.tmax, temp_unit))],
            [f'Min. Temp. [{suffix}]', str(self._display_temp(self.tmin, temp_unit))],
            [f'Average Temp. [{suffix}]', str(self._display_temp(self.tmean, temp_unit))],
            [f'Std. Dev. Temp. [{suffix}]', str(self.tstd * (1.8 if temp_unit == 'F' else 1))]
        ]
        return highlights

    def create_items(self, temp_unit='C'):
        initial_coords = self.get_coord_from_item(self.main_item)
        self.ellipse_items.clear()
        self.text_items.clear()
        top_left = initial_coords[0]
        x_t_l = top_left.x()
        y_t_l = top_left.y()
        # find location of minima
        # Statistics may be float32 while an orthomosaic uses float64. Looking
        # up extrema by exact equality can miss them and produce None coordinates.
        data = np.asarray(self.data_roi)
        finite = np.isfinite(data)
        if not finite.any():
            return
        min_index = np.unravel_index(np.argmin(np.where(finite, data, np.inf)), data.shape)
        max_index = np.unravel_index(np.argmax(np.where(finite, data, -np.inf)), data.shape)
        sx, sy = getattr(self, '_scene_scale', (1., 1.))
        origin_x, origin_y = getattr(self, '_raw_roi_origin', (x_t_l * sx, y_t_l * sy))
        offset = getattr(self, '_sample_center_offset', 0.)
        xmin, ymin = (min_index[1] + origin_x + offset) / sx, (min_index[0] + origin_y + offset) / sy
        xmax, ymax = (max_index[1] + origin_x + offset) / sx, (max_index[0] + origin_y + offset) / sy

        suffix = self._unit_suffix(temp_unit)
        temp_min = str(round(self._display_temp(self.tmin, temp_unit), 2)) + suffix
        temp_max = str(round(self._display_temp(self.tmax, temp_unit), 2)) + suffix

        self.create_labelled_point(xmin, ymin, temp_min)
        self.create_labelled_point(xmax, ymax, temp_max)

    def create_labelled_point(self, x, y, string):
        qpoint = QPointF(x, y)
        ellipse_item = annotation_marker(qpoint)
        text_item = AnnotationLabel(string, qpoint)

        self.text_items.append(text_item)
        self.ellipse_items.append(ellipse_item)


class PolygonMeas(RectMeas):
    """A closed area with exact native temperatures and a reusable region mask."""
    def __init__(self, item, vertices):
        super().__init__(item)
        from tools.polygon_geometry import validate_polygon
        points = validate_polygon([[point.x(), point.y()] for point in vertices])
        self.vertices = [QPointF(*point) for point in points]
        self.vertex_count = len(self.vertices)
        path = QPainterPath(self.vertices[0])
        for point in self.vertices[1:]:
            path.lineTo(point)
        path.closeSubpath()
        self.main_item.setPath(path)
        self.main_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self.region_mask = np.empty((0, 0), dtype=bool)
        self._scene_scale = (1., 1.)
        self._sample_center_offset = .5

    def get_coord_from_item(self, item):
        points = np.array([[point.x(), point.y()] for point in self.vertices])
        return [QPointF(*points.min(axis=0)), QPointF(*points.max(axis=0))]

    def compute_temp_data(self, coords, raw_data):
        from tools.polygon_geometry import polygon_roi
        if raw_data is None or raw_data.ndim != 2 or not raw_data.size:
            raise ValueError('No thermal data is available for this polygon')
        scale = np.asarray(self._scene_scale, dtype=float)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError('Invalid scene-to-thermal scale')
        points = np.array([[point.x(), point.y()] for point in self.vertices]) * scale
        bounds, mask = polygon_roi(points, raw_data.shape[1], raw_data.shape[0])
        x1, y1, x2, y2 = bounds
        if not mask.any():
            raise ValueError('The polygon contains no measurement pixels; draw a larger area')
        data = raw_data[y1:y2, x1:x2].astype(np.result_type(raw_data.dtype, np.float32), copy=True)
        data[~mask | ~np.isfinite(data)] = np.nan
        if not np.isfinite(data).any():
            raise ValueError('The polygon contains no valid temperature samples')
        self._raw_roi_origin = (x1, y1)
        self.region_mask, self.data_roi = mask, data

    def crop_pixels(self, pixels, scene_size):
        """Native RGB/IR bounding crop with transparent pixels outside the area."""
        from tools.polygon_geometry import polygon_roi
        height, width = pixels.shape[:2]
        points = np.array([[point.x(), point.y()] for point in self.vertices]) * [width / scene_size[0], height / scene_size[1]]
        (x1, y1, x2, y2), mask = polygon_roi(points, width, height)
        crop = pixels[y1:y2, x1:x2]
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGRA)
        elif crop.shape[2] == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
        else:
            crop = crop.copy()
        crop[~mask, 3] = 0
        return crop

    def compute_data(self, coords, raw_data, rgb_path, ir_path):
        if raw_data is None or raw_data.ndim != 2 or not raw_data.size:
            raise ValueError('No thermal data is available for this polygon')
        pixels = ir_path if isinstance(ir_path, np.ndarray) else cv_read_all_path(ir_path)
        if pixels is None or not pixels.size:
            raise ValueError('No thermal preview is available for this polygon')
        height, width = pixels.shape[:2]
        self._scene_scale = (raw_data.shape[1] / width, raw_data.shape[0] / height)
        self.compute_temp_data(coords, raw_data)
        self.roi_rgb = None
        if self.has_rgb:
            rgb = rgb_path if isinstance(rgb_path, np.ndarray) else cv_read_all_path(rgb_path) if rgb_path else None
            if rgb is not None and rgb.size:
                self.roi_rgb = self.crop_pixels(rgb, (width, height))
        return self.crop_pixels(pixels, (width, height)), self.roi_rgb

    def compute_highlights(self, temp_unit='C'):
        highlights = super().compute_highlights(temp_unit)
        self.area = int(np.count_nonzero(self.region_mask))
        highlights[0][1] = self.area
        return [['Vertices', self.vertex_count], *highlights,
                ['Valid temperature pixels', int(np.count_nonzero(np.isfinite(self.data_roi)))]]

    def create_items(self, temp_unit='C'):
        super().create_items(temp_unit)
        configure_annotation_item(self.main_item)
        for number, point in enumerate(self.vertices, 1):
            self.ellipse_items.append(annotation_marker(point, 4))
            self.text_items.append(AnnotationLabel(f'P{number}', point, vertex=True))


class SmartSegMeas(PolygonMeas):
    """SAM2-derived polygon with an authoritative native thermal mask."""
    def __init__(self, path_item, vertices):
        super().__init__(path_item, vertices)
        self.segmentation_mask = np.empty((0, 0), dtype=bool)
        self.segmentation_origin = (0, 0)
        self.segmentation_shape = (0, 0)
        self.segmentation_metadata = {}

    def compute_temp_data(self, coords, raw_data):
        mask = np.asarray(self.segmentation_mask, dtype=bool)
        if raw_data is None or tuple(raw_data.shape) != tuple(self.segmentation_shape):
            raise ValueError('Segmentation mask and native thermal dimensions differ')
        x, y = map(int, self.segmentation_origin)
        height, width = mask.shape
        if not mask.any() or x < 0 or y < 0 or x + width > raw_data.shape[1] or y + height > raw_data.shape[0]:
            raise ValueError('Invalid segmentation mask bounds')
        data = raw_data[y:y + height, x:x + width].astype(np.result_type(raw_data.dtype, np.float32), copy=True)
        data[~mask | ~np.isfinite(data)] = np.nan
        if not np.isfinite(data).any():
            raise ValueError('The segmented object contains no valid temperatures')
        self._raw_roi_origin = (x, y)
        self.region_mask, self.data_roi = mask, data

    def crop_pixels(self, pixels, scene_size):
        # RGB passed here is the full-resolution aligned crop, on the IR grid.
        height, width = pixels.shape[:2]
        ih, iw = self.segmentation_shape
        x, y = self.segmentation_origin
        mh, mw = self.segmentation_mask.shape
        x1, y1 = int(np.floor(x * width / iw)), int(np.floor(y * height / ih))
        x2, y2 = min(width, int(np.ceil((x + mw) * width / iw))), min(height, int(np.ceil((y + mh) * height / ih)))
        crop = pixels[y1:y2, x1:x2]
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGRA)
        elif crop.shape[2] == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
        else:
            crop = crop.copy()
        xx, yy = np.meshgrid((np.arange(x1, x2) + .5) * iw / width - .5 - x,
                             (np.arange(y1, y2) + .5) * ih / height - .5 - y)
        mask = cv2.remap(self.segmentation_mask.astype(np.uint8), xx.astype(np.float32), yy.astype(np.float32),
                         cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        crop[mask == 0, 3] = 0
        return crop

    def create_items(self, temp_unit='C'):
        # Hundreds of contour vertices are useful geometry, not temperature labels.
        RectMeas.create_items(self, temp_unit)
        configure_annotation_item(self.main_item)

    def compute_highlights(self, temp_unit='C'):
        return [['Segmentation source', self.segmentation_metadata.get('source', 'SAM2')],
                *super().compute_highlights(temp_unit)]


# CROP OPS __________________________________________________
def get_corresponding_crop_rectangle(p1, p2, scale):
    # Scale the coordinates of p1 and p2 to the larger image size
    p1_large = (int(p1[0] * scale), int(p1[1] * scale))
    p2_large = (int(p2[0] * scale), int(p2[1] * scale))

    # Calculate the top-left and bottom-right coordinates of the crop rectangle
    crop_tl = (min(p1_large[0], p2_large[0]), min(p1_large[1], p2_large[1]))
    crop_br = (max(p1_large[0], p2_large[0]), max(p1_large[1], p2_large[1]))

    # print(p1, p2, crop_tl, crop_br)

    return crop_tl, crop_br
