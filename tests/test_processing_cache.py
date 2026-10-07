import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import sys
import types
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event, get_ident
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from PyQt6.QtCore import QPointF, QRectF, QSignalBlocker, QTimer
from PyQt6.QtWidgets import QApplication, QGraphicsRectItem, QDialog

logger = types.ModuleType('utils.logger')
for name in ('info', 'error', 'debug', 'warning'):
    setattr(logger, name, lambda *args, **kwargs: None)
sys.modules.setdefault('utils.logger', logger)

from tools.processing_cache import ProcessingCache, file_signature
from tools.core import ProcessedIm, OrthoProcessedIm, RectMeas, CameraUndistorter, extract_raw_data
from tools import thermal_tools as tt
from utils.background import LatestJobRunner
from main import DroneIrWindow
from gui.dialogs import Meas3dDialog
from gui.widgets import DualViewer


def image(cache, path='image.JPG', rgb=''):
    model = types.SimpleNamespace(zoom=2, x_offset=0, y_offset=0, dim_undis_ir=(80, 60), name='M3T')
    result = ProcessedIm(path, rgb, rgb, None, model, delayed_compute=True, processing_cache=cache)
    result._exif = Image.Exif()
    return result


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = ProcessingCache(memory_limit=256)
        self.addCleanup(self.cache.close)

    def test_byte_lru_eviction_and_readonly_arrays(self):
        first = self.cache.put('a', np.ones(100, np.uint8))
        self.cache.put('b', np.ones(100, np.uint8))
        self.assertIs(self.cache.get('a'), first)
        self.cache.put('c', np.ones(100, np.uint8))
        self.assertIsNone(self.cache.get('b'))
        self.assertLessEqual(self.cache.memory_bytes, 256)
        self.assertFalse(first.flags.writeable)
        np.testing.assert_array_equal(first, np.ones(100))  # evicted consumers remain valid
        self.cache.put('oversize', np.ones(1000, np.uint8))
        self.assertIsNone(self.cache.get('oversize'))
        self.assertLessEqual(self.cache.memory_bytes, 256)

    def test_single_flight_concurrent_nested_and_failed_generation(self):
        calls = []
        def create():
            calls.append(True)
            time.sleep(.02)
            return self.cache.get_or_create('dependent-map', lambda: np.ones(12, np.uint8))
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: self.cache.get_or_create('raw', create), range(4)))
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(value is results[0] for value in results))
        with self.assertRaises(ValueError):
            self.cache.get_or_create('failed', lambda: (_ for _ in ()).throw(ValueError('bad SDK')))
        self.assertEqual(self.cache.get_or_create('failed', lambda: np.ones(3, np.uint8)).size, 3)

    def test_lazy_file_bridge_lossless_cleanup_and_failed_write(self):
        pixels = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
        self.cache.put('pixels', pixels)
        self.assertIsNone(self.cache._directory)
        path = self.cache.materialize('pixels', pixels)
        np.testing.assert_array_equal(tt.cv_read_all_path(path), pixels)
        self.assertEqual(self.cache.materialize('pixels', pixels), path)
        with patch('cv2.imencode', return_value=(False, None)):
            with self.assertRaises(ValueError):
                self.cache.materialize('bad', pixels)
        self.cache.close()
        self.assertFalse(Path(path).exists())
        with self.assertRaises(RuntimeError):
            self.cache.get_or_create('late', lambda: pixels)

    def test_source_fingerprint_detects_edits_and_unicode(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'roof é &.png')
            Image.new('RGB', (20, 12)).save(path)
            first = file_signature(path)
            Image.new('RGB', (30, 12)).save(path)
            self.assertNotEqual(first, file_signature(path))

    def test_raw_cache_reuses_params_and_preserves_manual_range(self):
        self.cache.memory_limit = 4096
        sample = image(self.cache)
        raw = np.arange(80, dtype=np.float32).reshape(8, 10)
        with patch('tools.core.extract_raw_data', return_value=(raw, raw.copy())) as extract:
            sample.ensure_data_loaded()
            self.assertFalse(getattr(sample, '_measurement_data_dirty', False))
            sample.tmin_shown, sample.tmax_shown = 12, 34
            sample.release_data()
            sample.ensure_data_loaded(reset_shown_values=False)
            self.assertEqual(extract.call_count, 1)
            self.assertEqual((sample.tmin_shown, sample.tmax_shown), (12, 34))
            changed = {**sample.thermal_param, 'emissivity': .8}
            sample.update_data_from_param(changed, reset_shown_values=False)
            self.assertEqual(extract.call_count, 2)
            self.assertTrue(sample._measurement_data_dirty)
            sample.release_data()
            sample.ensure_data_loaded(reset_shown_values=False)
            self.assertEqual(extract.call_count, 2)

    def test_failed_raw_update_is_transactional(self):
        self.cache.memory_limit = 4096
        sample = image(self.cache)
        raw = np.ones((8, 10), np.float32)
        with patch('tools.core.extract_raw_data', return_value=(raw, raw.copy())):
            sample.ensure_data_loaded()
        params, before = dict(sample.thermal_param), sample.raw_data
        with patch('tools.core.extract_raw_data', side_effect=ValueError('bad data')):
            with self.assertRaises(ValueError):
                sample.update_data_from_param({**params, 'emissivity': .7})
        self.assertEqual(sample.thermal_param, params)
        self.assertIs(sample.raw_data, before)
        self.assertFalse(getattr(sample, '_measurement_data_dirty', False))

    def test_sdk_temp_output_never_overwrites_existing_source_raw(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, 'thermal.JPG')
            source.touch()
            existing = source.with_suffix('.raw')
            existing.write_bytes(b'preserve user data')
            outputs = []
            def sdk(_source, output, **kwargs):
                outputs.append(Path(output))
                np.ones((512, 640), '<f4').tofile(output)
            undistorter = types.SimpleNamespace(undis=lambda data: (data.copy(), (640, 512)))
            with patch('tools.core.read_dji_image', side_effect=sdk):
                raw, _ = extract_raw_data({}, str(source), undistorter)
            self.assertEqual(raw.shape, (512, 640))
            self.assertNotEqual(outputs[0].parent, source.parent)
            self.assertFalse(outputs[0].exists())
            self.assertEqual(existing.read_bytes(), b'preserve user data')

    def test_ram_rgb_crop_is_native_cached_and_does_not_write_files(self):
        self.cache.memory_limit = 100000
        source = np.arange(160 * 240 * 3, dtype=np.uint8).reshape(160, 240, 3)
        sample = image(self.cache, rgb='source.jpg')
        with patch.object(tt, 'read_rgb_for_export', return_value=source) as read, \
             patch.object(tt, 'cv_write_all_path', side_effect=AssertionError('No preview files')):
            first = tt.full_rgb_crop(sample)
            second = tt.full_rgb_crop(sample)
            self.assertIs(first, second)
            self.assertEqual(read.call_count, 1)
            self.assertTrue(first.flags.owndata)
            self.assertIsNone(self.cache._directory)
            sample.x_offset += 1
            self.assertIsNot(tt.full_rgb_crop(sample), first)
            self.assertEqual(read.call_count, 2)
            sample.correct_rgb_distortion = True
            tt.full_rgb_crop(sample)
            self.assertEqual(read.call_count, 3)

    def test_render_and_export_pixels_match_for_all_postprocessors_and_flat_range(self):
        self.cache.memory_limit = 100000
        sample = image(self.cache)
        sample.raw_data = sample.raw_data_undis = np.linspace(10, 50, 80 * 60, dtype=np.float32).reshape(60, 80)
        sample.has_data = True
        sample.tmin_shown, sample.tmax_shown = 10, 50
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, 'thermal.JPG')
            Image.new('RGB', (80, 60)).save(source)
            sample.path = str(source)
            sample._exif = None
            for mode in ('none', 'smooth', 'sharpen', 'sharpen strong', 'denoise - light', 'sharpen + denoise',
                         'edge (simple)', 'contours', 'contours blended', 'contours soft'):
                with self.subTest(mode=mode):
                    sample.post_process, sample.n_colors = mode, 8
                    ram = tt.thermal_preview_array(sample)
                    destination = str(Path(folder, mode + '.PNG'))
                    tt.process_raw_data(sample, destination)
                    np.testing.assert_array_equal(ram, tt.cv_read_all_path(destination))
            sample.tmax_shown = sample.tmin_shown
            self.assertTrue(np.isfinite(tt.thermal_preview_array(sample)).all())

    def test_rectangle_from_arrays_keeps_exact_native_rois_without_parent_pinning(self):
        annotation = RectMeas(None)
        raw = np.arange(60 * 80, dtype=np.float32).reshape(60, 80)
        rgb = np.ones((300, 400, 3), np.uint8)
        with patch('tools.core.cv_read_all_path', side_effect=AssertionError('No disk decode')):
            _, roi = annotation.compute_data([QPointF(10, 12), QPointF(30, 32)], raw, rgb,
                                             np.zeros((60, 80, 3), np.uint8))
        self.assertEqual(roi.shape, (100, 100, 3))
        self.assertTrue(roi.flags.owndata)
        self.assertTrue(annotation.data_roi.flags.owndata)
        np.testing.assert_array_equal(annotation.data_roi, raw[12:32, 10:30])

    def test_scaled_rectangle_stats_and_markers_share_same_native_coordinates(self):
        annotation = RectMeas(QGraphicsRectItem(QRectF(5, 6, 10, 10)))
        annotation.has_rgb = False
        raw = np.arange(60 * 80, dtype=np.float32).reshape(60, 80)
        annotation.compute_data([QPointF(5, 6), QPointF(15, 16)], raw, '', np.zeros((30, 40, 3), np.uint8))
        np.testing.assert_array_equal(annotation.data_roi, raw[12:32, 10:30])
        annotation.compute_temp_data([QPointF(5, 6), QPointF(15, 16)], raw + 1)
        np.testing.assert_array_equal(annotation.data_roi, raw[12:32, 10:30] + 1)

    def test_lens_remap_matches_opencv_and_is_reused_across_frames(self):
        self.cache.memory_limit = 8 * 1024 ** 2
        camera = CameraUndistorter('resources/other/cam_calib_m5t_opencv.xml')
        camera.processing_cache = self.cache
        source = np.linspace(10, 50, 80 * 64, dtype=np.float32).reshape(64, 80)
        matrix = camera.camera_matrix_for_size(80, 64)
        new, (x, y, w, h) = cv2.getOptimalNewCameraMatrix(matrix, camera.d, (80, 64), 1, (80, 64))
        expected = cv2.undistort(source, matrix, camera.d, None, new)[y:y+h, x:x+w]
        with patch('cv2.initUndistortRectifyMap', wraps=cv2.initUndistortRectifyMap) as maps:
            actual, _ = camera.undis(source)
            camera.undis(source + 1)
        self.assertEqual(maps.call_count, 1)
        np.testing.assert_array_equal(actual, expected)

    def test_orthomosaic_matrix_is_preserved_when_releasing_derived_data(self):
        raw = np.ones((20, 30), np.float32)
        ortho = OrthoProcessedIm('matrix.tiff', '', raw)
        ortho.release_data()
        ortho.ensure_data_loaded()
        self.assertIs(ortho.raw_data, raw)


class BackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait(self, condition, timeout=3):
        deadline = time.perf_counter() + timeout
        while not condition() and time.perf_counter() < deadline:
            self.app.processEvents()
            time.sleep(.001)
        self.assertTrue(condition())

    def test_latest_only_and_ui_heartbeat_while_worker_blocked(self):
        runner = LatestJobRunner()
        started, release, accepted = Event(), Event(), []
        ticks = []
        timer = QTimer()
        timer.setInterval(1)
        timer.timeout.connect(lambda: ticks.append(True))
        timer.start()
        def slow():
            started.set()
            release.wait(2)
            return 'old'
        runner.submit(slow, accepted.append)
        self.assertTrue(started.wait(1))
        try:
            for value in ('dropped', 'latest'):
                runner.submit(lambda value=value: value, accepted.append)
            # Windows timers have coarser granularity than their requested
            # interval. Wait for actual heartbeats, not a 16 ms wall-clock guess.
            self.wait(lambda: len(ticks) >= 3, timeout=1)
            release.set()
            self.wait(lambda: accepted == ['latest'])
        finally:
            release.set()
            timer.stop()
            runner.pool.waitForDone()

    def test_reset_discards_late_result_and_reports_errors(self):
        runner, results, errors = LatestJobRunner(), [], []
        runner.submit(lambda: 1, results.append)
        runner.invalidate()
        runner.pool.waitForDone()
        self.app.processEvents()
        self.assertEqual(results, [])
        runner.submit(lambda: (_ for _ in ()).throw(ValueError('failed')), results.append, errors.append)
        self.wait(lambda: len(errors) == 1)
        self.assertIsInstance(errors[0], ValueError)

    def test_result_commit_failure_is_reported_and_does_not_stall_runner(self):
        runner, results, errors = LatestJobRunner(), [], []
        def reject(value):
            raise ValueError('cannot display result')
        runner.submit(lambda: 1, reject, errors.append)
        self.wait(lambda: len(errors) == 1)
        self.assertIsInstance(errors[0], ValueError)
        runner.submit(lambda: 2, results.append)
        self.wait(lambda: results == [2])

    def test_image_navigation_keeps_old_owner_until_background_load_and_releases_previous(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        cache = ProcessingCache()
        images = [image(cache, 'first.JPG'), image(cache, 'second.JPG')]
        window.images, window.work_image, window.n_imgs = images, images[0], 2
        window._populate_picture_navigation()
        window.lineEdit_min_temp.setText('0')
        window.lineEdit_max_temp.setText('10')
        threads = []
        raw = np.ones((60, 80), np.float32)
        def extract(*args):
            threads.append(get_ident())
            time.sleep(.03)
            return raw.copy(), raw.copy()
        with patch('tools.core.extract_raw_data', side_effect=extract), patch.object(window, 'update_img_preview'), \
                patch('main.QMessageBox.warning') as warning:
            images[0].ensure_data_loaded()
            threads.clear()
            window.update_img_to_preview('plus')
            self.assertIs(window.work_image, images[0])
            self.wait(lambda: window.work_image is images[1] or warning.called)
            warning.assert_not_called()
            self.assertTrue(all(thread != get_ident() for thread in threads))
            self.assertFalse(images[0].has_data)
            window.update_img_to_preview('minus')
            self.wait(lambda: window.work_image is images[0])
            self.assertEqual(len(threads), 1)  # switch back reuses raw cache

    def test_area_surface_is_bounded_without_reducing_measurement_precision(self):
        raw = np.arange(300 * 400, dtype=np.float32).reshape(300, 400)
        annotation = RectMeas(QGraphicsRectItem(QRectF(0, 0, 400, 300)))
        annotation.data_roi = raw.copy()
        dialog = Meas3dDialog(annotation)
        self.addCleanup(dialog.close)
        dialog.surface_from_image_matplot('inferno', 256, 'c', 'c')
        self.assertLessEqual(max(dialog.data.shape), 48)
        self.assertEqual(annotation.data_roi.size, 120000)
        self.assertEqual(annotation.area, 120000)

    def test_area_fahrenheit_values_and_std_are_correct_without_changing_raw(self):
        raw = np.array([[10, 20], [20, 30]], np.float32)
        annotation = RectMeas(QGraphicsRectItem(QRectF(0, 0, 2, 2)))
        annotation.data_roi = raw
        dialog = Meas3dDialog(annotation, temp_unit='F')
        self.addCleanup(dialog.close)
        np.testing.assert_array_equal(dialog.data, raw * 1.8 + 32)
        self.assertAlmostEqual(float(annotation.compute_highlights('F')[-1][1]), float(raw.std()) * 1.8)
        np.testing.assert_array_equal(annotation.data_roi, raw)

    def test_array_display_preserves_transparency(self):
        bgra = np.full((4, 5, 4), 100, np.uint8)
        bgra[:, :, 3] = 0
        rendered = DualViewer._load_display_image(bgra)
        self.assertEqual(rendered.pixelColor(1, 1).alpha(), 0)

    def test_preview_path_bridge_prepares_ir_even_if_current_view_is_rgb(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        cache = ProcessingCache()
        sample = image(cache)
        raw = np.ones((60, 80), np.float32)
        sample.raw_data = sample.raw_data_undis = raw
        sample.has_data = True
        sample.tmin_shown, sample.tmax_shown = 0, 10
        window.images, window.work_image = [sample], sample
        self.assertIsNone(window._preview_buffer)
        path = window._ensure_current_preview_file()
        self.assertTrue(Path(path).is_file())
        np.testing.assert_array_equal(tt.cv_read_all_path(path), tt.thermal_preview_array(sample))


if __name__ == '__main__':
    unittest.main()
