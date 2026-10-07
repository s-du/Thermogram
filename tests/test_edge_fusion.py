import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
logger = types.ModuleType('utils.logger')
for name in ('info', 'error', 'debug', 'warning'):
    setattr(logger, name, lambda *_args, **_kwargs: None)
sys.modules.setdefault('utils.logger', logger)

import cv2
import numpy as np
from PIL import Image
from PyQt6 import uic
from PyQt6.QtCore import QThreadPool
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QGraphicsScene
from PyQt6.QtWidgets import QApplication

from tools import thermal_tools as tt
from tools.core import CameraUndistorter
from tools import edge_fusion as ef
from utils.ui import ImageGraphicsView
from utils.comparison_view import BeforeAfterImageView
from gui.edge_fusion_dialog import EdgeFusionDialog, preview_image, save_workshop_image


RUNTIME = Path(__file__).parent / '_runtime'


def sample_data():
    raw = np.linspace(10, 50, 48 * 64, dtype=np.float32).reshape(48, 64)
    rgb = np.zeros((192, 256, 3), dtype=np.uint8)
    cv2.rectangle(rgb, (40, 25), (190, 160), (140, 230, 250), 3)
    cv2.line(rgb, (10, 30), (210, 150), (90, 200, 40), 2)
    return raw, rgb


def sample_image(raw):
    return types.SimpleNamespace(
        raw_data_undis=raw, raw_data=raw, colormap='inferno', n_colors=256,
        tmin_shown=10., tmax_shown=50., user_lim_col_low='c', user_lim_col_high='c',
        path='source.JPG', exif=b'', has_data=True, post_process='none',
        thermal_param={}, rgb_path_original='', drone_model=types.SimpleNamespace(),
    )


class EdgeFusionBackendTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.rgb = sample_data()
        self.settings = ef.EdgeFusionSettings(tmin=10, tmax=50)

    def test_backend_imports_work_when_core_is_imported_first(self):
        script = (
            "import sys, types; logger=types.ModuleType('utils.logger'); "
            "[setattr(logger, n, lambda *a, **k: None) for n in ('info','error','debug','warning')]; "
            "sys.modules['utils.logger']=logger; import tools.core; "
            "from tools import thermal_tools as tt; "
            "assert callable(tt.cv_read_all_path); assert callable(tt.full_rgb_crop_path)"
        )
        subprocess.run([sys.executable, '-c', script], check=True, capture_output=True)

    def test_legacy_detector_ids_and_masks_are_preserved(self):
        self.assertEqual(tuple(tt.EDGE_METHODS), ef.ALGORITHMS[:5])
        for mode in range(5):
            for bilateral in (True, False):
                settings = ef.EdgeFusionSettings.from_current(sample_image(self.raw),
                    [mode, 'white', bilateral, False, 3, .7])
                np.testing.assert_array_equal(ef.extract_edges(self.rgb, settings),
                                              tt.create_lines(self.rgb, bil=bilateral, mode=mode))

    def test_native_and_rgb_resolution_use_the_correct_detector_input(self):
        loader = Mock(return_value=self.rgb)
        engine = ef.EdgeFusionEngine(self.raw, loader)
        with patch.object(ef, 'extract_edges', wraps=ef.extract_edges) as detector:
            basic, _ = engine.render(self.settings)
            native, _ = engine.render(replace(self.settings, full_resolution=True))
        self.assertEqual(basic.shape[:2], self.raw.shape)
        self.assertEqual(native.shape[:2], self.rgb.shape[:2])
        self.assertEqual(detector.call_args_list[0].args[0].shape[:2], self.raw.shape)
        self.assertIs(detector.call_args_list[1].args[0], self.rgb)
        loader.assert_called_once()

    def test_opacity_palette_and_legend_changes_reuse_edge_cache(self):
        engine = ef.EdgeFusionEngine(self.raw, lambda: self.rgb)
        original, _ = engine.render(self.settings)
        engine.render(replace(self.settings, opacity=.2, colormap='Greys_r', color='red'))
        self.assertEqual(engine.edge_computations, 1)
        engine.render(replace(self.settings, kernel=5))
        self.assertEqual(engine.edge_computations, 2)
        identical, _ = engine.render(self.settings)
        np.testing.assert_array_equal(original, identical)
        self.assertLessEqual(len(engine._masks), 2)

    def test_all_detectors_filters_and_postprocessors_are_finite(self):
        for algorithm in range(len(ef.ALGORITHMS)):
            for preprocess in ef.PREPROCESSORS:
                for postprocess in ef.POSTPROCESSORS:
                    mask = ef.extract_edges(self.rgb, replace(self.settings, algorithm=algorithm,
                        preprocess=preprocess, postprocess=postprocess, clahe=True, normalize=True,
                        min_component=4, line_width=2, edge_floor=10, edge_blur=True))
                    self.assertEqual(mask.shape, self.rgb.shape[:2])
                    self.assertEqual(mask.dtype, np.uint8)

    def test_fusion_modes_colours_and_effects_do_not_mutate_inputs(self):
        base = np.full_like(self.rgb, 120)
        mask = ef.extract_edges(self.rgb, self.settings)
        for mode in ef.BLEND_MODES:
            for color in ef.EDGE_COLORS:
                result = ef.blend_edges(base, mask, self.rgb, replace(self.settings,
                    color=color, blend_mode=mode, outline=True, glow=.4))
                self.assertEqual(result.shape, base.shape)
                self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(base, np.full_like(base, 120))
        raw_copy = self.raw.copy()
        ef.EdgeFusionEngine(self.raw, lambda: self.rgb).render(self.settings)
        np.testing.assert_array_equal(self.raw, raw_copy)

    def test_zero_opacity_and_non_edge_pixels_are_bit_exact(self):
        rng = np.random.default_rng(7)
        base = rng.integers(0, 256, size=self.rgb.shape, dtype=np.uint8)
        mask = ef.extract_edges(self.rgb, self.settings)
        result = ef.blend_edges(base, mask, self.rgb, replace(self.settings, opacity=0))
        np.testing.assert_array_equal(result, base)
        result = ef.blend_edges(base, mask, self.rgb, replace(self.settings, opacity=0, outline=True, glow=1))
        np.testing.assert_array_equal(result, base)
        result = ef.blend_edges(base, mask, self.rgb, self.settings)
        np.testing.assert_array_equal(result[mask == 0], base[mask == 0])

    def test_presets_preserve_resolution_and_temperature_palette(self):
        settings = replace(self.settings, full_resolution=True, colormap='Greys_r')
        for name in ('Clean architectural', 'Bold outlines', 'Neon glow'):
            result = ef.preset_settings(name, settings)
            self.assertTrue(result.full_resolution)
            self.assertEqual(result.colormap, 'Greys_r')
            self.assertEqual(result.tmin, settings.tmin)
            self.assertEqual(result.algorithm, 6)

    def test_updated_presets_include_supplied_recipes_and_soft_neon(self):
        self.assertNotIn('Fine detail', ef.PRESET_NAMES)
        neon = ef.preset_settings('Neon glow', self.settings)
        self.assertTrue(neon.edge_blur)
        self.assertEqual(neon.blur_kernel, 3)
        for name, palette, color, blend, minimum, normalized in (
                ('RGB overlay', 'Greys_r', 'RGB colours', 'Multiply', 12, False),
                ('Subtle white', 'Rainbow', 'white', 'Normal', 1, True)):
            payload = ef.bundled_preset_recipe(name)
            self.assertTrue(payload['include_legend'])
            self.assertEqual(payload['legend_type'], 'compact')
            result = ef.preset_settings(name, self.settings)
            self.assertTrue(result.full_resolution)
            self.assertEqual(result.interpolation, 'Nearest')
            self.assertEqual(result.colormap, palette)
            self.assertEqual(result.color, color)
            self.assertEqual(result.blend_mode, blend)
            self.assertEqual(result.preprocess, 'Median filter')
            self.assertEqual(result.kernel, 5)
            self.assertEqual(result.line_width, 2)
            self.assertEqual(result.opacity, .75)
            self.assertEqual(result.glow, .06)
            self.assertEqual(result.glow_radius, 5)
            self.assertEqual(result.min_component, minimum)
            self.assertEqual(result.normalize, normalized)
            self.assertEqual((result.tmin, result.tmax), (10, 50))

    def test_invalid_range_and_cancellation_are_explicit(self):
        engine = ef.EdgeFusionEngine(self.raw, lambda: self.rgb)
        for low, high in ((1, 1), (2, 1), (np.nan, 50), (1, np.inf)):
            with self.assertRaises(ValueError):
                engine.render(replace(self.settings, tmin=low, tmax=high))
        with self.assertRaises(ef.RenderCancelled):
            engine.render(self.settings, cancelled=lambda: True)
        self.assertIsNone(engine.rgb)

    def test_visual_exports_embed_exact_selected_legend_and_recipe(self):
        engine = ef.EdgeFusionEngine(self.raw, lambda: self.rgb)
        settings = replace(self.settings, full_resolution=True, colormap='Greys_r')
        bgr, _ = engine.render(settings)
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            for legend in ('compact', 'colorbar', 'histo'):
                path = Path(folder) / f'visual_{legend}.png'
                save_workshop_image(path, bgr, settings, True, legend, self.raw, 'F', True)
                expected = tt.append_export_legend(bgr, settings.legend_params(), legend, self.raw, 'F')
                np.testing.assert_array_equal(tt.cv_read_all_path(path), expected)
                payload = json.loads(path.with_suffix('.edge-mix.json').read_text())
                self.assertEqual(payload['settings']['colormap'], 'Greys_r')
                self.assertEqual(payload['legend_type'], legend)
                self.assertEqual(payload['temp_unit'], 'F')
            for suffix in ('.jpg', '.tiff', '.png'):
                path = Path(folder) / ('no_legend' + suffix)
                save_workshop_image(path, bgr, settings)
                with Image.open(path) as image:
                    self.assertEqual(image.size, (256, 192))
                    self.assertEqual(image.mode, 'RGB')

    def test_failed_atomic_save_preserves_existing_image(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder) / 'existing.png'
            original = np.full_like(self.rgb, 27)
            tt.cv_write_all_path(original, path)
            with patch('gui.edge_fusion_dialog.os.replace', side_effect=PermissionError('File locked')):
                with self.assertRaises(PermissionError):
                    save_workshop_image(path, self.rgb, self.settings)
            np.testing.assert_array_equal(tt.cv_read_all_path(path), original)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_radiometric_tiff_skips_edge_fusion_and_keeps_float_values(self):
        image = sample_image(self.raw)
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            destination = str(Path(folder) / 'thermal.PNG')
            with patch.object(tt, 'add_lines_from_rgb') as fuse:
                tt.process_raw_data(image, destination, edges=True, export_tif=True)
            fuse.assert_not_called()
            self.assertFalse(Path(destination).exists())
            with Image.open(Path(destination).with_suffix('.tiff')) as tiff:
                np.testing.assert_array_equal(np.asarray(tiff), self.raw)

    def test_legacy_colour_export_does_not_require_camera_exif(self):
        image = sample_image(self.raw)
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            destination = str(Path(folder) / 'thermal.PNG')
            with patch.object(tt, 'full_rgb_crop', return_value=self.rgb), \
                 patch.object(tt, 'cv_read_all_path', return_value=self.rgb), \
                 patch.object(tt, 'get_drone_model_from_exif', side_effect=AssertionError('No EXIF lookup')):
                tt.process_raw_data(image, destination, edges=True, edge_params=[3, 'white', True, False, 3, .7], zoom=2)
            with Image.open(destination) as output:
                self.assertEqual(output.size, (128, 96))

    def test_legacy_export_detects_edges_at_ir_reference_resolution(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder) / 'large.png'
            Image.new('RGB', (128, 96)).save(path)
            with patch.object(tt, 'create_lines', wraps=tt.create_lines) as detector:
                output = tt.add_lines_from_rgb(path, self.rgb, None, mode=3, blur=False, reference_size=(64, 48))
            self.assertEqual(detector.call_args.args[0].shape[:2], (48, 64))
            self.assertEqual(output.size, (128, 96))

    def test_distorted_export_coordinates_follow_ir_calibration(self):
        camera = CameraUndistorter('resources/other/cam_calib_m5t_opencv.xml')
        image = types.SimpleNamespace(raw_data=np.zeros((64, 80), np.float32), undistorder_ir=camera)
        yy, xx = np.indices((240, 320))
        rgb = np.dstack((xx * .7, yy, np.zeros_like(xx))).astype(np.uint8)
        self.assertIs(tt.rgb_in_thermal_coordinates(image, rgb, undis=True), rgb)
        mapped = tt.rgb_in_thermal_coordinates(image, rgb, undis=False)
        self.assertEqual(mapped.shape, (64, 80, 3))
        self.assertGreater(np.count_nonzero(mapped != cv2.resize(rgb, (80, 64))), 100)
        k = camera.camera_matrix_for_size(80, 64)
        new_k, roi = cv2.getOptimalNewCameraMatrix(k, camera.d, (80, 64), 1, (80, 64))
        point = cv2.undistortPoints(np.array([[[37., 29.]]], np.float32), k, camera.d, P=new_k)[0, 0]
        coordinate = [(point[0] - roi[0] + .5) * 320 / roi[2] - .5,
                      (point[1] - roi[1] + .5) * 240 / roi[3] - .5]
        expected = cv2.remap(rgb, np.array([[coordinate[0]]], np.float32), np.array([[coordinate[1]]], np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        np.testing.assert_array_equal(mapped[29, 37], expected[0, 0])


class EdgeFusionUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        raw, rgb = sample_data()
        self.image = sample_image(raw)
        self.engine = ef.EdgeFusionEngine(raw, lambda: rgb)
        self.dialog = EdgeFusionDialog(self.image, [3, 'white', True, False, 3, .7], engine=self.engine)

    def tearDown(self):
        self.dialog.reject()
        QThreadPool.globalInstance().waitForDone(10000)
        self.app.processEvents()

    def await_render(self):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            self.app.processEvents()
            if self.dialog._result and self.dialog._result[0] == self.dialog._generation and self.dialog._worker is None:
                self.app.processEvents()
                return
            time.sleep(.005)
        self.fail(self.dialog.status.text())

    def test_toolbar_action_is_next_to_overlay_and_initially_disabled(self):
        window = uic.loadUi('ui/main_window.ui')
        actions = window.toolBar.actions()
        self.assertIs(actions[actions.index(window.actionCompose) + 1], window.actionCreate_edge_mix)
        self.assertFalse(window.actionCreate_edge_mix.isEnabled())
        window.close()

    def test_dialog_starts_from_current_settings_and_fits_standard_viewer(self):
        self.dialog.show()
        self.await_render()
        self.assertIsInstance(self.dialog.viewer, ImageGraphicsView)
        self.assertFalse(self.dialog.settings().full_resolution)
        self.assertEqual(self.dialog.settings().algorithm, 3)
        self.assertEqual(self.dialog.settings().opacity, .7)
        self.assertTrue(self.dialog.save_button.isEnabled())
        rect = self.dialog.viewer.transform().mapRect(self.dialog.scene.sceneRect())
        self.assertLessEqual(rect.width(), self.dialog.viewer.viewport().width() + 2)
        self.assertGreater(rect.width(), self.dialog.viewer.viewport().width() * .6)

    def test_queued_fit_does_not_override_a_new_user_zoom(self):
        self.dialog.show()
        self.await_render()
        view = self.dialog.viewer
        view.mark_content_changed()
        view.scale(2, 2)
        view._user_zoomed = True
        zoom = view.transform().m11()
        with patch.object(view, 'fit_scene') as fit:
            self.app.processEvents()
            fit.assert_not_called()
        self.assertEqual(view.transform().m11(), zoom)

    def test_live_edits_keep_only_latest_generation_and_reuse_mask(self):
        self.await_render()
        self.dialog._widgets['opacity'].setValue(10)
        self.dialog._widgets['opacity'].setValue(30)
        self.dialog._widgets['opacity'].setValue(55)
        self.assertFalse(self.dialog.save_button.isEnabled())
        self.await_render()
        self.assertEqual(self.dialog._result[1].opacity, .55)
        self.assertEqual(self.engine.edge_computations, 1)
        self.dialog._widgets['full_resolution'].setChecked(True)
        self.await_render()
        self.assertEqual(self.dialog._result[2].shape[:2], (192, 256))

    def test_legend_changes_refresh_preview_and_original_is_comparison_only(self):
        self.await_render()
        self.dialog.include_legend.setChecked(True)
        self.dialog.legend_type.setCurrentIndex(self.dialog.legend_type.findData('histo'))
        self.await_render()
        fused = self.dialog._result[2].copy()
        self.assertEqual(self.dialog._previews[0].width(), fused.shape[1])
        self.assertEqual(self.dialog._previews[0].height(), fused.shape[0])
        self.assertFalse(self.dialog.legend_pane.verticalLegendLabel.pixmap().isNull())
        self.dialog.original_check.setChecked(True)
        np.testing.assert_array_equal(self.dialog._result[2], fused)
        self.assertEqual(self.engine.edge_computations, 1)

    def test_legend_placeholder_is_outside_image_and_independent_of_zoom(self):
        self.dialog.show()
        self.await_render()
        self.dialog.include_legend.setChecked(True)
        self.await_render()
        pane = self.dialog.legend_pane
        self.assertTrue(pane.horizontalLegendLabel.isVisible())
        self.assertGreater(pane.horizontalLegendLabel.geometry().top(), self.dialog.viewer.geometry().bottom())
        self.assertEqual(self.dialog.scene.sceneRect().width(), self.dialog._previews[0].width())
        legend_size = pane.horizontalLegendLabel.pixmap().size()
        self.dialog.viewer.scale(3, 3)
        self.dialog.viewer._user_zoomed = True
        self.app.processEvents()
        self.assertEqual(pane.horizontalLegendLabel.pixmap().size(), legend_size)
        self.dialog.legend_type.setCurrentIndex(self.dialog.legend_type.findData('colorbar'))
        self.await_render()
        self.assertTrue(pane.verticalLegendLabel.isVisible())
        self.assertTrue(pane.horizontalLegendLabel.isHidden())
        self.assertLess(pane.verticalLegendLabel.geometry().right(), self.dialog.viewer.geometry().left())
        self.dialog.include_legend.setChecked(False)
        self.await_render()
        self.assertTrue(pane.verticalLegendLabel.isHidden())

    def test_legend_updates_with_palette_but_not_image_resolution_or_opacity(self):
        self.dialog.show()
        self.dialog.include_legend.setChecked(True)
        self.await_render()
        source_key = self.dialog.legend_pane._legend_source.cacheKey()
        self.dialog._widgets['full_resolution'].setChecked(True)
        self.dialog._widgets['opacity'].setValue(35)
        self.await_render()
        self.assertEqual(self.dialog.legend_pane._legend_source.cacheKey(), source_key)
        combo = self.dialog._widgets['colormap']
        combo.setCurrentIndex(combo.findData('Greys_r'))
        self.await_render()
        self.assertNotEqual(self.dialog.legend_pane._legend_source.cacheKey(), source_key)

    def test_supplied_recipe_is_available_as_a_default_preset(self):
        names = [self.dialog.presets.itemText(i) for i in range(self.dialog.presets.count())]
        self.assertNotIn('Fine detail', names)
        self.assertIn('RGB overlay', names)
        self.assertIn('Subtle white', names)
        self.dialog._apply_preset(self.dialog.presets.findText('RGB overlay'))
        self.await_render()
        self.assertEqual(self.dialog._result[1].color, 'RGB colours')
        self.assertTrue(self.dialog._result[1].full_resolution)
        self.assertEqual(self.dialog._result[1].tmin, 10.)
        self.assertTrue(self.dialog.include_legend.isChecked())
        self.assertEqual(self.dialog.legend_type.currentData(), 'compact')
        self.dialog._apply_preset(self.dialog.presets.findText('Subtle white'))
        self.await_render()
        self.assertEqual(self.dialog._result[1].colormap, 'Rainbow')
        self.assertEqual(self.dialog._result[1].color, 'white')

    def test_dragging_comparison_divider_does_not_render_or_pan(self):
        self.dialog.show()
        self.await_render()
        view = self.dialog.viewer
        original = self.dialog._result[2].copy()
        generation, computations, zoom = self.dialog._generation, self.engine.edge_computations, view.transform().m11()
        self.assertAlmostEqual(view.comparison_position, .5)
        visible = view.visible_image_rect()
        start = view.divider_point().toPoint()
        finish = start.__class__(round(visible.left() + visible.width() * .75), start.y())
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        self.assertTrue(view._comparison_dragging)
        self.assertFalse(view._is_panning)
        # A completed live preview must not interrupt an ongoing divider drag.
        self.dialog._show_preview()
        self.assertTrue(view._comparison_dragging)
        QTest.mouseMove(view.viewport(), finish)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=finish)
        self.assertAlmostEqual(view.comparison_position, .75, delta=.01)
        self.assertFalse(view._comparison_dragging)
        self.assertEqual(view.transform().m11(), zoom)
        self.assertEqual(self.dialog._generation, generation)
        self.assertEqual(self.engine.edge_computations, computations)
        np.testing.assert_array_equal(self.dialog._result[2], original)
        QTest.keyClick(view, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier)
        self.assertAlmostEqual(view.comparison_position, .73, delta=.01)
        self.dialog.original_check.setChecked(True)
        self.assertFalse(view.comparison_enabled)
        self.assertFalse(self.dialog.compare_check.isEnabled())
        self.dialog.original_check.setChecked(False)
        self.assertTrue(view.comparison_enabled)
        self.dialog.compare_check.setChecked(False)
        self.assertFalse(view.comparison_enabled)

    def test_comparison_paints_before_on_left_after_on_right_and_stays_visible_when_zoomed(self):
        view = BeforeAfterImageView()
        self.addCleanup(view.close)
        scene = QGraphicsScene(view)
        view.setScene(scene)
        after = QPixmap(500, 400)
        after.fill(Qt.GlobalColor.red)
        before = QPixmap(500, 400)
        before.fill(Qt.GlobalColor.blue)
        scene.addPixmap(after)
        scene.setSceneRect(0, 0, 500, 400)
        view.set_before_pixmap(before)
        view.resize(500, 450)
        view.show()
        self.app.processEvents()
        view.fit_scene()

        def check_pixels():
            image = view.viewport().grab().toImage()
            visible = view.visible_image_rect()
            y = round(visible.top() + visible.height() * .8)
            self.assertEqual(image.pixelColor(round(visible.left() + visible.width() * .25), y).name(), '#0000ff')
            self.assertEqual(image.pixelColor(round(visible.left() + visible.width() * .75), y).name(), '#ff0000')
            self.assertAlmostEqual(view.divider_point().x(), visible.center().x(), delta=1)

        check_pixels()
        view.scale(3, 3)
        view._user_zoomed = True
        view.centerOn(370, 210)
        self.app.processEvents()
        check_pixels()

    def test_zoom_and_thermal_focus_survive_legend_and_resolution_changes(self):
        self.dialog.reject()
        raw = np.linspace(10, 50, 320 * 256, dtype=np.float32).reshape(256, 320)
        engine = ef.EdgeFusionEngine(raw, lambda: np.zeros((512, 640, 3), np.uint8))
        self.dialog = EdgeFusionDialog(sample_image(raw), [3, 'white', True, False, 3, .7], engine=engine)
        self.dialog.show()
        self.await_render()
        view = self.dialog.viewer
        view.scale(4, 4)
        view._user_zoomed = True
        view.centerOn(175, 138)

        def focus():
            point = view.mapToScene(view.viewport().rect().center())
            rect = self.dialog._displayed_image_rect
            return ((point.x() - rect.x()) / rect.width(),
                    (point.y() - rect.y()) / rect.height(), view.transform().m11() * rect.width())

        original = focus()
        self.dialog.include_legend.setChecked(True)
        self.await_render()
        self.dialog._widgets['full_resolution'].setChecked(True)
        self.await_render()
        updated = focus()
        self.assertAlmostEqual(updated[0], original[0], delta=.003)
        self.assertAlmostEqual(updated[1], original[1], delta=.003)
        self.assertAlmostEqual(updated[2], original[2], delta=.01)
        self.assertTrue(view._user_zoomed)

    def test_edits_during_an_active_render_discard_stale_results(self):
        entered, release = threading.Event(), threading.Event()
        original = self.engine.render

        def slow_render(settings, cancelled):
            if not entered.is_set():
                entered.set()
                release.wait(5)
            return original(settings, cancelled)

        with patch.object(self.engine, 'render', side_effect=slow_render):
            try:
                deadline = time.monotonic() + 3
                while not entered.is_set() and time.monotonic() < deadline:
                    self.app.processEvents()
                    time.sleep(.005)
                self.assertTrue(entered.is_set())
                self.dialog._widgets['opacity'].setValue(22)
                self.dialog._widgets['opacity'].setValue(66)
            finally:
                release.set()
            self.await_render()
        self.assertEqual(self.dialog._result[1].opacity, .66)
        self.assertEqual(self.engine.edge_computations, 1)

    def test_native_pixel_preview_preserves_pixels_above_display_limit(self):
        bgr = np.zeros((80, 2600, 3), dtype=np.uint8)
        self.assertEqual(preview_image(bgr, maximum=None).width(), 2600)
        self.assertEqual(preview_image(bgr, maximum=2400).width(), 2400)

    def test_closed_dialog_releases_native_image_buffers(self):
        self.dialog.show()
        self.await_render()
        self.dialog.close()
        self.assertIsNone(self.dialog.engine)
        self.assertIsNone(self.dialog._result)
        self.assertIsNone(self.dialog._previews)
        self.assertTrue(self.dialog.item.pixmap().isNull())

    def test_save_cancel_keeps_dialog_open_then_saves_latest_fusion(self):
        self.await_render()
        with patch('gui.edge_fusion_dialog.QFileDialog.getSaveFileName', return_value=('', 'PNG')):
            self.dialog._choose_save()
        self.assertFalse(self.dialog._closed)
        self.dialog.original_check.setChecked(True)
        expected = self.dialog._result[2].copy()
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder) / 'accepted.png'
            with patch('gui.edge_fusion_dialog.QFileDialog.getSaveFileName', return_value=(str(path), 'PNG')):
                self.dialog._choose_save()
            deadline = time.monotonic() + 10
            while not self.dialog.saved_path and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.assertEqual(self.dialog.saved_path, str(path))
            np.testing.assert_array_equal(tt.cv_read_all_path(path), expected)

    def test_fahrenheit_display_roundtrips_without_mutating_image(self):
        self.dialog.reject()
        self.dialog = EdgeFusionDialog(self.image, [3, 'white', True, False, 3, .7], engine=self.engine, temp_unit='F')
        self.assertEqual(self.dialog._widgets['tmin'].value(), 50.)
        self.assertEqual(self.dialog._widgets['tmax'].value(), 122.)
        self.assertEqual(self.dialog.settings().tmin, 10.)
        self.assertEqual(self.image.tmin_shown, 10.)

    def test_invalid_temperature_range_disables_save(self):
        self.await_render()
        self.dialog._widgets['tmin'].setValue(60)
        self.assertFalse(self.dialog.save_button.isEnabled())
        self.assertIsNone(self.dialog._pending)

    def test_recipe_reuses_styling_but_keeps_this_images_temperature_range(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder) / 'recipe.json'
            settings = replace(ef.EdgeFusionSettings(), tmin=-20, tmax=100, algorithm=6,
                               colormap='Greys_r', full_resolution=True)
            from dataclasses import asdict
            path.write_text(json.dumps({'version': 1, 'settings': asdict(settings), 'legend_type': 'colorbar'}))
            with patch('gui.edge_fusion_dialog.QFileDialog.getOpenFileName', return_value=(str(path), 'JSON')):
                self.dialog._load_recipe()
            self.assertEqual(self.dialog.settings().tmin, 10.)
            self.assertEqual(self.dialog.settings().tmax, 50.)
            self.assertEqual(self.dialog.settings().algorithm, 6)
            self.assertEqual(self.dialog.settings().colormap, 'Greys_r')


if __name__ == '__main__':
    unittest.main()
