"""Residual radial alignment remains invertible, fast, and radiometrically safe."""
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from test_polyline_measurements import QtTests, SAMPLE
from gui.dialogs import AlignmentDialog, PointToPointAlignmentDialog
from tools import alignment as geometry, thermal_tools as tt, project_store as store
from tools.core import DroneModel, CameraUndistorter, ProcessedIm
from tools.processing_cache import ProcessingCache


def anchors():
    return np.array([[30, 30], [125, 35], [35, 90], [130, 95],
                     [80, 60], [85, 40], [60, 72], [110, 70]], dtype=float)


def settings(k=.12):
    return SimpleNamespace(zoom=2., y_offset=3., x_offset=5., lens_deformation=k,
                           dim_undis_ir=(160, 120))


class LensAlignmentTests(QtTests):
    def test_signed_warp_is_invertible_and_center_is_fixed(self):
        points = np.vstack((anchors(), [[0, 0], [160, 120], [80, 60], [-160, -120]]))
        for k in (-.25, -.1, 0., .1, .25):
            theta = [2.36, 24.6, 2.8, k]
            rgb = geometry.map_ir_points_to_rgb(points, theta, (3072, 4096), (120, 160))
            restored = tt.map_rgb_points_to_ir(rgb, theta, (3072, 4096), (120, 160))
            np.testing.assert_allclose(restored, points, atol=1e-8)
            np.testing.assert_allclose(geometry.radial_warp([[80, 60]], (120, 160), k), [[80, 60]])
        np.testing.assert_allclose(geometry.radial_warp([[0, 0]], (120, 160), .1), [[-8, -6]])

    def test_zero_preserves_existing_point_mapping_and_crop(self):
        theta = [2., 3., 5.]
        points = np.array([[120, 80], [240, 160]], float)
        expected = [80, 60] + (points - [200, 150] - [5, 3]) * .8
        np.testing.assert_allclose(tt.map_rgb_points_to_ir(points, theta, (300, 400), (120, 160)), expected)
        rgb = np.arange(300 * 400 * 3, dtype=np.uint8).reshape(300, 400, 3)
        first = tt.match_rgb_custom_parameters_zoom(rgb, settings(0))
        model = settings(0)
        del model.lens_deformation
        np.testing.assert_array_equal(first, tt.match_rgb_custom_parameters_zoom(rgb, model))

    def test_fit_recovers_all_four_parameters_at_multiple_resolutions(self):
        for k in (-.18, .16):
            for scale in (1, 2):
                ir, rgb_shape, ir_shape = anchors() * scale, (300 * scale, 400 * scale), (120 * scale, 160 * scale)
                expected = [2.36, 3.5 * scale, -4.2 * scale, k]
                rgb = geometry.map_ir_points_to_rgb(ir, expected, rgb_shape, ir_shape)
                result = tt.fit_rgb_to_ir_alignment(rgb, ir, rgb_shape, ir_shape,
                                                    initial_theta=[2, 0, 0, 0], optimize_lens=True)
                np.testing.assert_allclose(result['theta'], expected, atol=1e-6)
                self.assertLess(result['rms'], 1e-6)

    def test_fit_rejects_wrong_pair_and_can_hold_manual_lens_value(self):
        ir, expected = anchors(), [2.36, 3.5, -4.2, -.16]
        rgb = geometry.map_ir_points_to_rgb(ir, expected, (300, 400), (120, 160))
        incorrect = ir.copy()
        incorrect[2] += [60, -30]
        result = tt.fit_rgb_to_ir_alignment(rgb, incorrect, (300, 400), (120, 160),
                                            initial_theta=[2, 0, 0, 0], optimize_lens=True)
        np.testing.assert_allclose(result['theta'], expected, atol=1e-6)
        self.assertFalse(result['inlier_mask'][2])
        result = tt.fit_rgb_to_ir_alignment(rgb[:3], ir[:3], (300, 400), (120, 160),
                                            initial_theta=[2, 0, 0, -.16], optimize_lens=False)
        np.testing.assert_allclose(result['theta'], expected, atol=1e-6)

    def test_ambiguous_lens_fit_requests_center_and_edge_points(self):
        angles = np.arange(6) * np.pi / 3
        ir = np.column_stack((np.cos(angles), np.sin(angles))) * 30 + [80, 60]
        rgb = geometry.map_ir_points_to_rgb(ir, [2, 0, 0, .1], (300, 400), (120, 160))
        with self.assertRaisesRegex(ValueError, 'centre and edges'):
            tt.fit_rgb_to_ir_alignment(rgb, ir, (300, 400), (120, 160),
                                       initial_theta=[2, 0, 0, 0], optimize_lens=True)
        with self.assertRaisesRegex(ValueError, 'at least 4'):
            tt.fit_rgb_to_ir_alignment(rgb[:3], ir[:3], (300, 400), (120, 160),
                                       initial_theta=[2, 0, 0, 0], optimize_lens=True)

    def test_invalid_coefficients_are_rejected(self):
        for value in (float('nan'), float('inf'), -.251, .251):
            with self.assertRaises(ValueError):
                geometry.normalize_theta([2, 0, 0, value])

    def test_preview_and_native_crop_sample_the_same_geometry(self):
        y, x = np.indices((300, 400), dtype=np.float32)
        rgb = np.dstack((x, y, x * 0))
        params = settings()
        theta = geometry.alignment_theta(params)
        preview = geometry.rgb_on_ir_grid(rgb, theta, (120, 160), (160, 120))
        point = np.array([[35, 90]])
        expected = geometry.map_ir_points_to_rgb(point, theta, rgb.shape, (120, 160))[0]
        np.testing.assert_allclose(preview[90, 35, :2], expected, atol=.04)
        native = tt.match_rgb_custom_parameters_zoom(rgb, params)
        self.assertEqual(native.shape[:2], (150, 200))
        small = cv2.resize(native, (160, 120), interpolation=cv2.INTER_AREA)
        np.testing.assert_allclose(small[10:-10, 10:-10, :2], preview[10:-10, 10:-10, :2], atol=.12)
        with patch.object(tt, 'create_lines', side_effect=lambda image, **_: np.zeros(image.shape[:2], np.uint8)):
            _, displayed, _, _ = tt.process_th_image_with_zoom(params, '.', theta,
                prepare_ir=False, cv_rgb=rgb, cv_ir=np.zeros((120, 160, 3), np.uint8),
                write_files=False, return_arrays=True)
        np.testing.assert_array_equal(displayed, preview)

    def test_lens_change_invalidates_crops_edges_and_preview_cache(self):
        params = settings(0)
        params.path = params.rgb_path_original = 'source.jpg'
        params.drone_model = SimpleNamespace(rgb_xml_path='')
        params.processing_cache = ProcessingCache()
        self.addCleanup(params.processing_cache.close)
        params.thermal_param = {}
        params.tmin_shown, params.tmax_shown = 0., 1.
        params.colormap, params.n_colors = 'Greys_r', 256
        params.user_lim_col_high = params.user_lim_col_low = 'c'
        params.post_process = 'none'
        rgb = np.full((300, 400, 3), 80, np.uint8)
        with patch.object(tt, 'read_rgb_for_export', return_value=rgb):
            original = tt.full_rgb_crop(params)
            self.assertIs(original, tt.full_rgb_crop(params))
            key = tt.thermal_preview_key(params, edges=True)
            params.lens_deformation = .1
            self.assertNotEqual(tt.thermal_preview_key(params, edges=True), key)
            self.assertIsNot(original, tt.full_rgb_crop(params))
        with patch.object(tt, 'read_rgb_for_processing', return_value=rgb):
            first = tt.rgb_preview_array(params)
            params.lens_deformation = -.1
            self.assertIsNot(first, tt.rgb_preview_array(params))

    def test_applying_alignment_keeps_lens_resolution_independent_and_same_model_only(self):
        from main import DroneIrWindow
        model = DroneModel('M3T')
        images = [ProcessedIm(SAMPLE, '', SAMPLE, CameraUndistorter(model.ir_xml_path), model,
                              delayed_compute=True) for _ in range(2)]
        other = DroneModel('M5T')
        images.append(ProcessedIm(SAMPLE, '', SAMPLE, CameraUndistorter(other.ir_xml_path), other,
                                  delayed_compute=True))
        images[0].source_metadata = {'rgb_size': [4000, 3000]}
        images[1].source_metadata = {'rgb_size': [8000, 6000]}
        window = DroneIrWindow()
        self.addCleanup(window.close)
        window.images, window.work_image, window.active_image = images, images[0], 0
        window._sync_current_image_capabilities()
        with tempfile.TemporaryDirectory() as folder:
            window.app_folder = folder
            with patch('main.dia.AlignmentDialog') as manual, patch('main.dia.DialogSelectImages') as selector, \
                 patch.object(window, 'miniat_finish'), patch.object(window.project, 'mark_dirty') as dirty:
                manual.return_value.exec.return_value = True
                manual.return_value.theta = [2.5, 30, 20, -.125]
                selector.return_value.exec.return_value = True
                selector.return_value.get_selected_indices.return_value = [0, 1]
                window.image_matching()
            self.assertEqual([im.lens_deformation for im in images], [-.125, -.125, other.lens_deformation])
            self.assertEqual([im.x_offset for im in images[:2]], [20, 40])
            self.assertEqual([im.y_offset for im in images[:2]], [30, 60])
            dirty.assert_called_once()

    def test_pip_inverse_warp_and_export_mask_preserve_rgb_outside_support(self):
        rgb = np.full((300, 400, 3), 10, np.float32)
        y, x = np.indices((120, 160), dtype=np.float32)
        ir = np.dstack((x + 100, y + 100, x * 0 + 100))
        params = settings(.15)
        output, mask = tt._insert_thermal_with_lens(rgb, ir, params)
        np.testing.assert_array_equal(output[mask == 0], rgb[mask == 0])
        self.assertEqual(output.shape, rgb.shape)
        point = [35, 90]
        target = geometry.map_ir_points_to_rgb([point], geometry.alignment_theta(params), rgb.shape, ir.shape)[0]
        px, py = np.rint(target).astype(int)
        self.assertEqual(mask[py, px], 255)
        np.testing.assert_allclose(output[py, px, :2], np.array(point) + 100, atol=1)
        with tempfile.TemporaryDirectory() as folder:
            destination = str(Path(folder, 'pip.png'))
            with patch.object(tt, 'read_rgb_for_processing', return_value=rgb.astype(np.uint8)):
                saved = tt.insert_th_in_rgb(params, ir.astype(np.uint8), destination, params, 'PNG')
            np.testing.assert_array_equal(cv2.imread(destination), saved)
            np.testing.assert_array_equal(cv2.imread(str(Path(folder, 'pip_mask.PNG')), 0), mask)

    def test_manual_dialog_exposes_lens_slider_and_preserves_source_state(self):
        rgb = np.full((300, 400, 3), 80, np.uint8)
        ir = np.full((120, 160, 3), 80, np.uint8)
        params = settings(.12)
        with tempfile.TemporaryDirectory() as folder, patch('gui.dialogs.copyfile'), \
             patch.object(tt, 'prepare_alignment_ir'), patch.object(tt, 'cv_write_all_path'), \
             patch.object(tt, 'read_rgb_for_processing', return_value=rgb), \
             patch.object(tt, 'cv_read_all_path', return_value=ir):
            params.path = SAMPLE
            dialog = AlignmentDialog(params, folder)
            self.addCleanup(dialog.close)
            self.assertEqual(len(dialog.sliders), 4)
            self.assertAlmostEqual(dialog.theta[3], .12)
            dialog.sliders[3].setValue(-1000)
            self.assertAlmostEqual(dialog.theta[3], -.1)
            self.assertAlmostEqual(params.lens_deformation, .12)
            dialog._min_edits[3].setText('-.5')
            dialog._on_limit_edit_finished(3)
            self.assertEqual(dialog.sliders[3].minimum(), -2500)
            with patch.object(dialog, '_open_point_to_point_matching') as matching:
                dialog.optimize_button.click()
                matching.assert_called_once()

    def test_point_dialog_optimizes_lens_and_invalidates_on_setting_change(self):
        params = settings()
        dialog = PointToPointAlignmentDialog(params, '.', np.zeros((300, 400, 3), np.uint8),
                                             np.zeros((120, 160, 3), np.uint8), [2, 0, 0])
        self.addCleanup(dialog.close)
        self.assertAlmostEqual(dialog.theta[3], .12)
        ir = anchors()
        expected = [2.36, 3.5, -4.2, -.16]
        dialog.ir_points = ir.tolist()
        dialog.rgb_points = geometry.map_ir_points_to_rgb(ir, expected, (300, 400), (120, 160)).tolist()
        with patch.object(dialog, '_show_alignment_preview'):
            dialog._align_and_preview()
        np.testing.assert_allclose(dialog.theta, expected, atol=1e-6)
        self.assertTrue(dialog.apply_button.isEnabled())
        self.assertIn('Lens deformation:', dialog.result_label.text())
        dialog.lens_spin.setValue(.08)
        self.assertIsNone(dialog._fit_result)
        self.assertFalse(dialog.apply_button.isEnabled())
        dialog.rgb_points, dialog.ir_points = dialog.rgb_points[:3], dialog.ir_points[:3]
        dialog._update_info()
        self.assertFalse(dialog.btn_align.isEnabled())
        dialog.optimize_lens_cb.setChecked(False)
        self.assertTrue(dialog.btn_align.isEnabled())

    def test_project_round_trip_and_old_project_defaults(self):
        model = DroneModel('M3T')
        self.assertEqual(model.lens_deformation, 0)
        model.lens_deformation = .04
        image = ProcessedIm(SAMPLE, '', '', CameraUndistorter(model.ir_xml_path), model, delayed_compute=True)
        self.assertEqual(image.lens_deformation, .04)
        image.lens_deformation = -.12
        image.tmin_shown, image.tmax_shown = 0., 5.
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder, 'session.tgp')
            snapshot = store.snapshot_images([image], destination)
            self.assertEqual(snapshot.manifest['cameras']['M3T']['lens_deformation'], .04)
            self.assertEqual(snapshot.manifest['images'][0]['state']['lens_deformation'], -.12)
            store.write_project(destination, snapshot)
            with closing(store.read_project(destination)) as contents:
                matrix = np.ones((120, 160), np.float32)
                with patch('tools.core.extract_raw_data', return_value=(matrix, matrix)), \
                     patch('tools.core.extract_exif', return_value={}):
                    images = store.prepare_images(contents, destination)
                self.addCleanup(images[0].processing_cache.close)
                self.assertAlmostEqual(images[0].lens_deformation, -.12)
                self.assertAlmostEqual(images[0].drone_model.lens_deformation, .04)
            del snapshot.manifest['cameras']['M3T']['lens_deformation']
            del snapshot.manifest['images'][0]['state']['lens_deformation']
            store.write_project(destination, snapshot)
            with closing(store.read_project(destination)) as contents:
                with patch('tools.core.extract_raw_data', return_value=(matrix, matrix)), \
                     patch('tools.core.extract_exif', return_value={}):
                    images = store.prepare_images(contents, destination)
                self.addCleanup(images[0].processing_cache.close)
                self.assertEqual(images[0].lens_deformation, 0)

    def test_projects_reject_unsafe_lens_values(self):
        model = DroneModel('M3T')
        image = ProcessedIm(SAMPLE, '', '', CameraUndistorter(model.ir_xml_path), model, delayed_compute=True)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder, 'session.tgp')
            for value in (.26, 'invalid', True):
                snapshot = store.snapshot_images([image], destination)
                snapshot.manifest['images'][0]['state']['lens_deformation'] = value
                with self.assertRaisesRegex(ValueError, 'alignment'):
                    store._validate_manifest(snapshot.manifest)
                snapshot.manifest['images'][0]['state']['lens_deformation'] = 0
                snapshot.manifest['cameras']['M3T']['lens_deformation'] = value
                with self.assertRaisesRegex(ValueError, 'camera lens'):
                    store._validate_manifest(snapshot.manifest)
