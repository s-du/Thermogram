import sys
import shutil
import types
import unittest
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

# Thermal tools configure the application logger at import time. Unit tests do
# not need file logging, and avoiding it keeps the suite self-contained.
logger_stub = types.ModuleType("utils.logger")
for function_name in ("info", "error", "debug", "warning"):
    setattr(logger_stub, function_name, lambda *_args, **_kwargs: None)
sys.modules["utils.logger"] = logger_stub

from tools import thermal_tools as tt
from tools.core import CameraUndistorter, DroneModel, ProcessedIm, RectMeas, infer_raw_dimensions
from PyQt6.QtCore import QPointF


RUNTIME_DIR = Path(__file__).parent / "_runtime"


class ThermalResolutionTests(unittest.TestCase):
    def test_infer_known_dji_raw_dimensions(self):
        raw_path = RUNTIME_DIR / "thermal.raw"
        try:
            for shape in ((512, 640), (1024, 1280)):
                with self.subTest(shape=shape):
                    np.zeros(shape, dtype="<f4").tofile(raw_path)
                    self.assertEqual(infer_raw_dimensions(raw_path), shape)
        finally:
            raw_path.unlink(missing_ok=True)

    def test_folder_scan_accepts_m5t_uhd_presentation_jpeg(self):
        thermal_path = RUNTIME_DIR / "DJI_0001_T.JPG"
        rgb_path = RUNTIME_DIR / "DJI_0001_W.JPG"
        try:
            Image.new("L", (2560, 2048)).save(thermal_path)
            # A filename identifying the wide camera takes precedence even if
            # an exported RGB copy happens to share a thermal-sized raster.
            Image.new("RGB", (2560, 2048)).save(rgb_path)

            rgb_paths, ir_paths, zoom_paths = tt.list_th_rgb_images_from_res(RUNTIME_DIR)

            self.assertEqual(ir_paths, [str(thermal_path)])
            self.assertEqual(rgb_paths, [str(rgb_path)])
            self.assertEqual(zoom_paths, [])
        finally:
            thermal_path.unlink(missing_ok=True)
            rgb_path.unlink(missing_ok=True)

    def test_camera_intrinsics_scale_to_sdk_raw_resolution(self):
        undistorter = CameraUndistorter("resources/other/cam_calib_m5t_opencv.xml")

        scaled = undistorter.camera_matrix_for_size(640, 512)

        self.assertAlmostEqual(scaled[0, 0], undistorter.K[0, 0] * 0.5)
        self.assertAlmostEqual(scaled[0, 2], undistorter.K[0, 2] * 0.5)
        self.assertAlmostEqual(scaled[1, 1], undistorter.K[1, 1] * 0.5)
        self.assertAlmostEqual(scaled[1, 2], undistorter.K[1, 2] * 0.5)
        self.assertAlmostEqual(scaled[2, 2], 1.0)

    def test_camera_intrinsics_reject_aspect_ratio_change(self):
        undistorter = CameraUndistorter("resources/other/cam_calib_m5t_opencv.xml")

        with self.assertRaisesRegex(ValueError, "aspect ratios differ"):
            undistorter.camera_matrix_for_size(640, 480)

    def test_rgb_undistortion_preserves_input_dimensions(self):
        undistorter = CameraUndistorter(
            "resources/other/rgb_cam_calib_m5t_opencv.xml"
        )
        rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        rgb[8:40, 12:52] = (30, 120, 240)

        corrected, dimensions = undistorter.undis_preserve_size(rgb)

        self.assertEqual(corrected.shape, rgb.shape)
        self.assertEqual(dimensions, (64, 48))

    def test_model_rgb_correction_helper_preserves_dimensions(self):
        model = DroneModel("M5T")
        rgb = np.zeros((48, 64, 3), dtype=np.uint8)

        corrected = tt.correct_rgb_distortion(rgb, model, enabled=True)

        self.assertEqual(corrected.shape, rgb.shape)

    def test_export_rgb_crop_can_override_import_correction(self):
        source_path = RUNTIME_DIR / "rgb_export_source.JPG"
        crop_path = RUNTIME_DIR / "rgb_export_crop.JPG"
        try:
            yy, xx = np.indices((48, 64))
            source = np.dstack((xx * 4, yy * 5, (xx + yy) * 2)).astype(np.uint8)
            Image.fromarray(source[:, :, ::-1]).save(source_path)
            Image.new("RGB", (20, 16), color=(0, 0, 0)).save(crop_path)

            model = DroneModel("M5T")
            image = types.SimpleNamespace(
                rgb_path_original=str(source_path),
                rgb_path=str(crop_path),
                drone_model=model,
                dim_undis_ir=model.dim_undis_ir,
                zoom=model.zoom,
                x_offset=model.x_offset,
                y_offset=model.y_offset,
                correct_rgb_distortion=False,
            )

            existing = tt.rgb_crop_for_export(image, undistort_rgb=False)
            corrected = tt.rgb_crop_for_export(image, undistort_rgb=True)

            expected = tt.match_rgb_custom_parameters_zoom(tt.cv_read_all_path(source_path), image)
            self.assertEqual(existing.shape, expected.shape)
            np.testing.assert_array_equal(existing, expected)
            self.assertEqual(corrected.shape, existing.shape)
            self.assertGreater(int(np.count_nonzero(corrected)), 0)
        finally:
            source_path.unlink(missing_ok=True)
            crop_path.unlink(missing_ok=True)

    def test_full_rgb_crop_is_lazy_reused_and_invalidated_by_alignment(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME_DIR) as folder:
            source_path = Path(folder) / "rgb.png"
            preview_path = Path(folder) / "rgb_preview.png"
            yy, xx = np.indices((160, 240))
            source = np.dstack((xx, yy, xx // 2)).astype(np.uint8)
            tt.cv_write_all_path(source, source_path)
            tt.cv_write_all_path(np.zeros((24, 32, 3), dtype=np.uint8), preview_path)
            model = types.SimpleNamespace(zoom=2.0, x_offset=0, y_offset=0, dim_undis_ir=(80, 60))
            with mock.patch.object(tt, "read_rgb_for_export", wraps=tt.read_rgb_for_export) as read_source:
                image = ProcessedIm("unused_ir.jpg", str(preview_path), str(source_path), None, model, delayed_compute=True)
                self.assertEqual(read_source.call_count, 0)
                self.assertFalse((Path(folder) / "full_resolution").exists())
                first = tt.full_rgb_crop_path(image)
                second = tt.full_rgb_crop_path(image)
                self.assertEqual(first, second)
                self.assertEqual(read_source.call_count, 1)
                np.testing.assert_array_equal(tt.cv_read_all_path(first), source[35:125, 60:180])
                self.assertEqual(tt.cv_read_all_path(preview_path).shape, (24, 32, 3))
                image.x_offset = 10
                third = tt.full_rgb_crop_path(image)
                self.assertNotEqual(third, first)
                self.assertEqual(read_source.call_count, 2)
                np.testing.assert_array_equal(tt.cv_read_all_path(third), source[35:125, 70:190])

                source[:, :, 0] = 0
                tt.cv_write_all_path(source, source_path)
                fourth = tt.full_rgb_crop_path(image)
                self.assertNotEqual(fourth, third)
                self.assertEqual(read_source.call_count, 3)

    def test_rect_measurement_stores_native_rgb_roi_without_full_image_reference(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME_DIR) as folder:
            rgb_path = Path(folder) / "rgb.png"
            ir_path = Path(folder) / "ir.png"
            rgb = np.full((300, 400, 3), 120, dtype=np.uint8)
            tt.cv_write_all_path(rgb, rgb_path)
            tt.cv_write_all_path(np.zeros((60, 80, 3), dtype=np.uint8), ir_path)
            annotation = RectMeas(None)
            _, roi_rgb = annotation.compute_data(
                [QPointF(10, 12), QPointF(30, 32)],
                np.zeros((60, 80), dtype=np.float32),
                str(rgb_path.resolve()), str(ir_path),
            )
            self.assertEqual(roi_rgb.shape, (100, 100, 3))
            self.assertIs(annotation.roi_rgb, roi_rgb)
            self.assertTrue(roi_rgb.flags.owndata)

    def test_import_miniature_worker_does_not_request_full_crops(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME_DIR) as folder:
            model = types.SimpleNamespace(zoom=2.0, x_offset=0, y_offset=0, dim_undis_ir=(80, 60))
            worker = tt.RunnerMiniature(["source.jpg"], model, 60, folder, 0, 100)
            with mock.patch.object(tt, "_cv_read_all_path_reduced", return_value=np.zeros((160, 240, 3), dtype=np.uint8)) as reduced:
                with mock.patch.object(tt, "full_rgb_crop_path") as full:
                    worker.run()
            reduced.assert_called_once_with("source.jpg", reduction=2)
            full.assert_not_called()
            self.assertFalse((Path(folder) / "full_resolution").exists())

    def test_export_legends_follow_selected_style_and_stay_outside_image(self):
        image = np.full((240, 320, 3), 80, dtype=np.uint8)
        raw_data = np.linspace(10.0, 50.0, 240 * 320, dtype=np.float32).reshape(240, 320)
        params = {
            "tmin": 10.0,
            "tmax": 50.0,
            "colormap": "inferno",
            "n_colors": 256,
            "col_low": "c",
            "col_high": "r",
        }

        compact = tt.append_export_legend(
            image, params, legend_type="compact", raw_data=raw_data
        )
        colorbar = tt.append_export_legend(
            image, params, legend_type="colorbar", raw_data=raw_data
        )
        histogram = tt.append_export_legend(
            image, params, legend_type="histo", raw_data=raw_data
        )

        self.assertEqual(compact.shape[1], image.shape[1])
        self.assertGreater(compact.shape[0], image.shape[0])
        self.assertLessEqual(compact.shape[0] - image.shape[0], 100)
        self.assertEqual(colorbar.shape[0], image.shape[0])
        self.assertGreater(colorbar.shape[1], image.shape[1])
        self.assertEqual(histogram.shape[0], image.shape[0])
        self.assertGreater(histogram.shape[1], image.shape[1])
        self.assertNotEqual(colorbar.shape[1], histogram.shape[1])

    def test_batch_worker_embeds_requested_legend_style(self):
        output_dir = RUNTIME_DIR / "batch_legend_export"
        shutil.rmtree(output_dir, ignore_errors=True)
        raw_data = np.linspace(5.0, 45.0, 240 * 320, dtype=np.float32).reshape(240, 320)
        image = types.SimpleNamespace(
            tmin_shown=5.0,
            tmax_shown=45.0,
            colormap="inferno",
            n_colors=256,
            user_lim_col_high="r",
            user_lim_col_low="c",
            post_process="none",
            thermal_param={},
            raw_data=raw_data,
        )

        def fake_process_raw_data(_image, destination, **_kwargs):
            tt.cv_write_all_path(
                np.full((240, 320, 3), 90, dtype=np.uint8),
                destination,
                extension="PNG",
            )

        try:
            runner = tt.RunnerDJI(
                0,
                100,
                str(output_dir),
                [image],
                image,
                False,
                [],
                file_format="PNG",
                include_legend=True,
                legend_type="histo",
            )
            with mock.patch.object(tt, "process_raw_data", side_effect=fake_process_raw_data):
                runner.run()

            exported = tt.cv_read_all_path(output_dir / "IR_Images" / "thermal_0000.PNG")
            self.assertEqual(exported.shape[0], 240)
            self.assertGreater(exported.shape[1], 320)
            self.assertTrue((output_dir / "plot_onlycbar_tight.png").exists())
        finally:
            shutil.rmtree(output_dir, ignore_errors=True)

    def test_m5t_exif_aliases_load_same_model(self):
        for exif_name in ("M5T", "M5TS"):
            with self.subTest(exif_name=exif_name):
                model = DroneModel(exif_name)
                self.assertEqual(Path(model.ir_xml_path).name, "cam_calib_m5t_opencv.xml")
                self.assertEqual(
                    Path(model.rgb_xml_path).name,
                    "rgb_cam_calib_m5t_opencv.xml",
                )
                # The installed calibration can change; do not pin its ROI to
                # a stale raster from an older XML calibration.
                calibrated = CameraUndistorter(model.ir_xml_path)
                _, expected_size = calibrated.undis(tt.cv_read_all_path('resources/img/M5T_IR.JPG'))
                self.assertEqual(model.dim_undis_ir, expected_size)
                self.assertAlmostEqual(model.zoom, 2.37590)
                self.assertAlmostEqual(model.x_offset, -3.31)
                self.assertAlmostEqual(model.y_offset, 18.00)
                self.assertAlmostEqual(model.lens_deformation, .0075)

    def test_compute_delta_reads_complete_1280_raw(self):
        image_path = RUNTIME_DIR / "input.JPG"
        raw_path = image_path.with_suffix(".raw")

        def fake_read_dji_image(_img_in, raw_out, _param):
            values = np.full((1024, 1280), 12.5, dtype="<f4")
            values[-1, -1] = 87.25
            values.tofile(raw_out)

        with mock.patch.object(tt, "read_dji_image", side_effect=fake_read_dji_image):
            tmin, tmax = tt.compute_delta(str(image_path), {})

        self.assertAlmostEqual(float(tmin), 12.5)
        self.assertAlmostEqual(float(tmax), 87.25)
        self.assertFalse(raw_path.exists())

    def test_h30t_exposes_its_own_calibration_matrix(self):
        model = DroneModel("H30T")
        calibration = cv2.FileStorage(
            "resources/other/cam_calib_h30t_opencv.xml", cv2.FILE_STORAGE_READ
        )
        expected = calibration.getNode("Camera_Matrix").mat()
        calibration.release()

        np.testing.assert_allclose(model.K_ir, expected)

    def test_point_alignment_recovers_zoom_and_offsets(self):
        rgb_shape = (3072, 4096)
        ir_shape = (1015, 1270)
        expected_theta = np.array([2.36, 24.6, 2.8])
        rgb_points = np.array([
            [1300.0, 900.0],
            [1800.0, 1050.0],
            [2450.0, 1000.0],
            [2800.0, 1450.0],
            [2300.0, 1900.0],
            [1500.0, 1800.0],
        ])
        ir_points = tt.map_rgb_points_to_ir(
            rgb_points, expected_theta, rgb_shape, ir_shape
        )

        result = tt.fit_rgb_to_ir_alignment(
            rgb_points, ir_points, rgb_shape, ir_shape, initial_theta=[2.0, 0.0, 0.0]
        )

        np.testing.assert_allclose(result["theta"], expected_theta, atol=1e-6)
        self.assertLess(result["rms"], 1e-6)

    def test_point_alignment_rejects_gross_mismatch(self):
        rgb_shape = (3072, 4096)
        ir_shape = (1015, 1270)
        expected_theta = np.array([2.36, 24.6, 2.8])
        rgb_points = np.array([
            [1250.0, 850.0],
            [1650.0, 950.0],
            [2100.0, 900.0],
            [2750.0, 1100.0],
            [2850.0, 1700.0],
            [2350.0, 2050.0],
            [1600.0, 1950.0],
        ])
        ir_points = tt.map_rgb_points_to_ir(
            rgb_points, expected_theta, rgb_shape, ir_shape
        )
        ir_points[3] += np.array([220.0, -160.0])

        result = tt.fit_rgb_to_ir_alignment(
            rgb_points, ir_points, rgb_shape, ir_shape, initial_theta=expected_theta
        )

        np.testing.assert_allclose(result["theta"], expected_theta, atol=1e-5)
        self.assertFalse(bool(result["inlier_mask"][3]))
        self.assertEqual(int(np.count_nonzero(result["inlier_mask"])), 6)


if __name__ == "__main__":
    unittest.main()
