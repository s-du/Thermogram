"""All annotation types stay radiometrically current, including inactive frames."""
from copy import copy
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QGraphicsLineItem, QGraphicsPathItem, QGraphicsRectItem, QMessageBox

from test_polyline_measurements import QtTests, SAMPLE
from main import DroneIrWindow
from tools.core import DroneModel, ProcessedIm, PointMeas, LineMeas, PolylineMeas, RectMeas, PolygonMeas
from tools.analytics import calculate_statistics, snapshot_measurements
from tools.measurement_refresh import refresh_measurement_data
from tools.processing_cache import ProcessingCache
from tools.project_store import snapshot_images


FIELDS = ('meas_point_list', 'meas_line_list', 'meas_polyline_list', 'meas_rect_list', 'meas_polygon_list')


def samples(annotation):
    return np.array([annotation.temp]) if isinstance(annotation, PointMeas) else np.array(annotation.data_roi)


class RadiometricAnnotationTests(QtTests):
    def setUp(self):
        super().setUp()
        self.window = DroneIrWindow()
        self.addCleanup(self.window.close)
        yy, xx = np.indices((64, 80))
        self.before = (20 + yy * .05 + np.sin(xx * .3)).astype(np.float32)
        self.after = self.before * 2 + 7
        self.model = DroneModel('M3T')
        self.initial_params = {'emissivity': .95, 'distance': 5, 'humidity': 50, 'reflection': 25}
        def extract(params, *_args):
            raster = self.before if params == self.initial_params else self.after
            return raster.copy(), raster.copy()
        sdk = patch('tools.core.extract_raw_data', side_effect=extract)
        self.extract = sdk.start()
        self.addCleanup(sdk.stop)
        images = []
        for _ in range(2):
            cache = ProcessingCache()
            self.addCleanup(cache.close)
            image = ProcessedIm(SAMPLE, '', '', None, self.model, delayed_compute=True, processing_cache=cache)
            image._exif = Image.Exif()
            image.ensure_data_loaded()
            point = PointMeas(QPointF(20, 24))
            point.compute_data(image.raw_data_undis, .5, .5)
            line = LineMeas(QGraphicsLineItem(QLineF(12, 16, 100, 70)))
            line.compute_data(image.raw_data_undis, .5, .5)
            line.compute_highlights()
            polyline = PolylineMeas(QGraphicsPathItem(), [QPointF(*p) for p in ((10, 12), (100, 12), (100, 70))])
            polyline.compute_data(image.raw_data_undis, .5, .5)
            polyline.compute_highlights()
            rect = RectMeas(QGraphicsRectItem(QRectF(12, 16, 80, 50)))
            polygon = PolygonMeas(QGraphicsPathItem(), [QPointF(*p) for p in ((12, 16), (110, 16), (12, 80))])
            for area in (rect, polygon):
                area._scene_scale = (.5, .5)
                area.compute_temp_data(area.get_coord_from_item(area.main_item), image.raw_data_undis)
                area.compute_highlights()
            for field, annotation in zip(FIELDS, (point, line, polyline, rect, polygon)):
                annotation.name = field
                annotation.create_items()
                getattr(image, field).append(annotation)
            images.append(image)
        window = self.window
        window.images, window.work_image, window.active_image = images, images[0], 0
        window.ir_imgs, window.n_imgs, window.has_rgb = ['First', 'Second'], 2, False
        window.thermal_param = dict(images[0].thermal_param)
        window._populate_picture_navigation()
        window._preview_buffer = np.zeros((128, 160, 3), np.uint8)
        pixmap = QPixmap(160, 128)
        pixmap.fill(Qt.GlobalColor.white)
        window.viewer.setPhoto(pixmap)
        window.retrace_items()
        self.original = [[samples(getattr(image, field)[0]) for field in FIELDS] for image in images]

    def assert_current(self, image, index, changed=True):
        for field, previous in zip(FIELDS, self.original[index]):
            annotation = getattr(image, field)[0]
            expected = previous * 2 + 7 if changed else previous
            np.testing.assert_allclose(samples(annotation), expected, rtol=1e-6, equal_nan=True,
                                       err_msg=f'{field} did not refresh')
            if field != 'meas_point_list':
                self.assertAlmostEqual(float(annotation.tmin), float(np.nanmin(expected)), places=4)
                self.assertAlmostEqual(float(annotation.tmax), float(np.nanmax(expected)), places=4)
                self.assertAlmostEqual(float(annotation.tmean), float(np.nanmean(expected)), places=4)
                self.assertAlmostEqual(float(annotation.tstd), float(np.nanstd(expected)), places=4)
        self.assertFalse(getattr(image, '_measurement_data_dirty', False))

    def test_single_parameter_edit_refreshes_every_type_and_scaled_spot(self):
        window = self.window
        window.lineEdit_emissivity.setText('0.8')
        window.lineEdit_distance.setText('5')
        window.lineEdit_refl_temp.setText('25')
        with patch.object(window, 'update_img_preview'):
            window.define_thermal_parameters()
        self.assert_current(window.images[0], 0)
        self.assert_current(window.images[1], 1, changed=False)
        point = window.work_image.meas_point_list[0]
        self.assertEqual(float(point.temp), float(self.after[12, 10]))
        self.assertIn(f'{point.temp:.2f}', point.text_item.toPlainText())
        polygon = window.work_image.meas_polygon_list[0]
        self.assertIn(f'{polygon.tmax:.2f}', polygon.text_items[1].toPlainText())

    def test_apply_to_all_refreshes_inactive_samples_and_rebuilds_markers_lazily(self):
        window = self.window
        polygon = window.images[1].meas_polygon_list[0]
        original_mask = polygon.region_mask.copy()
        old_label = polygon.text_items[1]
        polygon.visible = False
        window.thermal_param['emissivity'] = .8
        with patch('main.QMessageBox.information'), patch.object(window, 'update_img_preview') as preview:
            window.apply_radiometric_settings_to_all()
        # Range-widget signals can also request a preview while switch_image_data
        # suppresses rendering; a final unsuppressed refresh is required.
        preview.assert_called()
        self.assertFalse(window.skip_update)
        for index, image in enumerate(window.images):
            self.assert_current(image, index)
        self.assertIs(polygon.text_items[1], old_label)
        self.assertTrue(window.images[1]._measurement_items_dirty)
        np.testing.assert_array_equal(polygon.region_mask, original_mask)
        window.work_image, window.active_image = window.images[1], 1
        window.retrace_items()
        self.assertFalse(window.work_image._measurement_items_dirty)
        self.assertIsNot(polygon.text_items[1], old_label)
        self.assertIs(polygon.text_items[1].scene(), window.viewer.scene())
        self.assertFalse(polygon.text_items[1].isVisible())
        self.assertIn(f'{polygon.tmax:.2f}', polygon.text_items[1].toPlainText())
        for image in window.images:
            image.release_data()
        # Analytics/export must also work from refreshed cached annotations
        # after the full temperature rasters have been released from RAM.
        records = calculate_statistics(snapshot_measurements(window.images))
        for record in records:
            previous = self.original[record.image_index][FIELDS.index({
                'Spot': 'meas_point_list', 'Line': 'meas_line_list', 'Polyline': 'meas_polyline_list',
                'Rectangle': 'meas_rect_list', 'Polygon': 'meas_polygon_list'}[record.kind])]
            self.assertAlmostEqual(record.mean, float(np.nanmean(previous * 2 + 7)), places=4)

    def test_global_reflection_adjustment_refreshes_noncurrent_image(self):
        window = self.window
        with patch('main.QMessageBox.question', return_value=QMessageBox.StandardButton.Yes), \
             patch('main.QMessageBox.information'), \
             patch.object(window.images[1], 'find_matching_refl_temp', return_value=30), \
             patch.object(window, 'update_img_preview'):
            window.global_adjust_refl_temp()
        self.assert_current(window.images[0], 0, changed=False)
        self.assert_current(window.images[1], 1)

    def test_dirty_retrace_and_cache_return_refresh_all_annotations(self):
        image = self.window.work_image
        image.update_data_from_param({**image.thermal_param, 'emissivity': .8})
        self.assertTrue(image._measurement_data_dirty)
        self.window.retrace_items()
        self.assert_current(image, 0)
        calls = self.extract.call_count
        image.update_data_from_param(self.initial_params)
        self.window.retrace_items()
        self.assertEqual(self.extract.call_count, calls)
        self.assert_current(image, 0, changed=False)

    def test_saving_dirty_measurements_updates_samples_and_preserves_spot_scale(self):
        image = self.window.work_image
        image.update_data_from_param({**image.thermal_param, 'emissivity': .8})
        with tempfile.TemporaryDirectory() as folder:
            snapshot = snapshot_images([image], Path(folder, 'session.tgp'))
        self.assert_current(image, 0)
        annotations = snapshot.manifest['images'][0]['annotations']
        self.assertEqual(annotations[0]['state']['_scene_scale'], [.5, .5])
        polygon = next(item for item in annotations if item['kind'] == 'Polygon')
        np.testing.assert_allclose(snapshot.arrays[polygon['arrays']['data_roi']],
                                   self.original[0][-1] * 2 + 7, equal_nan=True)

    def test_background_image_snapshot_only_marks_dirty_never_mutates_shared_annotations(self):
        image = self.window.work_image
        snapshot = copy(image)
        snapshot.update_data_from_param({**image.thermal_param, 'emissivity': .8})
        self.assertTrue(snapshot._measurement_data_dirty)
        self.assert_current(image, 0, changed=False)

    def test_invalid_sampling_keeps_previous_annotation_values_and_dirty_flag(self):
        image = self.window.work_image
        image.raw_data_undis = np.full((64, 80), np.nan)
        image._measurement_data_dirty = True
        with self.assertRaisesRegex(ValueError, 'no valid temperature'):
            refresh_measurement_data(image)
        for field, previous in zip(FIELDS, self.original[0]):
            np.testing.assert_array_equal(samples(getattr(image, field)[0]), previous)
        self.assertTrue(image._measurement_data_dirty)
