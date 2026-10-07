"""Exact polygon sampling and end-to-end annotation integration."""
import csv
import io
import tempfile
import time
import unittest
from threading import Event, get_ident
from unittest.mock import Mock, patch

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPen, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsRectItem

from test_polyline_measurements import QtTests, SAMPLE
from gui.analytics_dialog import AnalyticsTableModel, AnalyticsFilterProxy, RECORD_ROLE, HistogramDialog
from gui.dialogs import Meas3dDialog, _area_display_surface
from main import DroneIrWindow, POLYGON_MEAS_NAME
from tools.analytics import (calculate_statistics, histogram_distribution, snapshot_measurements,
                             write_samples_csv, write_statistics_csv)
from tools.core import PolygonMeas, RectMeas, OrthoProcessedIm
from tools.polygon_geometry import polygon_roi, validate_polygon
from utils.annotations import measurement_items
from utils.picture_navigation import ANNOTATIONS_ROLE, annotation_count
from gui.widgets import PhotoViewer


TRIANGLE = ((0, 0), (10, 0), (0, 10))


def polygon(vertices=TRIANGLE, raw=None, scale=(1., 1.)):
    item = QGraphicsPathItem()
    item.setPen(QPen(QColor('red'), 2))
    result = PolygonMeas(item, [QPointF(*point) for point in vertices])
    result._scene_scale = scale
    result.compute_temp_data(result.get_coord_from_item(item),
                             np.arange(100., dtype=float).reshape(10, 10) if raw is None else raw)
    result.compute_highlights()
    result.create_items()
    return result


class PolygonGeometryTests(unittest.TestCase):
    def test_triangle_includes_boundary_pixel_centres_only(self):
        bounds, mask = polygon_roi(TRIANGLE, 10, 10)
        self.assertEqual(bounds, (0, 0, 10, 10))
        self.assertEqual(mask.sum(), 55)
        self.assertTrue(mask[4, 5])
        self.assertFalse(mask[5, 5])
        self.assertTrue(mask.flags.owndata)

    def test_concave_shape_and_reversed_winding_are_identical(self):
        points = [(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)]
        bounds, mask = polygon_roi(points, 20, 20)
        self.assertEqual(bounds, (0, 0, 6, 6))
        self.assertEqual(mask.sum(), 20)
        np.testing.assert_array_equal(mask, polygon_roi(points[::-1], 20, 20)[1])

    def test_closed_repeated_endpoint_is_normalized_and_rectangle_matches(self):
        points = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
        self.assertEqual(len(validate_polygon(points)), 4)
        self.assertEqual(polygon_roi(points, 10, 10)[1].sum(), 100)

    def test_invalid_shapes_rejected(self):
        cases = [[], [(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)],
                 [(0, 0), (5, 5), (0, 5), (5, 0)],
                 [(0, 0), (5, 0), (3, 0), (3, 3)],
                 [(0, 0), (5, 0), (5, 5), (5, 0), (0, 5)],
                 [(0, 0), (np.nan, 3), (3, 0)]]
        for points in cases:
            with self.subTest(points=points), self.assertRaises(ValueError):
                validate_polygon(points)

    def test_outside_image_vertices_rejected_not_silently_clipped(self):
        for points in [((-1, 0), (5, 0), (0, 5)), ((0, 0), (11, 0), (0, 5))]:
            with self.assertRaises(ValueError):
                polygon_roi(points, 10, 10)


class PolygonSamplingTests(QtTests):
    def test_exact_mask_ignores_extreme_exterior_temperatures(self):
        raw = np.ones((10, 10)) * 20
        raw[9, 9] = 9999
        raw.setflags(write=False)
        annotation = polygon(raw=raw)
        self.assertEqual(annotation.area, 55)
        self.assertEqual((annotation.tmin, annotation.tmax, annotation.tmean, annotation.tstd), (20, 20, 20, 0))
        self.assertTrue(np.isnan(annotation.data_roi[9, 9]))
        self.assertEqual(raw[9, 9], 9999)
        self.assertTrue(annotation.data_roi.flags.owndata)

    def test_inside_nodata_counts_in_area_but_not_statistics(self):
        raw = np.ones((10, 10)) * 20
        raw[0, 0] = np.nan
        raw[0, 1] = np.inf
        annotation = polygon(raw=raw)
        self.assertEqual(annotation.area, 55)
        self.assertEqual(np.isfinite(annotation.data_roi).sum(), 53)
        self.assertEqual(annotation.compute_highlights()[-1][1], 53)

    def test_native_scale_and_extrema_are_kept_when_refreshing(self):
        raw = np.ones((10, 10)) * 20
        raw[2, 3] = 50
        annotation = polygon(((0, 0), (20, 0), (0, 20)), raw, (.5, .5))
        np.testing.assert_array_equal(annotation._scene_scale, [.5, .5])
        self.assertEqual(annotation.ellipse_items[1].pos(), QPointF(7, 5))  # Native pixel centre.
        before = annotation.data_roi.copy()
        annotation.compute_temp_data([], raw + 5)
        annotation.compute_highlights()
        np.testing.assert_allclose(annotation.data_roi, before + 5, equal_nan=True)
        self.assertEqual(annotation.area, 55)

    def test_empty_or_all_nodata_polygon_does_not_create_fake_measurement(self):
        for vertices, raw in [(((.01, .01), (.1, .01), (.01, .1)), np.ones((10, 10))),
                              (TRIANGLE, np.full((10, 10), np.nan))]:
            with self.assertRaises(ValueError):
                polygon(vertices, raw)

    def test_crop_keeps_native_rgb_resolution_and_transparency_without_pinning_full_image(self):
        annotation = polygon()
        rgb = np.full((60, 60, 3), 200, np.uint8)
        roi = annotation.crop_pixels(rgb, (10, 10))
        self.assertEqual(roi.shape, (60, 60, 4))
        self.assertEqual(roi[1, 1, 3], 255)
        self.assertEqual(roi[-1, -1, 3], 0)
        self.assertFalse(np.shares_memory(rgb, roi))
        roi[0, 0, 0] = 0
        self.assertEqual(rgb[0, 0, 0], 200)

    def test_ir_rgb_compute_data_uses_scene_dimensions_and_exact_native_thermal_data(self):
        annotation = polygon()
        ir = np.full((20, 20, 3), 50, np.uint8)
        rgb = np.full((120, 120, 3), 200, np.uint8)
        raw = np.arange(100.).reshape(10, 10)
        roi_ir, roi_rgb = annotation.compute_data([], raw, rgb, ir)
        self.assertEqual(roi_ir.shape, (10, 10, 4))
        self.assertEqual(roi_rgb.shape, (60, 60, 4))
        self.assertEqual(annotation.data_roi.shape, (5, 5))
        self.assertEqual(annotation.region_mask.sum(), 15)
        self.assertIs(annotation.roi_rgb, roi_rgb)

    def test_numbered_vertices_are_geometry_and_temperature_markers_are_zoom_independent(self):
        annotation = polygon()
        path = annotation.main_item.path()
        self.assertEqual(path.elementCount(), 4)
        self.assertEqual((path.elementAt(3).x, path.elementAt(3).y), (0, 0))
        self.assertEqual(annotation.main_item.brush().style(), Qt.BrushStyle.NoBrush)
        self.assertTrue(annotation.main_item.pen().isCosmetic())
        geometry, temperatures = measurement_items(annotation)
        self.assertEqual(len(geometry), 7)
        self.assertEqual(len(temperatures), 4)
        self.assertEqual([item.toPlainText() for item in annotation.text_items[2:]], ['P1', 'P2', 'P3'])
        for item in geometry[1:] + temperatures:
            self.assertTrue(item.flags() & QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)

    def test_fahrenheit_is_display_only(self):
        annotation = polygon()
        before = annotation.data_roi.copy()
        highlights = dict(annotation.compute_highlights('F'))
        self.assertAlmostEqual(float(highlights['Average Temp. [°F]']), annotation.tmean * 1.8 + 32)
        self.assertAlmostEqual(float(highlights['Std. Dev. Temp. [°F]']), annotation.tstd * 1.8)
        annotation.create_items('F')
        self.assertTrue(annotation.text_items[0].toPlainText().endswith('°F'))
        np.testing.assert_array_equal(annotation.data_roi, before)


class PolygonDrawingTests(QtTests):
    def setUp(self):
        super().setUp()
        self.viewer = PhotoViewer(None)
        self.addCleanup(self.viewer.close)
        self.viewer.resize(520, 380)
        pixmap = QPixmap(320, 240)
        pixmap.fill(Qt.GlobalColor.white)
        self.viewer.setPhoto(pixmap)
        self.viewer.show()
        self.app.processEvents()
        self.viewer.set_measurement_mode('polygon')
        self.completed = []
        self.viewer.endDrawing_polygon_meas.connect(lambda item, points: self.completed.append((item, points)))

    def click(self, x=30, y=40, button=Qt.MouseButton.LeftButton):
        QTest.mouseClick(self.viewer.viewport(), button, pos=self.viewer.mapFromScene(QPointF(x, y)))

    def test_three_vertices_right_click_closes_without_adding_point_or_magnifier(self):
        for point in ((30, 40), (170, 40), (170, 160)):
            self.click(*point)
        self.click(200, 200, Qt.MouseButton.RightButton)
        self.assertEqual(len(self.completed), 1)
        item, points = self.completed[0]
        self.assertEqual(len(points), 3)
        self.assertEqual(item.path().elementCount(), 4)
        self.assertEqual(item.path().elementAt(3).x, points[0].x())
        self.assertIs(item.scene(), self.viewer.scene())
        self.assertFalse(self.viewer.polygon_meas)
        self.assertFalse(self.viewer.magnifying_glass.isVisible())

    def test_two_points_cannot_finish_polygon(self):
        self.click()
        self.click(170, 40)
        self.click(button=Qt.MouseButton.RightButton)
        self.assertEqual(self.completed, [])
        self.assertTrue(self.viewer.polygon_meas)
        self.assertEqual(len(self.viewer._polyline_points), 2)

    def test_crossing_edges_keep_editable_draft_until_undo(self):
        for point in ((30, 40), (170, 160), (30, 160), (170, 40)):
            self.click(*point)
        self.click(button=Qt.MouseButton.RightButton)
        self.assertEqual(self.completed, [])
        self.assertTrue(self.viewer.polygon_meas)
        QTest.keyClick(self.viewer, Qt.Key.Key_Backspace)
        self.click(button=Qt.MouseButton.RightButton)
        self.assertEqual(len(self.completed), 1)

    def test_hover_includes_closing_edge_but_is_not_committed(self):
        self.click()
        self.click(170, 40)
        QTest.mouseMove(self.viewer.viewport(), self.viewer.mapFromScene(QPointF(170, 160)))
        self.assertEqual(self.viewer._polyline_hover_item.path().elementCount(), 3)
        self.assertEqual(len(self.viewer._polyline_points), 2)

    def test_escape_tool_switch_and_scene_cleanup_discard_only_draft(self):
        for operation in (lambda: QTest.keyClick(self.viewer, Qt.Key.Key_Escape),
                          lambda: self.viewer.set_measurement_mode('line'), self.viewer.clean_complete):
            self.viewer.set_measurement_mode('polygon')
            self.click()
            self.click(170, 40)
            draft = self.viewer._polyline_item
            operation()
            self.assertIsNone(draft.scene())
            self.assertFalse(self.viewer.polygon_meas)
            self.assertEqual(self.completed, [])

    def test_outside_click_does_not_add_a_vertex(self):
        self.viewer.scale(.5, .5)
        self.click(-20, 30)
        self.click(340, 100)
        self.assertEqual(self.viewer._polyline_points, [])


class PolygonIntegrationTests(QtTests):
    def setUp(self):
        super().setUp()
        self.window = DroneIrWindow()
        self.addCleanup(self.window.close)
        raw = np.fromfunction(lambda y, x: y + x, (80, 100))
        self.window.images = [OrthoProcessedIm(SAMPLE, '', raw.copy()) for _ in range(2)]
        self.window.ir_imgs = ['Frame 1', 'Frame 2']
        self.window.n_imgs = 2
        self.window.active_image = 0
        self.window.work_image = self.window.images[0]
        self.window.has_rgb = False
        self.window._populate_picture_navigation()
        self.window._preview_buffer = np.full((160, 200, 3), 255, np.uint8)
        pixmap = QPixmap(200, 160)
        pixmap.fill(Qt.GlobalColor.white)
        self.window.viewer.setPhoto(pixmap)
        self.dialog_patch = patch.object(self.window, '_show_rectangle_measurement')
        self.dialog = self.dialog_patch.start()
        self.addCleanup(self.dialog_patch.stop)

    def add_annotation(self):
        points = [QPointF(*point) for point in ((20, 40), (120, 40), (20, 100))]
        item = QGraphicsPathItem()
        self.window.viewer.scene().addItem(item)
        self.window.add_polygon_meas(item, points)
        return self.window.work_image.meas_polygon_list[-1]

    def test_annotation_is_registered_in_tree_navigation_dialog_and_native_mask(self):
        annotation = self.add_annotation()
        self.assertEqual(annotation.name, 'polygon_measure_1')
        self.assertEqual(annotation.area, 755)  # Includes five pixel centres on the diagonal.
        self.assertEqual(annotation.data_roi.shape, (30, 50))
        category = self.window.model.findItems(POLYGON_MEAS_NAME)[0]
        self.assertEqual(category.child(0).text(), annotation.name)
        self.assertEqual(annotation_count(self.window.work_image), 1)
        model = self.window.picture_navigation.model
        self.assertEqual(model.data(model.index(0), ANNOTATIONS_ROLE), 1)
        self.assertIn('1 polygons', model.data(model.index(0), Qt.ItemDataRole.ToolTipRole))
        self.assertEqual(self.dialog.call_args.args[1].shape, (60, 100, 4))
        self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_toolbar_workflow_finishes_status_and_adds_area(self):
        self.window.resize(1400, 900)
        self.window.show()
        self.app.processEvents()
        self.window.actionPolygon_meas.setEnabled(True)
        self.window.actionPolygon_meas.trigger()
        viewer = self.window.viewer
        for point in ((20, 40), (120, 40), (20, 100)):
            QTest.mouseClick(viewer.viewport(), Qt.MouseButton.LeftButton, pos=viewer.mapFromScene(QPointF(*point)))
        QTest.mouseClick(viewer.viewport(), Qt.MouseButton.RightButton, pos=viewer.mapFromScene(QPointF(160, 130)))
        self.assertEqual(len(self.window.work_image.meas_polygon_list), 1)
        self.dialog.assert_called_once()
        self.assertFalse(viewer.polygon_meas)
        self.assertTrue(self.window.actionHand_selector.isChecked())
        self.assertIn('Waiting for tool selection', self.window.label_status.text())

    def test_retrace_refresh_and_color_preserve_shape_mask_native_scale(self):
        annotation = self.add_annotation()
        values, mask = annotation.data_roi.copy(), annotation.region_mask.copy()
        self.window.viewer.pen_meas.setColor(QColor('blue'))
        self.window.retrace_items()
        self.assertEqual(annotation.main_item.pen().color(), QColor('blue'))
        self.window.work_image.raw_data_undis += 5
        self.window.refresh_measurements_from_raw_data()
        self.window.retrace_items()
        np.testing.assert_allclose(annotation.data_roi, values + 5, equal_nan=True)
        np.testing.assert_array_equal(annotation.region_mask, mask)
        self.assertTrue(all(item.scene() is self.window.viewer.scene() for item in annotation.text_items))

    def test_category_and_individual_visibility_and_global_markers(self):
        annotation = self.add_annotation()
        category = self.window.model.findItems(POLYGON_MEAS_NAME)[0]
        category.setCheckState(Qt.CheckState.Unchecked)
        self.assertFalse(annotation.visible)
        self.assertTrue(all(not item.isVisible() for group in measurement_items(annotation) for item in group))
        category.child(0).setCheckState(Qt.CheckState.Checked)
        self.window.hide_temperature_markers(True)
        geometry, temperatures = measurement_items(annotation)
        self.assertTrue(all(item.isVisible() for item in geometry))
        self.assertTrue(all(not item.isVisible() for item in temperatures))

    def test_tree_and_polygon_interior_pick_select_matching_annotation(self):
        annotation = self.add_annotation()
        self.window.treeView.setCurrentIndex(self.window._annotation_tree_items[id(annotation)].index())
        self.assertIs(self.window.viewer.selected_annotation, annotation)
        self.window.viewer.set_selected_annotation(None)
        point = self.window.viewer.mapFromScene(QPointF(55, 60))
        self.assertIs(self.window.viewer.annotation_at(point), annotation)
        self.assertEqual(len(self.window.viewer.selection_items), 0)
        self.window.select_annotation(annotation)
        self.assertEqual(len(self.window.viewer.selection_items), 2)

    def test_reopen_individual_delete_and_bulk_delete_do_not_touch_rectangles(self):
        annotation = self.add_annotation()
        rectangle = RectMeas(QGraphicsRectItem(QRectF(10, 10, 20, 20)))
        rectangle.name = 'rect_measure_1'
        rectangle.compute_temp_data(rectangle.get_coord_from_item(rectangle.main_item), self.window.work_image.raw_data_undis)
        rectangle.compute_highlights()
        rectangle.create_items()
        self.window.work_image.meas_rect_list.append(rectangle)
        self.window.retrace_items()
        category = self.window.model.findItems(POLYGON_MEAS_NAME)[0]
        self.window.showAnnotation(category.child(0))
        self.assertEqual(self.dialog.call_count, 2)
        self.window.deleteAnnotation(category.child(0))
        self.assertIsNone(annotation.main_item.scene())
        self.assertEqual(self.window.work_image.meas_rect_list, [rectangle])
        self.add_annotation()
        self.window.remove_annotations('polygon')
        self.assertEqual(self.window.work_image.meas_polygon_list, [])
        self.assertEqual(annotation_count(self.window.work_image), 1)

    def test_action_icons_are_available_only_in_thermal_single_view(self):
        action = self.window.actionPolygon_meas
        self.assertFalse(action.isEnabled())
        self.assertFalse(action.icon().isNull())
        self.assertFalse(self.window.pushButton_delete_polygons.icon().isNull())
        self.window.toggle_thermal_actions(True)
        self.assertTrue(action.isEnabled())
        self.window.on_tab_change(1)
        self.assertFalse(action.isEnabled())
        self.window.on_tab_change(0)
        self.assertTrue(action.isEnabled())
        self.window.toggle_thermal_actions(False)
        self.assertFalse(action.isEnabled())

    def test_navigation_cancels_draft_and_completed_measurement_survives(self):
        annotation = self.add_annotation()
        self.window.actionPolygon_meas.setEnabled(True)
        self.window.actionPolygon_meas.trigger()
        viewer = self.window.viewer
        viewer._polyline_points = [QPointF(20, 40)]
        viewer._update_polyline_preview()
        draft = viewer._polyline_item
        with patch.object(self.window, 'switch_image_data'), patch.object(self.window, 'update_img_preview'):
            self.window.update_img_to_preview('plus')
        self.assertFalse(viewer.polygon_meas)
        self.assertIsNone(draft.scene())
        self.assertIn(annotation, self.window.images[0].meas_polygon_list)
        self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_invalid_nodata_area_warns_without_storing_a_polygon(self):
        self.window.work_image.raw_data_undis[:] = np.nan
        item = QGraphicsPathItem()
        self.window.viewer.scene().addItem(item)
        with patch('main.QMessageBox.warning') as warning:
            self.window.add_polygon_meas(item, [QPointF(*point) for point in ((20, 40), (120, 40), (20, 100))])
        warning.assert_called_once()
        self.assertEqual(self.window.work_image.meas_polygon_list, [])
        self.assertIsNone(item.scene())
        self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_picture_switch_keeps_visibility_and_exact_mask_independent(self):
        annotation = self.add_annotation()
        self.window.model.findItems(POLYGON_MEAS_NAME)[0].setCheckState(Qt.CheckState.Unchecked)
        self.window.work_image = self.window.images[1]
        self.window.retrace_items()
        self.assertEqual(self.window.model.findItems(POLYGON_MEAS_NAME)[0].rowCount(), 0)
        self.window.work_image = self.window.images[0]
        self.window.retrace_items()
        self.assertFalse(annotation.visible)
        self.assertEqual(annotation.area, 755)
        self.assertEqual(self.window.model.findItems(POLYGON_MEAS_NAME)[0].checkState(), Qt.CheckState.Unchecked)

    def test_export_has_closed_polygon_not_selection_halo_and_plain_has_no_annotations(self):
        annotation = self.add_annotation()
        self.window.viewer.pen_meas.setColor(QColor('red'))
        self.window.retrace_items()
        self.window.select_annotation(annotation)
        with tempfile.TemporaryDirectory() as folder:
            annotated = self.window.save_image(folder, 'polygon.png', include_legend=False, include_measurements=True)
            plain = self.window.save_image(folder, 'plain.png', include_legend=False, include_measurements=False)
            saved, clean = QImage(annotated), QImage(plain)
            self.assertEqual(saved.size(), self.window.viewer._photo.pixmap().size())
            self.assertEqual(saved.pixelColor(20, 70), QColor('red'))  # closing edge
            self.assertEqual(clean.pixelColor(20, 70), QColor('white'))
        self.assertTrue(all(item.isVisible() for item in self.window.viewer.selection_items))

    def test_real_dialog_has_ir_only_dual_view_and_native_masked_surface(self):
        annotation = self.add_annotation()
        self.dialog_patch.stop()
        seen = []
        def inspect(dialog):
            seen.append(dialog)
            self.assertEqual(dialog.windowTitle(), 'Polygon Area Measurement')
            self.assertFalse(dialog.dual_view.scene2.items()[0].pixmap().isNull())
            self.assertTrue(np.isnan(dialog.data).any())
            self.assertLessEqual(max(dialog.data.shape), 48)
            return 0
        with patch.object(Meas3dDialog, 'exec', inspect):
            self.window._show_rectangle_measurement(annotation)
        self.assertEqual(len(seen), 1)

    def test_native_rgb_roi_is_built_off_gui_thread_and_cached(self):
        annotation = self.add_annotation()
        self.dialog_patch.stop()
        self.window.has_rgb = annotation.has_rgb = True
        threads, dialog_count = [], []
        native = np.full((960, 1200, 3), 180, np.uint8)
        def build(_image):
            threads.append(get_ident())
            return native
        def inspect(dialog):
            dialog_count.append(True)
            deadline = time.monotonic() + 3
            while annotation.roi_rgb is None and time.monotonic() < deadline:
                QTest.qWait(10)
            self.assertIsNotNone(annotation.roi_rgb)
            self.assertEqual(annotation.roi_rgb.shape, (360, 600, 4))
            self.assertEqual(annotation.roi_rgb[-1, -1, 3], 0)
            self.assertEqual(dialog.dual_view.scene1.items()[0].pixmap().size().width(), 600)
            return 0
        with patch('main.tt.full_rgb_crop', side_effect=build), patch('main.tt.rgb_cache_key', return_value=('rgb',)), \
                patch.object(Meas3dDialog, 'exec', inspect):
            self.window._show_rectangle_measurement(annotation)
            self.window._show_rectangle_measurement(annotation)
        self.assertEqual(len(threads), 1)
        self.assertNotEqual(threads[0], get_ident())
        self.assertEqual(len(dialog_count), 2)

    def test_rgb_worker_can_finish_after_dialog_closes_and_does_not_restore_deleted_annotation(self):
        for delete in (False, True):
            annotation = self.add_annotation()
            self.dialog_patch.stop()
            self.window.has_rgb = annotation.has_rgb = True
            started, release = Event(), Event()
            def build(_image):
                started.set()
                release.wait(3)
                return np.ones((960, 1200, 3), np.uint8)
            try:
                with patch('main.tt.full_rgb_crop', side_effect=build), \
                        patch('main.tt.rgb_cache_key', return_value=('rgb',)), \
                        patch.object(Meas3dDialog, 'exec', return_value=0):
                    self.window._show_rectangle_measurement(annotation)
                    self.assertTrue(started.wait(1))
                    if delete:
                        self.window.remove_annotations('polygon')
                    release.set()
                    deadline = time.monotonic() + 3
                    while self.window._area_jobs and time.monotonic() < deadline:
                        QTest.qWait(10)
                    self.assertFalse(self.window._area_jobs)
            finally:
                release.set()
                self.window._area_pool.waitForDone()
            if delete:
                self.assertIsNone(annotation.roi_rgb)
            else:
                self.assertEqual(annotation.roi_rgb.shape, (360, 600, 4))
            self.dialog = self.dialog_patch.start()


class PolygonAnalyticsDialogTests(QtTests):
    def examples(self):
        raw = np.arange(100.).reshape(10, 10)
        raw[0, 0] = np.nan
        annotation = polygon(raw=raw)
        annotation.name = 'polygon_measure_1'
        image = OrthoProcessedIm(SAMPLE, '', raw)
        image.meas_polygon_list.append(annotation)
        return image, annotation

    def test_analytics_statistics_histogram_and_pixels_use_only_polygon(self):
        image, annotation = self.examples()
        rows = calculate_statistics(snapshot_measurements([image]))
        row = rows[0]
        self.assertEqual(row.kind, 'Polygon')
        self.assertEqual(row.pixels, 55)
        self.assertEqual(row.valid_count, 54)
        self.assertEqual(row.shape_text, '10 × 10 masked matrix')
        self.assertAlmostEqual(row.mean, np.nanmean(annotation.data_roi))
        self.assertAlmostEqual(row.std, np.nanstd(annotation.data_roi))
        self.assertEqual(histogram_distribution(rows).counts[0].sum(), 54)
        self.assertFalse(row.samples.flags.writeable)
        self.assertFalse(row.region_mask.flags.writeable)
        self.assertTrue(annotation.data_roi.flags.writeable)

    def test_analytics_uses_stored_masked_samples_after_raw_release(self):
        image, annotation = self.examples()
        image.raw_data_undis = None
        rows = calculate_statistics(snapshot_measurements([image]))
        self.assertEqual(rows[0].pixels, annotation.area)
        self.assertEqual(rows[0].valid_count, 54)

    def test_csv_skips_exterior_and_preserves_inside_nodata_row_and_coordinates(self):
        image, _ = self.examples()
        records = calculate_statistics(snapshot_measurements([image]))
        output = io.StringIO()
        write_samples_csv(output, records)
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(rows), 55)
        self.assertEqual(rows[0]['Valid'], '0')
        self.assertTrue(all(int(row['Matrix row (0-based)']) + int(row['Matrix column (0-based)']) <= 9 for row in rows))
        output = io.StringIO()
        write_statistics_csv(output, records)
        summary = list(csv.DictReader(io.StringIO(output.getvalue())))[0]
        self.assertEqual(summary['Measurement pixels'], '55')
        self.assertEqual(summary['Valid samples'], '54')

    def test_analytics_polygon_icon_filter_numeric_sort_and_histogram_dialog(self):
        image, _ = self.examples()
        records = calculate_statistics(snapshot_measurements([image]))
        model = AnalyticsTableModel(records)
        proxy = AnalyticsFilterProxy()
        proxy.setSourceModel(model)
        proxy.set_column_filter(2, {'Polygon'})
        proxy.sort(3, Qt.SortOrder.DescendingOrder)
        self.assertEqual(proxy.rowCount(), 1)
        self.assertIs(proxy.index(0, 0).data(RECORD_ROLE), records[0])
        self.assertFalse(model.index(0, 2).data(Qt.ItemDataRole.DecorationRole).isNull())
        dialog = HistogramDialog(records)
        self.addCleanup(dialog.close)
        dialog.normalization.setCurrentIndex(1)
        dialog.bins.setValue(12)
        deadline = time.monotonic() + 3
        while dialog.distribution is None and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertIsNotNone(dialog.distribution)
        self.assertEqual(sum(patch.get_height() for patch in dialog.axes.patches), 54)

    def test_3d_repeated_plotting_retains_nan_exterior_and_full_statistics(self):
        annotation = polygon(((0, 0), (400, 0), (0, 300)), np.ones((300, 400)) * 20)
        dialog = Meas3dDialog(annotation, temp_unit='F')
        self.addCleanup(dialog.close)
        for palette in ('inferno', 'viridis'):
            dialog.surface_from_image_matplot(palette, 256, 'c', 'c')
            self.assertLessEqual(max(dialog.data.shape), 48)
            self.assertTrue(np.isnan(dialog.data[-1, -1]))
            np.testing.assert_allclose(dialog.data[np.isfinite(dialog.data)], 68, atol=1e-5)
        self.assertEqual(annotation.data_roi.shape, (300, 400))
        self.assertEqual(annotation.tmean, 20)

    def test_area_summary_formats_display_without_rounding_measurements_or_truncating_labels(self):
        _, annotation = self.examples()
        dialog = Meas3dDialog(annotation)
        self.addCleanup(dialog.close)
        dialog.resize(1000, 700)
        dialog.show()
        self.app.processEvents()
        self.assertTrue(dialog.tableView.horizontalHeader().isHidden())
        self.assertTrue(dialog.tableView.verticalHeader().isHidden())
        self.assertEqual(dialog.model.index(4, 1).data(), f'{annotation.tmean:.2f}')
        self.assertEqual(float(dialog.model.index(4, 1).data(Qt.ItemDataRole.ToolTipRole)), annotation.tmean)
        self.assertEqual(dialog.model.index(1, 1).data(), '55')
        self.assertGreaterEqual(dialog.tableView.columnWidth(0),
                                dialog.tableView.fontMetrics().horizontalAdvance('Valid temperature pixels'))
        self.assertEqual(dialog.verticalLayout_3.count(), 2)  # Toolbar + filling canvas; no expanding spacer.

    def test_thin_region_survives_bounded_mesh_without_filling_exterior(self):
        annotation = polygon(((0, 0), (400, 0), (400, 1), (0, 1)), np.ones((300, 400)) * 20)
        surface = _area_display_surface(annotation.data_roi, annotation.region_mask)
        self.assertTrue(np.isfinite(surface).any())
        self.assertLessEqual(max(surface.shape), 48)

    def test_report_table_uses_exact_area_statistics_and_vertex_count(self):
        from tools.report_tools import add_table_from_annotations
        _, annotation = self.examples()
        document = Mock()
        table = document.add_table.return_value
        table.rows = [Mock(cells=[Mock(text='', paragraphs=[]) for _ in range(7)])]
        table.add_row.return_value.cells = [Mock(text='', paragraphs=[]) for _ in range(7)]
        add_table_from_annotations(document, [annotation], annotation_type='polygon')
        document.add_table.assert_called_once_with(rows=1, cols=7)
        values = [cell.text for cell in table.add_row.return_value.cells]
        self.assertEqual(values[0], annotation.name)
        self.assertEqual(values[-2:], ['55', '3'])
        self.assertEqual(values[3], f'{annotation.tmean:.2f}')


if __name__ == '__main__':
    unittest.main()
