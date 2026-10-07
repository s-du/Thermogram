import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
logger = types.ModuleType('utils.logger')
for name in ('info', 'error', 'debug', 'warning'):
    setattr(logger, name, lambda *_args, **_kwargs: None)
sys.modules.setdefault('utils.logger', logger)

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication, QGraphicsItem, QGraphicsLineItem, QGraphicsPathItem, QGraphicsScene

from main import DroneIrWindow, LINE_MEAS_NAME, POLYLINE_MEAS_NAME
from gui.polyline_dialog import PolylineMeasurementDialog
from tools.core import LineMeas, OrthoProcessedIm, PolylineMeas
from utils.picture_navigation import ANNOTATIONS_ROLE, annotation_count
from gui.widgets import PhotoViewer

SAMPLE = str(Path('resources/img/M5T_IR.JPG').resolve())


def make_measurement(coords=((1, 1), (4, 1), (4, 5)), raw=None, scale=(1., 1.)):
    points = [QPointF(*point) for point in coords]
    path = QPainterPath()
    if points:
        path.moveTo(points[0])
        for point in points[1:]:
            path.lineTo(point)
    item = QGraphicsPathItem(path)
    item.setPen(QPen(QColor('red'), 2))
    measurement = PolylineMeas(item, points)
    if raw is None:
        raw = np.fromfunction(lambda y, x: 100 * y + x, (20, 20))
    measurement.compute_data(raw, *scale)
    measurement.compute_highlights()
    measurement.create_items()
    return measurement


class QtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # Turn Qt slot exceptions into a test failure, not a modal error dialog.
        self.qt_errors = []
        self.exception_hook = sys.excepthook
        sys.excepthook = lambda *_args: self.qt_errors.append(str(_args[1]))
        self.addCleanup(setattr, sys, 'excepthook', self.exception_hook)

    def tearDown(self):
        self.app.processEvents()
        self.assertEqual(self.qt_errors, [])


class PolylineSamplingTests(QtTests):
    def test_bent_profile_follows_segments_and_includes_each_shared_vertex_once(self):
        measurement = make_measurement()
        np.testing.assert_array_equal(measurement.data_roi, [101, 102, 103, 104, 204, 304, 404, 504])
        np.testing.assert_array_equal(measurement.vertex_indices, [0, 3, 7])
        np.testing.assert_array_equal(measurement.vertex_distances, [0, 3, 7])
        np.testing.assert_array_equal(measurement.sample_distances, np.arange(8))
        np.testing.assert_array_equal(measurement.sample_points[measurement.vertex_indices], [[1, 1], [4, 1], [4, 5]])
        self.assertEqual(measurement.total_length, 7.)
        self.assertEqual(measurement.vertex_count, 3)
        self.assertEqual((measurement.tmin, measurement.tmax), (101., 504.))
        self.assertAlmostEqual(measurement.tmean, 228.25)

    def test_diagonal_distance_uses_native_euclidean_lengths(self):
        measurement = make_measurement([(0, 0), (3, 4), (6, 4)])
        np.testing.assert_allclose(measurement.vertex_distances, [0, 5, 8])
        self.assertEqual(len(measurement.data_roi), 9)
        self.assertEqual(measurement.data_roi[-1], 406)
        self.assertTrue(np.all(np.diff(measurement.sample_distances) <= 1 + 1e-12))

    def test_scene_scale_is_preserved_on_temperature_recomputation(self):
        raw = np.arange(200, dtype=float).reshape(10, 20)
        measurement = make_measurement([(2, 4), (10, 4), (10, 20)], raw, (.5, .25))
        np.testing.assert_allclose(measurement.raw_vertices, [[1, 1], [5, 1], [5, 5]])
        np.testing.assert_allclose(measurement.vertex_distances, [0, 4, 8])
        before = measurement.data_roi.copy()
        measurement.compute_data(raw + 10)
        np.testing.assert_allclose(measurement.data_roi, before + 10)
        np.testing.assert_allclose(measurement.sample_points[measurement.vertex_indices], [[2, 4], [10, 4], [10, 20]])

    def test_short_segment_still_has_both_endpoints(self):
        measurement = make_measurement([(1, 1), (1.25, 1), (1.5, 1)])
        np.testing.assert_allclose(measurement.sample_distances, [0, .25, .5])
        np.testing.assert_array_equal(measurement.vertex_indices, [0, 1, 2])

    def test_invalid_geometry_and_scale_are_rejected(self):
        for points in ([], [(1, 1)], [(1, 1), (1, 1)], [(-1, 1), (2, 2)],
                       [(1, 1), (20, 1)], [(float('nan'), 1), (2, 2)]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                make_measurement(points)
        for scale in ((0, 1), (-1, 1), (1, float('inf'))):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                make_measurement(scale=scale)

    def test_missing_raw_data_is_rejected(self):
        measurement = PolylineMeas(QGraphicsPathItem(), [QPointF(1, 1), QPointF(2, 2)])
        for raw in (None, np.zeros(10), np.zeros((0, 0)), np.full((20, 20), np.nan)):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                measurement.compute_data(raw)

    def test_nodata_pixels_remain_gaps_and_statistics_use_finite_samples(self):
        raw = np.zeros((20, 20))
        raw[1, 1:5] = [10, np.nan, np.inf, 20]
        measurement = make_measurement([(1, 1), (4, 1)], raw)
        np.testing.assert_allclose(measurement.data_roi, [10, np.nan, np.nan, 20], equal_nan=True)
        self.assertEqual((measurement.tmin, measurement.tmax, measurement.tmean), (10, 20, 15))

    def test_vertex_labels_and_markers_are_zoom_independent(self):
        measurement = make_measurement()
        self.assertTrue(measurement.main_item.pen().isCosmetic())
        for number, (marker, label) in enumerate(zip(measurement.spot_items[:3], measurement.text_items[:3]), 1):
            self.assertTrue(marker.flags() & QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            self.assertTrue(label.flags() & QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            self.assertTrue(marker.pen().isCosmetic())
            self.assertEqual(label.toPlainText(), f'P{number}')
            self.assertEqual(marker.pos(), measurement.vertices[number - 1])

    def test_annotations_are_preserved_in_scene_rendering(self):
        measurement = make_measurement([(20, 40), (100, 40), (100, 80)], np.zeros((100, 200)))
        scene = QGraphicsScene()
        scene.setSceneRect(0, 0, 200, 100)
        for item in [measurement.main_item, *measurement.spot_items, *measurement.text_items]:
            scene.addItem(item)
        image = QImage(200, 100, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        scene.render(painter, QRectF(0, 0, 200, 100), scene.sceneRect())
        painter.end()
        self.assertEqual(image.pixelColor(60, 40), QColor('red'))
        self.assertEqual(image.pixelColor(100, 60), QColor('red'))


class PolylineDrawingTests(QtTests):
    def setUp(self):
        super().setUp()
        self.viewer = PhotoViewer(None)
        self.viewer.resize(520, 380)
        pixmap = QPixmap(320, 240)
        pixmap.fill(Qt.GlobalColor.white)
        self.viewer.setPhoto(pixmap)
        self.viewer.show()
        self.app.processEvents()
        self.viewer.set_measurement_mode('polyline')
        self.finished = QSignalSpy(self.viewer.endDrawing_polyline_meas)
        # QSignalSpy/QVariant cannot retain non-QObject graphics-item pointers;
        # Python receivers are the same route used by the main window.
        self.completions = []
        self.viewer.endDrawing_polyline_meas.connect(lambda item, points: self.completions.append((item, points)))
        self.addCleanup(self.viewer.close)

    def click(self, x=50, y=50, button=Qt.MouseButton.LeftButton):
        QTest.mouseClick(self.viewer.viewport(), button, pos=self.viewer.mapFromScene(QPointF(x, y)))

    def test_left_clicks_add_points_and_right_click_commits_without_extra_point(self):
        for point in ((30, 40), (170, 40), (170, 160)):
            self.click(*point)
        points = self.viewer._polyline_points.copy()
        self.assertEqual(len(points), 3)
        self.click(200, 190, Qt.MouseButton.RightButton)
        self.assertEqual(len(self.finished), 1)
        path_item, vertices = self.completions[0]
        self.assertEqual(vertices, points)
        self.assertEqual(path_item.path().elementCount(), 3)
        self.assertIs(path_item.scene(), self.viewer.scene())
        self.assertFalse(self.viewer.polyline_meas)
        self.assertEqual(self.viewer._polyline_points, [])
        self.assertFalse(self.viewer.right_mouse_pressed)
        self.assertFalse(self.viewer.magnifying_glass.isVisible())

    def test_right_click_requires_two_different_points(self):
        self.click(button=Qt.MouseButton.RightButton)
        self.click()
        self.click()
        self.click(button=Qt.MouseButton.RightButton)
        self.assertEqual(len(self.finished), 0)
        self.assertTrue(self.viewer.polyline_meas)
        self.assertEqual(len(self.viewer._polyline_points), 1)
        self.click(120, 140)
        self.click(button=Qt.MouseButton.RightButton)
        self.assertEqual(len(self.finished), 1)

    def test_cursor_preview_is_not_a_committed_vertex(self):
        self.click(30, 40)
        self.click(170, 40)
        QTest.mouseMove(self.viewer.viewport(), self.viewer.mapFromScene(QPointF(250, 200)))
        self.assertTrue(self.viewer._polyline_hover_item.isVisible())
        self.assertEqual(self.viewer._polyline_item.path().elementCount(), 2)
        self.click(250, 200, Qt.MouseButton.RightButton)
        self.assertEqual(len(self.finished[0][1]), 2)

    def test_backspace_undo_and_escape_discard_without_annotation(self):
        self.click(30, 40)
        self.click(170, 40)
        QTest.keyClick(self.viewer, Qt.Key.Key_Backspace)
        self.assertEqual(len(self.viewer._polyline_points), 1)
        self.assertEqual(len(self.viewer._polyline_markers), 2)
        QTest.keyClick(self.viewer, Qt.Key.Key_Delete)
        QTest.mouseMove(self.viewer.viewport(), self.viewer.mapFromScene(QPointF(150, 150)))
        self.assertFalse(self.viewer._polyline_hover_item.isVisible())
        cancelled = QSignalSpy(self.viewer.polylineCancelled)
        QTest.keyClick(self.viewer, Qt.Key.Key_Escape)
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(len(self.finished), 0)
        self.assertIsNone(self.viewer._polyline_item)
        self.assertFalse(self.viewer.polyline_meas)

    def test_click_outside_image_is_ignored(self):
        self.viewer.scale(.5, .5)
        self.click(-20, 30)
        self.click(340, 100)
        self.assertEqual(self.viewer._polyline_points, [])

    def test_tool_switch_removes_only_unfinished_geometry(self):
        completed = QGraphicsLineItem(QLineF(20, 30, 60, 70))
        self.viewer.scene().addItem(completed)
        self.click(30, 40)
        draft = self.viewer._polyline_item
        self.viewer.set_measurement_mode('line')
        self.assertIsNone(draft.scene())
        self.assertIs(completed.scene(), self.viewer.scene())
        self.assertFalse(self.viewer.polyline_meas)
        self.assertTrue(self.viewer.line_meas)

    def test_scene_cleanup_removes_a_draft_without_emitting_a_measurement(self):
        self.click(30, 40)
        self.click(170, 40)
        self.viewer.clean_complete()
        self.assertEqual(len(self.finished), 0)
        self.assertFalse(self.viewer.polyline_meas)
        self.assertIsNone(self.viewer._polyline_item)

    def test_existing_line_and_rectangle_signals_keep_completed_geometry(self):
        for mode, signal in (('line', self.viewer.endDrawing_line_meas), ('rect', self.viewer.endDrawing_rect_meas)):
            with self.subTest(mode=mode):
                self.viewer.set_measurement_mode(mode)
                spy = QSignalSpy(signal)
                items = []
                signal.connect(items.append)
                signal.connect(lambda _: self.viewer.set_measurement_mode(None))
                viewport = self.viewer.viewport()
                QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=self.viewer.mapFromScene(QPointF(20, 20)))
                QTest.mouseMove(viewport, self.viewer.mapFromScene(QPointF(150, 100)))
                QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=self.viewer.mapFromScene(QPointF(150, 100)))
                self.assertEqual(len(spy), 1)
                self.assertIs(items[-1].scene(), self.viewer.scene())


class PolylineIntegrationTests(QtTests):
    def setUp(self):
        super().setUp()
        self.window = DroneIrWindow()
        self.addCleanup(self.window.close)
        raw = np.fromfunction(lambda y, x: y + x, (80, 100))
        self.window.images = [OrthoProcessedIm(SAMPLE, '', raw) for _ in range(2)]
        self.window.ir_imgs = ['Frame 1', 'Frame 2']
        self.window.n_imgs = 2
        self.window.active_image = 0
        self.window.work_image = self.window.images[0]
        self.window._populate_picture_navigation()
        pixmap = QPixmap(200, 160)
        pixmap.fill(Qt.GlobalColor.white)
        self.window.viewer.setPhoto(pixmap)
        self.dialog_patch = patch.object(self.window, '_show_polyline_measurement')
        self.dialog = self.dialog_patch.start()
        self.addCleanup(self.dialog_patch.stop)

    def add_annotation(self):
        measurement = make_measurement([(20, 40), (120, 40), (120, 100)], np.zeros((160, 200)))
        self.window.viewer.scene().addItem(measurement.main_item)
        self.window.add_polyline_meas(measurement.main_item, measurement.vertices)
        return self.window.work_image.meas_polyline_list[-1]

    def test_annotation_is_added_to_tree_navigation_and_measurement_dialog(self):
        annotation = self.add_annotation()
        self.assertEqual(annotation.name, 'polyline_measure_1')
        np.testing.assert_allclose(annotation.raw_vertices, [[10, 20], [60, 20], [60, 50]])
        self.assertEqual(annotation.total_length, 80)
        self.dialog.assert_called_once_with(annotation)
        category = self.window.model.findItems(POLYLINE_MEAS_NAME)[0]
        self.assertEqual(category.child(0).text(), annotation.name)
        self.assertEqual(annotation_count(self.window.work_image), 1)
        model = self.window.picture_navigation.model
        self.assertEqual(model.data(model.index(0), ANNOTATIONS_ROLE), 1)
        self.assertIn('1 polylines', model.data(model.index(0), Qt.ItemDataRole.ToolTipRole))
        self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_retrace_and_temperature_refresh_keep_geometry_and_native_scale(self):
        annotation = self.add_annotation()
        values = annotation.data_roi.copy()
        self.window.retrace_items()
        self.assertIs(annotation.main_item.scene(), self.window.viewer.scene())
        self.window.work_image.raw_data_undis += 5
        self.window.refresh_measurements_from_raw_data()
        np.testing.assert_allclose(annotation.data_roi, values + 5)
        self.window.retrace_items()
        self.assertTrue(all(item.scene() is self.window.viewer.scene() for item in annotation.text_items))

    def test_delete_and_reopen_polyline_do_not_target_line_annotations(self):
        annotation = self.add_annotation()
        line = LineMeas(QGraphicsLineItem(QLineF(10, 10, 30, 10)))
        line.name = 'line_measure_1'
        line.compute_data(self.window.work_image.raw_data_undis)
        line.compute_highlights()
        line.create_items()
        self.window.work_image.meas_line_list.append(line)
        self.window.retrace_items()
        category = self.window.model.findItems(POLYLINE_MEAS_NAME)[0]
        self.window.showAnnotation(category.child(0))
        self.assertEqual(self.dialog.call_count, 2)
        self.window.deleteAnnotation(category.child(0))
        self.assertEqual(self.window.work_image.meas_polyline_list, [])
        self.assertEqual(self.window.work_image.meas_line_list, [line])
        self.assertIsNone(annotation.main_item.scene())
        self.assertEqual(self.window.model.findItems(LINE_MEAS_NAME)[0].child(0).text(), line.name)

    def test_bulk_removal_refreshes_thumbnail_marker(self):
        self.add_annotation()
        self.window.remove_annotations('polyline')
        self.assertEqual(self.window.work_image.meas_polyline_list, [])
        self.assertEqual(annotation_count(self.window.work_image), 0)
        self.assertEqual(self.window.model.findItems(POLYLINE_MEAS_NAME)[0].rowCount(), 0)

    def test_action_uses_svg_and_is_unavailable_for_dual_or_nonthermal_views(self):
        action = self.window.actionPolyline_meas
        self.assertFalse(action.isEnabled())
        self.assertFalse(action.icon().isNull())
        self.window.toggle_thermal_actions(True)
        self.assertTrue(action.isEnabled())
        self.window.on_tab_change(1)
        self.assertFalse(action.isEnabled())
        self.window.on_tab_change(0)
        self.assertTrue(action.isEnabled())
        self.window.toggle_thermal_actions(False)
        self.assertFalse(action.isEnabled())

    def test_image_navigation_cancels_unfinished_polyline(self):
        viewer = self.window.viewer
        self.window.actionPolyline_meas.setEnabled(True)
        self.window.actionPolyline_meas.trigger()
        self.assertTrue(viewer.polyline_meas)
        viewer._polyline_points = [QPointF(20, 40)]
        viewer._update_polyline_preview()
        draft = viewer._polyline_item
        with patch.object(self.window, 'switch_image_data'), patch.object(self.window, 'update_img_preview'):
            self.window.update_img_to_preview('plus')
        self.assertFalse(viewer.polyline_meas)
        self.assertIsNone(draft.scene())
        self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_toolbar_click_draw_and_right_click_complete_real_window_workflow(self):
        self.window.resize(1400, 900)
        self.window.show()
        self.app.processEvents()
        self.window.actionPolyline_meas.setEnabled(True)
        self.window.actionPolyline_meas.trigger()
        viewer = self.window.viewer
        for point in ((20, 40), (120, 40), (120, 100)):
            QTest.mouseClick(viewer.viewport(), Qt.MouseButton.LeftButton,
                             pos=viewer.mapFromScene(QPointF(*point)))
        QTest.mouseClick(viewer.viewport(), Qt.MouseButton.RightButton,
                         pos=viewer.mapFromScene(QPointF(160, 130)))
        self.assertEqual(len(self.window.work_image.meas_polyline_list), 1)
        self.assertEqual(self.window.work_image.meas_polyline_list[0].vertex_count, 3)
        self.dialog.assert_called_once()
        self.assertFalse(viewer.polyline_meas)
        self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_saved_annotated_view_contains_polyline_but_plain_view_does_not(self):
        self.add_annotation()
        self.window.viewer.pen_meas.setColor(QColor('red'))
        self.window.retrace_items()
        with tempfile.TemporaryDirectory() as folder:
            annotated = self.window.save_image(folder, 'annotated.png', include_legend=False, include_measurements=True)
            plain = self.window.save_image(folder, 'plain.png', include_legend=False, include_measurements=False)
            annotated_image, plain_image = QImage(annotated), QImage(plain)
            self.assertEqual(annotated_image.size(), self.window.viewer._photo.pixmap().size())
            self.assertEqual(annotated_image.pixelColor(70, 40), QColor('red'))
            self.assertEqual(plain_image.pixelColor(70, 40), QColor('white'))


class PolylineDialogTests(QtTests):
    def dialog(self, **kwargs):
        measurement = make_measurement()
        dialog = PolylineMeasurementDialog(measurement, SAMPLE, (20, 20), **kwargs)
        self.addCleanup(dialog.close)
        return dialog

    def test_profile_has_numbered_vertices_and_explicit_segment_boundaries(self):
        dialog = self.dialog()
        measurement = dialog.polyline
        np.testing.assert_allclose(dialog.axes.lines[0].get_xdata(), measurement.sample_distances)
        self.assertEqual(len(dialog.segment_boundaries), 3)
        for boundary, distance in zip(dialog.segment_boundaries, measurement.vertex_distances):
            np.testing.assert_allclose(boundary.get_xdata(), [distance, distance])
            self.assertEqual(boundary.get_linestyle(), '--')
        labels = {text.get_text() for text in dialog.axes.texts}
        self.assertTrue({'P1', 'P2', 'P3', 'S1', 'S2'} <= labels)
        self.assertIn('Distance along polyline', dialog.axes.get_xlabel())
        dialog.canvas.draw()
        renderer = dialog.canvas.get_renderer()
        self.assertGreaterEqual(dialog.legend.get_window_extent(renderer).y0,
                                dialog.axes.get_window_extent(renderer).y1 - 1)

    def test_image_vertices_use_native_coordinates_and_preview_resolution(self):
        dialog = self.dialog()
        scale = np.array([dialog.scene.width() / 20, dialog.scene.height() / 20])
        np.testing.assert_allclose(dialog.preview_vertices, dialog.polyline.raw_vertices * scale)
        self.assertEqual([label.toPlainText() for label in dialog.vertex_labels], ['P1', 'P2', 'P3'])
        dialog.resize(1100, 720)
        dialog.show()
        self.app.processEvents()
        mapped = dialog.viewer.transform().mapRect(dialog.scene.sceneRect())
        self.assertLessEqual(mapped.width(), dialog.viewer.viewport().width() + 1)
        self.assertLessEqual(mapped.height(), dialog.viewer.viewport().height() + 1)
        self.assertGreater(mapped.width(), dialog.viewer.viewport().width() * .5)

    def test_selecting_table_vertex_highlights_same_image_and_profile_position(self):
        dialog = self.dialog()
        dialog.vertices_table.setCurrentCell(1, 0)
        self.assertTrue(dialog.selected_vertex.isVisible())
        self.assertEqual(dialog.selected_vertex.pos(), QPointF(*dialog.preview_vertices[1]))
        self.assertTrue(dialog.profile_selection.get_visible())
        np.testing.assert_allclose(dialog.profile_selection.get_xdata(), [3, 3])
        self.assertEqual(dialog.vertices_table.item(1, 0).text(), 'P2')

    def test_fahrenheit_is_display_only_and_missing_preview_does_not_break_profile(self):
        measurement = make_measurement()
        before = measurement.data_roi.copy()
        dialog = PolylineMeasurementDialog(measurement, 'missing-preview.png', (20, 20), temp_unit='F')
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.vertices_table.item(0, 4).text(), f'{101 * 1.8 + 32:.2f}')
        self.assertIn('°F', dialog.vertices_table.horizontalHeaderItem(4).text())
        self.assertEqual(dialog.scene.sceneRect(), QRectF(0, 0, 20, 20))
        np.testing.assert_array_equal(measurement.data_roi, before)

    def test_report_summary_includes_vertices_length_and_temperature_statistics(self):
        from tools.report_tools import add_table_from_annotations
        # Exercise table mapping without generating a document artifact.
        document = Mock()
        table = document.add_table.return_value
        table.rows = [Mock(cells=[Mock(text='', paragraphs=[]) for _ in range(6)])]
        table.add_row.return_value.cells = [Mock(text='', paragraphs=[]) for _ in range(6)]
        measurement = make_measurement()
        measurement.name = 'polyline_measure_1'
        add_table_from_annotations(document, [measurement], annotation_type='polyline')
        document.add_table.assert_called_once_with(rows=1, cols=6)
        values = [cell.text for cell in table.add_row.return_value.cells]
        self.assertEqual(values[:3], ['polyline_measure_1', '3', '7.00'])
        self.assertEqual(values[3:], ['101.00', '504.00', '228.25'])


if __name__ == '__main__':
    unittest.main()
