import os
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
logger = types.ModuleType('utils.logger')
for name in ('info', 'error', 'debug', 'warning'):
    setattr(logger, name, lambda *_args, **_kwargs: None)
sys.modules.setdefault('utils.logger', logger)

import numpy as np
from PyQt6.QtCore import QLineF, QPoint, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QGraphicsLineItem, QGraphicsRectItem

from main import DroneIrWindow, LINE_MEAS_NAME, POINT_MEAS_NAME, POLYLINE_MEAS_NAME, RECT_MEAS_NAME
from tools.core import LineMeas, OrthoProcessedIm, PointMeas, RectMeas
from utils.annotations import measurement_items
from test_polyline_measurements import QtTests, SAMPLE, make_measurement
import tools as tools_package


class AnalysisControlTests(QtTests):
    def setUp(self):
        super().setUp()
        self.window = DroneIrWindow()
        self.addCleanup(self.window.close)
        self.raw = np.fromfunction(lambda y, x: (y + x) / 10, (480, 640))
        self.window.images = [OrthoProcessedIm(SAMPLE, '', self.raw.copy()) for _ in range(2)]
        self.window.work_image = self.window.images[0]
        self.window.n_imgs = 2
        self.window.ir_imgs = ['Frame 1', 'Frame 2']
        self.window._populate_picture_navigation()
        self.window.has_rgb = False
        self.window.dest_path_post = SAMPLE
        self.viewer = self.window.viewer
        pixmap = QPixmap(640, 480)
        pixmap.fill(QColor('white'))
        self.viewer.setPhoto(pixmap)
        self.viewer.set_thermal_data(self.raw)
        self.window.resize(1500, 950)
        self.window.show()
        self.window.show_processing_tab('Measurements')
        self.app.processEvents()
        for action in (self.window.actionLine_meas, self.window.actionRectangle_meas,
                       self.window.actionSpot_meas, self.window.actionPolyline_meas,
                       self.window.actionPolygon_meas, self.window.actionHand_selector):
            action.setEnabled(True)
        self.window.pushButton_hide_markers.setEnabled(True)
        self.window.hand_pan()

    def add_examples(self):
        point = PointMeas(QPointF(100, 100))
        point.name, point.temp = 'spot_measure_1', 20
        point.create_items()
        line = LineMeas(QGraphicsLineItem(QLineF(100, 200, 500, 200)))
        line.name = 'line_measure_1'
        line.compute_data(self.raw)
        line.local_maxima, line.local_minima = np.array([150]), np.array([], dtype=int)
        line.create_items()
        rectangle = RectMeas(QGraphicsRectItem(QRectF(350, 300, 160, 100)))
        rectangle.name = 'rect_measure_1'
        rectangle.compute_temp_data(rectangle.get_coord_from_item(rectangle.main_item), self.raw)
        rectangle.compute_highlights()
        rectangle.create_items()
        polyline = make_measurement([(100, 300), (200, 350), (250, 420)], self.raw)
        polyline.name = 'polyline_measure_1'
        self.window.work_image.meas_point_list = [point]
        self.window.work_image.meas_line_list = [line]
        self.window.work_image.meas_rect_list = [rectangle]
        self.window.work_image.meas_polyline_list = [polyline]
        self.window.retrace_items()
        self.app.processEvents()
        return point, line, rectangle, polyline

    def category(self, name):
        return self.window.model.findItems(name)[0]

    def click_scene(self, point):
        QTest.mouseClick(self.viewer.viewport(), Qt.MouseButton.LeftButton,
                         pos=self.viewer.mapFromScene(QPointF(*point)))
        self.app.processEvents()

    def test_button_is_next_to_color_and_has_a_checkable_svg_icon(self):
        button = self.window.pushButton_hide_markers
        self.assertTrue(button.isCheckable())
        self.assertFalse(button.icon().isNull())
        self.assertEqual(self.window.horizontalLayout_16.indexOf(button),
                         self.window.horizontalLayout_16.indexOf(self.window.pushButton_meas_color) + 1)

    def test_marker_toggle_keeps_geometry_vertices_and_measurement_data(self):
        examples = self.add_examples()
        before = examples[3].data_roi.copy()
        self.window.pushButton_hide_markers.click()
        for annotation in examples:
            geometry, temperatures = measurement_items(annotation)
            self.assertTrue(all(item.isVisible() for item in geometry))
            self.assertTrue(all(not item.isVisible() for item in temperatures))
        np.testing.assert_array_equal(examples[3].data_roi, before)
        self.window.retrace_items()
        self.window.refresh_measurements_from_raw_data()
        self.window.retrace_items()
        self.assertFalse(examples[0].text_item.isVisible())
        self.window.pushButton_hide_markers.click()
        self.assertTrue(examples[0].text_item.isVisible())

    def test_every_category_and_measurement_has_visibility_checkbox(self):
        examples = self.add_examples()
        for name, annotation in zip((POINT_MEAS_NAME, LINE_MEAS_NAME, RECT_MEAS_NAME, POLYLINE_MEAS_NAME), examples):
            category = self.category(name)
            self.assertTrue(category.isCheckable())
            self.assertTrue(category.child(0).isCheckable())
            category.setCheckState(Qt.CheckState.Unchecked)
            self.assertFalse(annotation.visible)
            self.assertTrue(all(not item.isVisible() for group in measurement_items(annotation) for item in group))
            category.child(0).setCheckState(Qt.CheckState.Checked)
            self.assertTrue(annotation.visible)
            self.assertEqual(category.checkState(), Qt.CheckState.Checked)

    def test_mixed_state_and_category_cascade(self):
        point, *_ = self.add_examples()
        second = PointMeas(QPointF(200, 100))
        second.name = 'spot_measure_2'
        second.create_items()
        self.window.work_image.meas_point_list.append(second)
        self.window.retrace_items()
        category = self.category(POINT_MEAS_NAME)
        category.child(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(category.checkState(), Qt.CheckState.PartiallyChecked)
        self.assertFalse(point.visible)
        self.assertTrue(second.visible)
        category.setCheckState(Qt.CheckState.Unchecked)
        self.assertFalse(second.visible)
        category.setCheckState(Qt.CheckState.Checked)
        self.assertTrue(point.visible and second.visible)

    def test_real_checkbox_click_changes_visibility_without_opening_details(self):
        point, *_ = self.add_examples()
        index = self.category(POINT_MEAS_NAME).child(0).index()
        rect = self.window.treeView.visualRect(index)
        QTest.mouseClick(self.window.treeView.viewport(), Qt.MouseButton.LeftButton,
                         pos=QPoint(rect.left() + 8, rect.center().y()))
        self.assertFalse(point.visible)
        self.assertFalse(point.text_item.isVisible())

    def test_visibility_persists_per_picture_and_new_items_respect_hidden_category(self):
        point, *_ = self.add_examples()
        self.category(POINT_MEAS_NAME).setCheckState(Qt.CheckState.Unchecked)
        self.window.retrace_items()
        self.assertFalse(point.visible)
        self.window.add_point_meas(QPointF(200, 100))
        added = self.window.work_image.meas_point_list[-1]
        self.assertFalse(added.visible)
        self.window.work_image = self.window.images[1]
        self.window.retrace_items()
        self.assertEqual(self.category(POINT_MEAS_NAME).checkState(), Qt.CheckState.Checked)
        self.window.work_image = self.window.images[0]
        self.window.retrace_items()
        self.assertEqual(self.category(POINT_MEAS_NAME).checkState(), Qt.CheckState.Unchecked)

    def test_tree_selection_highlights_each_annotation_without_altering_pens(self):
        examples = self.add_examples()
        for annotation in examples:
            geometry, _ = measurement_items(annotation)
            color = geometry[0].pen().color()
            self.window.treeView.setCurrentIndex(self.window._annotation_tree_items[id(annotation)].index())
            self.assertIs(self.viewer.selected_annotation, annotation)
            self.assertEqual(len(self.viewer.selection_items), 2)
            self.assertEqual(geometry[0].pen().color(), color)
            self.assertTrue(all(item.pen().isCosmetic() for item in self.viewer.selection_items))
            self.assertTrue(all(item.zValue() < 1000 for item in self.viewer.selection_items))

    def test_viewer_click_selects_all_geometry_types_and_matching_tree_row(self):
        examples = self.add_examples()
        for annotation, position in zip(examples, ((100, 100), (300, 200), (430, 350), (150, 325))):
            self.click_scene(position)
            self.assertIs(self.viewer.selected_annotation, annotation)
            selected_item = self.window.model.itemFromIndex(self.window.treeView.currentIndex())
            self.assertIs(selected_item.annotation, annotation)
        self.click_scene((580, 450))
        self.assertIsNone(self.viewer.selected_annotation)
        self.assertEqual(self.viewer.selection_items, [])

    def test_temperature_label_click_selects_its_annotation(self):
        point, *_ = self.add_examples()
        self.viewer.layout_annotations()
        rect = point.text_item.deviceTransform(self.viewer.viewportTransform()).mapRect(point.text_item.boundingRect())
        QTest.mouseClick(self.viewer.viewport(), Qt.MouseButton.LeftButton, pos=rect.center().toPoint())
        self.assertIs(self.viewer.selected_annotation, point)

    def test_ctrl_click_in_viewer_adds_and_toggles_measurement_selection(self):
        point, line, *_ = self.add_examples()
        self.window.select_annotation(line)
        position = self.viewer.mapFromScene(QPointF(100, 100))
        QTest.mouseClick(self.viewer.viewport(), Qt.MouseButton.LeftButton,
                         modifier=Qt.KeyboardModifier.ControlModifier, pos=position)
        self.assertEqual({id(a) for a in self.window._selected_measurements()}, {id(point), id(line)})
        QTest.mouseClick(self.viewer.viewport(), Qt.MouseButton.LeftButton,
                         modifier=Qt.KeyboardModifier.ControlModifier, pos=position)
        self.assertEqual(self.window._selected_measurements(), [line])

    def test_stroke_picking_tolerance_is_screen_scaled_after_zoom(self):
        _, line, *_ = self.add_examples()
        for scale in (.3, 1., 5.):
            self.viewer.resetTransform()
            self.viewer.scale(scale, scale)
            self.viewer.centerOn(300, 200)
            point = self.viewer.mapFromScene(QPointF(300, 200)) + QPoint(0, 5)
            self.assertIs(self.viewer.annotation_at(point), line)

    def test_panning_does_not_clear_or_change_selection(self):
        point, *_ = self.add_examples()
        self.window.select_annotation(point)
        self.viewer.scale(3, 3)
        start = self.viewer.viewport().rect().center()
        QTest.mousePress(self.viewer.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(self.viewer.viewport(), start + QPoint(50, 30))
        QTest.mouseRelease(self.viewer.viewport(), Qt.MouseButton.LeftButton, pos=start + QPoint(50, 30))
        self.assertIs(self.viewer.selected_annotation, point)

    def test_hide_refresh_and_delete_keep_selection_coherent(self):
        point, *_ = self.add_examples()
        self.window.select_annotation(point)
        self.category(POINT_MEAS_NAME).child(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(self.viewer.selection_items, [])
        self.category(POINT_MEAS_NAME).child(0).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(len(self.viewer.selection_items), 2)
        self.window.refresh_measurements_from_raw_data()
        self.window.retrace_items()
        self.assertIs(self.viewer.selected_annotation, point)
        self.window.deleteAnnotation(self.category(POINT_MEAS_NAME).child(0))
        self.assertIsNone(self.viewer.selected_annotation)
        self.assertEqual(self.viewer.selection_items, [])

    def test_selected_highlight_is_not_exported_and_visibility_is_respected(self):
        _, line, *_ = self.add_examples()
        self.window.select_annotation(line)
        with tempfile.TemporaryDirectory() as folder:
            path = self.window.save_image(folder, 'selected.png', include_measurements=True, include_legend=False)
            image = QImage(path)
            self.assertEqual(image.pixelColor(300, 200), QColor('red'))
            self.assertEqual(image.pixelColor(300, 203), QColor('white'))
            self.category(LINE_MEAS_NAME).setCheckState(Qt.CheckState.Unchecked)
            path = self.window.save_image(folder, 'hidden.png', include_measurements=True, include_legend=False)
            self.assertEqual(QImage(path).pixelColor(300, 200), QColor('white'))
        self.category(LINE_MEAS_NAME).setCheckState(Qt.CheckState.Checked)
        self.assertTrue(all(item.isVisible() for item in self.viewer.selection_items))

    def test_all_drawing_tools_emit_instructions_and_escape_returns_to_idle(self):
        for action, label in ((self.window.actionRectangle_meas, 'Rectangle'), (self.window.actionSpot_meas, 'Spot'),
                              (self.window.actionLine_meas, 'Line'), (self.window.actionPolyline_meas, 'Polyline'),
                              (self.window.actionPolygon_meas, 'Polygon')):
            action.trigger()
            self.assertTrue(self.window.label_status.text().startswith(label))
            QTest.keyClick(self.viewer, Qt.Key.Key_Escape)
            self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')
            self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_completed_line_spot_and_polyline_return_to_idle(self):
        with patch('main.dia.MeasLineDialog'), patch.object(self.window, '_show_polyline_measurement'):
            self.window.actionLine_meas.trigger()
            QTest.mousePress(self.viewer.viewport(), Qt.MouseButton.LeftButton,
                             pos=self.viewer.mapFromScene(QPointF(100, 200)))
            QTest.mouseMove(self.viewer.viewport(), self.viewer.mapFromScene(QPointF(500, 200)))
            QTest.mouseRelease(self.viewer.viewport(), Qt.MouseButton.LeftButton,
                               pos=self.viewer.mapFromScene(QPointF(500, 200)))
            self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')
            self.window.actionSpot_meas.trigger()
            self.click_scene((100, 100))
            self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')
            self.window.actionPolyline_meas.trigger()
            self.click_scene((100, 300))
            self.click_scene((200, 350))
            QTest.mouseClick(self.viewer.viewport(), Qt.MouseButton.RightButton,
                             pos=self.viewer.mapFromScene(QPointF(200, 350)))
            self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')

    def test_zero_length_line_or_rectangle_cancels_without_storing_an_annotation(self):
        for action in (self.window.actionLine_meas, self.window.actionRectangle_meas):
            action.trigger()
            self.click_scene((100, 100))
            self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')
            self.assertTrue(self.window.actionHand_selector.isChecked())
        self.assertEqual(self.window._current_annotations(), [])

    def test_completed_rectangle_returns_to_idle_after_dialog(self):
        with tempfile.TemporaryDirectory() as folder, patch('main.dia.Meas3dDialog_simple'):
            path = os.path.join(folder, 'thermal.png')
            self.viewer._photo.pixmap().save(path)
            self.window.dest_path_post = path
            self.window.preview_folder = folder
            self.window.actionRectangle_meas.trigger()
            QTest.mousePress(self.viewer.viewport(), Qt.MouseButton.LeftButton,
                             pos=self.viewer.mapFromScene(QPointF(350, 300)))
            QTest.mouseMove(self.viewer.viewport(), self.viewer.mapFromScene(QPointF(510, 400)))
            QTest.mouseRelease(self.viewer.viewport(), Qt.MouseButton.LeftButton,
                               pos=self.viewer.mapFromScene(QPointF(510, 400)))
        self.assertEqual(len(self.window.work_image.meas_rect_list), 1)
        self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')
        self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_outside_click_keeps_the_drawing_tool_available(self):
        # A wide viewport with a small image gives a clear off-image margin.
        self.viewer.scale(.5, .5)
        outside = QPoint(2, 2)
        for action, flag in ((self.window.actionRectangle_meas, 'rect_meas'),
                             (self.window.actionLine_meas, 'line_meas'), (self.window.actionSpot_meas, 'point_meas')):
            action.trigger()
            QTest.mouseClick(self.viewer.viewport(), Qt.MouseButton.LeftButton, pos=outside)
            self.assertTrue(getattr(self.viewer, flag))
            self.assertEqual(self.window._current_annotations(), [])
            QTest.keyClick(self.viewer, Qt.Key.Key_Escape)

    def test_all_missing_rectangle_temperatures_do_not_create_invalid_markers(self):
        rectangle = RectMeas(QGraphicsRectItem(QRectF(10, 10, 5, 5)))
        rectangle.compute_temp_data(rectangle.get_coord_from_item(rectangle.main_item), np.full((480, 640), np.nan))
        rectangle.compute_highlights()
        rectangle.create_items()
        self.assertEqual(rectangle.ellipse_items, [])
        self.assertEqual(rectangle.text_items, [])

    def test_full_reset_clears_selection_visibility_and_stale_tool_status(self):
        point, *_ = self.add_examples()
        self.window.select_annotation(point)
        self.window.pushButton_hide_markers.click()
        self.window.actionPolyline_meas.trigger()
        self.click_scene((100, 300))
        self.window.full_reset()
        self.assertIsNone(self.viewer.selected_annotation)
        self.assertEqual(self.viewer.selection_items, [])
        self.assertFalse(self.viewer.temperature_markers_hidden)
        self.assertFalse(self.window.pushButton_hide_markers.isEnabled())
        self.assertEqual(self.window.label_status.text(), 'Status: Choose image folder')
        self.assertEqual(self.category(POINT_MEAS_NAME).rowCount(), 0)

    def test_numeric_progress_does_not_erase_tool_text(self):
        self.window.actionPolyline_meas.trigger()
        before = self.window.label_status.text()
        self.window.update_progress(42)
        self.assertEqual(self.window.label_status.text(), before)
        self.assertEqual(self.window.progressBar.value(), 42)

    def test_dialog_tool_closes_active_draft_and_restores_idle_even_on_error(self):
        self.window.actionPolyline_meas.trigger()
        self.click_scene((100, 300))
        draft = self.viewer._polyline_item
        with patch('main.dia.HotSpotDialog', side_effect=ValueError('test error')):
            with self.assertRaises(ValueError):
                self.window.find_maxima()
        self.assertIsNone(draft.scene())
        self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')
        self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_all_dialog_toolbar_actions_accept_qt_checked_signal_without_forwarding_it(self):
        # Keep the actual connected wrappers and tool bodies; replace only the
        # external viewers/dialogs so this exercises real QAction dispatch.
        fake_3d = types.ModuleType('tools.thermal_3d_refactored')
        fake_3d.run_viz_app = Mock()
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            self.window.custom_images_folder = folder
            self.window.has_rgb = True
            stack.enter_context(patch.dict(sys.modules, {'tools.thermal_3d_refactored': fake_3d}))
            stack.enter_context(patch.object(tools_package, 'thermal_3d_refactored', fake_3d, create=True))
            stack.enter_context(patch.object(self.window, '_ensure_current_preview_file', return_value=SAMPLE))
            stack.enter_context(patch('main.tt.full_rgb_crop_path', return_value=SAMPLE))
            cases = [(self.window.action3D_temperature, fake_3d.run_viz_app)]
            for action, target in (
                (self.window.actionCompose, 'main.dia.ImageFusionDialog'),
                (self.window.actionCreate_edge_mix, 'gui.edge_fusion_dialog.EdgeFusionDialog'),
                (self.window.actionFind_maxima, 'main.dia.HotSpotDialog'),
                (self.window.actionDetect_object, 'main.dia.DetectionDialog'),
                (self.window.actionAnalytics, 'main.AnalyticsDialog'),
                (self.window.actionSmart_segmentation, 'gui.smart_segmentation_dialog.SmartSegmentationDialog'),
            ):
                factory = stack.enter_context(patch(target))
                factory.return_value.exec.return_value = 0
                cases.append((action, factory))
            for action, dependency in cases:
                with self.subTest(action=action.objectName()):
                    action.setEnabled(True)
                    action.trigger()
                    # Also exercise the checked variant of triggered(bool).
                    action.triggered.emit(True)
                    self.assertEqual(dependency.call_count, 2)
                    self.assertEqual(self.qt_errors, [])
                    self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')
                    self.assertTrue(self.window.actionHand_selector.isChecked())

    def test_rebuild_reuses_model_and_connections_without_duplicates(self):
        point, *_ = self.add_examples()
        model = self.window.model
        for _ in range(3):
            self.window.retrace_items()
        self.assertIs(self.window.model, model)
        self.category(POINT_MEAS_NAME).child(0).setCheckState(Qt.CheckState.Unchecked)
        self.assertFalse(point.visible)
        self.window.treeView.setCurrentIndex(self.category(LINE_MEAS_NAME).child(0).index())
        self.assertIs(self.viewer.selected_annotation, self.window.work_image.meas_line_list[0])

    def test_retrace_during_drawing_closes_draft_and_resets_status(self):
        self.add_examples()
        self.window.actionPolyline_meas.trigger()
        self.click_scene((100, 300))
        draft = self.viewer._polyline_item
        self.window.retrace_items()
        self.assertIsNone(draft.scene())
        self.assertFalse(self.viewer.polyline_meas)
        self.assertTrue(self.window.actionHand_selector.isChecked())
        self.assertEqual(self.window.label_status.text(), 'Waiting for tool selection')


if __name__ == '__main__':
    unittest.main()
