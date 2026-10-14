"""Compact inspector, multi-selection and image-level diagnostics regressions."""
import time
import unittest
from threading import Event
from unittest.mock import patch

from test_polyline_measurements import QtTests, SAMPLE, make_measurement

import numpy as np
from PyQt6.QtCore import QItemSelectionModel, QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import QPainterPath, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QGraphicsLineItem, QGraphicsPathItem, QGraphicsRectItem

from main import DroneIrWindow, RECT_MEAS_NAME
from tools.analytics import MeasurementRecord, calculate_statistics, combined_statistics, snapshot_measurements
from tools.core import LineMeas, OrthoProcessedIm, PointMeas, PolygonMeas, RectMeas, SmartSegMeas


class PooledStatisticsTests(unittest.TestCase):
    def test_weighted_population_statistics_and_invalid_samples(self):
        records = calculate_statistics([
            MeasurementRecord(0, '', '', None, 'Small', 'Line', np.array([1., np.nan])),
            MeasurementRecord(0, '', '', None, 'Large', 'Rectangle', np.array([[10., 20.], [30., np.inf]])),
        ])
        summary = combined_statistics(records)
        self.assertEqual(summary['pixels'], 6)
        self.assertEqual(summary['valid_count'], 4)
        self.assertAlmostEqual(summary['mean'], np.mean([1, 10, 20, 30]))
        self.assertAlmostEqual(summary['std'], np.std([1, 10, 20, 30]))
        self.assertEqual((summary['minimum'], summary['maximum']), (1, 30))

    def test_empty_statistics_are_missing_not_zero(self):
        self.assertIsNone(combined_statistics([])['mean'])
        self.assertIsNone(combined_statistics([])['std'])


class InspectorTests(QtTests):
    def setUp(self):
        super().setUp()
        self.window = DroneIrWindow()
        self.addCleanup(self.window.close)
        self.raw = np.arange(160 * 128, dtype=np.float32).reshape(128, 160) / 100
        self.raw[25:30, 25:30] = np.nan
        image = OrthoProcessedIm(SAMPLE, '', self.raw.copy())
        self.window.images = [image, OrthoProcessedIm(SAMPLE, '', self.raw.copy() + 30)]
        self.window.work_image = image
        self.window.ir_imgs = ['First', 'Second']
        self.window.n_imgs, self.window.has_rgb = 2, False
        self.window._preview_buffer = np.zeros((128, 160, 3), dtype=np.uint8)
        pixmap = QPixmap(160, 128)
        pixmap.fill(Qt.GlobalColor.white)
        self.window.viewer.setPhoto(pixmap)
        self.annotations = []
        spot = PointMeas(QPointF(10, 10))
        spot.compute_data(self.raw)
        line = LineMeas(QGraphicsLineItem(QLineF(12, 18, 100, 60)))
        line.compute_data(self.raw)
        polyline = make_measurement([(10, 10), (60, 10), (60, 60)], self.raw)
        rectangle = RectMeas(QGraphicsRectItem(QRectF(20, 20, 60, 50)))
        rectangle.compute_temp_data(rectangle.get_coord_from_item(rectangle.main_item), self.raw)
        points = [QPointF(*p) for p in ((20, 20), (90, 20), (55, 90))]
        polygon, segmentation = None, None
        for cls in (PolygonMeas, SmartSegMeas):
            path = QPainterPath(points[0])
            for point in points[1:]:
                path.lineTo(point)
            path.closeSubpath()
            area = cls(QGraphicsPathItem(path), points)
            if cls is SmartSegMeas:
                from tools.polygon_geometry import polygon_roi
                bounds, mask = polygon_roi(np.array([[p.x(), p.y()] for p in points]), 160, 128)
                area.segmentation_mask = mask
                area.segmentation_origin = bounds[:2]
                area.segmentation_shape = self.raw.shape
            area.compute_temp_data(area.get_coord_from_item(area.main_item), self.raw)
            if cls is PolygonMeas:
                polygon = area
            else:
                segmentation = area
        fields = ('meas_point_list', 'meas_line_list', 'meas_polyline_list', 'meas_rect_list',
                  'meas_polygon_list', 'meas_segmentation_list')
        for field, annotation in zip(fields, (spot, line, polyline, rectangle, polygon, segmentation)):
            annotation.name = field
            if annotation is not spot:
                annotation.compute_highlights()
            annotation.create_items()
            getattr(image, field).append(annotation)
            self.annotations.append(annotation)
        self.window.retrace_items()
        self.window.resize(1400, 900)
        self.window.show()
        self.window.show_processing_tab('Measurements')
        self.app.processEvents()
        self.panel = self.window.measurement_inspector

    def settle(self, expected):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.app.processEvents()
            if (not self.panel.timer.isActive() and self.panel.jobs.active is None
                    and len(self.panel.records) == expected):
                return
            QTest.qWait(5)
        self.fail(f'Inspector did not settle: {self.panel.status.text()}')

    def test_dock_title_tabs_tools_and_remarks_placement(self):
        self.assertEqual(self.window.dockWidget.windowTitle(), 'Processing/Analysis')
        self.assertEqual([self.window.processing_tabs.tabText(i) for i in range(4)],
                         ['Temperature', 'Measurements', 'Edge mix', 'Diagnostics'])
        self.assertFalse(hasattr(self.window, 'label_img_info'))
        self.assertEqual(self.window.horizontalLayout_16.contentsMargins().left(), 0)
        self.assertTrue(self.window.processing_tabs.widget(3).isAncestorOf(self.window.plainTextEdit_remarks))
        self.assertFalse(self.window.processing_tabs.widget(1).isAncestorOf(self.window.plainTextEdit_remarks))
        self.window.show_radio_dock()
        self.assertEqual(self.window.processing_tabs.currentIndex(), 0)
        self.window.show_edge_dock()
        self.assertEqual(self.window.processing_tabs.currentIndex(), 2)

    def test_all_measurement_types_show_exact_native_statistics(self):
        for annotation in self.annotations:
            with self.subTest(annotation=annotation.name):
                self.window.select_annotation(annotation)
                self.settle(1)
                record = self.panel.records[0]
                values = np.array([annotation.temp]) if annotation is self.annotations[0] else annotation.data_roi
                self.assertAlmostEqual(record.mean, float(np.nanmean(values)), places=4)
                self.assertEqual(self.panel.table.item(0, 1).text(), annotation.name)
                self.assertEqual(self.panel.table.item(5, 1).text(), f'{record.mean:.2f} °C')
                if record.kind == 'Spot':
                    self.assertIsNone(self.panel.distribution)
                else:
                    self.assertEqual(int(self.panel.distribution.counts[0].sum()), record.valid_count)

    def test_multi_selection_shared_bins_spot_exclusion_and_persistent_halos(self):
        selected = [self.annotations[0], self.annotations[1], self.annotations[3]]
        self.window.select_annotations(selected, selected[1])
        self.settle(3)
        self.assertEqual(self.panel.title.text(), 'Multiple selection')
        self.assertEqual(self.panel.table.item(0, 1).text(), 'Multiple selection')
        self.assertEqual(len(self.panel.distribution.records), 2)
        self.assertEqual(len(self.window.viewer.selection_items), 6)
        for counts, record in zip(self.panel.distribution.counts, self.panel.distribution.records):
            self.assertEqual(int(counts.sum()), record.valid_count)
        self.window.retrace_items()
        self.assertEqual({id(a) for a in self.window._selected_measurements()}, {id(a) for a in selected})
        self.assertEqual(len(self.window.viewer.selection_items), 6)
        self.assertIs(self.window.viewer.selected_annotation, selected[1])

    def test_tree_selection_changes_even_when_current_row_does_not_change(self):
        selection = self.window.treeView.selectionModel()
        for annotation in self.annotations[1:3]:
            selection.select(self.window._annotation_tree_items[id(annotation)].index(),
                             QItemSelectionModel.SelectionFlag.Select)
        self.settle(2)
        selection.select(self.window._annotation_tree_items[id(self.annotations[1])].index(),
                         QItemSelectionModel.SelectionFlag.Deselect)
        self.settle(1)
        self.assertIs(self.panel.records[0].annotation, self.annotations[2])

    def test_category_selection_expands_to_measurements(self):
        category = self.window.model.findItems(RECT_MEAS_NAME)[0]
        self.window.treeView.setCurrentIndex(category.index())
        self.settle(1)
        self.assertIs(self.panel.records[0].annotation, self.annotations[3])

    def test_selection_does_not_resample_geometry_or_call_sdk(self):
        with patch('tools.analytics._current_samples', side_effect=AssertionError('GUI resampling')):
            with patch('tools.core.read_dji_image', side_effect=AssertionError('SDK called')):
                self.window.select_annotation(self.annotations[4])
                self.settle(1)
                self.assertFalse(self.panel.records[0].issue)

    def test_radiometric_refresh_and_fahrenheit_update_the_existing_selection(self):
        self.window.select_annotation(self.annotations[3])
        self.settle(1)
        before = self.panel.records[0].mean
        image = self.window.work_image
        image.raw_data_undis = image.raw_data_undis + 10
        image._measurement_data_dirty = True
        self.window.retrace_items()
        self.settle(1)
        self.assertAlmostEqual(self.panel.records[0].mean, before + 10, places=4)
        self.window.temp_unit = 'F'
        self.window.retrace_items()
        self.settle(1)
        self.assertEqual(self.panel.table.item(5, 1).text(), f'{(before + 10) * 1.8 + 32:.2f} °F')
        self.assertEqual(self.panel.table.item(8, 1).text(), f'{self.panel.records[0].std * 1.8:.2f} °F')
        self.assertEqual(self.panel.distribution.unit, 'F')

    def test_stale_results_do_not_repopulate_after_image_switch_or_reset(self):
        self.window.select_annotation(self.annotations[3])
        self.window.work_image = self.window.images[1]
        self.window.retrace_items()
        QTest.qWait(100)
        self.assertEqual(self.panel.records, [])
        self.assertIsNone(self.panel.distribution)
        self.window.full_reset()
        self.assertFalse(self.window.plainTextEdit_remarks.isEnabled())
        self.assertEqual(self.window.plainTextEdit_remarks.toPlainText(), '')

    def test_active_worker_is_cancelled_and_a_new_selection_wins(self):
        started, release = Event(), Event()
        original = calculate_statistics

        def slow(records, cancelled):
            started.set()
            release.wait(2)
            return original(records, cancelled=cancelled)

        with patch('gui.measurement_inspector.calculate_statistics', side_effect=slow):
            try:
                self.window.select_annotation(self.annotations[3])
                deadline = time.monotonic() + 2
                while not started.is_set() and time.monotonic() < deadline:
                    QTest.qWait(5)
                self.assertTrue(started.is_set())
                self.window.select_annotation(self.annotations[0])
            finally:
                release.set()
            self.settle(1)
            self.assertIs(self.panel.records[0].annotation, self.annotations[0])

    def test_remarks_are_image_level_and_report_inclusion_works(self):
        self.window.show_processing_tab('Diagnostics')
        self.window.plainTextEdit_remarks.setPlainText('A note about the facade')
        self.window.select_annotation(self.annotations[1])
        self.window.select_annotation(self.annotations[3])
        self.assertEqual(self.window.work_image.remarks, 'A note about the facade')
        self.window.checkBox_report.setChecked(True)
        self.assertTrue(self.window.work_image.include_in_report)
        self.window.checkBox_report.setChecked(False)
        self.assertFalse(self.window.work_image.include_in_report)

    def test_four_distributions_render_at_condensed_width_without_errors(self):
        self.window.select_annotations(self.annotations[1:])
        self.settle(5)
        self.panel.plot.resize(270, 190)
        self.assertFalse(self.panel.plot.grab().isNull())
        self.assertTrue(self.panel.plot._plot_rect.width() > 100)
        self.assertEqual(self.qt_errors, [])

    def test_queued_dual_fit_cannot_erase_new_zoom_or_restored_focus(self):
        dual = self.window.dual_viewer
        pixmap = QPixmap(600, 480)
        pixmap.fill(Qt.GlobalColor.white)
        dual.load_images_from_pixmaps(pixmap, pixmap)
        dual.clear_legend()  # Queue a fit while the viewer is still unzoomed.
        dual._zoom_at(dual.view1, dual.view1.viewport().rect().center(), 3)
        dual._sync_focus(QPointF(.6, .4))
        scale = dual.view1.transform().m11()
        QTest.qWait(30)
        self.assertAlmostEqual(dual.view1.transform().m11(), scale)
        center = dual._normalized_scene_point(dual.view1, dual.view1.mapToScene(dual.view1.viewport().rect().center()))
        self.assertAlmostEqual(center.x(), .6, delta=.02)


if __name__ == '__main__':
    unittest.main()
