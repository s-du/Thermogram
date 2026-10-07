import csv
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
logger = types.ModuleType('utils.logger')
for name in ('info', 'error', 'debug', 'warning'):
    setattr(logger, name, lambda *_args, **_kwargs: None)
sys.modules.setdefault('utils.logger', logger)

import numpy as np
from PyQt6.QtCore import QItemSelectionModel, QLineF, QPoint, QPointF, QRectF, Qt, QThreadPool
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QGraphicsLineItem, QGraphicsRectItem, QMessageBox

from gui.analytics_dialog import (AnalyticsDialog, AnalyticsFilterProxy, AnalyticsJob, AnalyticsTableModel,
                              ColumnFilterMenu, HistogramDialog, RECORD_ROLE, atomic_csv, series_color)
from main import DroneIrWindow
from tools.analytics import (MeasurementRecord, calculate_statistics, histogram_distribution,
                             snapshot_measurements, write_histogram_csv, write_samples_csv,
                             write_statistics_csv)
from tools.core import LineMeas, OrthoProcessedIm, PointMeas, RectMeas
from test_polyline_measurements import QtTests, SAMPLE, make_measurement


def record(samples, kind='Line', name='Test'):
    return MeasurementRecord(0, 'Picture.jpg', '/folder/Picture.jpg', None, name, kind, np.asarray(samples))


class StatisticsTests(unittest.TestCase):
    def test_statistics_all_types_shapes_population_std_and_nodata(self):
        records = calculate_statistics([record([4], 'Spot'), record([1, 2, 3]),
                                       record([4, np.nan, 8], 'Polyline'),
                                       record([[1, 2], [3, 4]], 'Rectangle')])
        self.assertEqual([row.pixels for row in records], [1, 3, 3, 4])
        self.assertEqual([row.valid_count for row in records], [1, 3, 2, 4])
        self.assertEqual(records[3].shape_text, '2 × 2 matrix')
        self.assertEqual(records[0].shape_text, '1 array')
        self.assertEqual(records[0].std, 0)
        self.assertFalse(records[0].comparable)
        self.assertTrue(records[1].comparable)
        self.assertEqual(records[2].mean, 6)
        self.assertEqual(records[2].std, 2)
        self.assertAlmostEqual(records[3].std, np.std([1, 2, 3, 4]))

    def test_empty_or_all_invalid_never_becomes_zero_temperature(self):
        results = calculate_statistics([record([]), record([np.nan, np.inf, -np.inf])])
        for result in results:
            self.assertIsNone(result.mean)
            self.assertIsNone(result.minimum)
            self.assertIsNone(result.std)
            self.assertFalse(result.comparable)

    def test_stable_large_noncontiguous_statistics_do_not_change_source(self):
        source = np.arange(1_200_000., dtype=float).reshape(1200, 1000) + 1e9
        samples = source[::2, ::3]
        result = calculate_statistics([record(samples, 'Rectangle')])[0]
        self.assertAlmostEqual(result.mean, samples.mean(), places=5)
        self.assertAlmostEqual(result.std, samples.std(), places=5)
        self.assertEqual(source[0, 0], 1e9)

    def test_statistics_cancellation_and_progress(self):
        self.assertIsNone(calculate_statistics([record([1])], cancelled=lambda: True))
        progress = Mock()
        calculate_statistics([record([1]), record([2])], progress=progress)
        self.assertEqual(progress.call_args_list[-1].args, (2, 2))

    def test_shared_histogram_bins_counts_normalization_and_spot_exclusion(self):
        records = calculate_statistics([record([1], 'Spot'), record([1, 2, 3]),
                                       record([[1, 1], [3, 3]], 'Rectangle')])
        dist = histogram_distribution(records, bins=2)
        self.assertEqual(len(dist.records), 2)
        np.testing.assert_array_equal(dist.edges, [1, 2, 3])
        np.testing.assert_array_equal(dist.counts, [[1, 2], [2, 2]])
        np.testing.assert_array_equal(dist.percentages(1), [50, 50])

    def test_constant_distribution_and_fahrenheit_float32_extrema(self):
        records = calculate_statistics([record(np.array([1.1, 4.3], dtype=np.float32))])
        dist = histogram_distribution(records, bins=5, unit='F')
        self.assertEqual(int(dist.counts[0].sum()), 2)
        constant = histogram_distribution(calculate_statistics([record([20, 20, 20])]))
        self.assertEqual(int(constant.counts[0].sum()), 3)
        self.assertLess(constant.edges[0], 20)
        self.assertGreater(constant.edges[-1], 20)

    def test_histogram_no_distributions_or_cancel(self):
        with self.assertRaises(ValueError):
            histogram_distribution(calculate_statistics([record([1], 'Spot')]))
        self.assertIsNone(histogram_distribution(calculate_statistics([record([1, 2])]),
                                               cancelled=lambda: True))

    def test_csv_binned_data_corresponds_exactly_to_plot(self):
        dist = histogram_distribution(calculate_statistics([record([1, 2, 3]), record([2, 4])]), bins=3)
        stream = io.StringIO()
        write_histogram_csv(stream, dist)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(int(row['Count']) for row in rows), 5)
        self.assertAlmostEqual(sum(float(row['Percentage']) for row in rows[:3]), 100)
        self.assertEqual(float(rows[0]['Bin lower [°C]']), dist.edges[0])

    def test_raw_csv_retains_matrix_indices_gaps_and_c_order(self):
        samples = np.array([[1., 2, 3], [4, np.nan, 6]])[:, ::2]
        stream = io.StringIO()
        write_samples_csv(stream, calculate_statistics([record(samples, 'Rectangle')]))
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual([row['Temperature [°C]'] for row in rows], ['1.0', '3.0', '4.0', '6.0'])
        self.assertEqual([(row['Matrix row (0-based)'], row['Matrix column (0-based)']) for row in rows],
                         [('0', '0'), ('0', '1'), ('1', '0'), ('1', '1')])
        stream = io.StringIO()
        write_samples_csv(stream, [record([1, np.nan, np.inf])], 'F')
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(rows[0]['Temperature [°F]'], '33.8')
        self.assertEqual(rows[1]['Temperature [°F]'], '')
        self.assertEqual(rows[1]['Valid'], '0')

    def test_csv_units_std_difference_and_excel_formula_safety(self):
        row = record([0, 10], name='=HYPERLINK("bad")')
        row.picture = 'Photo, é.jpg'
        stream = io.StringIO()
        write_statistics_csv(stream, calculate_statistics([row]), 'F')
        exported = list(csv.DictReader(io.StringIO(stream.getvalue())))[0]
        self.assertEqual(exported['Average [°F]'], '41.0')
        self.assertEqual(exported['Std. deviation [°F]'], '9.0')
        self.assertTrue(exported['Annotation'].startswith("'="))
        self.assertEqual(exported['Picture'], 'Photo, é.jpg')


class AnalyticsQtTests(QtTests):
    def examples(self):
        raw = np.arange(80., dtype=float).reshape(8, 10)
        images = [OrthoProcessedIm(SAMPLE, '', raw.copy()) for _ in range(2)]
        first, second = images
        point = PointMeas(QPointF(1, 2))
        point.name, point.temp = 'Spot A', -999
        line = LineMeas(QGraphicsLineItem(QLineF(1, 1, 6, 1)))
        line.name = 'Line A'
        line.compute_data(raw)
        line.visible = False
        rectangle = RectMeas(QGraphicsRectItem(QRectF(2, 2, 3, 2)))
        rectangle.name = 'Area B'
        rectangle.compute_temp_data(rectangle.get_coord_from_item(rectangle.main_item), raw)
        polyline = make_measurement([(1, 1), (4, 1), (4, 4)], raw)
        polyline.name = 'Profile B'
        first.meas_point_list, first.meas_line_list = [point], [line]
        second.meas_rect_list, second.meas_polyline_list = [rectangle], [polyline]
        return images

    def wait_for(self, predicate):
        for _ in range(200):
            self.app.processEvents()
            if predicate():
                return
            QTest.qWait(10)
        self.fail('Background analytics did not finish')

    def dialog(self):
        dialog = AnalyticsDialog(self.examples(), ['Flight 1', 'Flight 2'])
        self.addCleanup(dialog.close)
        dialog.show()
        self.wait_for(lambda: dialog.model.rowCount() == 4)
        return dialog

    def select(self, dialog, rows):
        selection = dialog.table.selectionModel()
        selection.clearSelection()
        for row in rows:
            selection.select(dialog.proxy.index(row, 0), QItemSelectionModel.SelectionFlag.Select
                             | QItemSelectionModel.SelectionFlag.Rows)
        self.app.processEvents()

    def test_snapshots_all_pictures_hidden_measurements_and_no_sdk_or_mutation(self):
        images = self.examples()
        images[0].ensure_data_loaded = Mock(side_effect=AssertionError('SDK must not be used'))
        images[1].ensure_data_loaded = images[0].ensure_data_loaded
        old_line = images[0].meas_line_list[0].data_roi
        old_rect = images[1].meas_rect_list[0].data_roi
        images[0].raw_data_undis = images[0].raw_data_undis + 100
        images[1].raw_data_undis = images[1].raw_data_undis + 200
        rows = calculate_statistics(snapshot_measurements(images, ['One', 'Two']))
        self.assertEqual([row.kind for row in rows], ['Spot', 'Line', 'Polyline', 'Rectangle'])
        self.assertEqual(rows[0].mean, 121)
        self.assertEqual(rows[1].mean, 113)
        self.assertEqual(rows[3].mean, 228)
        self.assertEqual(rows[1].picture, 'One')
        self.assertFalse(images[0].meas_line_list[0].visible)
        self.assertIs(images[0].meas_line_list[0].data_roi, old_line)
        self.assertIs(images[1].meas_rect_list[0].data_roi, old_rect)
        self.assertTrue(images[1].raw_data_undis.flags.writeable)
        self.assertFalse(rows[3].samples.flags.writeable)
        images[0].ensure_data_loaded.assert_not_called()

    def test_cached_only_measurements_and_legacy_missing_category(self):
        images = self.examples()
        images[0].raw_data_undis = None
        images[1].raw_data_undis = None
        del images[0].meas_polyline_list
        rows = calculate_statistics(snapshot_measurements(images))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0].mean, -999)
        self.assertEqual(rows[-1].mean, 28)
        self.assertEqual(rows[0].picture, SAMPLE)

    def test_invalid_annotation_does_not_hide_other_measurements(self):
        images = self.examples()
        images[0].meas_line_list[0].compute_data = Mock(side_effect=ValueError('Bad geometry'))
        rows = calculate_statistics(snapshot_measurements(images))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1].issue, 'Bad geometry')
        self.assertIsNone(rows[1].mean)
        self.assertEqual(rows[3].mean, 28)

    def test_table_numeric_sorting_and_fahrenheit_std(self):
        records = calculate_statistics([record([2, 4]), record([10, 12])])
        model = AnalyticsTableModel(records, 'F')
        proxy = AnalyticsFilterProxy()
        proxy.setSourceModel(model)
        proxy.sort(5, Qt.SortOrder.AscendingOrder)
        self.assertIs(proxy.index(0, 0).data(RECORD_ROLE), records[0])
        proxy.sort(5, Qt.SortOrder.DescendingOrder)
        self.assertIs(proxy.index(0, 0).data(RECORD_ROLE), records[1])
        self.assertEqual(model.data(model.index(0, 8)), '1.80')
        self.assertIn('°F', model.headerData(8, Qt.Orientation.Horizontal))
        self.assertFalse(model.flags(model.index(0, 0)) & Qt.ItemFlag.ItemIsEditable)

    def test_filter_sort_updates_header_and_right_click_preserves_multiple_selection(self):
        dialog = self.dialog()
        dialog.proxy.sort(5, Qt.SortOrder.DescendingOrder)
        self.assertEqual(dialog.header.sortIndicatorSection(), 5)
        self.assertEqual(dialog.header.sortIndicatorOrder(), Qt.SortOrder.DescendingOrder)
        self.select(dialog, [0, 1, 2])
        expected = dialog.selected_records()
        point = dialog.table.visualRect(dialog.proxy.index(1, 1)).center()
        QTest.mouseClick(dialog.table.viewport(), Qt.MouseButton.RightButton, pos=point)
        self.assertEqual(dialog.selected_records(), expected)
        with patch('gui.analytics_dialog.QMenu.exec'):
            dialog.context_menu(point)
        self.assertEqual(dialog.selected_records(), expected)
        point = dialog.table.visualRect(dialog.proxy.index(3, 1)).center()
        with patch('gui.analytics_dialog.QMenu.exec'):
            dialog.context_menu(point)
        self.assertEqual(dialog.selected_records(), [dialog.proxy.index(3, 0).data(RECORD_ROLE)])

    def test_multicolumn_filters_numeric_range_search_and_reset(self):
        dialog = self.dialog()
        dialog.proxy.set_column_filter(2, {'Line', 'Rectangle'})
        self.assertEqual(dialog.proxy.rowCount(), 2)
        dialog.proxy.set_column_filter(3, lower=6, upper=20)
        self.assertEqual(dialog.proxy.rowCount(), 1)
        self.assertEqual(dialog.visible_records()[0].kind, 'Rectangle')
        dialog.search.setText('Flight 2')
        self.assertEqual(dialog.proxy.rowCount(), 1)
        dialog.search.setText('Flight 1')
        self.assertEqual(dialog.proxy.rowCount(), 0)
        dialog.clear_button.click()
        self.assertEqual(dialog.proxy.rowCount(), 4)
        self.assertEqual(dialog.search.text(), '')

    def test_filter_menu_checklists_retain_hidden_checks_and_reject_bad_range(self):
        dialog = self.dialog()
        menu = ColumnFilterMenu(dialog.proxy, 2, dialog)
        self.addCleanup(menu.close)
        menu.check_shown(False)
        menu.search.setText('Line')
        menu.check_shown(True)
        menu.apply_filter()
        self.assertEqual({row.kind for row in dialog.visible_records()}, {'Line', 'Polyline'})
        numeric = ColumnFilterMenu(dialog.proxy, 5, dialog)
        self.addCleanup(numeric.close)
        numeric.lower.setText('20')
        numeric.upper.setText('1')
        numeric.apply_filter()
        self.assertIn('Minimum', numeric.error_label.text())
        self.assertNotIn(5, dialog.proxy.column_filters)
        numeric.lower.setText('nan')
        numeric.apply_filter()
        self.assertIn('finite', numeric.error_label.text())

    def test_header_filter_button_does_not_sort_and_title_still_sorts(self):
        dialog = self.dialog()
        header = dialog.header
        header.filterRequested.disconnect(dialog.open_filter)
        spy = QSignalSpy(header.filterRequested)
        x = header.sectionViewportPosition(2) + header.sectionSize(2) - 12
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(x, 14))
        self.assertEqual(len(spy), 1)
        self.assertEqual(spy[0][0], 2)
        QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton,
                         pos=QPoint(header.sectionViewportPosition(3) + 20, 14))
        self.assertEqual(header.sortIndicatorSection(), 3)

    def test_context_histogram_first_action_spots_excluded_selection_identity_after_sort(self):
        dialog = self.dialog()
        self.select(dialog, range(4))
        menu = dialog.build_context_menu()
        self.assertEqual(menu.actions()[0].text(), 'Show histogram…')
        self.assertTrue(menu.actions()[0].isEnabled())
        self.assertIn('Spots are excluded', menu.actions()[1].text())
        menu.deleteLater()
        dialog.proxy.sort(5, Qt.SortOrder.DescendingOrder)
        self.select(dialog, [0])
        self.assertEqual(dialog.selected_records()[0].mean, max(row.mean for row in dialog.model.records))
        spot_row = next(row for row in range(4) if dialog.proxy.index(row, 0).data(RECORD_ROLE).kind == 'Spot')
        self.select(dialog, [spot_row])
        self.assertFalse(dialog.histogram_button.isEnabled())
        menu = dialog.build_context_menu()
        self.assertFalse(menu.actions()[0].isEnabled())
        menu.deleteLater()

    def test_comparison_dialog_shared_bins_color_key_and_external_legend(self):
        records = calculate_statistics(snapshot_measurements(self.examples()))
        histogram = HistogramDialog(records, 'F')
        self.addCleanup(histogram.close)
        histogram.show()
        self.wait_for(lambda: histogram.distribution is not None)
        self.assertEqual(len(histogram.distribution.records), 3)
        self.assertEqual(histogram.series_key.count(), 3)
        self.assertEqual(histogram.axes.get_ylabel(), 'Samples [%]')
        self.assertIn('°F', histogram.axes.get_xlabel())
        self.assertEqual(histogram.axes.get_legend().get_bbox_to_anchor()._bbox.y0, 1.02)
        for counts, record_ in zip(histogram.distribution.counts, histogram.distribution.records):
            self.assertEqual(int(counts.sum()), record_.valid_count)
        self.assertEqual(len({series_color(index) for index in range(40)}), 40)
        histogram.normalization.setCurrentIndex(1)
        self.assertEqual(histogram.axes.get_ylabel(), 'Sample count')
        histogram.bins.setValue(25)
        self.wait_for(lambda: histogram.distribution is not None and len(histogram.distribution.edges) == 26)

    def test_atomic_csv_success_unicode_bom_failure_cancel_preserve_destination(self):
        with tempfile.TemporaryDirectory(dir='tests') as folder:
            path = Path(folder) / 'résultat.csv'
            rows = calculate_statistics([record([1, 2, 3])])
            atomic_csv(path, lambda stream: write_statistics_csv(stream, rows), lambda: False)
            original = path.read_bytes()
            self.assertTrue(original.startswith(b'\xef\xbb\xbf'))
            self.assertIn('°C', original.decode('utf-8-sig'))
            def broken(stream):
                stream.write('partial')
                raise OSError('Disk error')
            with self.assertRaises(OSError):
                atomic_csv(path, broken, lambda: False)
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(InterruptedError):
                atomic_csv(path, lambda stream: stream.write('test'), lambda: True)
            self.assertEqual(path.read_bytes(), original)

    def test_export_filtered_and_selected_table_in_visual_order(self):
        dialog = self.dialog()
        dialog.proxy.sort(5, Qt.SortOrder.DescendingOrder)
        dialog.proxy.set_column_filter(2, {'Rectangle', 'Polyline'})
        with tempfile.TemporaryDirectory(dir='tests') as folder:
            path = Path(folder) / 'export.csv'
            with patch('gui.analytics_dialog.QFileDialog.getSaveFileName', return_value=(str(path), '')):
                dialog.export_table()
            self.wait_for(lambda: path.exists() and dialog._export_job is None)
            rows = list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
            self.assertEqual([row['Annotation'] for row in rows], [row.name for row in dialog.visible_records()])
            self.select(dialog, [1])
            with patch('gui.analytics_dialog.QFileDialog.getSaveFileName', return_value=(str(path), '')):
                dialog.export_table(True)
            self.wait_for(lambda: dialog._export_job is None)
            rows = list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['Annotation'], dialog.selected_records()[0].name)

    def test_copy_and_locate_use_selected_source_record_not_sorted_row_number(self):
        dialog = self.dialog()
        dialog.proxy.sort(5, Qt.SortOrder.DescendingOrder)
        self.select(dialog, [0])
        selected = dialog.selected_records()[0]
        dialog.copy_rows()
        self.assertIn(selected.name, self.app.clipboard().text())
        spy = QSignalSpy(dialog.locateAnnotation)
        dialog.locate_selected()
        self.assertEqual(spy[0][0], selected.image_index)
        self.assertIs(spy[0][1], selected.annotation)

    def test_empty_dialog_and_background_failure_and_cancellation(self):
        dialog = AnalyticsDialog([])
        self.addCleanup(dialog.close)
        self.wait_for(lambda: not dialog.progress.isVisible())
        self.assertFalse(dialog.histogram_button.isEnabled())
        self.assertFalse(dialog.export_button.isEnabled())
        job = AnalyticsJob(1, lambda *_: 42)
        spy = QSignalSpy(job.signals.ready)
        job.cancelled.set()
        job.run()
        self.assertEqual(len(spy), 0)
        job = AnalyticsJob(1, Mock(side_effect=ValueError('Broken')))
        failed = QSignalSpy(job.signals.failed)
        job.run()
        self.assertEqual(failed[0], [1, 'Broken'])

    def test_toolbar_icon_position_lifecycle_and_status_returns_idle(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        actions = window.toolBar.actions()
        self.assertIs(actions[actions.index(window.actionPolygon_meas) + 1], window.actionSmart_segmentation)
        self.assertIs(actions[actions.index(window.actionSmart_segmentation) + 1], window.actionAnalytics)
        self.assertFalse(window.actionAnalytics.icon().isNull())
        self.assertFalse(window.actionAnalytics.isEnabled())
        window.images = self.examples()
        window.ir_imgs = ['One', 'Two']
        window.actionAnalytics.setEnabled(True)
        with patch('main.AnalyticsDialog') as dialog:
            window.actionAnalytics.trigger()
            dialog.assert_called_once_with(window.images, window.ir_imgs, 'C', window)
            dialog.return_value.exec.assert_called_once()
        self.assertIn('Waiting for tool selection', window.label_status.text())
        window.full_reset()
        self.assertFalse(window.actionAnalytics.isEnabled())

    def test_locate_annotation_returns_to_thermal_view_and_highlights_correct_picture(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        window.images = self.examples()
        window.work_image = window.images[0]
        window.n_imgs = 2
        window.ir_imgs = ['One', 'Two']
        window._populate_picture_navigation()
        annotation = window.images[1].meas_rect_list[0]
        def switch():
            window.work_image = window.images[window.active_image]
            window._rebuild_measurement_tree()
        with patch.object(window, 'switch_image_data', side_effect=switch), \
                patch.object(window, 'update_img_preview'), patch.object(window, 'select_annotation') as select:
            window._locate_analytics_annotation(1, annotation)
            self.assertIs(window.work_image, window.images[1])
            self.assertEqual(window.active_image, 1)
            self.assertEqual(window.comboBox_view.currentIndex(), 0)
            select.assert_called_once_with(annotation)
        window.work_image = window.images[0]
        with patch.object(window, 'select_annotation') as select:
            window._locate_analytics_annotation(1, annotation)
            select.assert_not_called()

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(5000)
        super().tearDown()


if __name__ == '__main__':
    unittest.main()
