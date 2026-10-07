import os
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
logger = types.ModuleType('utils.logger')
for name in ('info', 'error', 'debug', 'warning'):
    setattr(logger, name, lambda *_args, **_kwargs: None)
sys.modules.setdefault('utils.logger', logger)

from PyQt6.QtCore import QItemSelectionModel, QPoint, QRect, Qt
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication, QAbstractItemView, QDialogButtonBox, QListView, QStyle, QStyleOptionViewItem

from gui.dialogs import DialogBatchExport
from main import DroneIrWindow
from utils.picture_navigation import (
    ACTIVE_ROLE, ANNOTATIONS_ROLE, THUMBNAIL_ROLE, THUMBNAIL_STATE_ROLE,
    PictureListModel, PictureNavigationWidget, ThumbnailWorker, annotation_count,
)


SAMPLE = str(Path('resources/img/M5T_IR.JPG').resolve())


def pictures(count):
    return [types.SimpleNamespace(path=SAMPLE, rgb_path='', meas_point_list=[],
                                  meas_line_list=[], meas_rect_list=[])
            for _ in range(count)]


class PictureNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.panel = PictureNavigationWidget()
        self.panel.resize(330, 700)
        self.addCleanup(self.panel.close)

    def events(self, seconds=.1):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.002)

    def populate(self, count=8):
        images = pictures(count)
        self.panel.set_images(images, [f'DJI_{row:04}_T.JPG' for row in range(count)])
        self.panel.show()
        self.events()
        return images

    def select(self, rows):
        selection = self.panel.view.selectionModel()
        selection.clearSelection()
        for row in rows:
            selection.select(self.panel.model.index(row), QItemSelectionModel.SelectionFlag.Select)

    def test_grid_has_drag_selection_and_resizes_without_changing_font(self):
        view = self.panel.view
        self.assertEqual(view.viewMode(), QListView.ViewMode.IconMode)
        self.assertEqual(view.selectionMode(), QAbstractItemView.SelectionMode.ExtendedSelection)
        self.assertTrue(view.isSelectionRectVisible())
        self.assertEqual(view.dragDropMode(), QAbstractItemView.DragDropMode.NoDragDrop)
        font_size, before = view.font().pointSizeF(), view.gridSize()
        self.panel.size_slider.setValue(160)
        self.assertGreater(view.gridSize().width(), before.width())
        self.assertEqual(view.font().pointSizeF(), font_size)

    def test_model_population_does_not_decode_or_request_thermal_data(self):
        class LazyImage:
            path = SAMPLE
            @property
            def raw_data_undis(self):
                raise AssertionError('Navigation must not calculate thermal data')
        with patch('utils.picture_navigation.QImageReader') as reader:
            self.panel.set_images([LazyImage() for _ in range(2000)])
            self.assertEqual(self.panel.model.rowCount(), 2000)
            self.assertEqual(self.panel.model.data(self.panel.model.index(0), ANNOTATIONS_ROLE), 0)
            self.assertEqual(self.panel.model._workers, {})
            reader.assert_not_called()

    def test_view_only_requests_visible_thumbnails_and_nearby_rows(self):
        with patch.object(self.panel.model, 'request_thumbnails') as request:
            self.populate(2000)
            self.panel.view.request_visible_thumbnails()
            rows = request.call_args.args[0]
            self.assertTrue(rows)
            self.assertLess(len(rows), 40)
            self.assertLess(max(rows), 40)
            self.panel.view.scrollTo(self.panel.model.index(500))
            self.events()
            self.panel.view.request_visible_thumbnails()
            rows = request.call_args.args[0]
            self.assertIn(500, rows)
            self.assertLess(len(rows), 40)

    def test_thumbnail_worker_reads_a_scaled_image(self):
        worker = ThumbnailWorker(2, 7, [SAMPLE], lambda: False)
        spy = QSignalSpy(worker.signals.ready)
        worker.run()
        self.assertEqual(len(spy), 1)
        generation, row, image = spy[0]
        self.assertEqual((generation, row), (2, 7))
        self.assertFalse(image.isNull())
        self.assertLessEqual(image.width(), 256)
        self.assertLessEqual(image.height(), 192)

    def test_thumbnail_cache_is_bounded_and_old_results_are_discarded(self):
        model = self.panel.model
        model.CACHE_LIMIT = 3
        model.set_images(pictures(7))
        old_generation = model._generation
        image = QImage(8, 8, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.red)
        for row in range(7):
            model._thumbnail_ready(old_generation, row, image)
        self.assertEqual(list(model._cache), [4, 5, 6])
        self.assertIsNotNone(model.data(model.index(5), THUMBNAIL_ROLE))
        model.set_images(pictures(2))
        model._thumbnail_ready(old_generation, 0, image)
        self.assertEqual(model._cache, {})
        self.assertEqual(model.active_row, -1)

    def test_missing_thumbnails_still_allow_selection(self):
        model = self.panel.model
        model.set_images(pictures(2))
        model._thumbnail_ready(model._generation, 1, QImage())
        self.assertEqual(model.data(model.index(1), THUMBNAIL_STATE_ROLE), 'unavailable')
        self.select([1])
        self.assertEqual(self.panel.selected_rows(), [1])
        self.assertTrue(self.panel.export_button.isEnabled())

    def test_annotation_count_and_tooltip_update_in_place(self):
        images = self.populate()
        model = self.panel.model
        spy = QSignalSpy(model.dataChanged)
        images[3].meas_point_list.append(object())
        images[3].meas_line_list.extend([object(), object()])
        images[3].meas_rect_list.append(object())
        model.refresh_annotations(3)
        self.assertEqual(annotation_count(images[3]), 4)
        self.assertEqual(model.data(model.index(3), ANNOTATIONS_ROLE), 4)
        self.assertIn('4 annotations', model.data(model.index(3), Qt.ItemDataRole.ToolTipRole))
        self.assertIn(ANNOTATIONS_ROLE, spy[-1][2])
        images[3].meas_point_list.clear()
        images[3].meas_line_list.clear()
        images[3].meas_rect_list.clear()
        model.refresh_annotations(3)
        self.assertEqual(model.data(model.index(3), ANNOTATIONS_ROLE), 0)

    def test_selected_card_paints_thumbnail_and_annotation_badge(self):
        images = self.populate()
        images[0].meas_point_list.extend([object(), object()])
        self.select([0])
        model = self.panel.model
        model.set_active(0)
        image = QImage(180, 180, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)
        thumbnail = QImage(40, 30, QImage.Format.Format_RGB32)
        thumbnail.fill(Qt.GlobalColor.blue)
        model._thumbnail_ready(model._generation, 0, thumbnail)
        option = QStyleOptionViewItem()
        option.initFrom(self.panel.view)
        option.rect = QRect(0, 0, 160, 170)
        option.state |= QStyle.StateFlag.State_Selected
        painter = QPainter(image)
        try:
            self.panel.view.itemDelegate().paint(painter, option, model.index(0))
        finally:
            painter.end()
        colours = {image.pixelColor(x, y).name() for x in range(180) for y in range(180)}
        self.assertIn('#ffd166', colours)
        self.assertIn('#0000ff', colours)

    def test_single_click_opens_but_ctrl_selection_does_not(self):
        self.populate()
        spy = QSignalSpy(self.panel.openPicture)
        view = self.panel.view
        self.assertEqual(view.visualRect(self.panel.model.index(1)).size(), view.gridSize())
        one = view.visualRect(self.panel.model.index(1)).center()
        two = view.visualRect(self.panel.model.index(2)).center()
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=one)
        self.assertEqual(list(spy[-1]), [1])
        count = len(spy)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.ControlModifier, pos=two)
        self.assertEqual(self.panel.selected_rows(), [1, 2])
        self.assertEqual(len(spy), count)

    def test_drag_selects_multiple_pictures_without_opening_them(self):
        self.populate(4)
        view = self.panel.view
        spy = QSignalSpy(self.panel.openPicture)
        start = QPoint(view.viewport().width() - 2, view.viewport().height() - 5)
        self.assertFalse(view.indexAt(start).isValid())
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(view.viewport(), QPoint(3, 3), delay=20)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(3, 3))
        self.assertEqual(self.panel.selected_rows(), [0, 1, 2, 3])
        self.assertEqual(len(spy), 0)

    def test_keyboard_navigation_opens_and_shift_extends_selection(self):
        self.populate()
        view = self.panel.view
        self.panel.set_active(0)
        opened = QSignalSpy(self.panel.openPicture)
        QTest.keyClick(view, Qt.Key.Key_Right)
        self.assertEqual(list(opened[-1]), [1])
        count = len(opened)
        QTest.keyClick(view, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        self.assertGreater(len(self.panel.selected_rows()), 1)
        self.assertEqual(len(opened), count)
        QTest.keyClick(view, Qt.Key.Key_Return)
        self.assertEqual(len(opened), count + 1)

    def test_right_click_on_selected_picture_preserves_and_exports_selection(self):
        self.populate()
        self.select([1, 3, 4])
        spy = QSignalSpy(self.panel.exportSelection)
        point = self.panel.view.visualRect(self.panel.model.index(3)).center()
        menu = self.panel.create_context_menu(point)
        self.addCleanup(menu.deleteLater)
        self.assertEqual(self.panel.selected_rows(), [1, 3, 4])
        export = next(action for action in menu.actions() if action.objectName() == 'exportSelection')
        self.assertTrue(export.isEnabled())
        self.assertIn('3 selected', export.text())
        export.trigger()
        self.assertEqual(list(spy[-1][0]), [1, 3, 4])

    def test_right_click_on_unselected_picture_selects_only_it(self):
        self.populate()
        self.select([0, 1])
        opened = QSignalSpy(self.panel.openPicture)
        menu = self.panel.create_context_menu(self.panel.view.visualRect(self.panel.model.index(3)).center())
        self.addCleanup(menu.deleteLater)
        self.assertEqual(self.panel.selected_rows(), [3])
        self.assertEqual(len(opened), 0)

    def test_navigation_preserves_batch_selection_and_reset_clears_everything(self):
        self.populate()
        self.select([0, 2, 4])
        self.panel.set_active(1)
        self.assertEqual(self.panel.selected_rows(), [0, 2, 4])
        self.assertTrue(self.panel.model.data(self.panel.model.index(1), ACTIVE_ROLE))
        self.panel.set_images([])
        self.assertEqual(self.panel.selected_rows(), [])
        self.assertFalse(self.panel.export_button.isEnabled())
        self.assertEqual(self.panel.model._cache, {})
        self.assertEqual(self.panel.model.active_row, -1)

    def test_orthomosaic_disables_unsupported_batch_export(self):
        self.panel.set_images(pictures(1), export_enabled=False)
        self.panel.set_active(0)
        self.assertFalse(self.panel.export_button.isEnabled())
        spy = QSignalSpy(self.panel.exportSelection)
        self.panel._export_selection()
        self.assertEqual(len(spy), 0)


class MainNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = DroneIrWindow()
        self.addCleanup(self.window.close)

    def populate(self):
        window = self.window
        window.images = pictures(8)
        window.ir_imgs = [f'Picture {row}' for row in range(8)]
        window.n_imgs = 8
        window.work_image = window.images[0]
        window._populate_picture_navigation()
        window.comboBox_img.setEnabled(True)

    def test_dock_is_left_hideable_and_hosts_original_controls(self):
        window = self.window
        self.assertEqual(window.dockWidgetArea(window.navigation_dock), Qt.DockWidgetArea.LeftDockWidgetArea)
        self.assertIs(window.comboBox_img.parentWidget(), window.picture_navigation)
        self.assertIs(window.pushButton_left.parentWidget(), window.picture_navigation)
        self.assertIs(window.comboBox_img.model(), window.picture_navigation.model)
        self.assertIn(window.navigation_dock.toggleViewAction(), window.menuview.actions())

    def test_grid_combo_and_arrows_share_navigation_without_duplicate_renders(self):
        window = self.window
        self.populate()
        with patch.object(window, 'switch_image_data') as switch, patch.object(window, 'update_img_preview') as render:
            window.picture_navigation.openPicture.emit(3)
            self.assertEqual(window.active_image, 3)
            self.assertEqual(window.comboBox_img.currentIndex(), 3)
            self.assertEqual(window.picture_navigation.model.active_row, 3)
            self.assertEqual(switch.call_count, 1)
            self.assertEqual(render.call_count, 1)
            window.update_img_to_preview('plus')
            self.assertEqual(window.active_image, 4)
            self.assertEqual(window.comboBox_img.currentIndex(), 4)
            self.assertEqual(window.picture_navigation.model.active_row, 4)
            self.assertEqual(render.call_count, 2)
            window.comboBox_img.setCurrentIndex(0)
            self.assertEqual(window.picture_navigation.model.active_row, 0)
            self.assertFalse(window.pushButton_left.isEnabled())

    def test_context_export_hands_exact_rows_to_existing_batch_workflow(self):
        self.populate()
        with patch.object(self.window, 'batch_export') as export:
            self.window.picture_navigation.exportSelection.emit([1, 4, 7])
        export.assert_called_once_with(preselect_indices=[1, 4, 7])

    def test_batch_workflow_keeps_global_indices_and_default_all(self):
        window = self.window
        self.populate()
        window.work_image.get_colormap_data = Mock(return_value=['inferno', 256, 'c', 'c', 'none'])
        window.work_image.get_temp_data = Mock(return_value=[10, 50, 10, 50])
        window.work_image.thermal_param = {}
        window.app_folder = str(Path('tests/_runtime'))
        with patch('main.os.path.exists', return_value=True), patch('main.dia.DialogBatchExport') as dialog:
            dialog.return_value.exec.return_value = False
            window.batch_export(preselect_indices=[2, 5])
            self.assertEqual(dialog.call_args.args[0], window.ir_imgs)
            self.assertEqual(dialog.call_args.kwargs['preselect_indices'], [2, 5])
            window.batch_export(True)
            self.assertIsNone(dialog.call_args.kwargs['preselect_indices'])

    def test_annotation_marker_refresh_and_full_reset(self):
        self.populate()
        window = self.window
        window.images[0].meas_point_list.append(object())
        spy = QSignalSpy(window.picture_navigation.model.dataChanged)
        window._refresh_navigation_annotations()
        self.assertIn(ANNOTATIONS_ROLE, spy[-1][2])
        window.full_reset()
        self.assertEqual(window.picture_navigation.model.rowCount(), 0)
        self.assertEqual(window.comboBox_img.count(), 0)
        self.assertFalse(window.picture_navigation.export_button.isEnabled())

    def test_export_runner_receives_only_selected_picture_objects(self):
        self.populate()
        window = self.window
        window.work_image.get_colormap_data = Mock(return_value=['inferno', 256, 'c', 'c', 'none'])
        window.work_image.get_temp_data = Mock(return_value=[10, 50, 10, 50])
        window.work_image.thermal_param = {}
        window.edge_params = [3, 'white', True, False, 3, .7]
        window.app_folder = str(Path('tests/_runtime'))
        real_dialog = DialogBatchExport(window.ir_imgs, '', ['inferno', 256, 'c', 'c', 'none'],
                                       [10, 50, 10, 50], {}, preselect_indices=[2, 6])
        self.addCleanup(real_dialog.close)
        with patch('main.os.path.exists', return_value=True), \
             patch('main.dia.DialogBatchExport', return_value=real_dialog), \
             patch.object(real_dialog, 'exec', return_value=True), \
             patch('main.tt.RunnerDJI') as runner, \
             patch.object(window, '_DroneIrWindow__pool') as pool:
            window.batch_export(preselect_indices=[2, 6])
        self.assertEqual(runner.call_args.args[3], [window.images[2], window.images[6]])
        pool.start.assert_called_once_with(runner.return_value)


class BatchSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def dialog(self, **kwargs):
        dialog = DialogBatchExport([f'Image {row}' for row in range(8)], '',
                                  ['inferno', 256, 'c', 'c', 'none'], [10, 50, 10, 50], {}, **kwargs)
        self.addCleanup(dialog.close)
        return dialog

    def test_default_is_all_images_and_subset_uses_original_rows(self):
        self.assertEqual(self.dialog().get_selected_indices(), list(range(8)))
        dialog = self.dialog(preselect_indices=[6, 2, 6, -1, 10])
        self.assertEqual(dialog.list_model.rowCount(), 8)
        self.assertEqual(dialog.get_selected_indices(), [2, 6])
        self.assertFalse(dialog.list_model.item(2).isEditable())
        self.assertIn('2 pictures selected', dialog.windowTitle())

    def test_empty_selection_disables_export_instead_of_exporting_all(self):
        dialog = self.dialog(preselect_indices=[])
        self.assertEqual(dialog.get_selected_indices(), [])
        self.assertFalse(dialog.buttonBox.button(QDialogButtonBox.StandardButton.Ok).isEnabled())
        spy = QSignalSpy(dialog.accepted)
        dialog.accept()
        self.assertEqual(len(spy), 0)
        dialog.listView.selectAll()
        self.assertTrue(dialog.buttonBox.button(QDialogButtonBox.StandardButton.Ok).isEnabled())


if __name__ == '__main__':
    unittest.main()
