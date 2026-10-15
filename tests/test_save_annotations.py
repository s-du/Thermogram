"""Optional annotations in the single-image export dialog and worker pipeline."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import tempfile
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

# Keep the application's Windows native-runtime initialization order.
from main import DroneIrWindow
import numpy as np
from PIL import Image
from PyQt6.QtCore import QPointF, QRectF, QLineF, QSignalBlocker, Qt
from PyQt6.QtGui import QColor, QImage, QPainterPath, QPen, QPixmap, QTransform
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QGraphicsLineItem, QGraphicsPathItem, QGraphicsRectItem, QGraphicsScene, QMessageBox
from gui.dialogs import DialogSingleImageExport, DialogBatchExport
from tools.core import (PointMeas, LineMeas, PolylineMeas, RectMeas, PolygonMeas, SmartSegMeas,
                        OrthoProcessedIm)
from tools import thermal_tools as tt
from utils.annotations import measurement_items, render_annotation_overlay
from utils.ui import AnnotationLabel, annotation_marker, configure_annotation_item
from gui.view_export import compose_view, save_view_image


STYLE = ['Greys_r', 256, 'c', 'c', 'none']
TEMPERATURE = [10, 50, 10, 50]


def rectangle(scale=(1., 1.)):
    item = QGraphicsRectItem(QRectF(20, 20, 60, 40))
    configure_annotation_item(item)
    pen = QPen(QColor('red'), 2)
    pen.setCosmetic(True)
    item.setPen(pen)
    annotation = RectMeas(item)
    annotation._scene_scale = scale
    return annotation


def raster_image(path=''):
    raw = np.linspace(10, 50, 100 * 80, dtype=np.float32).reshape(80, 100)
    image = OrthoProcessedIm(path, '', raw)
    image._exif = {}
    image.colormap = 'Greys_r'
    return image


class SaveAnnotationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # Flush queued Qt layout callbacks while their owning widgets still exist,
        # and report slot exceptions as failures instead of opening a modal box.
        self.qt_errors = []
        previous_hook = sys.excepthook
        sys.excepthook = lambda *_args: self.qt_errors.append(str(_args[1]))
        self.addCleanup(setattr, sys, 'excepthook', previous_hook)
        self.addCleanup(self.flush_qt_events)

    def flush_qt_events(self):
        self.app.processEvents()
        self.assertEqual(self.qt_errors, [])

    def tearDown(self):
        self.flush_qt_events()

    def single_dialog(self, **kwargs):
        dialog = DialogSingleImageExport('.', STYLE, TEMPERATURE, {}, **kwargs)
        self.addCleanup(dialog.close)
        return dialog

    def test_checkbox_is_available_only_in_single_export_and_no_annotations_disables_it(self):
        dialog = self.single_dialog()
        self.assertEqual(dialog.checkBox_annotations.text(), 'Include annotations')
        self.assertFalse(dialog.checkBox_annotations.isHidden())
        self.assertTrue(dialog.checkBox_annotations.isEnabled())
        self.assertFalse(dialog.checkBox_annotations.isChecked())
        self.assertGreaterEqual(dialog.spinBox.minimum(), 1)
        empty = self.single_dialog(annotations_available=False)
        self.assertFalse(empty.checkBox_annotations.isHidden())
        self.assertFalse(empty.checkBox_annotations.isEnabled())
        batch = DialogBatchExport(['image.JPG'], '.', STYLE, TEMPERATURE, {})
        self.addCleanup(batch.close)
        self.assertTrue(batch.checkBox_annotations.isHidden())

    def test_annotation_toggle_uses_correct_coordinates_and_restores_plain_export_choice(self):
        for original in (False, True):
            dialog = self.single_dialog()
            dialog.checkBox_undis.setChecked(original)
            dialog.checkBox_annotations.setChecked(True)
            self.assertTrue(dialog.checkBox_undis.isChecked())
            self.assertFalse(dialog.checkBox_undis.isEnabled())
            dialog.checkBox_annotations.setChecked(False)
            self.assertTrue(dialog.checkBox_undis.isEnabled())
            self.assertEqual(dialog.checkBox_undis.isChecked(), original)

    def test_layer_maps_stored_scene_scale_and_does_not_move_live_items(self):
        annotation = rectangle((.5, .5))
        label = AnnotationLabel('35.00°C', QPointF(40, 25))
        annotation.text_items = [label]
        scene = QGraphicsScene()
        scene.addItem(annotation.main_item)
        scene.addItem(label)
        before = QTransform(label.transform())
        overlay = render_annotation_overlay([annotation], (100, 80), (200, 160))
        self.assertEqual(overlay.mode, 'RGBA')
        self.assertEqual(overlay.size, (200, 160))
        self.assertGreater(overlay.getpixel((20, 40))[3], 0)
        self.assertEqual(overlay.getpixel((100, 120))[3], 0)
        self.assertIs(annotation.main_item.scene(), scene)
        self.assertIs(label.scene(), scene)
        self.assertEqual(label.transform(), before)
        self.assertTrue(annotation.main_item.isVisible())

    def test_hidden_annotations_and_marker_switch_are_respected(self):
        annotation = rectangle()
        label = AnnotationLabel('42°C', QPointF(30, 30))
        annotation.ellipse_items = [annotation_marker(QPointF(30, 30))]
        annotation.text_items = [label]
        full = render_annotation_overlay([annotation], (100, 80), (100, 80))
        no_labels = render_annotation_overlay([annotation], (100, 80), (100, 80),
                                              temperature_markers_hidden=True)
        self.assertGreater(np.count_nonzero(np.asarray(full)[:, :, 3]),
                           np.count_nonzero(np.asarray(no_labels)[:, :, 3]))
        annotation.visible = False
        self.assertEqual(render_annotation_overlay([annotation], (100, 80), (100, 80)).getbbox(), None)
        self.assertTrue(label.isVisible())

    def test_scene_drafts_selection_and_magnifier_are_not_captured(self):
        annotation = rectangle()
        scene = QGraphicsScene()
        scene.addItem(annotation.main_item)
        transient = QGraphicsRectItem(QRectF(2, 2, 10, 10))
        transient.setBrush(QColor('cyan'))
        scene.addItem(transient)
        overlay = render_annotation_overlay([annotation], (100, 80), (100, 80))
        self.assertEqual(overlay.getpixel((5, 5))[3], 0)
        self.assertTrue(transient.isVisible())
        self.assertIs(transient.scene(), scene)

    def test_all_six_annotation_types_render_without_source_scene(self):
        raw = np.arange(80 * 100, dtype=np.float32).reshape(80, 100)
        vertices = [QPointF(20, 20), QPointF(75, 20), QPointF(75, 60)]
        point = PointMeas(QPointF(35, 35))
        point.compute_data(raw)
        point.create_items()
        line = LineMeas(QGraphicsLineItem(QLineF(vertices[0], vertices[1])))
        line.compute_data(raw)
        line.compute_highlights()
        line.create_items()
        path = QPainterPath(vertices[0])
        for vertex in vertices[1:]:
            path.lineTo(vertex)
        polyline = PolylineMeas(QGraphicsPathItem(path), vertices)
        polyline.compute_data(raw)
        polyline.compute_highlights()
        polyline.create_items()
        rect = rectangle()
        rect.compute_temp_data(rect.get_coord_from_item(rect.main_item), raw)
        rect.compute_highlights()
        rect.create_items()
        polygon = PolygonMeas(QGraphicsPathItem(), vertices)
        polygon.compute_temp_data(polygon.get_coord_from_item(polygon.main_item), raw)
        polygon.compute_highlights()
        polygon.create_items()
        segmentation = SmartSegMeas(QGraphicsPathItem(), vertices)
        segmentation.segmentation_mask = np.ones((40, 55), bool)
        segmentation.segmentation_origin = (20, 20)
        segmentation.segmentation_shape = raw.shape
        segmentation.compute_temp_data([], raw)
        segmentation.compute_highlights()
        segmentation.create_items()
        for annotation in (point, line, polyline, rect, polygon, segmentation):
            with self.subTest(type=type(annotation).__name__):
                layer = render_annotation_overlay([annotation], (100, 80), (300, 240))
                self.assertIsNotNone(layer.getbbox())
                self.assertTrue(all(item.scene() is None for group in measurement_items(annotation)
                                    for item in group if item is not None))

    def test_png_and_jpeg_overlay_is_optional_and_does_not_modify_raw_values(self):
        image = raster_image()
        raw = image.raw_data_undis.copy()
        layer = render_annotation_overlay([rectangle()], (100, 80), (200, 160))
        plain = tt.process_raw_data(image, None, zoom=2)
        with tempfile.TemporaryDirectory() as folder:
            for extension in ('png', 'jpg'):
                path = str(Path(folder, 'annotated.' + extension))
                tt.process_raw_data(image, path, zoom=2, annotation_overlay=layer)
                with Image.open(path) as exported:
                    self.assertEqual(exported.size, plain.size)
                    r, g, b = exported.getpixel((40, 65))
                    self.assertGreater(r, g + 50)
                self.assertNotEqual(tuple(np.asarray(plain)[65, 40]), (255, 0, 0))
        np.testing.assert_array_equal(image.raw_data_undis, raw)

    def test_raw_tiff_never_contains_the_visual_annotation_layer(self):
        image = raster_image()
        layer = render_annotation_overlay([rectangle()], (100, 80), (300, 240))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'raw.png'))
            tt.process_raw_data(image, path, export_tif=True, zoom=3, annotation_overlay=layer)
            with Image.open(Path(folder, 'raw.tiff')) as exported:
                np.testing.assert_array_equal(np.asarray(exported), image.raw_data_undis)

    def test_invalid_overlay_geometry_cannot_silently_export_misaligned_annotations(self):
        image = raster_image()
        overlay = Image.new('RGBA', (100, 80))
        with self.assertRaises(ValueError):
            tt.process_raw_data(image, None, undis=False, annotation_overlay=overlay)
        with self.assertRaises(ValueError):
            tt.process_raw_data(image, None, zoom=2, annotation_overlay=overlay)
        with self.assertRaises(ValueError):
            tt.RunnerDJI(0, 100, '.', [image, image], image, False, [], undis=True,
                         annotation_overlay=overlay)

    def test_worker_snapshots_layer_and_composites_before_derivatives_and_legend(self):
        image = raster_image()
        image.rgb_path_original = 'RGB.JPG'
        layer = render_annotation_overlay([rectangle()], (100, 80), (200, 160))
        with tempfile.TemporaryDirectory() as folder:
            worker = tt.RunnerDJI(0, 100, folder, [image], image, False, [], undis=True, zoom=2,
                                  individual_settings=True, annotation_overlay=layer,
                                  list_of_ir_export=['IR', 'IR_TIF', 'PICPIC'],
                                  list_of_rgb_export=['SIDE_BY_SIDE'], include_legend=True)
            self.assertIsNot(worker.annotation_overlay, layer)
            consumed = []
            def derivative(_img, ir_path, _destination, *_args, **_kwargs):
                with Image.open(ir_path) as thermal:
                    self.assertEqual(thermal.size, (200, 160))
                    red, green, _ = thermal.getpixel((40, 65))
                    self.assertGreater(red, green + 50)
                consumed.append(True)
            with patch.object(tt, 'insert_th_in_rgb', side_effect=derivative), \
                 patch.object(tt, 'rgb_crop_for_export', return_value=np.zeros((160, 200, 3), np.uint8)), \
                 patch.object(tt, 'export_side_by_side', side_effect=derivative), \
                 patch.object(tt, 'append_export_legend', side_effect=lambda pixels, *a, **k: pixels), \
                 patch('tools.core.subprocess.run'):
                worker._run()
            self.assertEqual(len(consumed), 2)
            with Image.open(Path(folder, 'TIFF_Images/thermal_0000.tiff')) as thermal:
                np.testing.assert_array_equal(np.asarray(thermal), image.raw_data_undis)

    def test_toolbar_save_passes_checkbox_choice_to_real_export_worker(self):
        for selected in (False, True):
            with self.subTest(annotations=selected), tempfile.TemporaryDirectory() as folder:
                window = DroneIrWindow()
                self.addCleanup(window.close)
                window.app_folder = folder
                image = raster_image()
                image.meas_rect_list.append(rectangle())
                window.images = [image]
                window.work_image = image
                window.edge_params = []
                window.viewer.setPhoto(QPixmap(100, 80))
                dialog = DialogSingleImageExport(folder, STYLE, TEMPERATURE, {}, parent=window)
                self.addCleanup(dialog.close)
                dialog.spinBox.setValue(2)
                dialog.checkBox_annotations.setChecked(selected)
                dialog.checkBox_legend.setChecked(True)
                pool = Mock()
                pool.start.side_effect = lambda worker: worker._run()
                with patch('main.dia.DialogSingleImageExport', return_value=dialog) as factory, \
                     patch.object(dialog, 'exec', return_value=True), \
                     patch.object(window, '_DroneIrWindow__pool', pool):
                    result = window.save_image()
                self.assertEqual(result, folder)
                self.assertTrue(factory.call_args.kwargs['annotations_available'])
                worker = pool.start.call_args.args[0]
                self.assertEqual(worker.annotation_overlay is not None, selected)
                with Image.open(Path(folder, 'IR_Images/thermal_0000.PNG')) as exported:
                    self.assertGreater(exported.height, 160)  # requested horizontal legend
                    image_x = (exported.width - 200) // 2
                    red, green, _ = exported.getpixel((image_x + 40, 65))
                    self.assertEqual(red > green + 50, selected,
                                     f'pixel={exported.getpixel((image_x + 40, 65))}, '
                                     f'overlay={worker.annotation_overlay.getpixel((40, 65)) if selected else None}')

    def test_cancel_does_not_capture_annotations_or_launch_worker(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        window.work_image = raster_image()
        with tempfile.TemporaryDirectory() as folder:
            window.app_folder = folder
            with patch('main.dia.DialogSingleImageExport') as factory, \
                 patch('main.render_annotation_overlay') as render, \
                 patch.object(window, '_DroneIrWindow__pool') as pool:
                factory.return_value.exec.return_value = False
                self.assertIsNone(window.save_image())
                render.assert_not_called()
                pool.start.assert_not_called()


class CurrentViewExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = DroneIrWindow()
        self.addCleanup(self.window.close)
        self.qt_errors = []
        previous_hook = sys.excepthook
        sys.excepthook = lambda *_args: self.qt_errors.append(str(_args[1]))
        self.addCleanup(setattr, sys, 'excepthook', previous_hook)
        self.image = raster_image('thermal.JPG')
        self.image.colormap = 'inferno'
        self.image.tmin_shown, self.image.tmax_shown = 12, 42
        self.annotation = rectangle()
        self.annotation.name = 'rect_measure_1'
        self.annotation.compute_temp_data(self.annotation.get_coord_from_item(self.annotation.main_item),
                                          self.image.raw_data_undis)
        self.annotation.compute_highlights()
        self.annotation.create_items()
        self.image.meas_rect_list.append(self.annotation)
        window = self.window
        window.images, window.work_image = [self.image], self.image
        window.has_rgb, window.is_ortho_mode = False, True
        window._preview_buffer = tt.thermal_preview_array(self.image)
        window.viewer.setPhoto(wid_pixmap(window._preview_buffer))
        window.retrace_items()
        window.checkBox_legend.setChecked(False)
        self.app.processEvents()  # Finish the initial fit/label layout before snapshot assertions.

    def tearDown(self):
        self.wait_exports()
        self.assertEqual(self.qt_errors, [])

    def wait_exports(self):
        deadline = time.monotonic() + 5
        while getattr(self.window, '_view_export_jobs', ()) and time.monotonic() < deadline:
            self.app.processEvents()
            QTest.qWait(5)
        self.assertFalse(getattr(self.window, '_view_export_jobs', ()))

    def save(self, path, selected_filter='PNG image (*.png)'):
        with patch('main.QFileDialog.getSaveFileName', return_value=(str(path), selected_filter)) as dialog:
            result = self.window.save_current_view()
        self.wait_exports()
        self.assertEqual(dialog.call_args.args[1], 'Save current view')
        return result

    def test_action_shortcut_placement_and_busy_reset_enablement(self):
        window = self.window
        action = window.actionSave_current_view
        self.assertEqual(action.shortcut().toString(), 'Ctrl+Shift+E')
        self.assertIn(action, window.menuFile.actions())
        self.assertIs(window.toolBar.actions()[window.toolBar.actions().index(action) + 1], window.actionSave_Image)
        self.assertTrue(action.isEnabled())
        window._set_processing_busy(True)
        self.assertFalse(action.isEnabled())
        window._set_processing_busy(False)
        self.assertTrue(action.isEnabled())
        window.full_reset()
        self.assertFalse(action.isEnabled())

    def test_quick_save_keeps_palette_and_annotations_without_sdk_or_export_options(self):
        window = self.window
        raw = self.image.raw_data_undis.copy()
        pixels = window._preview_buffer.copy()
        window.select_annotation(self.annotation)
        label = self.annotation.text_items[0]
        transform, scene = QTransform(label.transform()), label.scene()
        transient = window.viewer.scene().addRect(QRectF(2, 2, 10, 10), QPen(QColor('cyan')))
        transient.setBrush(QColor('cyan'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'quick.png')
            with patch('main.dia.DialogSingleImageExport') as options, \
                 patch('tools.core.read_dji_image', side_effect=AssertionError('SDK called')):
                self.assertEqual(self.save(path), str(path))
            options.assert_not_called()
            with Image.open(path) as image:
                self.assertEqual(image.size, (100, 80))
                self.assertEqual(image.getpixel((95, 40))[:3], tuple(pixels[40, 95, ::-1]))
                self.assertEqual(image.getpixel((5, 5))[:3], tuple(pixels[5, 5, ::-1]))
                self.assertEqual(image.getpixel((20, 35))[:3], (255, 0, 0))
                self.assertEqual(image.getpixel((24, 35))[:3], tuple(pixels[35, 24, ::-1]))
        self.assertEqual(label.transform(), transform)
        self.assertIs(label.scene(), scene)
        np.testing.assert_array_equal(self.image.raw_data_undis, raw)

    def test_current_view_does_not_crop_to_zoomed_viewport(self):
        self.window.viewer.scale(4, 4)
        self.window.viewer.centerOn(80, 60)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'full-thermal.png')
            self.save(path)
            with Image.open(path) as exported:
                self.assertEqual(exported.size, (100, 80))

    def test_hidden_annotations_and_temperature_marker_preference_are_respected(self):
        with tempfile.TemporaryDirectory() as folder:
            self.window.viewer.temperature_markers_hidden = True
            with patch('main.render_annotation_overlay', wraps=render_annotation_overlay) as render:
                self.save(Path(folder, 'no-markers.png'))
            self.assertTrue(render.call_args.kwargs['temperature_markers_hidden'])
            self.annotation.visible = False
            self.save(Path(folder, 'hidden.png'))
            with Image.open(Path(folder, 'hidden.png')) as image:
                self.assertEqual(image.getpixel((20, 35))[:3], tuple(self.window._preview_buffer[35, 20, ::-1]))

    def test_all_legend_styles_and_units_follow_current_choice_in_dual_view(self):
        window = self.window
        window.temp_unit, window.viewer.temp_unit = 'F', 'F'
        window.tab_2.setEnabled(True)
        with QSignalBlocker(window.tabWidget):
            window.tabWidget.setCurrentIndex(1)
        window.dual_viewer.load_images_from_pixmaps(QPixmap(100, 80), QPixmap(100, 80))
        # Deliberately show RGB in the single viewer; the export must still be IR.
        rgb = QPixmap(600, 450)
        rgb.fill(QColor('green'))
        window.viewer.setPhoto(rgb)
        with QSignalBlocker(window.comboBox_view):
            window.comboBox_view.setCurrentIndex(1)
        window.checkBox_legend.setChecked(True)
        with tempfile.TemporaryDirectory() as folder:
            for index, style in enumerate(('compact', 'colorbar', 'histo')):
                with QSignalBlocker(window.comboBox_legend_type):
                    window.comboBox_legend_type.setCurrentIndex(index)
                path = Path(folder, style + '.png')
                with patch('main.tt.build_export_legend_image', wraps=tt.build_export_legend_image) as legend:
                    self.save(path)
                self.assertEqual(legend.call_args.args[1], style)
                self.assertEqual(legend.call_args.args[3], 'F')
                with Image.open(path) as image:
                    if style == 'compact':
                        self.assertEqual(image.width, 100)
                        self.assertGreater(image.height, 80)
                        x = 95
                    else:
                        self.assertGreater(image.width, 100)
                        self.assertEqual(image.height, 80)
                        x = image.width - 100 + 95
                    self.assertEqual(image.getpixel((x, 40))[:3], tuple(window._preview_buffer[40, 95, ::-1]))

    def test_compact_export_rebuilds_at_native_resolution_in_single_and_dual_view(self):
        from utils.temperature_legend import horizontal_legend_width

        window = self.window
        window.checkBox_legend.setChecked(True)
        with QSignalBlocker(window.comboBox_legend_type):
            window.comboBox_legend_type.setCurrentIndex(0)
        thermal = QImage(4096, 2048, QImage.Format.Format_RGB32)
        thermal.fill(QColor('gray'))
        for view_index in (0, 1):
            with self.subTest(view=view_index), QSignalBlocker(window.comboBox_view):
                window.comboBox_view.setCurrentIndex(view_index)
                with patch('main.tt.build_export_legend_image', wraps=tt.build_export_legend_image) as render:
                    legend = window._current_thermal_export_legend(thermal)
                self.assertEqual(render.call_args.kwargs['target_width'], horizontal_legend_width(4096))
                self.assertEqual(legend.width(), 2253)
                self.assertEqual(legend.devicePixelRatio(), 1.)
                composed = compose_view(thermal, legend=legend)
                self.assertEqual(composed.width(), thermal.width())
                self.assertEqual(composed.height(), thermal.height() + 20 + legend.height())

    def test_view_composition_ignores_desktop_dpi_metadata(self):
        thermal = QImage(640, 512, QImage.Format.Format_RGB32)
        thermal.fill(QColor('gray'))
        legend = QImage(352, 80, QImage.Format.Format_RGB32)
        legend.fill(QColor('red'))
        legend.setDevicePixelRatio(2.)
        exported = compose_view(thermal, legend=legend)
        self.assertEqual(exported.size().width(), 640)
        self.assertEqual(exported.size().height(), 512 + 8 + 80)
        self.assertEqual(exported.pixelColor(495, 560), QColor('red'))
        self.assertEqual(legend.devicePixelRatio(), 2.)  # Do not mutate the UI source.

    def test_cancel_is_a_noop(self):
        with patch('main.QFileDialog.getSaveFileName', return_value=('', '')), \
             patch('main.compose_view') as compose, patch('main.ViewExportWorker') as worker:
            self.assertIsNone(self.window.save_current_view())
        compose.assert_not_called()
        worker.assert_not_called()

    def test_extension_and_jpeg_encoding_are_consistent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'view')
            result = self.save(path, 'JPEG image (*.jpg *.jpeg)')
            self.assertEqual(result, str(path) + '.jpg')
            with Image.open(result) as image:
                self.assertEqual(image.format, 'JPEG')
            with patch('main.QMessageBox.question', return_value=QMessageBox.StandardButton.No):
                self.assertIsNone(self.save(path, 'JPEG image (*.jpg *.jpeg)'))

    def test_encoding_is_background_and_capture_is_frozen(self):
        from threading import Event
        started, release = Event(), Event()
        def slow_save(image, path):
            started.set()
            release.wait(3)
            return save_view_image(image, path)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'frozen.png')
            with patch('gui.view_export.save_view_image', side_effect=slow_save), \
                 patch('main.QFileDialog.getSaveFileName', return_value=(str(path), 'PNG image (*.png)')):
                try:
                    self.window.save_current_view()
                    self.assertTrue(started.wait(1))
                    before = self.window._preview_buffer.copy()
                    self.window._preview_buffer = np.zeros_like(before)
                    self.window.viewer.setPhoto(QPixmap(20, 20))
                    self.app.processEvents()  # UI remains available during encoding.
                finally:
                    release.set()
                self.wait_exports()
            with Image.open(path) as image:
                self.assertEqual(image.size, (100, 80))
                self.assertEqual(image.getpixel((95, 40))[:3], tuple(before[40, 95, ::-1]))

    def test_atomic_save_preserves_original_file_on_encoding_failure(self):
        image = QImage(20, 20, QImage.Format.Format_RGB32)
        image.fill(QColor('blue'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'existing.png')
            image.save(str(path))
            original = path.read_bytes()
            with patch.object(QImage, 'save', return_value=False):
                with self.assertRaises(OSError):
                    save_view_image(image, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ['existing.png'])

    def test_transparency_is_preserved_in_png_and_white_in_jpeg(self):
        image = QImage(30, 20, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        frozen = compose_view(image)
        with tempfile.TemporaryDirectory() as folder:
            png, jpg = Path(folder, 'alpha.png'), Path(folder, 'alpha.jpg')
            save_view_image(frozen, png)
            save_view_image(frozen, jpg)
            self.assertEqual(QImage(str(png)).pixelColor(10, 10).alpha(), 0)
            self.assertEqual(QImage(str(jpg)).pixelColor(10, 10), QColor('white'))


def wid_pixmap(pixels):
    from gui.widgets import DualViewer
    return DualViewer._load_display_pixmap(pixels, max_dim=None)


if __name__ == '__main__':
    unittest.main()
