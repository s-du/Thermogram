import os
import sys
import types
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, QSignalBlocker
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PyQt6.QtTest import QSignalSpy
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsTextItem,
)

from utils.ui import ImageGraphicsView, configure_annotation_item
from utils.comparison_view import LegendImagePane
from utils.temperature_legend import horizontal_legend_width, render_compact_legend

logger_stub = types.ModuleType("utils.logger")
for function_name in ("info", "error", "debug", "warning"):
    setattr(logger_stub, function_name, lambda *_args, **_kwargs: None)
sys.modules.setdefault("utils.logger", logger_stub)

from gui.dialogs import DialogBatchExport, HotSpotDialog, MeasLineDialog, PointToPointAlignmentDialog
from utils.config import config
from gui.widgets import (
    DualViewer,
    PhotoViewer,
    FullRGBPreviewWorker,
    build_compact_temperature_legend_pixmap,
    populate_colormap_combobox,
)


class UiConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_image_view_fits_scene_on_request(self):
        view = ImageGraphicsView()
        scene = QGraphicsScene(view)
        scene.setSceneRect(0, 0, 1000, 500)
        scene.addPixmap(QPixmap(1000, 500))
        view.setScene(scene)
        view.resize(500, 400)
        view.show()
        self.app.processEvents()

        view.fit_scene()
        mapped = view.transform().mapRect(scene.sceneRect())

        self.assertLessEqual(mapped.width(), view.viewport().width() + 2)
        self.assertLessEqual(mapped.height(), view.viewport().height() + 2)
        self.assertGreater(mapped.width(), view.viewport().width() * 0.85)
        view.close()

    def test_annotation_style_is_zoom_independent(self):
        rect = QGraphicsRectItem(QRectF(20, 20, 80, 40))
        rect.setPen(QPen(QColor("red"), 2))
        text = QGraphicsTextItem("42.0°C")
        text.setPos(25, 25)

        configure_annotation_item(rect)
        configure_annotation_item(text)

        self.assertTrue(rect.pen().isCosmetic())
        self.assertTrue(
            text.flags()
            & QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations
        )
        self.assertEqual(rect.rect(), QRectF(20, 20, 80, 40))
        self.assertEqual(text.pos().x(), 25)
        self.assertEqual(text.pos().y(), 25)

    def test_annotations_remain_in_scene_export(self):
        scene = QGraphicsScene()
        scene.setSceneRect(0, 0, 200, 100)
        background = QPixmap(200, 100)
        background.fill(Qt.GlobalColor.white)
        scene.addPixmap(background)

        rect = QGraphicsRectItem(QRectF(20, 20, 80, 40))
        rect.setPen(QPen(QColor("red"), 2))
        text = QGraphicsTextItem("42.0°C")
        text.setDefaultTextColor(QColor("black"))
        text.setPos(105, 25)
        configure_annotation_item(rect)
        configure_annotation_item(text)
        scene.addItem(rect)
        scene.addItem(text)

        exported = QImage(200, 100, QImage.Format.Format_ARGB32)
        exported.fill(Qt.GlobalColor.white)
        painter = QPainter(exported)
        scene.render(painter, QRectF(0, 0, 200, 100), scene.sceneRect())
        painter.end()

        non_white = 0
        for y in range(exported.height()):
            for x in range(exported.width()):
                if exported.pixelColor(x, y) != QColor(Qt.GlobalColor.white):
                    non_white += 1
        self.assertGreater(non_white, 100)

    def test_batch_export_controls_are_readable_and_conditional(self):
        dialog = DialogBatchExport(
            ["image.JPG"],
            ".",
            ["inferno"],
            [0, 1, 0, 1],
            {},
            rgb_undistort_default=True,
        )

        self.assertGreaterEqual(dialog.spinBox.minimumWidth(), 84)
        self.assertEqual(dialog.spinBox.suffix(), " x")
        self.assertTrue(dialog.checkBox_undis_rgb.isHidden())
        self.assertFalse(dialog.checkBox_undis_rgb.isEnabled())

        dialog.checkBox_exp_rgb.setChecked(True)

        self.assertFalse(dialog.checkBox_undis_rgb.isHidden())
        self.assertTrue(dialog.checkBox_undis_rgb.isEnabled())
        self.assertTrue(dialog.checkBox_undis_rgb.isChecked())
        dialog.close()

    def test_point_matching_viewers_start_with_equal_space(self):
        rgb = np.zeros((900, 1600, 3), dtype=np.uint8)
        infrared = np.zeros((256, 320, 3), dtype=np.uint8)
        dialog = PointToPointAlignmentDialog(
            SimpleNamespace(),
            ".",
            rgb,
            infrared,
            theta=[1.0, 0.0, 0.0],
        )
        dialog.resize(1200, 700)
        dialog.show()
        self.app.processEvents()
        dialog._equalize_viewer_panels()
        self.app.processEvents()

        panel_sizes = dialog.viewer_splitter.sizes()
        self.assertEqual(len(panel_sizes), 2)
        self.assertLessEqual(abs(panel_sizes[0] - panel_sizes[1]), 2)
        self.assertGreater(dialog.rgb_view.width(), 250)
        self.assertGreater(dialog.ir_view.width(), 250)
        dialog.close()

    def test_dual_viewer_keeps_same_normalized_focus(self):
        viewer = DualViewer()
        viewer.resize(1000, 500)
        viewer.scene1.addPixmap(QPixmap(1600, 800))
        viewer.scene2.addPixmap(QPixmap(800, 600))
        viewer.scene1.setSceneRect(0, 0, 1600, 800)
        viewer.scene2.setSceneRect(0, 0, 800, 600)
        viewer.show()
        self.app.processEvents()
        viewer._fit_views()

        source_position = QPoint(
            int(viewer.view1.viewport().width() * 0.63),
            int(viewer.view1.viewport().height() * 0.44),
        )
        viewport_fraction = viewer._viewport_fraction(viewer.view1, source_position)
        viewer._zoom_at(viewer.view1, source_position, 3.0)

        target_position = QPoint(
            int(viewer.view2.viewport().width() * viewport_fraction.x()),
            int(viewer.view2.viewport().height() * viewport_fraction.y()),
        )
        focus1 = viewer._normalized_scene_point(
            viewer.view1, viewer.view1.mapToScene(source_position)
        )
        focus2 = viewer._normalized_scene_point(
            viewer.view2, viewer.view2.mapToScene(target_position)
        )
        self.assertAlmostEqual(focus1.x(), focus2.x(), places=3)
        self.assertAlmostEqual(focus1.y(), focus2.y(), places=3)

        source_position = QPoint(
            int(viewer.view2.viewport().width() * 0.37),
            int(viewer.view2.viewport().height() * 0.61),
        )
        viewport_fraction = viewer._viewport_fraction(viewer.view2, source_position)
        viewer._zoom_at(viewer.view2, source_position, 1.4)
        target_position = QPoint(
            int(viewer.view1.viewport().width() * viewport_fraction.x()),
            int(viewer.view1.viewport().height() * viewport_fraction.y()),
        )
        focus1 = viewer._normalized_scene_point(
            viewer.view1, viewer.view1.mapToScene(target_position)
        )
        focus2 = viewer._normalized_scene_point(
            viewer.view2, viewer.view2.mapToScene(source_position)
        )
        self.assertAlmostEqual(focus1.x(), focus2.x(), places=3)
        self.assertAlmostEqual(focus1.y(), focus2.y(), places=3)
        viewer.close()

    def test_line_measurement_legend_is_outside_axes(self):
        data = np.array([10.0, 12.0, 11.0, 15.0, 13.0, 16.0, 12.0])
        dialog = MeasLineDialog(data)
        dialog.canvas.draw()
        renderer = dialog.canvas.get_renderer()
        axes_bounds = dialog.axes.get_window_extent(renderer)
        legend_bounds = dialog.legend.get_window_extent(renderer)

        self.assertGreaterEqual(legend_bounds.y0, axes_bounds.y1 - 1.0)
        dialog.close()

    def test_line_dialog_opens_with_readable_plot_and_screen_bounded_size(self):
        dialog = MeasLineDialog(15 + np.sin(np.arange(240) / 12) * 3)
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        dialog.canvas.draw()
        available = dialog.screen().availableGeometry()
        self.assertLessEqual(dialog.width(), available.width())
        self.assertLessEqual(dialog.height(), available.height())
        self.assertGreater(dialog.canvas.width(), dialog.width() * .55)
        axes = dialog.axes.get_window_extent(dialog.canvas.get_renderer())
        self.assertGreater(axes.width, 280)
        self.assertGreater(axes.height, 280)
        legend = dialog.legend.get_window_extent(dialog.canvas.get_renderer())
        self.assertGreaterEqual(legend.x0, -1)
        self.assertLessEqual(legend.x1, dialog.canvas.width() + 1)

    def test_line_legend_reflows_when_the_plot_is_resized(self):
        dialog = MeasLineDialog(15 + np.sin(np.arange(240) / 12) * 3)
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        dialog.resize(1100, 700)
        self.app.processEvents()
        dialog.canvas.draw()
        wide_columns = dialog._legend_columns
        dialog.resize(650, 550)
        self.app.processEvents()
        dialog.canvas.draw()
        self.assertLess(dialog._legend_columns, wide_columns)
        renderer = dialog.canvas.get_renderer()
        axes, legend = dialog.axes.get_window_extent(renderer), dialog.legend.get_window_extent(renderer)
        self.assertGreaterEqual(legend.y0, axes.y1 - 1)
        self.assertLessEqual(legend.x1, dialog.canvas.width() + 1)

    def _hotspot_dialog(self, width=640, height=480, preview_scale=1, temp_unit='C'):
        raw = np.arange(width * height, dtype=np.float32).reshape(height, width) / 1000
        image = QImage(int(width * preview_scale), int(height * preview_scale), QImage.Format.Format_RGB888)
        image.fill(Qt.GlobalColor.gray)
        with patch.object(HotSpotDialog, 'detect_hotspots'):
            dialog = HotSpotDialog(image, raw, temp_unit=temp_unit)
        self.addCleanup(dialog.close)
        for x, y in ((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1),
                     (width // 2, 0), (width // 2, height - 1)):
            dialog.add_spot(y, x, Qt.GlobalColor.red)
        dialog.show()
        self.app.processEvents()
        dialog.graphics_view.fit_scene()
        return dialog

    def _assert_hotspot_labels_within_visible_image(self, dialog):
        view = dialog.graphics_view
        view.layout_annotations()
        transform = view.viewportTransform()
        bounds = transform.mapRect(dialog.scene.sceneRect()).intersected(
            QRectF(view.viewport().rect()).adjusted(3, 3, -3, -3))
        checked = 0
        for spot in dialog.spot_measurements:
            if bounds.adjusted(-4, -4, 4, 4).contains(transform.map(spot.qpoint)) and spot.text_item.isVisible():
                rect = spot.text_item.deviceTransform(transform).mapRect(spot.text_item.boundingRect())
                self.assertTrue(bounds.adjusted(-.1, -.1, .1, .1).contains(rect), f'{rect} outside {bounds}')
                checked += 1
        return checked

    def test_hotspot_edge_tags_fit_on_open_without_moving_measurement_points(self):
        dialog = self._hotspot_dialog()
        anchors = [QPointF(spot.qpoint) for spot in dialog.spot_measurements]
        self.assertEqual(self._assert_hotspot_labels_within_visible_image(dialog), len(anchors))
        self.assertEqual([spot.qpoint for spot in dialog.spot_measurements], anchors)

    def test_hotspot_labels_stay_bounded_after_zoom_pan_and_resize(self):
        dialog = self._hotspot_dialog()
        view = dialog.graphics_view
        point = view.viewport().rect().center()
        wheel = QWheelEvent(QPointF(point), QPointF(view.viewport().mapToGlobal(point)), QPoint(), QPoint(0, 240),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        view.wheelEvent(wheel)
        view.centerOn(0, 0)
        self.app.processEvents()
        self.assertGreater(self._assert_hotspot_labels_within_visible_image(dialog), 0)
        dialog.resize(760, 600)
        self.app.processEvents()
        self.assertGreater(self._assert_hotspot_labels_within_visible_image(dialog), 0)
        view.horizontalScrollBar().setValue(view.horizontalScrollBar().maximum())
        view.verticalScrollBar().setValue(view.verticalScrollBar().maximum())
        self.app.processEvents()
        self.assertGreater(self._assert_hotspot_labels_within_visible_image(dialog), 0)

    def test_hotspot_preview_scale_export_and_fahrenheit_temperature_are_consistent(self):
        dialog = self._hotspot_dialog(preview_scale=.5, temp_unit='F')
        spot = dialog.spot_measurements[-1]
        self.assertEqual(spot.qpoint, QPointF(320 * .5, 479 * .5))
        self.assertIn(f'{float(spot.temp) * 1.8 + 32:.2f}°F', spot.text_item.toPlainText())
        self._assert_hotspot_labels_within_visible_image(dialog)
        expected = [QPointF(spot.qpoint) for spot in dialog.spot_measurements]
        exported = QSignalSpy(dialog.spot_exported)
        dialog.export_all_measurements()
        self.assertEqual(exported[0][0], expected)

    def test_hotspot_labels_can_be_restored_after_hidden_detection_refresh(self):
        dialog = self._hotspot_dialog(width=100, height=80)
        dialog.show_labels_checkbox.setChecked(False)
        dialog.clear_spot_measurements()
        dialog.add_spot(79, 99, Qt.GlobalColor.red)
        self.assertFalse(dialog.spot_measurements[0].text_item.isVisible())
        self.assertIs(dialog.spot_measurements[0].text_item.scene(), dialog.scene)
        dialog.show_labels_checkbox.setChecked(True)
        self.app.processEvents()
        self.assertTrue(dialog.spot_measurements[0].text_item.isVisible())
        self.assertEqual(self._assert_hotspot_labels_within_visible_image(dialog), 1)

    def test_palette_combobox_items_have_gradient_previews(self):
        combo = QComboBox()
        populate_colormap_combobox(
            combo,
            ["WhiteHot", "Pyplot_Inferno"],
            ["Greys_r", "inferno"],
            selected_index=1,
        )

        self.assertEqual(combo.count(), 2)
        self.assertFalse(combo.itemIcon(0).isNull())
        self.assertFalse(combo.itemIcon(1).isNull())
        self.assertEqual(combo.currentData(), "inferno")

        preview = combo.itemIcon(1).pixmap(combo.iconSize()).toImage()
        left = preview.pixelColor(4, preview.height() // 2)
        right = preview.pixelColor(preview.width() - 5, preview.height() // 2)
        self.assertNotEqual(left, right)

    def test_dual_rgb_display_effects_preserve_alignment_and_source(self):
        rgb = np.zeros((80, 120, 3), dtype=np.uint8)
        rgb[:, 60:] = (20, 100, 220)
        original = rgb.copy()
        grayscale = DualViewer._process_rgb_display(rgb, "grayscale")
        edges = DualViewer._process_rgb_display(rgb, "sobel")

        np.testing.assert_array_equal(rgb, original)
        self.assertEqual(grayscale.shape, rgb.shape)
        self.assertEqual(edges.shape, rgb.shape)
        np.testing.assert_array_equal(grayscale[:, :, 0], grayscale[:, :, 1])
        self.assertGreater(int(edges[:, 58:62].max()), 0)
        self.assertEqual(int(edges[:, :55].max()), 0)
        self.assertEqual(int(edges[:, 65:].max()), 0)
        flat = np.full_like(rgb, 100)
        self.assertEqual(int(DualViewer._process_rgb_display(flat, "sobel").max()), 0)

    def test_dual_rgb_mode_change_preserves_zoom_and_focus(self):
        rgb = QPixmap(1200, 800)
        rgb.fill(Qt.GlobalColor.white)
        thermal = QPixmap(600, 400)
        thermal.fill(Qt.GlobalColor.gray)
        viewer = DualViewer()
        viewer.resize(1000, 600)
        viewer.show()
        self.app.processEvents()
        with patch.object(DualViewer, "_load_display_pixmap", side_effect=[rgb, thermal, rgb, thermal]):
            viewer.load_images_from_path("rgb", "thermal")
            viewer._zoom_at(viewer.view1, viewer.view1.viewport().rect().center(), 3.0)
            viewer._sync_focus(viewer._normalized_scene_point(viewer.view1, QPoint(720, 360)))
            focus = viewer._normalized_scene_point(
                viewer.view1, viewer.view1.mapToScene(viewer.view1.viewport().rect().center())
            )
            viewer.load_images_from_path("rgb", "thermal", rgb_mode="sobel", preserve_navigation=True)

        self.assertEqual(viewer.zoom_scale, 3.0)
        for view in (viewer.view1, viewer.view2):
            actual = viewer._normalized_scene_point(view, view.mapToScene(view.viewport().rect().center()))
            self.assertAlmostEqual(actual.x(), focus.x(), delta=0.005)
            self.assertAlmostEqual(actual.y(), focus.y(), delta=0.005)
        viewer.close()

    def test_full_rgb_requests_keep_only_latest_pending_view(self):
        from main import DroneIrWindow
        window = DroneIrWindow()
        window.work_image = SimpleNamespace(rgb_path="miniature", zoom=2.0, x_offset=0, y_offset=0,
                                             dim_undis_ir=(60, 40), drone_model=SimpleNamespace())
        window.has_rgb = True
        pool = Mock()
        miniature = QPixmap(120, 80)
        miniature.fill(Qt.GlobalColor.white)
        thermal = QPixmap(60, 40)
        thermal.fill(Qt.GlobalColor.gray)
        full_image = QImage(2400, 1600, QImage.Format.Format_RGB888)
        full_image.fill(Qt.GlobalColor.white)
        from tools.processing_cache import cache_for_image
        from tools import thermal_tools as tt
        cache_for_image(window.work_image).put(tt.rgb_cache_key(window.work_image, preview=True), 'miniature')
        try:
            with patch.object(window, "_DroneIrWindow__pool", pool):
                with patch.object(DualViewer, "_load_display_pixmap", side_effect=lambda path, **kwargs: miniature if path == "miniature" else thermal):
                    with QSignalBlocker(window.comboBox_dual_rgb_resolution):
                        window.comboBox_dual_rgb_resolution.setCurrentIndex(1)
                    window._load_dual_preview("thermal")
                    first_worker = pool.start.call_args.args[0]
                    for index in (2, 3):
                        with QSignalBlocker(window.comboBox_dual_rgb_resolution):
                            window.comboBox_dual_rgb_resolution.setCurrentIndex(index)
                        window._load_dual_preview("thermal", preserve_navigation=True)
                    self.assertEqual(pool.start.call_count, 1)
                    first_worker.signals.ready.emit(full_image)
                    self.assertEqual(window.dual_viewer.scene1.sceneRect().width(), 120)
                    first_worker.signals.finished.emit()
                    self.assertEqual(pool.start.call_count, 2)
                    last_worker = pool.start.call_args.args[0]
                    self.assertEqual(last_worker.mode, "sobel")
                    with patch("gui.widgets.tt.full_rgb_crop", return_value="full_crop") as full_crop:
                        with patch.object(DualViewer, "_load_display_image", return_value=full_image) as load_image:
                            last_worker.run()
                    full_crop.assert_called_once()
                    load_image.assert_called_once_with("full_crop", max_dim=None, processing="sobel")
                    self.assertEqual(window.dual_viewer.scene1.sceneRect().width(), 2400)
                    self.assertIsNone(window._dual_rgb_worker)
        finally:
            window.close()

    def test_processed_dual_rgb_modes_keep_native_pixels_above_preview_limit(self):
        rgb = np.zeros((100, 2400, 3), dtype=np.uint8)
        rgb[:, 1200:] = (20, 100, 220)
        for mode in ("full", "grayscale", "sobel"):
            with self.subTest(mode=mode):
                received = []
                worker = FullRGBPreviewWorker(SimpleNamespace(), mode)
                worker.signals.ready.connect(received.append)
                with patch("gui.widgets.tt.full_rgb_crop", return_value=rgb):
                    with patch("gui.widgets.tt.cv_read_all_path", return_value=rgb):
                        worker.run()
                self.assertEqual(len(received), 1)
                self.assertEqual(received[0].width(), 2400)
                self.assertEqual(received[0].height(), 100)

    def test_compact_temperature_legend_is_new_default(self):
        image = SimpleNamespace(
            tmin_shown=12.5,
            tmax_shown=48.5,
            n_colors=256,
            colormap="inferno",
            user_lim_col_low="c",
            user_lim_col_high="r",
        )
        pixmap = build_compact_temperature_legend_pixmap(image, temp_unit="C")

        self.assertGreater(pixmap.width(), pixmap.height() * 3)
        self.assertEqual(config.LEGEND[0], "Compact horizontal")
        self.assertIn("Matplotlib style", config.LEGEND)
        self.assertIn("Histogram", config.LEGEND)

        viewer = PhotoViewer(None)
        viewer.resize(900, 500)
        viewer.show()
        self.app.processEvents()
        viewer.setupLegendLabel(image)
        self.assertFalse(viewer.legendLabel.pixmap().isNull())
        expected_x = (viewer.width() - viewer.legendLabel.width()) // 2
        self.assertEqual(viewer.legendLabel.x(), expected_x)
        self.assertGreater(
            viewer.legendLabel.geometry().top(),
            viewer.viewport().geometry().bottom(),
        )

        viewer.resize(1100, 500)
        self.app.processEvents()
        expected_x = (viewer.width() - viewer.legendLabel.width()) // 2
        self.assertEqual(viewer.legendLabel.x(), expected_x)
        self.assertGreater(
            viewer.legendLabel.geometry().top(),
            viewer.viewport().geometry().bottom(),
        )
        viewer.close()

    def test_dual_viewer_places_horizontal_legend_below_images(self):
        image = SimpleNamespace(
            tmin_shown=10.0,
            tmax_shown=40.0,
            n_colors=256,
            colormap="inferno",
            user_lim_col_low="c",
            user_lim_col_high="c",
        )
        legend = build_compact_temperature_legend_pixmap(image)
        viewer = DualViewer()
        viewer.resize(1000, 600)
        viewer.set_legend_pixmap(legend, visible=True)
        viewer.show()
        self.app.processEvents()

        self.assertTrue(viewer.legendLabel.isVisible())
        self.assertGreater(
            viewer.legendLabel.geometry().top(),
            viewer.view1.geometry().bottom(),
        )
        self.assertGreater(
            viewer.legendLabel.geometry().top(),
            viewer.view2.geometry().bottom(),
        )
        viewer.close()

    def test_dual_viewer_places_vertical_legend_left_of_first_image(self):
        legend = QPixmap(120, 420)
        legend.fill(Qt.GlobalColor.white)
        viewer = DualViewer()
        viewer.resize(1000, 600)
        viewer.set_legend_pixmap(legend, visible=True)
        viewer.show()
        self.app.processEvents()

        self.assertIs(viewer.legendLabel, viewer.verticalLegendLabel)
        self.assertTrue(viewer.verticalLegendLabel.isVisible())
        self.assertFalse(viewer.horizontalLegendLabel.isVisible())
        self.assertLess(
            viewer.verticalLegendLabel.geometry().right(),
            viewer.view1.geometry().left(),
        )
        viewer.close()

    def test_compact_legend_density_does_not_enlarge_widget_geometry(self):
        image = SimpleNamespace(tmin_shown=7.4, tmax_shown=57., n_colors=256,
                                colormap='inferno', user_lim_col_low='c', user_lim_col_high='r')
        for ratio in (1., 1.25, 2., 2.5, 3.):
            with self.subTest(ratio=ratio):
                legend = build_compact_temperature_legend_pixmap(image, device_pixel_ratio=ratio)
                self.assertEqual(legend.devicePixelRatioF(), max(2., ratio))
                self.assertAlmostEqual(legend.deviceIndependentSize().width(), 370.)
                self.assertGreaterEqual(legend.width(), 740)
                viewer = DualViewer()
                viewer.resize(1000, 600)
                viewer.set_legend_pixmap(legend)
                self.assertEqual(viewer.legendLabel.width(), 370)
                self.assertAlmostEqual(viewer.legendLabel.pixmap().deviceIndependentSize().width(), 370.)
                # A small dock may shrink the legend, but must retain its DPI.
                viewer.resize(300, 600)
                viewer._update_legend_pixmap()
                self.assertLessEqual(viewer.legendLabel.width(), 276)
                self.assertEqual(viewer.legendLabel.pixmap().devicePixelRatioF(), max(2., ratio))
                viewer.close()

        viewer = PhotoViewer(None)
        viewer.resize(900, 500)
        viewer._setupCompactLegend(image)
        self.assertEqual(viewer.legendLabel.width(), 370)
        self.assertGreaterEqual(viewer.legendLabel.pixmap().width(), 740)
        viewer.close()

    def test_edge_workshop_legend_preserves_high_density_and_logical_size(self):
        image = SimpleNamespace(tmin_shown=10., tmax_shown=50., n_colors=256, colormap='inferno')
        pane = LegendImagePane(ImageGraphicsView())
        pane.resize(1000, 600)
        legend = build_compact_temperature_legend_pixmap(image, device_pixel_ratio=2.)
        pane.set_legend_pixmap(legend)
        self.assertEqual(pane.legendLabel.width(), 370)
        self.assertEqual(pane.legendLabel.pixmap().width(), 740)
        self.assertEqual(pane.legendLabel.pixmap().devicePixelRatioF(), 2.)
        pane.close()

    def test_export_legend_is_rerendered_not_enlarged_from_preview(self):
        from tools import thermal_tools as tt
        from PIL import Image

        params = dict(tmin=7.4, tmax=57., colormap='inferno', n_colors=256, col_low='k', col_high='r')
        small = tt.build_horizontal_legend_image(params, width=370)
        native = tt.build_horizontal_legend_image(params, width=1480)
        self.assertEqual(native.shape[:2], (small.shape[0] * 4, 1480))
        enlarged = np.asarray(Image.fromarray(small).resize((1480, native.shape[0]), Image.Resampling.BICUBIC))
        self.assertGreater(float(np.abs(native.astype(float) - enlarged.astype(float)).mean()), .5)
        # UI and all export paths share the very same layout and glyphs.
        name = tt.COLORMAP_NAMES[tt.COLORMAPS.index('inferno')]
        rgba = render_compact_legend(tt._legend_colormap(params), name, 7.4, 57.,
                                     width=1480, col_low='k', col_high='r')
        white = Image.new('RGBA', rgba.size, 'white')
        white.alpha_composite(rgba)
        np.testing.assert_array_equal(native, np.asarray(white.convert('RGB'))[:, :, ::-1])
        for width in (100, 640, 1280, 2560, 8192):
            with self.subTest(width=width):
                self.assertEqual(horizontal_legend_width(width), min(width, max(320, round(width * .55))))

    def test_legend_colors_units_and_rendering_are_worker_safe(self):
        from concurrent.futures import ThreadPoolExecutor
        from tools import thermal_tools as tt

        params = dict(tmin=-10., tmax=50., colormap='inferno', n_colors=4, col_low='k', col_high='r')
        with ThreadPoolExecutor(max_workers=2) as pool:
            celsius, fahrenheit = list(pool.map(
                lambda unit: tt.build_horizontal_legend_image(params, unit, width=740), ('C', 'F')))
        # Limit colors and discrete palette steps survive the higher definition.
        np.testing.assert_array_equal(celsius[80, 28], [0, 0, 0])
        np.testing.assert_array_equal(celsius[80, 710], [0, 0, 255])
        np.testing.assert_array_equal(celsius[76:96, 50:690], fahrenheit[76:96, 50:690])
        self.assertFalse(np.array_equal(celsius[120:150], fahrenheit[120:150]))


if __name__ == "__main__":
    unittest.main()
