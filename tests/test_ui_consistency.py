import os
import sys
import types
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from PyQt6.QtCore import QPoint, QRectF, Qt, QSignalBlocker
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsTextItem,
)

from utils.ui import ImageGraphicsView, configure_annotation_item

logger_stub = types.ModuleType("utils.logger")
for function_name in ("info", "error", "debug", "warning"):
    setattr(logger_stub, function_name, lambda *_args, **_kwargs: None)
sys.modules.setdefault("utils.logger", logger_stub)

from gui.dialogs import DialogBatchExport, MeasLineDialog, PointToPointAlignmentDialog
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


if __name__ == "__main__":
    unittest.main()
