import os
import sys
import types
import unittest
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from PyQt6.QtCore import QPoint, QRectF, Qt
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

from dialogs import DialogBatchExport, MeasLineDialog, PointToPointAlignmentDialog
from utils.config import config
from widgets import (
    DualViewer,
    PhotoViewer,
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
