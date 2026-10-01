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
from widgets import DualViewer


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


if __name__ == "__main__":
    unittest.main()
