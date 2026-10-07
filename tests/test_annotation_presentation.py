import os
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
logger = types.ModuleType('utils.logger')
for name in ('info', 'error', 'debug', 'warning'):
    setattr(logger, name, lambda *_args, **_kwargs: None)
sys.modules.setdefault('utils.logger', logger)

import numpy as np
from PyQt6.QtCore import QLineF, QPoint, QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPainterPathStroker, QPen, QPixmap, QTransform, QWheelEvent
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QGraphicsLineItem, QGraphicsScene

from main import DroneIrWindow
from tools.core import LineMeas, PointMeas
from utils.ui import AnnotationLabel, annotation_export_layout, layout_annotation_labels
from gui.widgets import CircularPixmapItem, PhotoViewer
from test_polyline_measurements import make_measurement


class AnnotationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.errors = []
        original_hook = sys.excepthook
        sys.excepthook = lambda *_args: self.errors.append(str(_args[1]))
        self.addCleanup(setattr, sys, 'excepthook', original_hook)

    def tearDown(self):
        self.app.processEvents()
        self.assertEqual(self.errors, [])

    def viewer(self):
        viewer = PhotoViewer(None)
        viewer.resize(700, 500)
        pixmap = QPixmap(640, 480)
        pixmap.fill(QColor('#278348'))
        viewer.setPhoto(pixmap)
        viewer.set_thermal_data(np.full((480, 640), 30.))
        viewer.show()
        self.app.processEvents()
        self.addCleanup(viewer.close)
        return viewer

    def wheel(self, viewer, modifiers=Qt.KeyboardModifier.NoModifier, delta=120):
        point = QPointF(viewer.mapFromScene(QPointF(320, 240)))
        event = QWheelEvent(point, point, QPoint(), QPoint(0, delta), Qt.MouseButton.RightButton,
                            modifiers, Qt.ScrollPhase.NoScrollPhase, False)
        viewer.wheelEvent(event)
        self.app.processEvents()

    def device_rect(self, item, viewer):
        return item.deviceTransform(viewer.viewportTransform()).mapRect(item.boundingRect())


class LabelTests(AnnotationTests):
    def test_polyline_and_spot_use_identical_semitransparent_backgrounds(self):
        polyline = make_measurement()
        spot = PointMeas(QPointF(10, 10))
        spot.temp = 42
        spot.create_items()
        for label in [spot.text_item, *polyline.text_items]:
            self.assertIsInstance(label, AnnotationLabel)
            self.assertEqual(label.background_color.alpha(), 77)
        self.assertEqual(spot.text_item.background_color, polyline.text_items[0].background_color)
        scene = QGraphicsScene()
        scene.setSceneRect(0, 0, 200, 200)
        label = AnnotationLabel('42.0°C', QPointF(80, 80))
        label.set_offset(0, 0)
        scene.addItem(label)
        image = QImage(200, 200, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        scene.render(painter, QRectF(0, 0, 200, 200), scene.sceneRect())
        painter.end()
        self.assertAlmostEqual(image.pixelColor(95, 81).alpha(), 77, delta=2)

    def test_dense_labels_avoid_overlap_at_fit_and_zoom_without_moving_anchors(self):
        scene = QGraphicsScene()
        scene.setSceneRect(0, 0, 800, 600)
        labels = [AnnotationLabel(f'P{i}' if i < 6 else f'{20 + i}.00°C', QPointF(400 + i % 3, 300 + i % 2),
                                  vertex=i < 6) for i in range(12)]
        for label in labels:
            scene.addItem(label)
        for scale in (.25, 1., 4.):
            with self.subTest(scale=scale):
                transform = QTransform.fromScale(scale, scale)
                layout_annotation_labels(scene, transform)
                rects = [label.deviceTransform(transform).mapRect(label.boundingRect()) for label in labels]
                for i, rect in enumerate(rects):
                    for other in rects[i + 1:]:
                        self.assertFalse(rect.intersects(other))
                for i, label in enumerate(labels):
                    self.assertEqual(label.pos(), QPointF(400 + i % 3, 300 + i % 2))

    def test_line_labels_remain_near_their_exact_samples_when_zooming(self):
        scene = QGraphicsScene()
        scene.setSceneRect(0, 0, 800, 600)
        line = LineMeas(QGraphicsLineItem(QLineF(100, 300, 500, 300)))
        line.compute_data(np.zeros((600, 800)))
        line.local_maxima, line.local_minima = np.array([200]), np.array([], dtype=int)
        line.create_items()
        label, marker = line.text_items[0], line.spot_items[0]
        scene.addItem(label)
        scene.addItem(marker)
        np.testing.assert_allclose([label.pos().x(), label.pos().y()], line.sample_points[200])
        self.assertEqual(label.pos(), marker.pos())
        offsets = []
        sizes = []
        for scale in (.25, 1., 4., 12.):
            transform = QTransform.fromScale(scale, scale)
            layout_annotation_labels(scene, transform)
            rect = label.deviceTransform(transform).mapRect(label.boundingRect())
            anchor = transform.map(label.pos())
            offsets.append(rect.topLeft() - anchor)
            sizes.append(rect.size())
        self.assertTrue(all((offset - offsets[0]).manhattanLength() < 1e-6 for offset in offsets))
        self.assertTrue(all(abs(size.width() - sizes[0].width()) < 1e-6 for size in sizes))
        self.assertLess(offsets[-1].manhattanLength(), 45)

    def test_line_recomputation_keeps_scene_to_native_scale_and_sample_positions(self):
        raw = np.fromfunction(lambda y, x: y * 100 + x, (160, 200))
        line = LineMeas(QGraphicsLineItem(QLineF(20, 40, 200, 40)))
        line.compute_data(raw, .5, .5)
        before = line.data_roi.copy()
        line.compute_data(raw + 5)
        np.testing.assert_allclose(line.data_roi, before + 5)
        np.testing.assert_allclose(line.sample_points[[0, 20]], [[20, 40], [60, 40]])

    def test_label_placement_avoids_the_measurement_stroke_itself(self):
        scene = QGraphicsScene()
        scene.setSceneRect(0, 0, 800, 600)
        line = QGraphicsLineItem(QLineF(100, 100, 700, 500))
        line.setPen(QPen(QColor('red'), 2))
        scene.addItem(line)
        label = AnnotationLabel('45.32°C', QPointF(400, 300), placement='below')
        scene.addItem(label)
        path = QPainterPath(line.line().p1())
        path.lineTo(line.line().p2())
        stroker = QPainterPathStroker()
        stroker.setWidth(4)
        for scale in (.5, 1., 3.):
            transform = QTransform.fromScale(scale, scale)
            layout_annotation_labels(scene, transform)
            rect = label.deviceTransform(transform).mapRect(label.boundingRect())
            self.assertFalse(stroker.createStroke(transform.map(path)).intersects(rect))

    def test_repeated_layout_does_not_drift_or_change_sampling_anchors(self):
        scene = QGraphicsScene()
        scene.setSceneRect(0, 0, 800, 600)
        labels = [AnnotationLabel(f'{20 + i}.00°C', QPointF(400 + i, 300)) for i in range(6)]
        for label in labels:
            scene.addItem(label)
        transform = QTransform.fromScale(1.7, 1.7)
        layout_annotation_labels(scene, transform)
        offsets = [QTransform(label.transform()) for label in labels]
        for _ in range(10):
            layout_annotation_labels(scene, transform)
        self.assertEqual([label.transform() for label in labels], offsets)
        self.assertEqual([label.pos() for label in labels], [QPointF(400 + i, 300) for i in range(6)])

    def test_photo_viewer_reflows_labels_after_zoom(self):
        viewer = self.viewer()
        labels = [AnnotationLabel(f'P{i}', QPointF(320 + i, 240), vertex=True) for i in range(6)]
        for label in labels:
            viewer.add_item_from_annot(label)
        self.app.processEvents()
        for _ in range(3):
            self.wheel(viewer)
        rects = [self.device_rect(label, viewer) for label in labels]
        for i, rect in enumerate(rects):
            self.assertTrue(all(not rect.intersects(other) for other in rects[i + 1:]))

    def test_export_layout_restores_view_offsets_even_when_export_fails(self):
        viewer = self.viewer()
        labels = [AnnotationLabel(f'{25 + i}.0°C', QPointF(320 + i, 240)) for i in range(8)]
        for label in labels:
            viewer.add_item_from_annot(label)
        viewer.scale(3, 3)
        viewer.layout_annotations()
        original = [QTransform(label.transform()) for label in labels]
        viewer.update_magnifier(viewer.mapFromScene(QPointF(320, 240)))
        with self.assertRaisesRegex(ValueError, 'test failure'):
            with annotation_export_layout(viewer.scene(), transient_items=(viewer.magnifying_glass,)):
                self.assertFalse(viewer.magnifying_glass.isVisible())
                rects = [label.deviceTransform(QTransform()).mapRect(label.boundingRect()) for label in labels]
                for i, rect in enumerate(rects):
                    self.assertTrue(all(not rect.intersects(other) for other in rects[i + 1:]))
                raise ValueError('test failure')
        self.assertTrue(viewer.magnifying_glass.isVisible())
        self.assertEqual([label.transform() for label in labels], original)


class MagnifierTests(AnnotationTests):
    def test_picker_svg_renders_with_its_tip_at_the_sampled_pixel(self):
        background = QPixmap(200, 200)
        background.fill(Qt.GlobalColor.white)
        item = CircularPixmapItem(background, 200, center_temperature=30)
        self.assertFalse(item.eyedropper_icon.isNull())
        self.assertTrue(item._picker_renderer.isValid())
        rendered = QImage(200, 200, QImage.Format.Format_ARGB32)
        rendered.fill(Qt.GlobalColor.white)
        painter = QPainter(rendered)
        painter.translate(100, 100)
        item.paint(painter, None)
        painter.end()

        expected = QImage(200, 200, QImage.Format.Format_ARGB32)
        expected.fill(Qt.GlobalColor.white)
        painter = QPainter(expected)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer = QSvgRenderer(str(Path('resources/img/svg_icons/picker.svg').resolve()))
        renderer.render(painter, QRectF(100 - 18 / 8, 100 - 18 * 7 / 8, 18, 18))
        painter.end()
        # Compare only the cursor, excluding the temperature label below it.
        self.assertEqual(rendered.copy(90, 80, 35, 25), expected.copy(90, 80, 35, 25))
        self.assertNotEqual(rendered.pixelColor(111, 88), QColor('white'))

    def test_temperature_range_button_uses_the_same_picker_svg(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        actual = window.pushButton_estimate.icon().pixmap(QSize(32, 32), QIcon.Mode.Normal).toImage()
        expected = QIcon(str(Path('resources/img/svg_icons/picker.svg').resolve())).pixmap(QSize(32, 32)).toImage()
        self.assertFalse(actual.isNull())
        self.assertEqual(actual, expected)

    def test_magnifier_covers_annotations_and_shows_on_right_press(self):
        viewer = self.viewer()
        line = QGraphicsLineItem(QLineF(200, 240, 440, 240))
        line.setPen(QPen(QColor('red'), 5))
        viewer.add_item_from_annot(line)
        label = AnnotationLabel('42.0°C', QPointF(290, 240))
        viewer.add_item_from_annot(label)
        pos = viewer.mapFromScene(QPointF(320, 240))
        QTest.mousePress(viewer.viewport(), Qt.MouseButton.RightButton, pos=pos)
        self.assertTrue(viewer.magnifying_glass.isVisible())
        self.assertGreater(viewer.magnifying_glass.zValue(), label.zValue())
        self.app.processEvents()
        rendered = viewer.viewport().grab().toImage()
        self.assertEqual(rendered.pixelColor(pos + QPoint(-40, 0)), QColor('#278348'))
        QTest.mouseRelease(viewer.viewport(), Qt.MouseButton.RightButton, pos=pos)
        self.assertFalse(viewer.magnifying_glass.isVisible())

    def test_lens_and_temperature_text_remain_screen_sized_at_large_zoom(self):
        viewer = self.viewer()
        sizes, text_sizes = [], []
        for zoom in (1., 5.):
            viewer.fitInView()
            viewer.scale(zoom, zoom)
            viewer.centerOn(QPointF(320, 240))
            self.app.processEvents()
            pos = viewer.mapFromScene(QPointF(320, 240))
            viewer.update_magnifier(pos)
            self.app.processEvents()
            sizes.append(self.device_rect(viewer.magnifying_glass.pixmap_item, viewer).size())
            rendered = viewer.viewport().grab().toImage()
            pixels = [(x, y) for y in range(pos.y() + 20, pos.y() + 65)
                      for x in range(pos.x() - 80, pos.x() + 80)
                      if rendered.pixelColor(x, y).value() < 50]
            self.assertTrue(pixels)
            xs, ys = zip(*pixels)
            text_sizes.append((max(xs) - min(xs), max(ys) - min(ys)))
        self.assertAlmostEqual(sizes[0].width(), sizes[1].width())
        self.assertAlmostEqual(sizes[0].height(), sizes[1].height())
        self.assertLessEqual(abs(text_sizes[1][0] - text_sizes[0][0]), 2)
        self.assertLessEqual(abs(text_sizes[1][1] - text_sizes[0][1]), 2)

    def test_mouse_moves_and_wheel_changes_do_not_leave_orphan_pixmaps(self):
        viewer = self.viewer()
        pos = viewer.mapFromScene(QPointF(320, 240))
        QTest.mousePress(viewer.viewport(), Qt.MouseButton.RightButton, pos=pos)
        count = len(viewer.scene().items())
        child = viewer.magnifying_glass.pixmap_item
        for i in range(20):
            QTest.mouseMove(viewer.viewport(), pos + QPoint(i, i))
            self.wheel(viewer, Qt.KeyboardModifier.ControlModifier)
            self.wheel(viewer, Qt.KeyboardModifier.ShiftModifier)
        self.assertIs(viewer.magnifying_glass.pixmap_item, child)
        self.assertEqual(len(viewer.scene().items()), count)
        self.assertEqual(sum(isinstance(item, CircularPixmapItem) for item in viewer.scene().items()), 1)
        self.assertLessEqual(viewer.magnifying_glass_size, 600)
        self.assertLessEqual(viewer.magnifying_factor, 64)

    def test_annotation_cleanup_keeps_lens_child_and_scene_reset_reattaches_it(self):
        viewer = self.viewer()
        lens, child = viewer.magnifying_glass, viewer.magnifying_glass.pixmap_item
        viewer.add_item_from_annot(AnnotationLabel('42°C', QPointF(100, 100)))
        viewer.clean_scene()
        self.assertIs(child.scene(), viewer.scene())
        self.assertIs(child.parentItem(), lens)
        viewer.clean_complete()
        self.assertIs(lens.scene(), viewer.scene())
        self.assertIs(child.scene(), viewer.scene())
        self.assertFalse(viewer.has_photo())
        pixmap = QPixmap(320, 240)
        pixmap.fill(QColor('blue'))
        viewer.setPhoto(pixmap)
        self.assertIs(viewer.magnifying_glass, lens)
        viewer.update_magnifier(viewer.mapFromScene(QPointF(160, 120)))
        self.assertTrue(lens.isVisible())
        self.assertIs(child.scene(), viewer.scene())

    def test_image_resolution_does_not_change_lens_size(self):
        viewer = self.viewer()
        size = viewer.magnifying_glass_size
        pixmap = QPixmap(2560, 2048)
        pixmap.fill(Qt.GlobalColor.white)
        viewer.setPhoto(pixmap)
        self.assertEqual(viewer.magnifying_glass_size, size)

    def test_temperature_conversion_nodata_and_zero_wheel_delta(self):
        viewer = self.viewer()
        viewer.temp_unit = 'F'
        pos = viewer.mapFromScene(QPointF(320, 240))
        viewer.update_magnifier(pos)
        self.assertEqual(viewer.magnifying_glass.center_temperature, 30)
        self.assertEqual(viewer.magnifying_glass.pixmap_item.display_temp(30), 86)
        viewer.thermal_array[:] = np.nan
        viewer.update_magnifier(pos)
        self.assertIsNone(viewer.magnifying_glass.center_temperature)
        viewer.right_mouse_pressed = True
        size = viewer.magnifying_glass_size
        self.wheel(viewer, Qt.KeyboardModifier.ControlModifier, 0)
        self.assertEqual(viewer.magnifying_glass_size, size)

    def test_annotated_export_excludes_magnifier_and_restores_interactive_view(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        window.resize(1400, 900)
        window.show()
        viewer = window.viewer
        pixmap = QPixmap(640, 480)
        pixmap.fill(QColor('#278348'))
        viewer.setPhoto(pixmap)
        viewer.set_thermal_data(np.full((480, 640), 30.))
        self.app.processEvents()
        label = AnnotationLabel('42.0°C', QPointF(320, 240))
        viewer.add_item_from_annot(label)
        viewer.scale(3, 3)
        viewer.layout_annotations()
        original_offset = QTransform(label.transform())
        viewer.update_magnifier(viewer.mapFromScene(QPointF(320, 240)))
        with tempfile.TemporaryDirectory() as folder:
            path = window.save_image(folder, 'annotation.png', include_measurements=True, include_legend=False)
            image = QImage(path)
            self.assertEqual(image.pixelColor(325, 270), QColor('#278348'))
        self.assertTrue(viewer.magnifying_glass.isVisible())
        self.assertEqual(label.transform(), original_offset)


class DeleteIconTests(AnnotationTests):
    def test_combined_svg_paths_match_originals_and_render_only_red(self):
        folder = Path('resources/img/svg_icons')
        namespace = {'s': 'http://www.w3.org/2000/svg'}
        delete_path = ET.parse(folder / 'delete.svg').getroot().find('s:path', namespace).attrib['d']
        for name in ('point', 'line', 'rectangle', 'polyline', 'polygon'):
            with self.subTest(name=name):
                path = folder / f'delete_{name}.svg'
                root = ET.parse(path).getroot()
                paths = root.findall('.//s:path', namespace)
                original = ET.parse(folder / f'{name}.svg').getroot().find('s:path', namespace).attrib['d']
                self.assertEqual([item.attrib['d'] for item in paths], [original, delete_path])
                renderer = QSvgRenderer(str(path))
                self.assertTrue(renderer.isValid())
                image = QImage(64, 64, QImage.Format.Format_ARGB32)
                image.fill(Qt.GlobalColor.transparent)
                painter = QPainter(image)
                renderer.render(painter)
                painter.end()
                pixels = [image.pixelColor(x, y) for y in range(64) for x in range(64)
                          if image.pixelColor(x, y).alpha() > 200]
                self.assertGreater(len(pixels), 40)
                self.assertTrue(all(color.red() > color.green() * 2 for color in pixels))

    def test_analysis_buttons_use_five_distinct_red_svg_icons(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        icons = []
        for button in (window.pushButton_delete_points, window.pushButton_delete_lines,
                       window.pushButton_delete_area, window.pushButton_delete_polylines,
                       window.pushButton_delete_polygons):
            self.assertEqual(button.iconSize(), QSize(22, 22))
            image = button.icon().pixmap(QSize(32, 32), QIcon.Mode.Normal).toImage()
            self.assertFalse(image.isNull())
            icons.append(image)
            colours = [image.pixelColor(x, y) for y in range(image.height()) for x in range(image.width())
                       if image.pixelColor(x, y).alpha() > 200]
            self.assertTrue(all(colour.red() > colour.green() * 2 for colour in colours))
        for i, icon in enumerate(icons):
            self.assertTrue(all(icon != other for other in icons[i + 1:]))


if __name__ == '__main__':
    unittest.main()
