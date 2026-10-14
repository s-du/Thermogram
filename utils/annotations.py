"""Shared measurement presentation, independent of temperature calculations."""
from PyQt6.QtWidgets import QGraphicsEllipseItem, QGraphicsLineItem, QGraphicsPathItem, QGraphicsRectItem
from PyQt6.QtGui import QPainterPath


def measurement_items(annotation):
    """Return (geometry/vertex items, temperature callouts) for any measurement."""
    if hasattr(annotation, 'qpoint'):
        return [annotation.ellipse_item], [annotation.text_item]
    geometry = [annotation.main_item]
    temperatures = []
    for marker, label in zip(getattr(annotation, 'spot_items', getattr(annotation, 'ellipse_items', [])),
                             annotation.text_items):
        (geometry if getattr(label, 'layout_priority', 1) == 0 else temperatures).extend((marker, label))
    return geometry, temperatures


def item_scene_path(item):
    """Image-coordinate outline used for picking and transient highlighting."""
    path = QPainterPath()
    if isinstance(item, QGraphicsLineItem):
        path.moveTo(item.line().p1())
        path.lineTo(item.line().p2())
    elif isinstance(item, QGraphicsPathItem):
        path = item.path()
    elif isinstance(item, QGraphicsEllipseItem):
        path.addEllipse(item.rect())
    elif isinstance(item, QGraphicsRectItem):
        path.addRect(item.rect().normalized())
    return item.sceneTransform().map(path)


def render_annotation_overlay(annotations, native_size, output_size, *, temperature_markers_hidden=False):
    """Snapshot measurement graphics on the GUI thread; return worker-safe PIL RGBA.

    Clone only stored measurement items, not the live viewer scene. This works
    from RGB/dual views too, never captures selection/drawing/magnifier overlays,
    and leaves live visibility, label positions and graphics ownership intact.
    Each measurement's saved sampling scale maps its geometry to native IR.
    """
    from PIL import Image
    from PyQt6.QtCore import QRectF, Qt
    from PyQt6.QtGui import QImage, QPainter, QPen, QTransform
    from PyQt6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsTextItem
    from utils.ui import AnnotationLabel, annotation_export_layout

    width, height = map(int, native_size)
    out_width, out_height = map(int, output_size)
    if min(width, height, out_width, out_height) < 1:
        raise ValueError('Annotation export requires positive image dimensions')
    scene = QGraphicsScene()
    source_rect = QRectF(0, 0, width, height)
    scene.setSceneRect(source_rect)
    for annotation in annotations:
        if not getattr(annotation, 'visible', True):
            continue
        sx, sy = getattr(annotation, '_scene_scale',
                         (getattr(annotation, '_scale_x', 1.), getattr(annotation, '_scale_y', 1.)))
        to_raw = QTransform.fromScale(sx, sy)
        geometry, temperatures = measurement_items(annotation)
        for item in geometry + ([] if temperature_markers_hidden else temperatures):
            if item is None:
                continue
            if isinstance(item, QGraphicsTextItem):
                anchor = item.parentItem().mapToScene(item.pos()) if item.parentItem() else item.pos()
                clone = AnnotationLabel(item.toPlainText(), to_raw.map(anchor),
                                        placement=getattr(item, 'placement', 'above'),
                                        vertex=getattr(item, 'layout_priority', 1) == 0)
                clone.setFont(item.font())
                clone.setDefaultTextColor(item.defaultTextColor())
                clone.background_color = getattr(item, 'background_color', clone.background_color)
            elif (isinstance(item, QGraphicsEllipseItem) and
                  item.flags() & QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations):
                clone = QGraphicsEllipseItem(item.rect())
                clone.setPos(to_raw.map(item.scenePos()))
                clone.setFlags(item.flags())
                clone.setPen(QPen(item.pen()))
                clone.setBrush(item.brush())
            else:
                clone = QGraphicsPathItem(to_raw.map(item_scene_path(item)))
                clone.setPen(QPen(item.pen()))
                if hasattr(item, 'brush'):
                    clone.setBrush(item.brush())
            clone.setZValue(item.zValue())
            clone.setOpacity(item.opacity())
            scene.addItem(clone)

    raster = QImage(out_width, out_height, QImage.Format.Format_RGBA8888)
    raster.fill(Qt.GlobalColor.transparent)
    if raster.isNull():
        raise MemoryError('Could not allocate the annotation export image')
    transform = QTransform.fromScale(out_width / width, out_height / height)
    painter = QPainter(raster)
    painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
    try:
        with annotation_export_layout(scene, transform):
            scene.render(painter, QRectF(0, 0, out_width, out_height), source_rect,
                         Qt.AspectRatioMode.IgnoreAspectRatio)
    finally:
        painter.end()
    # Detach all bytes before deleting the temporary scene/QImage. No Qt GUI
    # object is passed to the export worker, even when it runs asynchronously.
    return Image.frombytes('RGBA', (out_width, out_height),
                           raster.bits().asstring(raster.sizeInBytes()))
