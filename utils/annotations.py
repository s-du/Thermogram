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
