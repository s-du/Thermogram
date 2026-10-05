"""Shared Qt presentation helpers used across Thermogram viewers and dialogs."""

from PyQt6.QtCore import QPoint, QRectF, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsItem,
    QGraphicsTextItem,
    QGraphicsView,
)


def screen_scaled_point_size(screen=None, base_size=10) -> int:
    """Return a conservative UI font size based only on screen geometry."""
    app = QApplication.instance()
    if screen is None and app is not None:
        screen = app.primaryScreen()
    height = screen.availableGeometry().height() if screen is not None else 1080
    return max(9, min(14, int(round(float(base_size) * height / 1080.0))))


def apply_application_font(app: QApplication) -> int:
    """Apply one screen-derived font size to the complete widget hierarchy."""
    point_size = screen_scaled_point_size()
    font = QFont(app.font())
    font.setPointSize(point_size)
    app.setFont(font)
    return point_size


def annotation_font(bold=False) -> QFont:
    app = QApplication.instance()
    font = QFont(app.font() if app is not None else QFont())
    font.setPointSize(screen_scaled_point_size())
    font.setBold(bool(bold))
    return font


def graphics_view_stylesheet() -> str:
    """Neutral compact scrollbars that work with Qt's light and dark palettes."""
    return """
        QGraphicsView { border: none; background: transparent; }
        QGraphicsView QScrollBar:vertical {
            background: rgba(80, 80, 80, 45); width: 10px; margin: 0px;
        }
        QGraphicsView QScrollBar:horizontal {
            background: rgba(80, 80, 80, 45); height: 10px; margin: 0px;
        }
        QGraphicsView QScrollBar::handle:vertical,
        QGraphicsView QScrollBar::handle:horizontal {
            background: rgba(140, 140, 140, 170); border-radius: 5px; min-height: 24px; min-width: 24px;
        }
        QGraphicsView QScrollBar::handle:vertical:hover,
        QGraphicsView QScrollBar::handle:horizontal:hover {
            background: rgba(165, 165, 165, 210);
        }
        QGraphicsView QScrollBar::add-line,
        QGraphicsView QScrollBar::sub-line { width: 0px; height: 0px; }
        QGraphicsView QScrollBar::add-page,
        QGraphicsView QScrollBar::sub-page { background: transparent; }
    """


def configure_graphics_view(view: QGraphicsView) -> None:
    view.setRenderHints(
        QPainter.RenderHint.Antialiasing
        | QPainter.RenderHint.TextAntialiasing
        | QPainter.RenderHint.SmoothPixmapTransform
    )
    view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
    view.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    view.setFrameShape(QFrame.Shape.NoFrame)
    view.setAlignment(Qt.AlignmentFlag.AlignCenter)
    view.setStyleSheet(graphics_view_stylesheet())


def make_cosmetic_pen(pen: QPen, minimum_width=2.0) -> QPen:
    """Copy a pen and keep its on-screen width stable at every view zoom."""
    result = QPen(pen)
    result.setCosmetic(True)
    if result.widthF() <= 0:
        result.setWidthF(float(minimum_width))
    return result


def configure_annotation_item(item, minimum_pen_width=2.0):
    """Make a graphics annotation legible independently of image resolution.

    Geometry remains in scene/image coordinates. Text ignores the view
    transform, while line-like items use cosmetic pens. Both behaviors are
    also honored by ``QGraphicsScene.render`` during annotated export.
    """
    if isinstance(item, QGraphicsTextItem):
        item.setFont(annotation_font())
        item.setFlag(
            QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations,
            True,
        )
        item.setZValue(max(item.zValue(), 20.0))
        return item

    if hasattr(item, "pen") and hasattr(item, "setPen"):
        pen = make_cosmetic_pen(item.pen(), minimum_width=minimum_pen_width)
        if pen.widthF() < minimum_pen_width:
            pen.setWidthF(float(minimum_pen_width))
        item.setPen(pen)
        item.setZValue(max(item.zValue(), 10.0))
    return item


class ImageGraphicsView(QGraphicsView):
    """Common image view: fit-on-open, wheel zoom and button-drag panning."""

    def __init__(
        self,
        parent=None,
        *,
        pan_buttons=(Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton),
        auto_fit=True,
        zoom_factor=1.2,
    ):
        super().__init__(parent)
        self._pan_buttons = tuple(pan_buttons)
        self._auto_fit = bool(auto_fit)
        self._zoom_factor = float(zoom_factor)
        self._user_zoomed = False
        self._is_panning = False
        self._last_pan_pos = QPoint()
        configure_graphics_view(self)

    def mark_content_changed(self):
        self._user_zoomed = False
        if self._auto_fit:
            QTimer.singleShot(0, self._fit_if_unzoomed)

    def _fit_if_unzoomed(self):
        # A wheel event may arrive after an automatic fit was queued. Never
        # let that stale callback override the user's newly selected zoom.
        if self._auto_fit and not self._user_zoomed:
            self.fit_scene()

    def fit_scene(self):
        scene = self.scene()
        if scene is None:
            return
        rect = scene.sceneRect()
        if not rect.isValid() or rect.isNull():
            rect = scene.itemsBoundingRect()
        if not rect.isValid() or rect.isNull():
            return
        self.resetTransform()
        super().fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        self._user_zoomed = False

    def showEvent(self, event):
        super().showEvent(event)
        if self._auto_fit and not self._user_zoomed:
            QTimer.singleShot(0, self._fit_if_unzoomed)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit and not self._user_zoomed:
            QTimer.singleShot(0, self._fit_if_unzoomed)

    def wheelEvent(self, event):
        if self.scene() is None or self.scene().sceneRect().isNull():
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return

        factor = self._zoom_factor if delta > 0 else 1.0 / self._zoom_factor
        prospective = abs(self.transform().m11() * factor)
        if 0.01 <= prospective <= 100.0:
            self.scale(factor, factor)
            self._user_zoomed = True
        event.accept()

    def mousePressEvent(self, event):
        if event.button() in self._pan_buttons:
            self._is_panning = True
            self._last_pan_pos = event.pos()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._is_panning:
            delta = event.pos() - self._last_pan_pos
            self._last_pan_pos = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._is_panning and event.button() in self._pan_buttons:
            self._is_panning = False
            self.viewport().unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)
