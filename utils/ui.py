"""Shared Qt presentation helpers used across Thermogram viewers and dialogs."""

from contextlib import contextmanager
from html import escape
from itertools import count
from math import ceil, floor

from PyQt6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPainterPath, QPainterPathStroker, QPen, QTransform
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsTextItem,
    QGraphicsView,
    QToolButton,
    QToolTip,
)
import resources as res

MAGNIFIER_Z = 1000
_LABEL_ORDER = count()


class InfoTipButton(QToolButton):
    """Compact guidance available on hover, click, or keyboard activation."""
    def __init__(self, text, parent=None, *, name='More information'):
        super().__init__(parent)
        self.setIcon(QIcon(res.find('img/svg_icons/info.svg')))
        size = max(16, min(24, self.fontMetrics().height()))
        self.setIconSize(QSize(size, size))
        self.setAutoRaise(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(name)
        self.set_info_text(text)
        self.clicked.connect(self.show_info)

    def set_info_text(self, text):
        self.setAccessibleDescription(text)
        self.setToolTip('<qt>' + escape(text).replace('\n', '<br>') + '</qt>')

    def show_info(self):
        QToolTip.showText(self.mapToGlobal(QPoint(0, self.height())), self.toolTip(), self)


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


def logical_pixmap_size(pixmap):
    """Widget geometry must use logical units, not HiDPI raster dimensions."""
    size = pixmap.deviceIndependentSize()
    return QSize(ceil(size.width()), ceil(size.height()))


def fit_legend_pixmap(pixmap, width, height):
    """Fit without enlarging, preserving the raster's high-density backing."""
    size = pixmap.deviceIndependentSize()
    if size.width() <= width and size.height() <= height:
        return pixmap
    ratio = pixmap.devicePixelRatioF()
    return pixmap.scaled(max(1, round(width * ratio)), max(1, round(height * ratio)),
                         Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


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


class AnnotationLabel(QGraphicsTextItem):
    """A translucent label anchored to an image point with a device-pixel offset.

    Moving the label never changes its sampled scene coordinate. Own transforms
    provide screen-sized spacing, while ItemIgnoresTransformations keeps text
    readable in both the viewer and QGraphicsScene exports.
    """
    def __init__(self, text, anchor, *, placement='above', vertex=False):
        super().__init__(str(text))
        self.setPos(QPointF(anchor))
        self.document().setDocumentMargin(2)
        self.setDefaultTextColor(QColor('black'))
        self.background_color = QColor(255, 255, 255, 77)
        self.placement = placement
        self.layout_priority = 0 if vertex else 1
        self.layout_order = next(_LABEL_ORDER)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        configure_annotation_item(self)
        height = self.boundingRect().height()
        self.set_offset(6, -height - 6 if placement == 'above' else 6)

    def set_offset(self, x, y):
        self.setTransform(QTransform.fromTranslate(float(x), float(y)))

    def paint(self, painter, option, widget=None):
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.background_color)
        painter.drawRoundedRect(self.boundingRect(), 3, 3)
        painter.restore()
        super().paint(painter, option, widget)


def annotation_marker(anchor, radius=2):
    marker = QGraphicsEllipseItem(-radius, -radius, radius * 2, radius * 2)
    marker.setPos(QPointF(anchor))
    marker.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
    marker.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
    return configure_annotation_item(marker)


def layout_annotation_labels(scene, scene_to_device, device_bounds=None, *, keep_inside=False):
    """Place labels near their anchors without collisions, in viewport/export pixels."""
    if scene is None:
        return
    labels = sorted((item for item in scene.items() if isinstance(item, AnnotationLabel) and item.isVisible()),
                    key=lambda item: (item.layout_priority, item.layout_order))
    if not labels:
        return
    if device_bounds is None:
        device_bounds = scene_to_device.mapRect(scene.sceneRect())
    # scenePos() includes the label's own translation transform. Use its
    # unshifted position so repeated layout passes never drift from the sample.
    anchors = [scene_to_device.map(label.parentItem().mapToScene(label.pos())
                                  if label.parentItem() is not None else label.pos()) for label in labels]
    markers = [QRectF(point.x() - 4, point.y() - 4, 8, 8) for point in anchors]
    # Device-space bins avoid comparing every label with every annotation on
    # images with many spots. Rebuild on zoom so no stale geometry is cached.
    obstacles, bins = [], {}

    def cell_keys(rect):
        for x in range(floor(rect.left() / 64), floor(rect.right() / 64) + 1):
            for y in range(floor(rect.top() / 64), floor(rect.bottom() / 64) + 1):
                yield x, y

    def occupy(rect):
        index = len(obstacles)
        obstacles.append(rect)
        for cell in cell_keys(rect):
            bins.setdefault(cell, []).append(index)

    for marker in markers:
        occupy(marker)
    strokes = []
    for item in scene.items():
        if not item.isVisible():
            continue
        if isinstance(item, QGraphicsLineItem):
            path = QPainterPath(item.line().p1())
            path.lineTo(item.line().p2())
        elif isinstance(item, QGraphicsPathItem):
            path = item.path()
        else:
            continue
        path = scene_to_device.map(item.sceneTransform().map(path))
        stroker = QPainterPathStroker()
        stroker.setWidth(max(2., item.pen().widthF()) + 2)
        strokes.append(stroker.createStroke(path))

    def area(rect):
        return max(0., rect.width()) * max(0., rect.height())

    for label, anchor in zip(labels, anchors):
        body = label.boundingRect()
        width, height = body.width(), body.height()
        if keep_inside and device_bounds.isValid() and not device_bounds.adjusted(-4, -4, 4, 4).contains(anchor):
            # Do not drag off-screen measurements' labels onto a viewport edge.
            # Reset any previous clamped offset so the tag stays by its sample.
            label.set_offset(6, -height - 6 if label.placement == 'above' else 6)
            continue
        best = None
        found = False
        for ring in range(max(4, min(12, len(labels)))):
            gap_x, gap_y = 6 + ring * (width + 4), 6 + ring * (height + 4)
            # First expand vertically/horizontally, not only diagonally. This
            # keeps displaced labels close to their marker in crowded areas.
            above = [(6, -height - gap_y), (-width - 6, -height - gap_y),
                     (-width / 2, -height - gap_y)]
            below = [(6, gap_y), (-width - 6, gap_y), (-width / 2, gap_y)]
            if ring:
                above += [(gap_x, -height - 6), (-width - gap_x, -height - 6)]
                below += [(gap_x, 6), (-width - gap_x, 6)]
            candidates = (above + below if label.placement == 'above' else below + above)
            candidates += [(gap_x, -height / 2), (-width - gap_x, -height / 2)]
            for x, y in candidates:
                rect = body.translated(anchor + QPointF(x, y))
                if keep_inside and device_bounds.isValid():
                    left = max(device_bounds.left(), min(rect.left(), device_bounds.right() - width))
                    top = max(device_bounds.top(), min(rect.top(), device_bounds.bottom() - height))
                    x += left - rect.left()
                    y += top - rect.top()
                    rect.moveTopLeft(QPointF(left, top))
                padded = rect.adjusted(-2, -2, 2, 2)
                nearby = {index for cell in cell_keys(padded) for index in bins.get(cell, ())}
                overlap = sum(area(padded.intersected(obstacles[index])) for index in sorted(nearby))
                crosses_stroke = any(stroke.intersects(padded) for stroke in strokes)
                outside = area(rect) - area(rect.intersected(device_bounds)) if device_bounds.isValid() else 0
                score = overlap * 1000 + crosses_stroke * 10000 + outside * 10 + x * x * .001 + y * y * .001
                if best is None or score < best[0]:
                    best = score, x, y, padded
                if overlap == 0 and not crosses_stroke and outside < .001:
                    best = score, x, y, padded
                    found = True
                    break
            if found:
                break
        _, x, y, rect = best
        label.set_offset(x, y)
        occupy(rect)


@contextmanager
def annotation_export_layout(scene, scene_to_device=None, *, transient_items=()):
    """Lay out labels for output resolution and restore the interactive view afterwards."""
    labels = [(item, QTransform(item.transform())) for item in scene.items() if isinstance(item, AnnotationLabel)]
    transient = [(item, item.isVisible()) for item in transient_items if item is not None and item.scene() is scene]
    try:
        for item, _ in transient:
            item.hide()
        layout_annotation_labels(scene, scene_to_device or QTransform())
        yield
    finally:
        for item, transform in labels:
            item.setTransform(transform)
        for item, visible in transient:
            item.setVisible(visible)


class ImageGraphicsView(QGraphicsView):
    """Common image view: fit-on-open, wheel zoom and button-drag panning."""

    def __init__(
        self,
        parent=None,
        *,
        pan_buttons=(Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton),
        auto_fit=True,
        zoom_factor=1.2,
        bound_annotation_labels=False,
    ):
        super().__init__(parent)
        self._pan_buttons = tuple(pan_buttons)
        self._auto_fit = bool(auto_fit)
        self._zoom_factor = float(zoom_factor)
        self._user_zoomed = False
        self._is_panning = False
        self._bound_annotation_labels = bool(bound_annotation_labels)
        self._annotation_layout_pending = False
        self._last_pan_pos = QPoint()
        configure_graphics_view(self)
        self.horizontalScrollBar().valueChanged.connect(self.request_annotation_layout)
        self.verticalScrollBar().valueChanged.connect(self.request_annotation_layout)

    def request_annotation_layout(self, *_):
        if not self._annotation_layout_pending:
            self._annotation_layout_pending = True
            QTimer.singleShot(0, self.layout_annotations)

    def layout_annotations(self):
        self._annotation_layout_pending = False
        scene = self.scene()
        bounds = None
        if scene is not None and self._bound_annotation_labels:
            # Keep screen-sized text in the visible image, not in letterboxing
            # or beyond a viewport edge after zooming/panning.
            bounds = self.viewportTransform().mapRect(scene.sceneRect()).intersected(
                QRectF(self.viewport().rect()).adjusted(3, 3, -3, -3))
        layout_annotation_labels(scene, self.viewportTransform(), bounds,
                                 keep_inside=self._bound_annotation_labels)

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
        self.layout_annotations()

    def showEvent(self, event):
        super().showEvent(event)
        if self._auto_fit and not self._user_zoomed:
            QTimer.singleShot(0, self._fit_if_unzoomed)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit and not self._user_zoomed:
            QTimer.singleShot(0, self._fit_if_unzoomed)
        self.request_annotation_layout()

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
            self.layout_annotations()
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
