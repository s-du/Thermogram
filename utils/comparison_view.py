"""Standard image navigation with a screen-sized legend and a live wipe divider."""
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from utils.ui import ImageGraphicsView


class BeforeAfterImageView(ImageGraphicsView):
    """Draw the 'before' image over the left side without rebuilding any pixels.

    The divider belongs to the visible image, so it stays usable when zoomed or
    panned. All comparison decorations are view-only, never part of an export.
    """
    comparisonPositionChanged = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent, pan_buttons=(Qt.MouseButton.LeftButton,
                         Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton))
        self.before_pixmap = QPixmap()
        self.comparison_enabled = True
        self.comparison_position = .5
        self._comparison_dragging = False
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setAccessibleName('Before/after image comparison')
        self.setToolTip('Drag the centre divider to compare thermal / edge mix.\n'
                        'Drag elsewhere to pan; wheel to zoom. Alt+Left/Right moves the divider.')

    def set_before_pixmap(self, pixmap):
        self.before_pixmap = QPixmap(pixmap)
        self.viewport().update()

    def set_comparison_enabled(self, enabled):
        enabled = bool(enabled)
        if enabled == self.comparison_enabled:
            return
        self.comparison_enabled = enabled
        if not enabled:
            self._comparison_dragging = False
            self.viewport().unsetCursor()
        self.viewport().update()

    def set_comparison_position(self, position):
        position = max(0., min(1., float(position)))
        if position != self.comparison_position:
            self.comparison_position = position
            self.comparisonPositionChanged.emit(position)
            self.viewport().update()

    def visible_image_rect(self):
        if self.scene() is None or self.scene().sceneRect().isEmpty():
            return QRectF()
        return QRectF(self.mapFromScene(self.scene().sceneRect()).boundingRect()).intersected(
            QRectF(self.viewport().rect()))

    def divider_point(self):
        rect = self.visible_image_rect()
        return QPointF(rect.left() + rect.width() * self.comparison_position, rect.center().y())

    def _has_comparison(self):
        return self.comparison_enabled and not self.before_pixmap.isNull()

    def _on_divider(self, position):
        rect = self.visible_image_rect()
        return (self._has_comparison() and not rect.isEmpty()
                and rect.top() <= position.y() <= rect.bottom()
                and abs(position.x() - self.divider_point().x()) <= 14)

    def _drag_divider(self, position):
        rect = self.visible_image_rect()
        if rect.width() > 0:
            self.set_comparison_position((position.x() - rect.left()) / rect.width())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._on_divider(event.position()):
            self._comparison_dragging = True
            self.viewport().setCursor(Qt.CursorShape.SplitHCursor)
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._comparison_dragging:
            self._drag_divider(event.position())
            event.accept()
            return
        super().mouseMoveEvent(event)
        if not self._is_panning:
            self.viewport().setCursor(Qt.CursorShape.SplitHCursor if self._on_divider(event.position())
                                      else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if self._comparison_dragging and event.button() == Qt.MouseButton.LeftButton:
            self._drag_divider(event.position())
            self._comparison_dragging = False
            self.viewport().setCursor(Qt.CursorShape.SplitHCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._on_divider(event.position()):
            self.set_comparison_position(.5)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if (self._has_comparison() and event.modifiers() & Qt.KeyboardModifier.AltModifier
                and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)):
            self.set_comparison_position(self.comparison_position + (.02 if event.key() == Qt.Key.Key_Right else -.02))
            event.accept()
            return
        super().keyPressEvent(event)

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if not self._has_comparison():
            return
        visible = self.visible_image_rect()
        if visible.isEmpty():
            return
        divider = self.divider_point()
        scene_rect = self.scene().sceneRect()
        scene_x = self.mapToScene(divider.toPoint()).x()
        painter.save()
        painter.setClipRect(QRectF(scene_rect.left(), scene_rect.top(),
                                  max(0., min(scene_rect.width(), scene_x - scene_rect.left())), scene_rect.height()),
                            Qt.ClipOperation.IntersectClip)
        painter.drawPixmap(scene_rect.topLeft(), self.before_pixmap)
        painter.restore()

        # Work in viewport coordinates for a constant-size divider and handle.
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(20, 24, 30, 220), 4))
        painter.drawLine(QPointF(divider.x(), visible.top()), QPointF(divider.x(), visible.bottom()))
        painter.setPen(QPen(QColor('white'), 2))
        painter.drawLine(QPointF(divider.x(), visible.top()), QPointF(divider.x(), visible.bottom()))
        painter.setBrush(QColor(30, 36, 45, 230))
        painter.drawEllipse(divider, 14, 14)
        for direction in (-1, 1):
            x = divider.x() + direction * 6
            painter.drawLine(QPointF(x, divider.y()), QPointF(x - direction * 3, divider.y() - 4))
            painter.drawLine(QPointF(x, divider.y()), QPointF(x - direction * 3, divider.y() + 4))
        metrics = painter.fontMetrics()
        for text, left_side in (('Before · Thermal', True), ('After · Edge mix', False)):
            width = metrics.horizontalAdvance(text) + 16
            available = divider.x() - visible.left() if left_side else visible.right() - divider.x()
            if available < width + 12:
                continue
            x = visible.left() + 8 if left_side else visible.right() - width - 8
            card = QRectF(x, visible.top() + 8, width, metrics.height() + 10)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(30, 36, 45, 210))
            painter.drawRoundedRect(card, 4, 4)
            painter.setPen(QColor('white'))
            painter.drawText(card, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


class LegendImagePane(QWidget):
    """Keep legends in layout placeholders, separate from zoomable image pixels."""
    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        layout.addLayout(row, 1)
        self.verticalLegendLabel = QLabel(self)
        self.horizontalLegendLabel = QLabel(self)
        for label in (self.verticalLegendLabel, self.horizontalLegendLabel):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            label.hide()
        row.addWidget(self.verticalLegendLabel, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(viewer, 1)
        layout.addWidget(self.horizontalLegendLabel, 0, Qt.AlignmentFlag.AlignHCenter)
        self.legendLabel = self.horizontalLegendLabel
        self._legend_source = QPixmap()
        self._horizontal = True

    def set_legend_pixmap(self, pixmap, horizontal=True, visible=True):
        self._legend_source = QPixmap(pixmap) if pixmap is not None else QPixmap()
        self._horizontal = bool(horizontal)
        self.horizontalLegendLabel.hide()
        self.verticalLegendLabel.hide()
        self.legendLabel = self.horizontalLegendLabel if horizontal else self.verticalLegendLabel
        self._resize_legend()
        self.legendLabel.setVisible(bool(visible) and not self._legend_source.isNull())

    def clear_legend(self):
        self._legend_source = QPixmap()
        for label in (self.horizontalLegendLabel, self.verticalLegendLabel):
            label.clear()
            label.hide()

    def _resize_legend(self):
        if self._legend_source.isNull():
            return
        width = max(1, min(520, self.width() - 24)) if self._horizontal else min(180, max(100, self.width() // 4))
        height = 90 if self._horizontal else max(1, min(440, self.height() - 24))
        pixmap = self._legend_source
        if pixmap.width() > width or pixmap.height() > height:
            pixmap = pixmap.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatio,
                                  Qt.TransformationMode.SmoothTransformation)
        self.legendLabel.setPixmap(pixmap)
        self.legendLabel.setFixedSize(pixmap.size())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_legend()
