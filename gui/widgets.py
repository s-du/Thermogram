"""Thermogram graphical interface module."""
from PyQt6.QtCore import *  # Changed from PySide6.QtCore
from PyQt6.QtGui import *  # Changed from PySide6.QtGui
from PyQt6.QtWidgets import *  # Changed from PySide6.QtWidgets
from PyQt6.QtSvg import QSvgRenderer

from PIL import Image
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.colors import to_hex
from matplotlib import cm, colormaps as mpl_colormaps

import os
import cv2
import numpy as np
import resources as res
from tools import thermal_tools as tt
from utils.annotations import item_scene_path, measurement_items
from utils.ui import (
    AnnotationLabel,
    ImageGraphicsView,
    MAGNIFIER_Z,
    annotation_font,
    configure_annotation_item,
    configure_graphics_view,
    make_cosmetic_pen,
    layout_annotation_labels,
    screen_scaled_point_size,
)

# UI layouts and assets are resolved through utils.config and resources.
_LEGEND_FONT_FAMILY = None


def _legend_font(bold=False):
    """Return a renderable, screen-scaled font for raster legend exports."""
    global _LEGEND_FONT_FAMILY
    if _LEGEND_FONT_FAMILY is None:
        available = set(QFontDatabase.families())
        app = QApplication.instance()
        candidates = [
            app.font().family() if app is not None else "",
            "Segoe UI",
            "Arial",
            "DejaVu Sans",
        ]
        _LEGEND_FONT_FAMILY = next((name for name in candidates if name in available), "")
        if not _LEGEND_FONT_FAMILY:
            try:
                import matplotlib

                font_path = os.path.join(
                    matplotlib.get_data_path(),
                    "fonts",
                    "ttf",
                    "DejaVuSans.ttf",
                )
                font_id = QFontDatabase.addApplicationFont(font_path)
                families = QFontDatabase.applicationFontFamilies(font_id)
                if families:
                    _LEGEND_FONT_FAMILY = families[0]
            except (OSError, RuntimeError):
                pass

    font = annotation_font(bold=bold)
    if _LEGEND_FONT_FAMILY:
        font.setFamily(_LEGEND_FONT_FAMILY)
    return font


def thermal_colormap(colormap_name, n_colors=256):
    """Resolve built-in and Thermogram custom colormaps consistently."""
    if colormap_name in tt.LIST_CUSTOM_NAMES:
        return tt.get_all_custom_cmaps(n_colors)[colormap_name]
    colormap = mpl_colormaps.get_cmap(colormap_name)
    return colormap.resampled(n_colors) if hasattr(colormap, "resampled") else colormap


def colormap_preview_pixmap(colormap_name, width=170, height=18) -> QPixmap:
    """Render a compact horizontal palette preview for combo-box items."""
    colormap = thermal_colormap(colormap_name, 256)
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    rect = QRectF(0.5, 0.5, width - 1.0, height - 1.0)
    gradient = QLinearGradient(rect.left(), rect.top(), rect.right(), rect.top())
    for index in range(33):
        position = index / 32.0
        rgba = colormap(position)
        gradient.setColorAt(position, QColor.fromRgbF(*rgba))
    painter.setBrush(gradient)
    painter.setPen(QPen(QColor(75, 80, 88, 180), 1))
    painter.drawRoundedRect(rect, 2.5, 2.5)
    painter.end()
    return pixmap


def populate_colormap_combobox(combo_box, display_names, colormap_names, selected_index=0):
    """Populate a palette selector with a visual gradient for every item."""
    selected_index = max(0, min(int(selected_index), max(0, len(display_names) - 1)))
    blocker = QSignalBlocker(combo_box)
    combo_box.clear()
    combo_box.setIconSize(QSize(170, 18))
    combo_box.setMinimumContentsLength(22)
    combo_box.setMaxVisibleItems(18)
    if combo_box.view() is not None:
        combo_box.view().setMinimumWidth(310)

    for display_name, colormap_name in zip(display_names, colormap_names):
        icon = QIcon(colormap_preview_pixmap(colormap_name))
        combo_box.addItem(icon, display_name, colormap_name)
        combo_box.setItemData(
            combo_box.count() - 1,
            f"{display_name} ({colormap_name})",
            Qt.ItemDataRole.ToolTipRole,
        )
    combo_box.setCurrentIndex(selected_index)
    del blocker


def _palette_display_name(colormap_name):
    try:
        return tt.COLORMAP_NAMES[tt.COLORMAPS.index(colormap_name)]
    except (ValueError, IndexError):
        return str(colormap_name)


def build_compact_temperature_legend_pixmap(img_object, temp_unit='C', width=370) -> QPixmap:
    """Create the default compact horizontal temperature legend."""
    tmin = float(img_object.tmin_shown)
    tmax = float(img_object.tmax_shown)
    n_colors = max(2, int(img_object.n_colors))
    colormap_name = img_object.colormap
    colormap = thermal_colormap(colormap_name, n_colors)

    title_font = _legend_font(bold=True)
    value_font = _legend_font(bold=False)
    value_font.setPointSize(max(8, value_font.pointSize() - 1))
    title_metrics = QFontMetrics(title_font)
    value_metrics = QFontMetrics(value_font)

    outer_pad = 10
    title_baseline = outer_pad + title_metrics.ascent()
    bar_top = title_baseline + title_metrics.descent() + 7
    bar_height = 18
    value_baseline = bar_top + bar_height + 6 + value_metrics.ascent()
    height = value_baseline + value_metrics.descent() + outer_pad

    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHints(
        QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing
    )

    card_rect = QRectF(0.5, 0.5, width - 1.0, height - 1.0)
    card_path = QPainterPath()
    card_path.addRoundedRect(card_rect, 7.0, 7.0)
    painter.fillPath(card_path, QColor(255, 255, 255, 232))
    painter.setPen(QPen(QColor(45, 50, 58, 130), 1))
    painter.drawPath(card_path)

    painter.setFont(title_font)
    painter.setPen(QColor("#20242a"))
    painter.drawText(outer_pad, title_baseline, f"Temperature [{'°F' if temp_unit == 'F' else '°C'}]")

    palette_name = _palette_display_name(colormap_name)
    palette_width = title_metrics.horizontalAdvance(palette_name)
    painter.setPen(QColor("#5f6670"))
    painter.drawText(width - outer_pad - palette_width, title_baseline, palette_name)

    cap_width = 8
    bar_rect = QRectF(
        outer_pad + cap_width,
        bar_top,
        width - 2 * (outer_pad + cap_width),
        bar_height,
    )
    gradient = QLinearGradient(bar_rect.left(), bar_rect.top(), bar_rect.right(), bar_rect.top())
    for index in range(65):
        position = index / 64.0
        gradient.setColorAt(position, QColor.fromRgbF(*colormap(position)))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(gradient)
    painter.drawRect(bar_rect)

    low_color = QColor.fromRgbF(*colormap(0.0))
    high_color = QColor.fromRgbF(*colormap(1.0))
    matplotlib_color_names = {"k": "black", "w": "white", "r": "red"}
    low_limit_color = getattr(img_object, "user_lim_col_low", "c")
    high_limit_color = getattr(img_object, "user_lim_col_high", "c")
    if low_limit_color != "c":
        low_color = QColor(matplotlib_color_names.get(low_limit_color, str(low_limit_color)))
    if high_limit_color != "c":
        high_color = QColor(matplotlib_color_names.get(high_limit_color, str(high_limit_color)))
    painter.fillRect(
        QRectF(outer_pad, bar_top, cap_width, bar_height),
        low_color,
    )
    painter.fillRect(
        QRectF(width - outer_pad - cap_width, bar_top, cap_width, bar_height),
        high_color,
    )
    painter.setPen(QPen(QColor("#5f6670"), 1))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(QRectF(outer_pad, bar_top, width - 2 * outer_pad, bar_height))

    def display_temp(value):
        return value * 9.0 / 5.0 + 32.0 if temp_unit == 'F' else value

    span = abs(tmax - tmin)
    decimals = 2 if span < 10.0 else 1
    suffix = '°F' if temp_unit == 'F' else '°C'
    values = [display_temp(tmin), display_temp((tmin + tmax) * 0.5), display_temp(tmax)]
    labels = [f"{value:.{decimals}f}{suffix}" for value in values]
    painter.setFont(value_font)
    painter.setPen(QColor("#20242a"))
    painter.drawText(outer_pad, value_baseline, labels[0])
    middle_width = value_metrics.horizontalAdvance(labels[1])
    painter.drawText((width - middle_width) // 2, value_baseline, labels[1])
    maximum_width = value_metrics.horizontalAdvance(labels[2])
    painter.drawText(width - outer_pad - maximum_width, value_baseline, labels[2])
    painter.end()
    return pixmap


def build_fusion_legend_pixmap(legend_params: dict, temp_unit: str = 'C', target_height: int = 0) -> QPixmap:
    """Build fusion legend pixmap with full axis and visible-range infill."""
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcol
    from io import BytesIO

    def _display_temp(t_c):
        if temp_unit == 'F':
            return t_c * 9.0 / 5.0 + 32.0
        return t_c

    def _suffix():
        return '°F' if temp_unit == 'F' else '°C'

    axis_min = float(legend_params.get("axis_min", 0.0))
    axis_max = float(legend_params.get("axis_max", 1.0))
    shown_min = float(legend_params.get("shown_min", axis_min))
    shown_max = float(legend_params.get("shown_max", axis_max))
    map_min = float(legend_params.get("map_min", shown_min))
    map_max = float(legend_params.get("map_max", shown_max))
    n_colors = int(legend_params.get("n_colors", 256))
    colormap = legend_params.get("colormap", "inferno")

    if axis_max <= axis_min:
        axis_max = axis_min + 1e-6
    if shown_max < shown_min:
        shown_min, shown_max = shown_max, shown_min
    shown_min = max(axis_min, min(axis_max, shown_min))
    shown_max = max(axis_min, min(axis_max, shown_max))
    if map_max <= map_min:
        map_max = map_min + 1e-6

    if colormap in tt.LIST_CUSTOM_NAMES:
        all_cmaps = tt.get_all_custom_cmaps(n_colors)
        base_cmap = all_cmaps[colormap]
    else:
        base_cmap = cm.get_cmap(colormap, n_colors)

    n_steps = 512
    temps = np.linspace(axis_min, axis_max, n_steps)
    map_span = map_max - map_min
    colors = np.zeros((n_steps, 4), dtype=np.float32)
    for i, t in enumerate(temps):
        if t < shown_min or t > shown_max:
            grey = 0.72 if (i // 6) % 2 == 0 else 0.78
            colors[i] = (grey, grey, grey, 1.0)
        else:
            ratio = (t - map_min) / map_span
            ratio = max(0.0, min(1.0, ratio))
            colors[i] = base_cmap(ratio)

    fusion_cmap = mcol.ListedColormap(colors)
    norm = mcol.Normalize(vmin=axis_min, vmax=axis_max)
    data = temps.reshape(n_steps, 1)

    fig, ax = plt.subplots()
    im = ax.imshow(data, cmap=fusion_cmap, norm=norm, origin='lower', aspect='auto')
    ax.axis("off")

    ticks = np.linspace(axis_min, axis_max, 5)
    cbar = fig.colorbar(im, ticks=ticks, extend='both')
    cbar.ax.set_yticklabels([f"{_display_temp(t):.2f}{_suffix()}" for t in ticks])
    cbar.ax.tick_params(labelsize=8)

    fig.patch.set_facecolor((1, 1, 1, 0.5))
    ax.remove()

    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)

    image = QImage.fromData(buf.read())
    pixmap = QPixmap.fromImage(image)
    if target_height > 0 and not pixmap.isNull():
        pixmap = pixmap.scaledToHeight(target_height, Qt.TransformationMode.SmoothTransformation)
    return pixmap


class QRangeSlider(QSlider):
    lowerValueChanged = pyqtSignal(int)
    upperValueChanged = pyqtSignal(int)

    def __init__(self, colormap_name='', parent=None):
        super(QRangeSlider, self).__init__(Qt.Orientation.Horizontal, parent)

        self._lowerValue = self.minimum()
        self._upperValue = self.maximum()

        self._lowerPressed = False
        self._upperPressed = False
        self._blockEmit = False
        self.handleWidth = 20
        self.handleHeight = 30
        self.trackHeight = 30
        self.back_color = QColor(200, 200, 200)

        # Initialize handle colors
        self.lowerHandleColor = QColor(100, 100, 100)
        self.upperHandleColor = QColor(100, 100, 100)

        if colormap_name:
            self.setHandleColorsFromColormap(colormap_name)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Draw the slider track
        track_y = (self.height() - self.trackHeight) // 2  # Center the track vertically
        track_rect = QRect(0, track_y, self.width(), self.trackHeight)
        painter.setBrush(QBrush(self.back_color))
        painter.drawRect(track_rect)

        # Draw the lower handle
        lower_handle_rect = self.handleRect(self._lowerValue)
        painter.setBrush(QBrush(self.lowerHandleColor))
        painter.drawRect(lower_handle_rect)

        # Draw the upper handle
        upper_handle_rect = self.handleRect(self._upperValue)
        painter.setBrush(QBrush(self.upperHandleColor))
        painter.drawRect(upper_handle_rect)

    def handleRect(self, value):
        """Calculate handle position using separate width and height."""
        xPos = self.scalePosition(value)
        yPos = (self.height() - self.handleHeight) // 2  # Center handle vertically
        return QRect(
            int(xPos - self.handleWidth // 2),  # Horizontal center
            yPos,  # Vertical center
            int(self.handleWidth),  # Handle width
            int(self.handleHeight)  # Handle height
        )

    def scalePosition(self, value):
        range_ = self.maximum() - self.minimum()
        if range_ == 0:
            return self.width() / 2
        pos = ((value - self.minimum()) / range_) * self.width()
        # Clamp so handles never draw outside the widget
        pos = max(self.handleWidth // 2, min(pos, self.width() - self.handleWidth // 2))
        return pos

    def setHandleDimensions(self, width, height):
        """Allow external control over handle size."""
        self.handleWidth = width
        self.handleHeight = height
        self.update()  # Refresh the widget

    # Example: Set handle colors
    def setHandleColors(self, lowerColor, upperColor):
        self.lowerHandleColor = QColor(lowerColor)
        self.upperHandleColor = QColor(upperColor)
        self.update()  # Refresh the widget

    # Example: Set track height
    def setTrackHeight(self, height):
        self.trackHeight = height
        self.update()  # Refresh the widget

    def setHandleColorsFromColormap(self, colormap_name):
        if colormap_name in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(256)
            custom_cmap = all_cmaps[colormap_name]
        else:
            custom_cmap = cm.get_cmap(colormap_name, 256)
        lower_color = to_hex(custom_cmap(0.0))  # Color at the start of the colormap
        upper_color = to_hex(custom_cmap(1.0))  # Color at the end of the colormap

        self.setHandleColors(lower_color, upper_color)

    def lowerValue(self):
        return self._lowerValue

    def upperValue(self):
        return self._upperValue

    def setLowerValue(self, value):
        self._lowerValue = value
        if not self._blockEmit:
            self.lowerValueChanged.emit(int(value))
        self.update()

    def setUpperValue(self, value):
        self._upperValue = value
        if not self._blockEmit:
            self.upperValueChanged.emit(int(value))
        self.update()

    def setRange(self, lower, upper):
        """Set both handle values and slider min/max in one call without emitting intermediate signals."""
        self._blockEmit = True
        self.setMinimum(int(min(lower, self.minimum())))
        self.setMaximum(int(max(upper, self.maximum())))
        self._lowerValue = lower
        self._upperValue = upper
        self._blockEmit = False
        self.lowerValueChanged.emit(int(lower))
        self.upperValueChanged.emit(int(upper))
        self.update()

    def mousePressEvent(self, event):
        if self.handleRect(self._lowerValue).contains(event.pos()):
            self._lowerPressed = True
        elif self.handleRect(self._upperValue).contains(event.pos()):
            self._upperPressed = True

    def mouseMoveEvent(self, event):
        posValue = self.pixelPosToRangeValue(event.pos())

        if self._lowerPressed:
            # Constrain the lower handle
            if posValue < self.minimum():
                posValue = self.minimum()
            elif posValue > self._upperValue:
                posValue = self._upperValue
            self.setLowerValue(posValue)

        elif self._upperPressed:
            # Constrain the upper handle
            if posValue > self.maximum():
                posValue = self.maximum()
            elif posValue < self._lowerValue:
                posValue = self._lowerValue
            self.setUpperValue(posValue)

    def mouseReleaseEvent(self, event):
        self._lowerPressed = False
        self._upperPressed = False

    def pixelPosToRangeValue(self, pos):
        return int(((pos.x() / self.width()) * (self.maximum() - self.minimum())) + self.minimum())


class MplCanvas_project3d(FigureCanvasQTAgg):
    """
    Class for embedding matplotlib plots into PySide6
    """

    def __init__(self, parent=None):
        fig = Figure()
        super(MplCanvas_project3d, self).__init__(fig)


class TableModel(QAbstractTableModel):
    def __init__(self, data):
        super(TableModel, self).__init__()
        self._data = data

    def data(self, index, role):
        if role == Qt.ItemDataRole.DisplayRole:
            # See below for the nested-list data structure.
            # .row() indexes into the outer list,
            # .column() indexes into the sub-list
            return self._data[index.row()][index.column()]

    def rowCount(self, index):
        # The length of the outer list.
        return len(self._data)

    def columnCount(self, index):
        # The following takes the first sub-list, and returns
        # the length (only works if all rows are an equal length)
        return len(self._data[0])


def QPixmapFromItem(item):
    """
    Transform a QGraphicsitem into a Pixmap
    :param item: QGraphicsItem
    :return: QPixmap
    """
    pixmap = QPixmap(item.boundingRect().size().toSize())
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    # this line seems to be needed for all items except of a LineItem...
    painter.translate(-item.boundingRect().x(), -item.boundingRect().y())
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    opt = QStyleOptionGraphicsItem()
    item.paint(painter, opt)  # here in some cases the self is needed
    return pixmap


def QPixmapToArray(pixmap):
    ## Get the size of the current pixmap
    size = pixmap.size()
    h = size.width()
    w = size.height()

    ## Get the QImage Item and convert it to a byte string
    qimg = pixmap.toImage()
    byte_str = qimg.bits().tobytes()

    ## Using the np.frombuffer function to convert the byte string into an np array
    img = np.frombuffer(byte_str, dtype=np.uint8).reshape((w, h, 4))

    return img


# DUAL IMAGE VIEWER
class DualViewer(QWidget):
    imagesChanged = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self._has_images = False

        # Horizontal legends sit below both images. Vertical legends sit to
        # the left of the left image. Neither orientation covers image pixels.
        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(6)
        self.content_layout = QHBoxLayout()
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(6)
        self.layout.addLayout(self.content_layout, 1)

        self.verticalLegendLabel = QLabel(self)
        self.verticalLegendLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verticalLegendLabel.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.verticalLegendLabel.hide()
        self.content_layout.addWidget(
            self.verticalLegendLabel,
            0,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        )

        self.views_layout = QHBoxLayout()
        self.views_layout.setContentsMargins(0, 0, 0, 0)
        self.views_layout.setSpacing(6)
        self.content_layout.addLayout(self.views_layout, 1)

        self.horizontalLegendLabel = QLabel(self)
        self.horizontalLegendLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.horizontalLegendLabel.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.horizontalLegendLabel.hide()
        self.layout.addWidget(
            self.horizontalLegendLabel,
            0,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
        )
        self.legendLabel = self.horizontalLegendLabel
        self._legend_source_pixmap = QPixmap()
        self._legend_is_horizontal = True

        # Create the QGraphicsView widgets
        self.view1 = ImageGraphicsView(auto_fit=False, pan_buttons=())
        self.view2 = ImageGraphicsView(auto_fit=False, pan_buttons=())
        self.view1.setBackgroundBrush(QBrush(Qt.GlobalColor.transparent))
        self.view1.setFrameShape(QFrame.Shape.NoFrame)
        self.view2.setBackgroundBrush(QBrush(Qt.GlobalColor.transparent))
        self.view2.setFrameShape(QFrame.Shape.NoFrame)
        # Set widget attributes for transparency
        self.view1.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.view1.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.view2.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.view2.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        # Create the QGraphicsScenes for each view
        self.scene1 = QGraphicsScene()
        self.scene2 = QGraphicsScene()

        # Set the scenes for the views
        self.view1.setScene(self.scene1)
        self.view2.setScene(self.scene2)

        # Route navigation through this container so both views always keep
        # the same normalized image coordinate under the same viewport point.
        self.view1.wheelEvent = lambda event: self.zoom_views(event, self.view1)
        self.view2.wheelEvent = lambda event: self.zoom_views(event, self.view2)

        # Connect the view1's mouse events to the pan_views function
        self.view1.mousePressEvent = lambda event: self.pan_views(event, self.view1)
        self.view1.mouseMoveEvent = lambda event: self.pan_views(event, self.view1)
        self.view1.mouseReleaseEvent = lambda event: self.pan_views(event, self.view1)
        self.view2.mousePressEvent = lambda event: self.pan_views(event, self.view2)
        self.view2.mouseMoveEvent = lambda event: self.pan_views(event, self.view2)
        self.view2.mouseReleaseEvent = lambda event: self.pan_views(event, self.view2)

        # Add the views to the layout
        self.views_layout.addWidget(self.view1, 1)
        self.views_layout.addWidget(self.view2, 1)

        # Set the central widget
        self.setLayout(self.layout)

        # Store the zoom scale for synchronization
        self.zoom_scale = 1.0
        self.pan_origin = QPointF()
        self._base_transform1 = QTransform()
        self._base_transform2 = QTransform()
        self._pan_source = None
        self._sync_guard = False

        for view in (self.view1, self.view2):
            view.horizontalScrollBar().valueChanged.connect(
                lambda _value, source=view: self._sync_center_from(source)
            )
            view.verticalScrollBar().valueChanged.connect(
                lambda _value, source=view: self._sync_center_from(source)
            )

    @staticmethod
    def _normalized_scene_point(view, scene_point):
        rect = view.scene().sceneRect() if view.scene() is not None else QRectF()
        if rect.isNull() or not rect.isValid():
            return QPointF(0.5, 0.5)
        return QPointF(
            (scene_point.x() - rect.left()) / rect.width(),
            (scene_point.y() - rect.top()) / rect.height(),
        )

    @staticmethod
    def _scene_point_from_normalized(view, normalized_point):
        rect = view.scene().sceneRect() if view.scene() is not None else QRectF()
        return QPointF(
            rect.left() + normalized_point.x() * rect.width(),
            rect.top() + normalized_point.y() * rect.height(),
        )

    @staticmethod
    def _viewport_fraction(view, viewport_point):
        viewport = view.viewport()
        return QPointF(
            viewport_point.x() / max(1.0, float(viewport.width())),
            viewport_point.y() / max(1.0, float(viewport.height())),
        )

    @staticmethod
    def _place_scene_point(view, scene_point, viewport_fraction):
        """Place a scene point at a relative position in the viewport."""
        view.centerOn(scene_point)
        mapped = view.mapFromScene(scene_point)
        desired_x = viewport_fraction.x() * view.viewport().width()
        desired_y = viewport_fraction.y() * view.viewport().height()
        view.horizontalScrollBar().setValue(
            view.horizontalScrollBar().value() + int(round(mapped.x() - desired_x))
        )
        view.verticalScrollBar().setValue(
            view.verticalScrollBar().value() + int(round(mapped.y() - desired_y))
        )

    def _sync_focus(self, normalized_point, viewport_fraction=QPointF(0.5, 0.5)):
        if self._sync_guard:
            return
        self._sync_guard = True
        try:
            for view in (self.view1, self.view2):
                scene_point = self._scene_point_from_normalized(view, normalized_point)
                self._place_scene_point(view, scene_point, viewport_fraction)
        finally:
            self._sync_guard = False

    def _sync_center_from(self, source_view):
        if getattr(self, "_sync_guard", True) or source_view.scene() is None:
            return
        viewport_center = source_view.viewport().rect().center()
        normalized = self._normalized_scene_point(
            source_view,
            source_view.mapToScene(viewport_center),
        )
        self._sync_focus(normalized)

    def _fit_views(self):
        if self.scene1.sceneRect().isNull() or self.scene2.sceneRect().isNull():
            return
        self.view1.resetTransform()
        self.view2.resetTransform()
        self.view1.fitInView(self.scene1.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.view2.fitInView(self.scene2.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._base_transform1 = QTransform(self.view1.transform())
        self._base_transform2 = QTransform(self.view2.transform())
        self._sync_focus(QPointF(0.5, 0.5))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_legend_pixmap()
        if abs(self.zoom_scale - 1.0) < 1e-9:
            QTimer.singleShot(0, self._fit_if_unzoomed)

    def _fit_if_unzoomed(self):
        # A layout/legend change may queue a fit before project restoration or
        # a wheel event installs a zoomed camera. Never let that stale callback
        # reset the restored focus while leaving zoom_scale at its new value.
        if abs(self.zoom_scale - 1.0) < 1e-9:
            self._fit_views()

    def _update_legend_pixmap(self):
        if self._legend_source_pixmap.isNull():
            return
        if self._legend_is_horizontal:
            max_width = max(1, min(520, self.width() - 24))
            max_height = 90
            label = self.horizontalLegendLabel
        else:
            max_width = 180
            max_height = max(1, min(440, self.height() - 24))
            label = self.verticalLegendLabel
        pixmap = self._legend_source_pixmap
        if pixmap.width() > max_width or pixmap.height() > max_height:
            pixmap = pixmap.scaled(
                max_width,
                max_height,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        label.setPixmap(pixmap)
        label.setFixedSize(pixmap.size())
        self.legendLabel = label

    def set_legend_pixmap(self, pixmap, visible=True):
        if pixmap is None or pixmap.isNull():
            self.clear_legend()
            return
        self._legend_source_pixmap = QPixmap(pixmap)
        self._legend_is_horizontal = pixmap.width() >= pixmap.height() * 2
        self.horizontalLegendLabel.hide()
        self.verticalLegendLabel.hide()
        self._update_legend_pixmap()
        self.legendLabel.setVisible(bool(visible))
        if abs(self.zoom_scale - 1.0) < 1e-9:
            QTimer.singleShot(0, self._fit_if_unzoomed)

    def set_legend_visible(self, visible):
        self.legendLabel.setVisible(bool(visible) and not self._legend_source_pixmap.isNull())
        if abs(self.zoom_scale - 1.0) < 1e-9:
            QTimer.singleShot(0, self._fit_if_unzoomed)

    def clear_legend(self):
        self._legend_source_pixmap = QPixmap()
        for label in (self.horizontalLegendLabel, self.verticalLegendLabel):
            label.clear()
            label.hide()
        if abs(self.zoom_scale - 1.0) < 1e-9:
            QTimer.singleShot(0, self._fit_if_unzoomed)

    def refresh(self):
        # Create the QGraphicsScenes for each view
        self.scene1 = QGraphicsScene()
        self.scene2 = QGraphicsScene()

        # Set the scenes for the views
        self.view1.setScene(self.scene1)
        self.view2.setScene(self.scene2)

        # Store the zoom scale for synchronization
        self.zoom_scale = 1.0
        self.pan_origin = QPointF()
        self._base_transform1 = QTransform()
        self._base_transform2 = QTransform()
        self._pan_source = None
        self._has_images = False
        self.imagesChanged.emit(False)

    def has_images(self):
        return self._has_images

    @staticmethod
    def _load_display_image(image_path, max_dim=2048, processing="color"):
        if isinstance(image_path, QImage):
            return image_path
        if isinstance(image_path, QPixmap):
            return image_path.toImage()
        cv_img = image_path if isinstance(image_path, np.ndarray) else tt.cv_read_all_path(image_path)
        if cv_img is None:
            return QImage(str(image_path))

        if cv_img.ndim == 2:
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2BGR)
        elif cv_img.ndim == 3 and cv_img.shape[2] == 4 and processing not in ('color', 'full'):
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGRA2BGR)

        h, w = cv_img.shape[:2]
        m = max(h, w)
        if max_dim is not None and m > max_dim:
            scale = float(max_dim) / float(m)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            cv_img = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if cv_img.ndim == 3 and cv_img.shape[2] == 4:
            rgba = cv2.cvtColor(cv_img, cv2.COLOR_BGRA2RGBA)
            return QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
        cv_img = DualViewer._process_rgb_display(cv_img, processing)
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()

    @staticmethod
    def _load_display_pixmap(image_path, max_dim=2048, processing="color"):
        return QPixmap.fromImage(DualViewer._load_display_image(image_path, max_dim, processing))

    @staticmethod
    def _process_rgb_display(cv_img, processing):
        """Apply an RGB display effect without changing crop geometry."""
        if processing not in ("grayscale", "sobel"):
            return cv_img
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        if processing == "sobel":
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            magnitude = cv2.magnitude(dx, dy)
            maximum = float(magnitude.max())
            gray = (magnitude * (255.0 / maximum)).astype(np.uint8) if maximum > 0 else np.zeros_like(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def load_images_from_path(self, image_path1, image_path2, rgb_mode="color", preserve_navigation=False):
        # Bound ordinary previews; full-resolution RGB retains all crop pixels.
        pixmap1 = self._load_display_pixmap(
            image_path1,
            max_dim=None if rgb_mode in ("full", "grayscale", "sobel") else 2048,
            processing=rgb_mode,
        )
        pixmap2 = self._load_display_pixmap(image_path2)
        self.load_images_from_pixmaps(pixmap1, pixmap2, preserve_navigation=preserve_navigation)

    def load_images_from_pixmaps(self, pixmap1, pixmap2, preserve_navigation=False):
        previous_zoom = self.zoom_scale
        previous_focus = self._normalized_scene_point(
            self.view1, self.view1.mapToScene(self.view1.viewport().rect().center())
        ) if preserve_navigation else None
        w1 = max(1, pixmap1.width())
        w2 = max(1, pixmap2.width())
        self.ratio = w2 / w1

        # Clear the scenes
        self.scene1.clear()
        self.scene2.clear()

        # Add the images to the respective scenes
        self.scene1.addPixmap(pixmap1)
        self.scene2.addPixmap(pixmap2)
        self.scene1.setSceneRect(QRectF(pixmap1.rect()))
        self.scene2.setSceneRect(QRectF(pixmap2.rect()))

        # Fit the views to the images
        self._fit_views()

        # Reset the zoom scale and pan origin
        self.zoom_scale = 1.0
        self.pan_origin = QPointF()
        if previous_focus is not None:
            self._zoom_at(self.view1, self.view1.viewport().rect().center(), previous_zoom)
            self._sync_focus(previous_focus)
        self._has_images = not pixmap1.isNull() or not pixmap2.isNull()
        self.imagesChanged.emit(self._has_images)

    def _zoom_at(self, source_view, viewport_position, zoom_factor):
        if source_view not in (self.view1, self.view2):
            return
        normalized_focus = self._normalized_scene_point(
            source_view,
            source_view.mapToScene(viewport_position),
        )
        viewport_fraction = self._viewport_fraction(source_view, viewport_position)
        new_scale = min(100.0, max(0.05, self.zoom_scale * zoom_factor))
        if abs(new_scale - self.zoom_scale) < 1e-12:
            return
        self.zoom_scale = new_scale

        # Scale relative to each view's fitted transform. This preserves the
        # initial maximize-to-view behavior for differently sized images.
        view1_transform = QTransform(self._base_transform1)
        view1_transform.scale(self.zoom_scale, self.zoom_scale)
        self.view1.setTransform(view1_transform)

        view2_transform = QTransform(self._base_transform2)
        view2_transform.scale(self.zoom_scale, self.zoom_scale)
        self.view2.setTransform(view2_transform)
        self._sync_focus(normalized_focus, viewport_fraction)

    def zoom_views(self, event, source_view=None):
        source_view = source_view or self.view1
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        position = event.position().toPoint() if hasattr(event, "position") else event.pos()
        self._zoom_at(source_view, position, 1.2 ** (delta / 120.0))
        event.accept()

    def pan_views(self, event, source_view=None):
        source_view = source_view or self.view1
        pan_mask = Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton
        if event.type() == QEvent.Type.MouseButtonPress and event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton,
        ):
            self.pan_origin = event.pos()
            self._pan_source = source_view
            event.accept()
            return
        if (
            event.type() == QEvent.Type.MouseMove
            and event.buttons() & pan_mask
            and self._pan_source is source_view
        ):
            delta = event.pos() - self.pan_origin

            source_view.horizontalScrollBar().setValue(
                source_view.horizontalScrollBar().value() - delta.x()
            )
            source_view.verticalScrollBar().setValue(
                source_view.verticalScrollBar().value() - delta.y()
            )
            self._sync_center_from(source_view)
            self.pan_origin = event.pos()
            event.accept()
            return
        if event.type() == QEvent.Type.MouseButtonRelease and event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton,
        ):
            self.pan_origin = QPointF()
            self._pan_source = None
            event.accept()


# LEGEND
class RGBPreviewSignals(QObject):
    ready = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()


class FullRGBPreviewWorker(QRunnable):
    """Decode/correct/crop and compute display effects away from the GUI thread."""
    def __init__(self, img_object, mode):
        super().__init__()
        self.img_object = img_object
        self.mode = mode
        self.signals = RGBPreviewSignals()

    def run(self):
        try:
            pixels = tt.rgb_preview_array(self.img_object) if self.mode == 'color' else tt.full_rgb_crop(self.img_object)
            image = DualViewer._load_display_image(pixels, max_dim=2048 if self.mode == 'color' else None, processing=self.mode)
            if image.isNull():
                raise ValueError("Could not load the full-resolution RGB crop")
            self.signals.ready.emit(image)
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        finally:
            self.signals.finished.emit()


class LegendContainer(QGraphicsRectItem):
    def __init__(self, width, height, radius, parent=None):
        super().__init__(parent)
        self.setRect(0, 0, width, height)
        self.radius = radius

    def paint(self, painter, option, widget=None):
        painter.setBrush(QColor(255, 255, 255, 128))  # Semi-transparent white
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(self.rect(), self.radius, self.radius)


# MAGNIFYING GLASS
class CircularPixmapItem(QGraphicsRectItem):
    def __init__(self, pixmap, size, parent=None, center_temperature=None, eyedropper_icon=res.find('img/svg_icons/picker.svg'), temp_unit='C'):
        super().__init__(-size / 2, -size / 2, size, size, parent)
        self.pixmap = pixmap
        self.size = size
        self.center_temperature = center_temperature
        self.eyedropper_icon = QPixmap(eyedropper_icon)  # QPixmap for the icon
        self._picker_renderer = QSvgRenderer(eyedropper_icon) if str(eyedropper_icon).lower().endswith('.svg') else None
        # The supplied picker tip is at (120, 840) in its 960-square viewBox.
        # Place that tip exactly on the sampled pixel, not the SVG's corner.
        self._picker_hotspot = QPointF(.125, .875) if os.path.basename(str(eyedropper_icon)) == 'picker.svg' else QPointF(0, 1)
        self.temp_unit = temp_unit

    def display_temp(self, t_celsius):
        if self.temp_unit == 'F':
            return t_celsius * 9.0 / 5.0 + 32.0
        return t_celsius

    def temp_unit_suffix(self):
        return '°F' if self.temp_unit == 'F' else '°C'

    def set_center_temperature(self, temp):
        self.center_temperature = temp
        self.update()

    def paint(self, painter, option, widget=None):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Clip circle
        path = QPainterPath()
        path.addEllipse(self.rect())
        painter.setClipPath(path)
        painter.fillRect(self.rect(), QColor('#151a20'))

        # Draw the image
        targetRect = self.rect().toRect()
        painter.drawPixmap(targetRect, self.pixmap, self.pixmap.rect())

        painter.restore()


        # Draw temperature text in box *below* center
        if self.center_temperature is not None:
            # Draw eyedropper icon at center

            if not self.eyedropper_icon.isNull():
                icon_size = 18
                icon_rect = QRectF(
                    -icon_size * self._picker_hotspot.x(),
                    -icon_size * self._picker_hotspot.y(),
                    icon_size,
                    icon_size
                )
                if self._picker_renderer is not None and self._picker_renderer.isValid():
                    # Render the vector at paint time so HiDPI remains sharp;
                    # the lens keeps the same screen-space size when zooming.
                    self._picker_renderer.render(painter, icon_rect)
                else:
                    painter.drawPixmap(icon_rect.toRect(), self.eyedropper_icon)

            painter.save()
            text = f"{self.display_temp(self.center_temperature):.1f}{self.temp_unit_suffix()}"

            painter.setFont(annotation_font(bold=True))

            metrics = painter.fontMetrics()
            text_width = metrics.horizontalAdvance(text)
            text_height = metrics.height()
            padding = 6

            box_width = text_width + 2 * padding
            box_height = text_height + 2 * padding

            box_rect = QRectF(
                -box_width / 2,
                self.rect().center().y() + 20,  # 20 pixels below center
                box_width,
                box_height
            )

            # Draw semi-transparent background
            painter.setBrush(QColor(255, 255, 255, 180))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(box_rect, 8, 8)

            # Draw text
            painter.setPen(Qt.GlobalColor.black)
            painter.drawText(box_rect, Qt.AlignmentFlag.AlignCenter, text)
            painter.restore()


class MagnifyingGlass(QGraphicsEllipseItem):
    def __init__(self, size=200, border_width=5, parent=None):
        self._size = size
        super().__init__(-self._size / 2, -self._size / 2, self._size, self._size, parent)
        self.setBrush(Qt.GlobalColor.transparent)
        self.pen = QPen()
        self.pen.setStyle(Qt.PenStyle.DashDotLine)
        self.pen.setWidth(border_width)
        self.pen.setColor(QColor(255, 255, 255, 200))

        self.pen.setCosmetic(True)
        self.setPen(self.pen)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.pixmap_item = CircularPixmapItem(QPixmap(), self._size, self)
        self.pixmap_item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemStacksBehindParent, True)
        self.pixmap_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setZValue(MAGNIFIER_Z)

        self.setCursor(Qt.CursorShape.BlankCursor)

        self.center_temperature = None
        self.temp_unit = 'C'

    def update_size(self, new_size):
        self._size = new_size

        # Update the ellipse size
        self.setRect(-self._size / 2, -self._size / 2, self._size, self._size)
        self.pixmap_item.size = new_size
        self.pixmap_item.setRect(-new_size / 2, -new_size / 2, new_size, new_size)

    def set_pixmap(self, pixmap):
        # Reuse the child: detaching/recreating it leaves orphan pixmaps in the scene.
        self.pixmap_item.pixmap = pixmap
        self.pixmap_item.temp_unit = self.temp_unit
        self.pixmap_item.set_center_temperature(self.center_temperature)


class PhotoViewer(QGraphicsView):
    photoClicked = pyqtSignal(QPoint)
    photoChanged = pyqtSignal(bool)
    endDrawing_brush_meas = pyqtSignal(int)
    endDrawing_rect_meas = pyqtSignal(QGraphicsRectItem)
    endDrawing_point_meas = pyqtSignal(QPointF)
    endDrawing_line_meas = pyqtSignal(QGraphicsLineItem)
    endDrawing_polyline_meas = pyqtSignal(QGraphicsPathItem, list)
    endDrawing_polygon_meas = pyqtSignal(QGraphicsPathItem, list)
    polylineHint = pyqtSignal(str)
    polylineCancelled = pyqtSignal()
    toolHint = pyqtSignal(str)
    toolCancelled = pyqtSignal()
    annotationClicked = pyqtSignal(object)

    def __init__(self, parent):
        super(PhotoViewer, self).__init__(parent)
        self._zoom = 0
        self._empty = True
        self._scene = QGraphicsScene(self)
        self._photo = QGraphicsPixmapItem()
        self._scene.addItem(self._photo)
        self.setScene(self._scene)
        configure_graphics_view(self)
        self.setBackgroundBrush(QBrush(Qt.GlobalColor.transparent))

        # Set widget attributes for transparency
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self.rect_meas = False
        self.point_meas = False
        self.line_meas = False
        self.polyline_meas = False
        self.polygon_meas = False
        self._polyline_points = []
        self._polyline_item = None
        self._polyline_hover_item = None
        self._polyline_markers = []
        self._polyline_finish_pressed = False
        self.painting = False
        self.setMouseTracking(True)
        self.origin = QPoint()

        self._current_ellipse_item = None
        self._current_line_item = None
        self._current_rect_item = None
        self._current_path_item = None
        self._current_text_item = None
        self._current_path = None

        # define custom cursor
        cur_img = res.find('img/svg_icons/circle.svg')
        self.cur_pixmap = QIcon(cur_img).pixmap(QSize(12, 12))
        pixmap_scaled = self.cur_pixmap
        self.brush_cur = QCursor(pixmap_scaled)

        # measurement main color
        self.meas_color = QColor(255, 0, 0, 255)
        self.pen_meas = QPen()
        # self.pen.setStyle(Qt.DashDotLine)
        self.pen_meas.setWidth(2)
        self.pen_meas.setColor(self.meas_color)
        self.pen_meas.setCapStyle(Qt.PenCapStyle.RoundCap)
        self.pen_meas.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        self.pen_meas = make_cosmetic_pen(self.pen_meas)

        self.legendContainer = QLabel(self)
        self.legendLabel = QLabel(self)
        self.tickLabels = []  # List to store tick labels
        self.has_legend = False

        self.categories = None
        self.images = None
        self.active_image = None

        # magnifying glass
        self.right_mouse_pressed = False
        self.middle_mouse_pressed = False

        # thermal data
        self.thermal_array = []
        self.temp_unit = 'C'  # 'C' or 'F', set by main window

        # initialize magnifying glass
        self.magnifying_glass_size = 24 * screen_scaled_point_size(self.screen())
        self.magnifying_factor = 4
        self.magnifying_glass = None
        self.line_size = 3
        self._annotation_layout_pending = False
        self._annotations = []
        self._item_annotations = {}
        self.selected_annotation = None
        self.selected_annotations = []
        self.selection_items = []
        self.temperature_markers_hidden = False
        self._selection_press = None
        self._point_press_valid = False
        self.horizontalScrollBar().valueChanged.connect(self.request_annotation_layout)
        self.verticalScrollBar().valueChanged.connect(self.request_annotation_layout)


    # TEMPERATURE UNIT HELPERS
    def display_temp(self, t_celsius):
        """Convert a Celsius temperature to the current display unit."""
        if self.temp_unit == 'F':
            return t_celsius * 9.0 / 5.0 + 32.0
        return t_celsius

    def temp_unit_suffix(self):
        return '°F' if self.temp_unit == 'F' else '°C'

    # LEGEND-RELATED
    def setupLegendLabel(self, img_object, legend_type="compact"):
        # Clear existing legend and tick labels
        self.clearLegend()

        if legend_type == "compact":
            self._setupCompactLegend(img_object)
        elif legend_type == "bar":
            self._setupBarLegend(img_object)
        elif legend_type == "colorbar":
            self._setupMatplotlibLegend(img_object)
        elif legend_type == "histo":
            self._setupHistoLegend(img_object)
        else:
            print(f"Unknown legend_type: {legend_type}")

    def _setupCompactLegend(self, img_object):
        pixmap = build_compact_temperature_legend_pixmap(
            img_object,
            temp_unit=self.temp_unit,
        )
        self.legendLabel = QLabel(self)
        self.legendLabel.setPixmap(pixmap)
        self.legendLabel.setFixedSize(pixmap.size())
        self.legendLabel.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.legendLabel.setProperty("legendPlacement", "bottom-center")
        self._setCompactLegendMargin(True)
        self._positionLegendLabel()
        self.legendLabel.show()

    def _setCompactLegendMargin(self, visible):
        legend = getattr(self, "legendLabel", None)
        if legend is None or legend.property("legendPlacement") != "bottom-center":
            return
        bottom_margin = legend.height() + 14 if visible else 0
        self.setViewportMargins(0, 0, 0, bottom_margin)

    def _positionLegendLabel(self):
        legend = getattr(self, "legendLabel", None)
        if legend is None or legend.property("legendPlacement") != "bottom-center":
            return
        x = max(0, (self.width() - legend.width()) // 2)
        viewport_bottom = self.viewport().geometry().bottom() + 1
        reserved_height = max(legend.height() + 14, self.height() - viewport_bottom)
        y = viewport_bottom + max(4, (reserved_height - legend.height()) // 2)
        legend.move(x, y)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._positionLegendLabel()
        self.request_annotation_layout()

    def setupFusionLegendLabel(self, legend_params: dict):
        """Legend with full original span and fusion infill logic (main-style look)."""
        self.clearLegend()
        pixmap = build_fusion_legend_pixmap(legend_params, temp_unit=self.temp_unit, target_height=0)
        self.legendLabel = QLabel(self)
        self.legendLabel.setPixmap(pixmap)
        self.legendLabel.show()

    def _setupBarLegend(self, img_object):
        if img_object.colormap in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(256)
            custom_cmap = all_cmaps[img_object.colormap]
        else:
            custom_cmap = cm.get_cmap(img_object.colormap, 256)

        legendPixmap = self.createLegendPixmap(custom_cmap, img_object.n_colors)
        self.legendLabel = QLabel(self)
        self.legendLabel.setPixmap(legendPixmap)
        self.legendLabel.show()

        tick_interval = legendPixmap.height() / 4
        for i, temp in enumerate(self.generateTicks(img_object.tmin_shown, img_object.tmax_shown, 5)):
            tick_label = QLabel(f"{self.display_temp(temp):.2f}{self.temp_unit_suffix()}", self)
            tick_label_pos_y = (4 - i) * tick_interval
            tick_label_pos_x = legendPixmap.width() + 10
            tick_label.move(int(tick_label_pos_x), int(tick_label_pos_y))
            tick_label.setFont(annotation_font(bold=True))
            tick_label.setStyleSheet("background-color: rgba(255, 255, 255, 128);")
            tick_label.show()
            self.tickLabels.append(tick_label)

    def _setupMatplotlibLegend(self, img_object):
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib import cm
        from io import BytesIO

        tmin = img_object.tmin_shown
        tmax = img_object.tmax_shown
        n_colors = img_object.n_colors
        colormap = img_object.colormap

        # Get the colormap
        if colormap in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(n_colors)
            custom_cmap = all_cmaps[colormap]
        else:
            custom_cmap = cm.get_cmap(colormap, n_colors)

        if img_object.user_lim_col_high != 'c':
            custom_cmap.set_over(img_object.user_lim_col_high)
        if img_object.user_lim_col_low != 'c':
            custom_cmap.set_under(img_object.user_lim_col_low)

        # Dummy gradient data (internal values in °C)
        data = np.linspace(tmin, tmax, 100).reshape(10, 10)

        fig, ax = plt.subplots()
        im = ax.imshow(data, cmap=custom_cmap, vmin=tmin, vmax=tmax)

        ax.axis("off")  # Hide axes without removing

        ticks = np.linspace(tmin, tmax, 5)
        cbar = fig.colorbar(im, ticks=ticks, extend='both')
        cbar.ax.set_yticklabels([f"{self.display_temp(t):.2f}{self.temp_unit_suffix()}" for t in ticks])
        cbar.ax.tick_params(labelsize=8)

        # Add a semi-transparent rounded rectangle background
        fig.patch.set_facecolor((1, 1, 1, 0.5))

        ax.remove()

        # Save to memory buffer
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)

        image = QImage.fromData(buf.read())
        pixmap = QPixmap.fromImage(image)

        self.legendLabel = QLabel(self)
        self.legendLabel.setPixmap(pixmap)
        self.legendLabel.show()

    def _setupHistoLegend(self, img_object):
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib import cm
        from io import BytesIO

        tmin = img_object.tmin_shown
        tmax = img_object.tmax_shown
        n_colors = img_object.n_colors
        colormap = img_object.colormap

        temp_clipped = np.clip(img_object.raw_data, tmin, tmax).flatten()

        if colormap in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(n_colors)
            cmap = all_cmaps[colormap]
        else:
            cmap = cm.get_cmap(colormap, n_colors)

        # Manually calculate histogram so we can normalize counts
        counts, bin_edges = np.histogram(temp_clipped, bins=50, range=(tmin, tmax))
        counts = counts / counts.max()  # Normalize to range 0–1

        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bar_heights = bin_edges[1:] - bin_edges[:-1]

        # Plot
        fig, ax = plt.subplots(figsize=(1.2, 4), dpi=100)

        for count, center, height in zip(counts, bin_centers, bar_heights):
            norm_val = (center - tmin) / (tmax - tmin)
            norm_val = np.clip(norm_val, 0, 1)
            color = cmap(norm_val)
            ax.barh(y=center, width=count, height=height, color=color, edgecolor='none')

        # Set limits and ticks
        ax.set_xlim(0, 1)
        ax.set_ylim(tmin, tmax)

        # Show tmin and tmax labels (plus optional middle)
        ticks = np.linspace(tmin, tmax, 5)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{self.display_temp(t):.2f}{self.temp_unit_suffix()}" for t in ticks], fontsize=7)

        ax.grid(True, axis='y', linestyle='--', linewidth=0.3, alpha=0.4)
        fig.tight_layout()
        fig.patch.set_facecolor((1, 1, 1, 0.5))

        # Export to image
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)

        image = QImage.fromData(buf.read())
        pixmap = QPixmap.fromImage(image)

        self.legendLabel = QLabel(self)
        self.legendLabel.setPixmap(pixmap)
        self.legendLabel.show()

    def createLegendPixmap(self, colormap, num_colors):
        height = 300
        width = 15
        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)

        for i in range(num_colors):
            temp_fraction = i / (num_colors - 1)
            rgba = colormap(temp_fraction)
            color = QColor.fromRgbF(*rgba)
            painter.setPen(color)
            painter.setBrush(color)
            y = height - (i * (height / num_colors)) - (height / num_colors)
            painter.drawRect(0, int(y), int(width), int(height / num_colors))

        painter.end()
        return pixmap

    def generateTicks(self, min_temp, max_temp, num_ticks):
        temp_range = max_temp - min_temp
        return [min_temp + i * (temp_range / (num_ticks - 1)) for i in range(num_ticks)]

    def setupLegendContainer(self):
        self.has_legend = True
        containerWidth = 110
        containerHeight = 350
        radius = 7

        # Create a QPixmap with rounded corners
        pixmap = QPixmap(containerWidth, containerHeight)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(120, 120, 120, 75))
        painter.setPen(Qt.PenStyle.NoPen)
        rectPath = QPainterPath()
        rectPath.addRoundedRect(QRectF(0, 0, containerWidth, containerHeight), radius, radius)
        painter.drawPath(rectPath)
        painter.end()

        self.legendContainer.setPixmap(pixmap)
        self.legendContainer.setFixedSize(pixmap.size())

        self.legendContainer.move(10, 10)  # Adjust position

        print(f"Container Size: {self.legendContainer.width()}x{self.legendContainer.height()}")
        print(f"Container Position: {self.legendContainer.pos()}")

    def toggleLegendVisibility(self):
        # Toggle the visibility of the legend and tick labels
        isVisible = not self.legendLabel.isVisible()
        self.legendLabel.setVisible(isVisible)
        self._setCompactLegendMargin(isVisible)
        self._positionLegendLabel()
        # self.legendContainer.setVisible(isVisible)
        for label in self.tickLabels:
            label.setVisible(isVisible)

    def clearLegend(self):
        if self.legendLabel:
            if self.legendLabel.property("legendPlacement") == "bottom-center":
                self.setViewportMargins(0, 0, 0, 0)
            self.legendLabel.hide()
            self.legendLabel.deleteLater()
            self.legendLabel = None

        if self.legendContainer:
            self.legendContainer.hide()
            self.legendContainer.deleteLater()
            self.legendContainer = None

            # Hide and remove all tick labels
        for tick_label in self.tickLabels:
            if tick_label:
                tick_label.hide()
                tick_label.deleteLater()

        self.tickLabels.clear()

    # MEASUREMENT-RELATED
    def set_thermal_data(self, thermal_data):
        self.thermal_array = thermal_data
    def change_meas_color(self):
        self.meas_color = QColorDialog.getColor()
        self.pen_meas.setColor(self.meas_color)

    def draw_all_meas(self, meas_items):
        for item in meas_items:
            if isinstance(item, (QGraphicsLineItem, QGraphicsRectItem, QGraphicsEllipseItem, QGraphicsPathItem)):
                item.setPen(self.pen_meas)
            configure_annotation_item(item)
            self._scene.addItem(item)
        self.request_annotation_layout()

    def add_item_from_annot(self, item):
        if not isinstance(item, QGraphicsTextItem):
            item.setPen(self.pen_meas)
        configure_annotation_item(item)
        self._scene.addItem(item)
        self.request_annotation_layout()

    def request_annotation_layout(self, *_):
        if getattr(self, '_annotation_layout_pending', False):
            return
        self._annotation_layout_pending = True
        QTimer.singleShot(0, self.layout_annotations)

    def layout_annotations(self):
        self._annotation_layout_pending = False
        layout_annotation_labels(self._scene, self.viewportTransform())

    def register_annotations(self, annotations):
        self._annotations = list(annotations)
        self._item_annotations = {item: annotation for annotation in self._annotations
                                  for group in measurement_items(annotation) for item in group if item is not None}
        self.apply_annotation_visibility()

    def apply_annotation_visibility(self):
        for annotation in self._annotations:
            geometry, temperatures = measurement_items(annotation)
            visible = getattr(annotation, 'visible', True)
            for item in geometry:
                if item is not None:
                    item.setVisible(visible)
            for item in temperatures:
                if item is not None:
                    item.setVisible(visible and not self.temperature_markers_hidden)
        self.set_selected_annotations(self.selected_annotations, self.selected_annotation)
        self.request_annotation_layout()

    def set_selected_annotation(self, annotation):
        self.set_selected_annotations([] if annotation is None else [annotation], annotation)

    def set_selected_annotations(self, annotations, primary=None):
        for item in self.selection_items:
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        self.selection_items = []
        registered = {id(annotation) for annotation in self._annotations}
        self.selected_annotations = list({id(a): a for a in annotations if id(a) in registered}.values())
        self.selected_annotation = (primary if any(a is primary for a in self.selected_annotations) else
                                    next(iter(self.selected_annotations), None))
        for annotation in self.selected_annotations:
            if getattr(annotation, 'visible', True):
                self._add_selection_halo(annotation)

    def _add_selection_halo(self, annotation):
        geometry, _ = measurement_items(annotation)
        main = geometry[0]
        # A separate halo never alters stored measurement colors or exported geometry.
        for color, width, z in (('#ffffff', 7, 18), ('#00a6e8', 4, 19)):
            if isinstance(main, QGraphicsEllipseItem):
                halo = QGraphicsEllipseItem(-7, -7, 14, 14)
                halo.setPos(main.pos())
                halo.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            else:
                halo = QGraphicsPathItem(item_scene_path(main))
            pen = QPen(QColor(color), width)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            halo.setPen(pen)
            halo.setZValue(z)
            halo.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self._scene.addItem(halo)
            self.selection_items.append(halo)

    def annotation_at(self, viewport_pos):
        # Label/vertex clicks use Qt's device transform, including screen-sized text.
        for item in self.items(viewport_pos):
            annotation = self._item_annotations.get(item)
            if annotation is not None and getattr(annotation, 'visible', True):
                return annotation
        device_point = QPointF(viewport_pos)
        stroker = QPainterPathStroker()
        stroker.setWidth(14)
        rectangles = []
        for annotation in reversed(self._annotations):
            if not getattr(annotation, 'visible', True):
                continue
            geometry, _ = measurement_items(annotation)
            for item in geometry:
                if isinstance(item, QGraphicsTextItem):
                    continue
                path = item.deviceTransform(self.viewportTransform()).map(item.shape())
                if path.boundingRect().adjusted(-7, -7, 7, 7).contains(device_point):
                    if path.contains(device_point) or stroker.createStroke(path).contains(device_point):
                        return annotation
                if isinstance(item, QGraphicsRectItem) and path.boundingRect().contains(device_point):
                    rectangles.append((path.boundingRect().width() * path.boundingRect().height(), annotation))
        return min(rectangles, key=lambda pair: pair[0])[1] if rectangles else None

    @property
    def transient_annotation_items(self):
        return (self.magnifying_glass, *self.selection_items)

    def _polyline_hint(self, text):
        self.polylineHint.emit(text)  # Keep the public polyline signal for existing consumers.
        self.toolHint.emit(text)

    # IMAGE-RELATED
    def has_photo(self):
        return not self._empty

    def setPhoto(self, pixmap=None):
        # self._zoom = 0
        if pixmap and not pixmap.isNull():
            self._empty = False
            self.toggleDragMode()
            self._photo.setPixmap(pixmap)
            self.scene_image = pixmap.toImage()

            if self.magnifying_glass is None:
                self.magnifying_glass = MagnifyingGlass(self.magnifying_glass_size, border_width=self.line_size)
                self._scene.addItem(self.magnifying_glass)
            self.magnifying_glass.temp_unit = self.temp_unit
            self.magnifying_glass.center_temperature = None
            # Temporarily hide the magnifying glass to avoid rendering it
            self.magnifying_glass.hide()
            if self._zoom == 0:
                QTimer.singleShot(0, self.fitInView)
            self.request_annotation_layout()

        else:
            self._empty = True
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self._photo.setPixmap(QPixmap())
            if self.magnifying_glass is not None:
                self.magnifying_glass.hide()
            self.right_mouse_pressed = False
        # self.fitInView()
        self.photoChanged.emit(not self._empty)

    def get_current_image(self):
        return self.active_image

    # MAGNIFIER-RELATED
    def update_magnifier_wheel(self, event):
        self.update_magnifier(event.position().toPoint())

    def update_magnifier(self, viewport_pos):
        if not self.has_photo() or self.magnifying_glass is None:
            return
        scene_pos = self.mapToScene(viewport_pos)
        scale = self.transform()
        sx = max(1e-8, np.hypot(scale.m11(), scale.m12()))
        sy = max(1e-8, np.hypot(scale.m21(), scale.m22()))
        size = int(round(self.magnifying_glass_size))
        grab_width = min(self.scene_image.width(), max(1, round(size / (sx * self.magnifying_factor))))
        grab_height = min(self.scene_image.height(), max(1, round(size / (sy * self.magnifying_factor))))
        grab_x, grab_y = round(scene_pos.x() - grab_width / 2), round(scene_pos.y() - grab_height / 2)
        sub_image = self.scene_image.copy(grab_x, grab_y, grab_width, grab_height)
        magnified = QPixmap.fromImage(sub_image).scaled(size, size, Qt.AspectRatioMode.IgnoreAspectRatio,
                                                       Qt.TransformationMode.SmoothTransformation)
        temperature = None
        if isinstance(self.thermal_array, np.ndarray) and self.thermal_array.ndim == 2 and self.thermal_array.size:
            arr_h, arr_w = self.thermal_array.shape
            if 0 <= scene_pos.x() < self.scene_image.width() and 0 <= scene_pos.y() < self.scene_image.height():
                x = int(scene_pos.x() * arr_w / self.scene_image.width())
                y = int(scene_pos.y() * arr_h / self.scene_image.height())
                value = self.thermal_array[y, x]
                if np.isfinite(value):
                    temperature = float(value)
        self.magnifying_glass.center_temperature = temperature
        self.magnifying_glass.temp_unit = self.temp_unit
        self.magnifying_glass.setPos(scene_pos)
        self.magnifying_glass.update_size(size)
        self.magnifying_glass.set_pixmap(magnified)
        self.magnifying_glass.show()

    # MOUSE EVENTS
    def cancel_polyline(self):
        for item in [self._polyline_item, self._polyline_hover_item, *self._polyline_markers]:
            if item is not None and item.scene() is self._scene:
                self._scene.removeItem(item)
        self._polyline_points = []
        self._polyline_markers = []
        self._polyline_item = self._polyline_hover_item = None
        self._polyline_finish_pressed = False

    def set_measurement_mode(self, mode=None):
        """Select a single drawing tool and discard any unfinished geometry."""
        self.cancel_polyline()
        for attribute in ('_current_rect_item', '_current_line_item', '_current_path_item'):
            item = getattr(self, attribute, None)
            if item is not None and item.scene() is self._scene:
                self._scene.removeItem(item)
            setattr(self, attribute, None)
        self.rect_meas = mode == 'rect'
        self.point_meas = mode == 'point'
        self.line_meas = mode == 'line'
        self.polyline_meas = mode == 'polyline'
        self.polygon_meas = mode == 'polygon'
        self.painting = False
        self._selection_press = None
        self._point_press_valid = False
        self.right_mouse_pressed = self.middle_mouse_pressed = False
        if self.magnifying_glass is not None:
            self.magnifying_glass.hide()
        self.setDragMode(QGraphicsView.DragMode.NoDrag if mode else QGraphicsView.DragMode.ScrollHandDrag)
        self.setCursor(Qt.CursorShape.CrossCursor if mode else Qt.CursorShape.ArrowCursor)
        hints = {
            'rect': 'Rectangle: drag with the left button · Esc: cancel',
            'point': 'Spot: left-click on the thermal image · Esc: cancel',
            'line': 'Line: drag with the left button · Esc: cancel',
            'polyline': 'Polyline: left-click to add vertices · Right-click to finish (2+ points) · Backspace: undo · Esc: cancel',
            'polygon': 'Polygon: left-click to add vertices · Right-click to close (3+ points) · Backspace: undo · Esc: cancel',
            None: 'Waiting for tool selection',
        }
        if self.polyline_meas or self.polygon_meas:
            self._polyline_hint(hints[mode])
        else:
            self.toolHint.emit(hints.get(mode, hints[None]))

    def _update_polyline_preview(self, hover=None):
        if self._polyline_item is None:
            self._polyline_item = QGraphicsPathItem()
            self._polyline_item.setPen(self.pen_meas)
            self._scene.addItem(self._polyline_item)
            self._polyline_hover_item = QGraphicsPathItem()
            pen = QPen(self.pen_meas)
            pen.setStyle(Qt.PenStyle.DashLine)
            self._polyline_hover_item.setPen(pen)
            self._scene.addItem(self._polyline_hover_item)
        path = QPainterPath()
        if self._polyline_points:
            path.moveTo(self._polyline_points[0])
            for point in self._polyline_points[1:]:
                path.lineTo(point)
            if self.polygon_meas and len(self._polyline_points) >= 3:
                path.closeSubpath()
        self._polyline_item.setPath(path)
        fill = QColor(self.pen_meas.color())
        fill.setAlpha(24)
        self._polyline_item.setBrush(QBrush(fill) if self.polygon_meas else QBrush(Qt.BrushStyle.NoBrush))
        for item in self._polyline_markers:
            self._scene.removeItem(item)
        self._polyline_markers = []
        for number, point in enumerate(self._polyline_points, 1):
            circle = QGraphicsEllipseItem(-4, -4, 8, 8)
            circle.setPos(point)
            circle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            circle.setPen(self.pen_meas)
            circle.setBrush(QColor('white'))
            label = AnnotationLabel(f'P{number}', point, vertex=True)
            for item in (circle, label):
                self._scene.addItem(item)
                self._polyline_markers.append(item)
        if hover is not None and self._polyline_points:
            self._update_vertex_hover(hover)
        else:
            self._polyline_hover_item.hide()
        self.request_annotation_layout()

    def _update_vertex_hover(self, hover):
        path = QPainterPath(self._polyline_points[-1])
        path.lineTo(hover)
        if self.polygon_meas and len(self._polyline_points) >= 2:
            path.lineTo(self._polyline_points[0])
        self._polyline_hover_item.setPath(path)
        self._polyline_hover_item.show()

    def _vertex_hint(self):
        label = 'Polygon' if self.polygon_meas else 'Polyline'
        finish = 'close' if self.polygon_meas else 'finish'
        return f'{label}: {len(self._polyline_points)} vertices · Right-click to {finish} · Backspace: undo · Esc: cancel'

    def _finish_polyline(self):
        polygon = self.polygon_meas
        minimum = 3 if polygon else 2
        if len(self._polyline_points) < minimum:
            label = 'Polygon' if polygon else 'Polyline'
            self._polyline_hint(f'{label} needs at least {minimum} different vertices. Left-click to add more points.')
            return
        item, points = self._polyline_item, list(self._polyline_points)
        if polygon:
            from tools.polygon_geometry import validate_polygon
            try:
                points = [QPointF(*point) for point in validate_polygon([[point.x(), point.y()] for point in points])]
            except ValueError as exc:
                self._polyline_hint(f'Polygon: {exc}')
                return
            path = QPainterPath(points[0])
            for point in points[1:]:
                path.lineTo(point)
            path.closeSubpath()
            item.setPath(path)
            item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._polyline_item = None  # The completed path now belongs to the annotation.
        self.cancel_polyline()
        self.set_measurement_mode(None)
        if polygon:
            self.endDrawing_polygon_meas.emit(item, points)
        else:
            self.endDrawing_polyline_meas.emit(item, points)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and any((self.rect_meas, self.point_meas, self.line_meas, self.polyline_meas, self.polygon_meas)):
            was_polyline = self.polyline_meas
            self.set_measurement_mode(None)
            if was_polyline:
                self.polylineCancelled.emit()
            self.toolCancelled.emit()
            event.accept()
            return
        if self.polyline_meas or self.polygon_meas:
            if event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
                if self._polyline_points:
                    self._polyline_points.pop()
                    self._update_polyline_preview()
                self._polyline_hint(self._vertex_hint())
                event.accept()
                return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        if event.angleDelta().y() == 0:
            event.ignore()
            return
        if self.right_mouse_pressed:
            factor = 1.25 if event.angleDelta().y() > 0 else .8
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.magnifying_glass_size = max(160, min(600, self.magnifying_glass_size * factor))
                self.update_magnifier_wheel(event)
            elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.magnifying_factor = max(1, min(64, self.magnifying_factor * factor))
                self.update_magnifier_wheel(event)
            event.accept()
        elif self.has_photo():
            if event.angleDelta().y() > 0:
                factor = 1.25
                self._zoom += 1
            else:
                factor = 0.8
                self._zoom -= 1
            if self._zoom > 0:
                self.scale(factor, factor)
            elif self._zoom == 0:
                self.fitInView()
            else:
                self._zoom = 0
            self.request_annotation_layout()

    def mousePressEvent(self, event):
        if (self.polyline_meas or self.polygon_meas) and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            if event.button() == Qt.MouseButton.RightButton:
                self._polyline_finish_pressed = True
            else:
                point = self.mapToScene(event.pos())
                if (self.has_photo() and 0 <= point.x() < self._photo.pixmap().width()
                        and 0 <= point.y() < self._photo.pixmap().height()):
                    if not self._polyline_points or QLineF(self._polyline_points[-1], point).length() > 1e-4:
                        self._polyline_points.append(point)
                        self._update_polyline_preview()
                        self._polyline_hint(self._vertex_hint())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.pos())
            if any((self.rect_meas, self.line_meas, self.point_meas)) and not self._photo.boundingRect().contains(point):
                event.accept()
                return
            if self.rect_meas:
                self._current_rect_item = QGraphicsRectItem()
                # self._current_rect_item.setFlag(QGraphicsItem.ItemIsSelectable)
                self._current_rect_item.setPen(self.pen_meas)

                self._scene.addItem(self._current_rect_item)
                self.origin = self.mapToScene(event.pos())
                r = QRectF(self.origin, self.origin)
                self._current_rect_item.setRect(r)

            elif self.line_meas:
                self._current_line_item = QGraphicsLineItem()
                self._current_line_item.setPen(self.pen_meas)

                self._scene.addItem(self._current_line_item)
                self.origin = self.mapToScene(event.pos())

                self._current_line_item.setLine(QLineF(self.origin, self.origin))

            elif self.point_meas:
                self.origin = self.mapToScene(event.pos())
                self._point_press_valid = True

            else:
                self._selection_press = QPoint(event.pos())
                if self._photo.isUnderMouse():
                    self.photoClicked.emit(self.mapToScene(event.pos()).toPoint())
        elif event.button() == Qt.MouseButton.RightButton:
            if self.has_photo():
                self.right_mouse_pressed = True
                # Hide the cursor when the magnifying glass is active
                self.setCursor(Qt.CursorShape.BlankCursor)
                self.update_magnifier(event.pos())

        elif event.button() == Qt.MouseButton.MiddleButton:
            self.middle_mouse_pressed = True
            self._lastMousePosition = event.pos()

        super(PhotoViewer, self).mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.middle_mouse_pressed:
            delta = event.pos() - self._lastMousePosition
            self._lastMousePosition = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())

        elif self.right_mouse_pressed:
            self.setCursor(Qt.CursorShape.BlankCursor)
            self.update_magnifier(event.pos())

        elif self.polyline_meas or self.polygon_meas:
            point = self.mapToScene(event.pos())
            if self._polyline_item is not None:
                self._polyline_hover_item.setVisible(bool(self._polyline_points)
                                                     and 0 <= point.x() < self._photo.pixmap().width()
                                                     and 0 <= point.y() < self._photo.pixmap().height())
                if self._polyline_points:
                    if self._polyline_hover_item.isVisible():
                        self._update_vertex_hover(point)

        elif self.rect_meas:
            if self._current_rect_item is not None:
                new_coord = self.mapToScene(event.pos())
                r = QRectF(self.origin, new_coord)
                self._current_rect_item.setRect(r)
        elif self.line_meas:
            if self._current_line_item is not None:
                self.new_coord = self.mapToScene(event.pos())
                self._current_line_item.setLine(QLineF(self.origin, self.new_coord))


        elif self.painting:
            if self._current_path_item is not None:
                new_coord = self.mapToScene(event.pos())
                self._current_path.lineTo(new_coord)
                self._current_path_item.setPath(self._current_path)

        super(PhotoViewer, self).mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and (
                (self.rect_meas and self._current_rect_item is None) or
                (self.line_meas and self._current_line_item is None)):
            # A press outside the image does not silently deactivate the tool.
            event.accept()
            return
        if (self.polyline_meas or self.polygon_meas) and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            if event.button() == Qt.MouseButton.RightButton and self._polyline_finish_pressed:
                self._polyline_finish_pressed = False
                self._finish_polyline()
            event.accept()
            return
        if self.rect_meas and event.button() == Qt.MouseButton.LeftButton:
            self.rect_meas = False
            self.origin = QPoint()
            if self._current_rect_item is not None:
                # emit signal (end of measure)
                item, self._current_rect_item = self._current_rect_item, None
                if item.rect().normalized().width() > 0 and item.rect().normalized().height() > 0:
                    self.set_measurement_mode(None)
                    self.endDrawing_rect_meas.emit(item)
                else:
                    self._scene.removeItem(item)
                    self.set_measurement_mode(None)
                    self.toolCancelled.emit()
            self._current_rect_item = None
            self.toggleDragMode()

        elif self.line_meas and event.button() == Qt.MouseButton.LeftButton:
            self.line_meas = False

            if self._current_line_item is not None:
                # save measurement to image metadata

                # emit signal (end of measure)
                item, self._current_line_item = self._current_line_item, None
                if item.line().length() > 0:
                    self.set_measurement_mode(None)
                    self.endDrawing_line_meas.emit(item)
                else:
                    self._scene.removeItem(item)
                    self.set_measurement_mode(None)
                    self.toolCancelled.emit()

            self.origin = QPoint()
            self._current_line_item = None
            self.toggleDragMode()

        elif self.point_meas and event.button() == Qt.MouseButton.LeftButton:
            if not self._point_press_valid:
                event.accept()
                return
            # emit signal (end of measure)
            point = QPointF(self.origin)
            self.set_measurement_mode(None)
            self.endDrawing_point_meas.emit(point)

            self._current_ellipse_item = None
            self.toggleDragMode()
            self.origin = QPoint()

            self.point_meas = False

        elif event.button() == Qt.MouseButton.RightButton:
            # Reset the right mouse button state
            self.right_mouse_pressed = False
            # Hide the magnifying glass when right mouse button is released
            if self.magnifying_glass:
                self.magnifying_glass.hide()
            # Restore the cursor when the magnifying glass is deactivated
            self.setCursor(Qt.CursorShape.ArrowCursor)

        elif event.button() == Qt.MouseButton.MiddleButton:
            self.middle_mouse_pressed = False

        selection_press, self._selection_press = self._selection_press, None
        super(PhotoViewer, self).mouseReleaseEvent(event)
        if (event.button() == Qt.MouseButton.LeftButton and selection_press is not None
                and (event.pos() - selection_press).manhattanLength() <= 5):
            self.annotationClicked.emit(self.annotation_at(event.pos()))

    # MISC
    def toggleDragMode(self):
        drawing = any((self.rect_meas, self.point_meas, self.line_meas, self.polyline_meas, self.polygon_meas, self.painting))
        self.setDragMode(QGraphicsView.DragMode.NoDrag if drawing else QGraphicsView.DragMode.ScrollHandDrag)

    def showEvent(self, event):
        if self._zoom == 0:
            self.fitInView()
        super(PhotoViewer, self).showEvent(event)

    def fitInView(self, scale=True):
        rect = QRectF(self._photo.pixmap().rect())
        # A restored dock layout can briefly leave a hidden viewport at zero
        # size. Never install a singular transform; show/resize will fit later.
        if not rect.isNull() and self.viewport().width() > 1 and self.viewport().height() > 1:
            self.setSceneRect(rect)
            if self.has_photo():
                unity = self.transform().mapRect(QRectF(0, 0, 1, 1))
                if unity.width() <= 0 or unity.height() <= 0:
                    self.resetTransform()
                    unity = self.transform().mapRect(QRectF(0, 0, 1, 1))
                self.scale(1 / unity.width(), 1 / unity.height())
                viewrect = self.viewport().rect()
                scenerect = self.transform().mapRect(rect)
                factor = min(viewrect.width() / scenerect.width(),
                             viewrect.height() / scenerect.height())
                self.scale(factor, factor)
            self._zoom = 0
            self.request_annotation_layout()

    def clean_scene(self):
        self.set_selected_annotation(None)
        self._annotations = []
        self._item_annotations = {}
        if any((self.rect_meas, self.point_meas, self.line_meas, self.polyline_meas, self.polygon_meas)):
            self.set_measurement_mode(None)
            self.toolCancelled.emit()
        else:
            self.cancel_polyline()
        for item in self._scene.items():
            # Keep the lens and its reusable image child together.
            if (isinstance(item, MagnifyingGlass) or
                    (self.magnifying_glass is not None and item.parentItem() is self.magnifying_glass)):
                continue

            if isinstance(item, QGraphicsPathItem):
                self._scene.removeItem(item)
            elif isinstance(item, QGraphicsRectItem):
                self._scene.removeItem(item)
            elif isinstance(item, QGraphicsEllipseItem):
                self._scene.removeItem(item)
            elif isinstance(item, QGraphicsTextItem):
                self._scene.removeItem(item)
            elif isinstance(item, QGraphicsLineItem):
                self._scene.removeItem(item)

    def clean_complete(self):
        self.set_measurement_mode(None)
        self.clean_scene()
        if self.magnifying_glass is not None:
            self._scene.removeItem(self.magnifying_glass)
        self._scene = QGraphicsScene(self)
        self._photo = QGraphicsPixmapItem()
        self._scene.addItem(self._photo)
        if self.magnifying_glass is not None:
            self._scene.addItem(self.magnifying_glass)
        self.setScene(self._scene)
        self._empty = True
        self._zoom = 0
        self.scene_image = QImage()
        self.photoChanged.emit(False)
