"""Thermogram graphical interface module."""
# Standard library imports
import json
import logging
import os
import sys
import traceback
from shutil import copyfile

# Third-party imports
import cv2
from matplotlib import cm
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
import qimage2ndarray

# PyQt6 imports
from PyQt6 import QtCore, QtGui, QtWidgets  # Changed from PySide6
from PyQt6.QtCore import *
from PyQt6.QtGui import *
from PyQt6.QtWidgets import *
from PyQt6.uic import loadUi  # PyQt6 has uic to load UI files

# Custom library imports
from utils.config import config
from gui import widgets as wid
import resources as res
from tools import thermal_tools as tt
from tools import ai_tools as ai
from utils.ui import ImageGraphicsView, configure_annotation_item, make_cosmetic_pen, InfoTipButton
from scipy.ndimage import maximum_filter, minimum_filter, zoom

try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView
except Exception:
    QWebEngineView = None

try:
    import folium
except Exception:
    folium = None

# basic logger functionality
log = logging.getLogger(__name__)
handler = logging.StreamHandler(stream=sys.stdout)
log.addHandler(handler)

CLASS_COLORS = {
    0: QColor(255, 0, 0),  # Red for class 0
    1: QColor(0, 255, 0),  # Green for class 1
    2: QColor(0, 0, 255),  # Blue for class 2
    3: QColor(255, 255, 0),  # Yellow for class 3
    4: QColor(255, 0, 255),  # Magenta for class 4
    # Add more colors as needed for additional classes
}


def show_exception_box(log_msg):
    """Checks if a QApplication instance is available and shows a messagebox with the exception message.
    If unavailable (non-console application), log an additional notice.
    """
    if QtWidgets.QApplication.instance() is not None:
        errorbox = QtWidgets.QMessageBox()
        errorbox.setText("Oops. An unexpected error occured:\n{0}".format(log_msg))
        errorbox.exec()
    else:
        log.debug("No QApplication instance available.")


class UncaughtHook(QtCore.QObject):
    _exception_caught = QtCore.pyqtSignal(object)

    def __init__(self, *args, **kwargs):
        super(UncaughtHook, self).__init__(*args, **kwargs)

        # this registers the exception_hook() function as hook with the Python interpreter
        sys.excepthook = self.exception_hook

        # connect signal to execute the message box function always on main thread
        self._exception_caught.connect(show_exception_box)

    def exception_hook(self, exc_type, exc_value, exc_traceback):
        """Function handling uncaught exceptions.
        It is triggered each time an uncaught exception occurs.
        """
        if issubclass(exc_type, KeyboardInterrupt):
            # ignore keyboard interrupt to support console applications
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
        else:
            exc_info = (exc_type, exc_value, exc_traceback)
            log_msg = '\n'.join([''.join(traceback.format_tb(exc_traceback)),
                                 '{0}: {1}'.format(exc_type.__name__, exc_value)])
            log.critical("Uncaught exception:\n {0}".format(log_msg), exc_info=exc_info)

            # trigger message box show
            self._exception_caught.emit(log_msg)


# create a global instance of our class to register the hook
qt_exception_hook = UncaughtHook()


class AboutDialog(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()

        self.setWindowTitle('What is this app about?')
        self.setFixedSize(300, 300)
        self.layout = QtWidgets.QVBoxLayout()

        about_text = QtWidgets.QLabel(
            'The Thermogram app was made to simplify the analysis of thermal images. Any question/remark: samuel.dubois@buildwise.be')
        about_text.setWordWrap(True)

        logos1 = QtWidgets.QLabel()
        pixmap = QtGui.QPixmap(res.find('img/logo_buildwise2.png'))
        w = self.width()
        pixmap = pixmap.scaledToWidth(100, QtCore.Qt.TransformationMode.SmoothTransformation)
        logos1.setPixmap(pixmap)

        self.layout.addWidget(about_text)
        self.layout.addWidget(logos1, alignment=QtCore.Qt.AlignmentFlag.AlignCenter)

        self.setLayout(self.layout)


class MapDialog(QDialog):
    def __init__(self, parent=None, points=None):
        super().__init__(parent)
        self.setWindowTitle("Flight Map")
        self.setMinimumSize(900, 600)

        self.points = list(points or [])

        layout = QVBoxLayout(self)

        if QWebEngineView is None:
            layout.addWidget(QLabel(
                "PyQt6-WebEngine is not available.\n\n"
                "Install it to enable the Cesium map view:\n"
                "pip install PyQt6-WebEngine\n"
            ))
            return

        if folium is None:
            layout.addWidget(QLabel(
                "Folium is not available.\n\n"
                "Install it to enable the map view:\n"
                "pip install folium\n"
            ))
            return

        self.web = QWebEngineView(self)
        layout.addWidget(self.web)

        html = self._build_html(self.points)
        self.web.setHtml(html)

    def _build_html(self, points):
        valid = []
        for p in (points or []):
            try:
                lat = float(p.get("lat"))
                lon = float(p.get("lon"))
            except Exception:
                continue
            valid.append((lat, lon, p))

        if valid:
            lat0 = sum(v[0] for v in valid) / len(valid)
            lon0 = sum(v[1] for v in valid) / len(valid)
            m = folium.Map(location=[lat0, lon0], zoom_start=16, control_scale=True)
        else:
            m = folium.Map(location=[0, 0], zoom_start=2, control_scale=True)

        for lat, lon, p in valid:
            label = p.get("name")
            if not label:
                idx = p.get("idx")
                label = str(idx) if idx is not None else "Image"

            folium.Marker(
                location=[lat, lon],
                popup=label,
                tooltip=label,
                icon=folium.Icon(icon="camera", prefix="fa"),
            ).add_to(m)

        if len(valid) >= 2:
            lats = [v[0] for v in valid]
            lons = [v[1] for v in valid]
            m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])

        return m.get_root().render()


class CustomGraphicsItem(QGraphicsItem):
    def __init__(self, pixmap, target_size=None, parent=None):
        super().__init__(parent)
        self.pixmap = pixmap
        self.opacity = 1.0
        self.composition_mode = QtGui.QPainter.CompositionMode.CompositionMode_SourceOver
        self.target_size = target_size

        if self.target_size:
            self.pixmap = self.pixmap.scaled(self.target_size, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                             QtCore.Qt.TransformationMode.SmoothTransformation)

    def boundingRect(self):
        return QRectF(self.pixmap.rect())

    def paint(self, painter, option, widget=None):
        painter.setOpacity(self.opacity)
        painter.setCompositionMode(self.composition_mode)
        painter.drawPixmap(0, 0, self.pixmap)

    def setPixmap(self, pixmap, rescale=True):
        self.pixmap = pixmap
        if rescale:
            self.pixmap = self.pixmap.scaled(self.target_size, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                                             QtCore.Qt.TransformationMode.SmoothTransformation)
        self.update()


class FusionGraphicsView(ImageGraphicsView):
    """Graphics view for fusion preview with wheel zoom and right-drag pan."""

    def __init__(self, parent=None):
        super().__init__(
            parent,
            pan_buttons=(QtCore.Qt.MouseButton.RightButton,),
            auto_fit=True,
            zoom_factor=1.2,
        )
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setAutoFillBackground(True)
        self.viewport().setAutoFillBackground(True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)

    def set_background_color(self, color: QColor):
        """Use a stable solid background color (prevents white resize artifacts)."""
        self.setBackgroundBrush(QBrush(color))
        palette = self.viewport().palette()
        palette.setColor(QPalette.ColorRole.Window, color)
        self.viewport().setPalette(palette)
        css = f"background-color: rgb({color.red()}, {color.green()}, {color.blue()}); border: none;"
        self.viewport().setStyleSheet(css)

    def reset_to_fit(self):
        self.fit_scene()


class FusionTempScaleWidget(QWidget):
    """Horizontal temperature scale with palette markers and ticks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.axis_min = 0.0
        self.axis_max = 1.0
        self.map_min = 0.0
        self.map_max = 1.0
        self.colormap_name = 'inferno'
        self.n_colors = 256
        self.setMinimumSize(420, 96)
        self.setAutoFillBackground(True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

    def set_scale_data(self, axis_min, axis_max, map_min, map_max, colormap_name, n_colors):
        self.axis_min = float(axis_min)
        self.axis_max = float(axis_max)
        self.map_min = float(map_min)
        self.map_max = float(map_max)
        self.colormap_name = str(colormap_name)
        self.n_colors = int(max(2, n_colors))
        self.update()

    def _get_colormap(self):
        if self.colormap_name in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(self.n_colors)
            return all_cmaps[self.colormap_name]
        return cm.get_cmap(self.colormap_name, self.n_colors)

    def _temp_to_x(self, t, bar_left, bar_width):
        span = max(1e-9, self.axis_max - self.axis_min)
        ratio = (t - self.axis_min) / span
        ratio = max(0.0, min(1.0, ratio))
        return int(round(bar_left + ratio * bar_width))

    @staticmethod
    def _nice_step(span, target_ticks=6):
        if span <= 0:
            return 1.0
        rough = span / max(1, target_ticks)
        mag = 10 ** np.floor(np.log10(rough))
        norm = rough / mag
        if norm < 1.5:
            step = 1.0
        elif norm < 3.0:
            step = 2.0
        elif norm < 7.0:
            step = 5.0
        else:
            step = 10.0
        return step * mag

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Always paint full widget background to avoid tiny stale artifacts.
        bg = self.palette().color(QPalette.ColorRole.Window)
        painter.fillRect(self.rect(), bg)

        rect = self.rect().adjusted(6, 6, -6, -6)
        bar_w = max(80, rect.width() - 34)
        bar_h = 20
        bar_x = rect.left() + 12
        bar_y = rect.top() + 24
        bar_rect = QRect(bar_x, bar_y, bar_w, bar_h)

        if self.axis_max <= self.axis_min:
            painter.fillRect(bar_rect, QColor(160, 160, 160))
            return

        cmap = self._get_colormap()
        map_span = max(1e-9, self.map_max - self.map_min)
        # Draw a fixed-axis scale, with color mapped via palette limits.
        for i in range(bar_w):
            axis_ratio = i / max(1, bar_w - 1)
            temp = self.axis_min + axis_ratio * (self.axis_max - self.axis_min)
            palette_ratio = (temp - self.map_min) / map_span
            palette_ratio = max(0.0, min(1.0, palette_ratio))
            rgba = cmap(palette_ratio)
            col = QColor(
                int(rgba[0] * 255),
                int(rgba[1] * 255),
                int(rgba[2] * 255),
            )
            painter.setPen(col)
            painter.drawLine(bar_x + i, bar_y, bar_x + i, bar_y + bar_h - 1)

        painter.setPen(QPen(QColor(30, 30, 30), 1))
        painter.drawRect(bar_rect)

        # Palette limit handles on the fixed axis.
        map_min_clamped = max(self.axis_min, min(self.axis_max, self.map_min))
        map_max_clamped = max(self.axis_min, min(self.axis_max, self.map_max))
        if map_max_clamped < map_min_clamped:
            map_min_clamped, map_max_clamped = map_max_clamped, map_min_clamped
        x_map_min = self._temp_to_x(map_min_clamped, bar_x, bar_w)
        x_map_max = self._temp_to_x(map_max_clamped, bar_x, bar_w)

        # Quantized tick intervals on the right side.
        span = self.axis_max - self.axis_min
        step = self._nice_step(span, target_ticks=6)
        start = np.ceil(self.axis_min / step) * step
        ticks = []
        t = start
        while t <= self.axis_max + 1e-9:
            ticks.append(float(t))
            t += step

        tick_pen = QPen(QColor(20, 20, 20), 1)
        painter.setPen(tick_pen)
        tick_y0 = bar_y + bar_h + 2
        tick_y1 = tick_y0 + 6
        for t in ticks:
            x = self._temp_to_x(t, bar_x, bar_w)
            painter.drawLine(x, tick_y0, x, tick_y1)
            txt = f"{t:.2f}"
            tw = painter.fontMetrics().horizontalAdvance(txt)
            painter.drawText(x - tw // 2, tick_y1 + 14, txt)

        # Triangular handles for palette min/max.
        tri_brush = QBrush(QColor(0, 0, 0))
        painter.setBrush(tri_brush)
        painter.setPen(Qt.PenStyle.NoPen)
        tri_size = 8
        tri_min = QPolygon([
            QPoint(x_map_min, bar_y - 1),
            QPoint(x_map_min - tri_size // 2, bar_y - tri_size),
            QPoint(x_map_min + tri_size // 2, bar_y - tri_size),
        ])
        tri_max = QPolygon([
            QPoint(x_map_max, bar_y - 1),
            QPoint(x_map_max - tri_size // 2, bar_y - tri_size),
            QPoint(x_map_max + tri_size // 2, bar_y - tri_size),
        ])
        painter.drawPolygon(tri_min)
        painter.drawPolygon(tri_max)

        # Labels for current ranges.
        painter.setPen(QPen(QColor(20, 20, 20), 1))
        min_label = f"Palette min {map_min_clamped:.2f} C"
        max_label = f"Palette max {map_max_clamped:.2f} C"
        min_w = painter.fontMetrics().horizontalAdvance(min_label)
        max_w = painter.fontMetrics().horizontalAdvance(max_label)
        min_x = max(rect.left(), min(rect.right() - min_w, x_map_min - min_w // 2))
        max_x = max(rect.left(), min(rect.right() - max_w, x_map_max - max_w // 2))
        labels_y = rect.top() + 16
        painter.drawText(max_x, labels_y, max_label)
        painter.drawText(min_x, labels_y, min_label)

        temp_label = "Temperature (C)"
        temp_w = painter.fontMetrics().horizontalAdvance(temp_label)
        painter.drawText(bar_x + (bar_w - temp_w) // 2, tick_y1 + 30, temp_label)


class HotSpotDialog(QDialog):
    spot_exported = pyqtSignal(list)  # list of QPointF
    def __init__(self, thermal_image, raw_data, parent=None, *, temp_unit='C'):
        super().__init__(parent)
        self.temp_unit = temp_unit
        self.raw_data = raw_data  # Store the raw temperature data (NumPy array)
        self.thermal_image = thermal_image  # Path or QImage to the thermal JPEG
        self.normalized_data = self.normalize_data(self.raw_data)  # Normalize raw data to [0, 255]
        self.prominence = 80  # Default prominence factor (relative to 0-255 scale)
        self.structure_size = 35  # Default structure size
        self.show_labels = True  # Show temperature labels by default
        self.exclude_edges = False  # Whether to exclude maxima and minima at the edges
        self.selection_mode = 'both'  # Default is to show both maxima and minima

        # List to keep track of spot measurements (both maxima and minima)
        self.spot_measurements = []

        # pen
        self.pen = QPen()
        # self.pen.setStyle(Qt.DashDotLine)
        self.pen.setWidth(2)
        self.pen = make_cosmetic_pen(self.pen)

        # Layout setup
        self.setWindowTitle("Detect Temperature Hot Spots")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        screen = self.screen().availableGeometry()
        self.resize(min(1060, int(screen.width() * .94)), min(800, int(screen.height() * .9)))
        self.layout = QVBoxLayout()

        # Create a QGraphicsView to show the thermal image
        self.graphics_view = ImageGraphicsView(
            pan_buttons=(Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton),
            bound_annotation_labels=True,
        )
        self.scene = QGraphicsScene(self)
        self.graphics_view.setScene(self.scene)
        self.layout.addWidget(self.graphics_view, 1)



        # Display the image
        self.display_image()

        # Slider to adjust the prominence factor
        self.slider_label = QLabel("Prominence Factor: 80")
        self.layout.addWidget(self.slider_label)

        self.prominence_slider = QSlider(Qt.Orientation.Horizontal)
        self.prominence_slider.setMinimum(1)
        self.prominence_slider.setMaximum(255)  # Adjust as needed
        self.prominence_slider.setValue(80)
        self.prominence_slider.valueChanged.connect(self.update_prominence)
        self.layout.addWidget(self.prominence_slider)

        # Slider to adjust the structure size
        self.structure_slider_label = QLabel("Structure Size: 35")
        self.layout.addWidget(self.structure_slider_label)

        self.structure_slider = QSlider(Qt.Orientation.Horizontal)
        self.structure_slider.setMinimum(5)
        self.structure_slider.setMaximum(100)  # Structure size from 1 to 10
        self.structure_slider.setValue(35)
        self.structure_slider.valueChanged.connect(self.update_structure_size)
        self.layout.addWidget(self.structure_slider)

        # ComboBox to choose between maxima, minima, or both
        self.combo_box_label = QLabel("Show:")
        self.layout.addWidget(self.combo_box_label)

        self.combo_box = QComboBox()
        self.combo_box.addItem("Both")
        self.combo_box.addItem("Only Maxima")
        self.combo_box.addItem("Only Minima")
        self.combo_box.currentTextChanged.connect(self.update_selection_mode)
        self.layout.addWidget(self.combo_box)

        # Checkbox to toggle temperature labels
        self.show_labels_checkbox = QCheckBox("Show Temperature Labels")
        self.show_labels_checkbox.setChecked(True)  # Default is checked
        self.show_labels_checkbox.stateChanged.connect(self.toggle_labels)
        self.layout.addWidget(self.show_labels_checkbox)

        # Checkbox for excluding edge maxima and minima
        self.exclude_edges_checkbox = QCheckBox("Exclude Edge Maxima and Minima")
        self.exclude_edges_checkbox.setChecked(False)
        self.exclude_edges_checkbox.stateChanged.connect(self.toggle_edge_exclusion)
        self.layout.addWidget(self.exclude_edges_checkbox)

        # Export all spots button
        self.export_button = QPushButton("Export All Measurements")
        self.export_button.clicked.connect(self.export_all_measurements)
        self.layout.addWidget(self.export_button)

        self.setLayout(self.layout)

    def normalize_data(self, raw_data):
        """Normalize the raw temperature data to the 0-255 range."""
        values = np.asarray(raw_data, dtype=np.float32)
        valid = np.isfinite(values)
        if not valid.any():
            raise ValueError('No valid temperature pixels to analyze')
        min_val, max_val = float(values[valid].min()), float(values[valid].max())
        normalized = 255 * (values - min_val) / max(max_val - min_val, 1e-6)
        return np.where(valid, normalized, np.nan)

    def display_image(self):
        # Convert thermal_image to a QPixmap and display it in the QGraphicsView
        if isinstance(self.thermal_image, str):  # If it's a path, load the image
            image = QImage(self.thermal_image)
        elif isinstance(self.thermal_image, QImage):
            image = self.thermal_image
        else:
            raise ValueError("Invalid thermal image format")

        pixmap = QPixmap.fromImage(image)
        if pixmap.isNull():
            raise ValueError('Could not load the thermal preview')
        raw_height, raw_width = self.raw_data.shape[:2]
        self._preview_scale = (pixmap.width() / raw_width, pixmap.height() / raw_height)
        self.pixmap_item = QGraphicsPixmapItem(pixmap)
        self.scene.addItem(self.pixmap_item)  # Add the pixmap to the scene
        self.scene.setSceneRect(QRectF(pixmap.rect()))

        # Detect local maxima and minima and display them on the image
        self.detect_hotspots()
        self.graphics_view.mark_content_changed()

    def update_prominence(self):
        # Update prominence factor and refresh hot spot detection
        self.prominence = self.prominence_slider.value()
        self.slider_label.setText(f"Prominence Factor: {self.prominence}")
        self.detect_hotspots()

    def update_structure_size(self):
        # Update structure size and refresh hot spot detection
        self.structure_size = self.structure_slider.value()
        self.structure_slider_label.setText(f"Structure Size: {self.structure_size}")
        self.detect_hotspots()

    def update_selection_mode(self, mode):
        """Update whether to show maxima, minima, or both."""
        if mode == "Only Maxima":
            self.selection_mode = 'maxima'
        elif mode == "Only Minima":
            self.selection_mode = 'minima'
        else:
            self.selection_mode = 'both'
        self.detect_hotspots()

    def toggle_labels(self):
        # Toggle visibility of temperature labels
        self.show_labels = self.show_labels_checkbox.isChecked()
        for spot in self.spot_measurements:
            if spot.text_item:
                spot.text_item.setVisible(self.show_labels)
        self.graphics_view.request_annotation_layout()

    def toggle_edge_exclusion(self):
        # Toggle exclusion of edge maxima and minima
        self.exclude_edges = self.exclude_edges_checkbox.isChecked()
        self.detect_hotspots()

    def detect_hotspots(self):
        # Clear previous spots from the scene
        self.clear_spot_measurements()

        # Create a square structure based on the current structure size
        structure = np.ones((self.structure_size, self.structure_size), dtype=bool)

        # Detect local maxima
        valid = np.isfinite(self.normalized_data)
        local_max = valid & (self.normalized_data == maximum_filter(
            np.where(valid, self.normalized_data, -np.inf), footprint=structure))

        # Detect local minima (inverted maxima detection)
        local_min = valid & (self.normalized_data == minimum_filter(
            np.where(valid, self.normalized_data, np.inf), footprint=structure))

        # Exclude maxima and minima near the edges if requested
        if self.exclude_edges:
            local_max[0, :] = False
            local_max[-1, :] = False
            local_max[:, 0] = False
            local_max[:, -1] = False

            local_min[0, :] = False
            local_min[-1, :] = False
            local_min[:, 0] = False
            local_min[:, -1] = False

        # Get indices of the detected local maxima
        maxima_indices = np.argwhere(local_max)

        # Get indices of the detected local minima
        minima_indices = np.argwhere(local_min)

        # Filter maxima and minima based on prominence
        filtered_maxima = self.filter_by_prominence(maxima_indices, is_maxima=True)
        filtered_minima = self.filter_by_prominence(minima_indices, is_maxima=False)

        # Based on the selection mode, display only maxima, only minima, or both
        if self.selection_mode in ['maxima', 'both']:
            # Add markers for the filtered maxima (red)
            for maximum in filtered_maxima:
                x, y = maximum
                self.add_spot(x, y, color=Qt.GlobalColor.red)

        if self.selection_mode in ['minima', 'both']:
            # Add markers for the filtered minima (blue)
            for minimum in filtered_minima:
                x, y = minimum
                self.add_spot(x, y, color=Qt.GlobalColor.blue)
        self.graphics_view.request_annotation_layout()

    def filter_by_prominence(self, extrema_indices, is_maxima=True):
        """Filter detected maxima or minima based on the prominence value."""
        filtered_extrema = []
        for point in extrema_indices:
            x, y = point
            point_value = self.normalized_data[x, y]

            # Get the neighborhood around the point based on structure size
            min_surrounding_value, max_surrounding_value = self.get_surrounding_extrema(x, y, self.structure_size)

            # Calculate prominence
            if is_maxima:
                prominence = point_value - min_surrounding_value  # Prominence for maxima
            else:
                prominence = max_surrounding_value - point_value  # Prominence for minima

            if prominence >= self.prominence:
                filtered_extrema.append(point)

        return filtered_extrema

    def get_surrounding_extrema(self, x, y, structure_size):
        """Calculate the minimum and maximum values around a point based on the structure size."""
        x0, y0 = max(0, x - structure_size), max(0, y - structure_size)
        region = self.normalized_data[x0:min(self.raw_data.shape[0], x + structure_size + 1),
                                      y0:min(self.raw_data.shape[1], y + structure_size + 1)]
        valid = np.isfinite(region)
        valid[x - x0, y - y0] = False  # Exclude the point itself, plus all NoData.
        neighbors = region[valid]
        if neighbors.size:
            return float(neighbors.min()), float(neighbors.max())
        else:
            return self.normalized_data[x, y], self.normalized_data[x, y]

    def add_spot(self, x, y, color):
        # Create a QPointF for the spot location
        qpoint = QPointF(y * self._preview_scale[0], x * self._preview_scale[1])

        # Create a PointMeas object
        spot = tt.PointMeas(qpoint)
        spot.temp = self.raw_data[x, y]  # Assign the temperature value

        # Create the ellipse and text items
        spot.create_items(temp_unit=self.temp_unit)

        # Set ellipse color
        self.pen.setColor(color)
        spot.ellipse_item.setPen(self.pen)
        configure_annotation_item(spot.ellipse_item)
        configure_annotation_item(spot.text_item)

        # Add ellipse and text to the scene
        self.scene.addItem(spot.ellipse_item)
        self.scene.addItem(spot.text_item)
        spot.text_item.setVisible(self.show_labels)

        # Add all items to the scene for future reference
        spot.all_items = [spot.ellipse_item, spot.text_item]

        # Store the measurement in the list
        self.spot_measurements.append(spot)

    def clear_spot_measurements(self):
        # Remove all previously added items from the scene
        for spot in self.spot_measurements:
            for item in spot.all_items:
                if item.scene() is self.scene:
                    self.scene.removeItem(item)
        self.spot_measurements.clear()

    def export_all_measurements(self):
        """
        Emit all collected spot measurements as QPointF list.
        """
        points = [spot.qpoint for spot in self.spot_measurements]
        self.spot_exported.emit(points)
        self.accept()


class ImageFusionDialog(QtWidgets.QDialog):
    """
    Dialog that allows the user to choose advances thermography options
    """

    def __init__(self, img_object, ir_img_path, dest_path_preview):
        super().__init__()
        self.setWindowTitle("Create a custom overlay")
        self.resize(1100, 720)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self.ir_path = ir_img_path
        self.img_object = img_object
        self.colormap_name = img_object.colormap
        self.n_colors = img_object.n_colors
        self.temperatures = img_object.raw_data_undis

        self.dest_path_preview = dest_path_preview
        self.scene = QGraphicsScene()
        dialog_bg = self.palette().color(QPalette.ColorRole.Window)
        self.scene.setBackgroundBrush(QBrush(dialog_bg))
        self.view = FusionGraphicsView(self)
        self.view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.view.setMinimumSize(QSize(0, 0))
        self.view.setMaximumSize(QSize(16777215, 16777215))
        self.view.setScene(self.scene)
        self.view.set_background_color(dialog_bg)
        self.image_to_export = None

        min_temp_scaled = self.scale_temperature(img_object.tmin)
        max_temp_scaled = self.scale_temperature(img_object.tmax)
        min_shown_temp_scaled = self.scale_temperature(img_object.tmin_shown)
        max_shown_temp_scaled = self.scale_temperature(img_object.tmax_shown)
        if min_shown_temp_scaled < min_temp_scaled:
            min_shown_temp_scaled = min_temp_scaled
        if max_shown_temp_scaled > max_temp_scaled:
            max_shown_temp_scaled = max_temp_scaled

        # range slider for shown data
        self.range_slider_shown = wid.QRangeSlider()
        self.range_slider_shown.handleWidth = 15
        self.range_slider_shown.handleHeight = 20
        self.range_slider_shown.trackHeight = 20
        self.range_slider_shown.back_color = QColor(220, 220, 220)
        self.range_slider_shown.setLowerValue(min_shown_temp_scaled)
        self.range_slider_shown.setUpperValue(max_shown_temp_scaled)
        self.range_slider_shown.setMinimum(min_temp_scaled)
        self.range_slider_shown.setMaximum(max_temp_scaled)
        self.range_slider_shown.setFixedHeight(40)

        # range slider for palette
        self.range_slider_map = wid.QRangeSlider(self.colormap_name)
        self.range_slider_map.setLowerValue(min_shown_temp_scaled)
        self.range_slider_map.setUpperValue(max_shown_temp_scaled)
        self.range_slider_map.setMinimum(min_temp_scaled)
        self.range_slider_map.setMaximum(max_temp_scaled)
        self.range_slider_map.setFixedHeight(50)

        self.range_slider_shown.lowerValueChanged.connect(self.updateIRImage)
        self.range_slider_shown.upperValueChanged.connect(self.updateIRImage)

        self.range_slider_map.lowerValueChanged.connect(self.recolorIRImage)
        self.range_slider_map.upperValueChanged.connect(self.recolorIRImage)

        # Labels around sliders
        self.label_min = QLabel()
        self.label_max = QLabel()
        self.label_min_2 = QLabel()
        self.label_max_2 = QLabel()
        self.label_min.setText(f"{min_shown_temp_scaled / 100:.2f} C")
        self.label_max.setText(f"{max_shown_temp_scaled / 100:.2f} C")
        self.label_min_2.setText(f"{min_shown_temp_scaled / 100:.2f} C")
        self.label_max_2.setText(f"{max_shown_temp_scaled / 100:.2f} C")
        self.label_max.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.label_max_2.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.temp_scale_widget = FusionTempScaleWidget()
        self.temp_scale_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.temp_scale_widget.setFixedHeight(96)

        self.scale_bounds_group = QGroupBox("Scale bounds (C)")
        bounds_layout = QFormLayout(self.scale_bounds_group)
        self.edit_map_min = QLineEdit()
        self.edit_map_max = QLineEdit()
        self.edit_visible_min = QLineEdit()
        self.edit_visible_max = QLineEdit()
        dv = QDoubleValidator(-1000.0, 2000.0, 2)
        dv.setNotation(QDoubleValidator.Notation.StandardNotation)
        for le in (self.edit_map_min, self.edit_map_max, self.edit_visible_min, self.edit_visible_max):
            le.setValidator(dv)
            le.setMaximumWidth(110)
            le.editingFinished.connect(self.on_scale_edits_changed)

        bounds_layout.addRow("Map min:", self.edit_map_min)
        bounds_layout.addRow("Map max:", self.edit_map_max)
        bounds_layout.addRow("Visible min:", self.edit_visible_min)
        bounds_layout.addRow("Visible max:", self.edit_visible_max)

        shown_group = QGroupBox("Shown values")
        shown_layout = QVBoxLayout(shown_group)
        shown_labels = QHBoxLayout()
        shown_labels.addWidget(self.label_min)
        shown_labels.addWidget(self.label_max)
        shown_layout.addLayout(shown_labels)
        shown_layout.addWidget(self.range_slider_shown)

        palette_group = QGroupBox("Palette limits")
        palette_layout = QVBoxLayout(palette_group)
        palette_labels = QHBoxLayout()
        palette_labels.addWidget(self.label_min_2)
        palette_labels.addWidget(self.label_max_2)
        palette_layout.addLayout(palette_labels)
        palette_layout.addWidget(self.range_slider_map)

        self.left_scale_panel = QWidget()
        self.left_scale_panel.setAutoFillBackground(True)
        self.left_scale_panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        left_scale_layout = QVBoxLayout(self.left_scale_panel)
        left_scale_layout.setContentsMargins(6, 6, 6, 6)
        left_scale_layout.addWidget(shown_group)
        left_scale_layout.addWidget(palette_group)
        left_scale_layout.addWidget(self.scale_bounds_group)
        left_scale_layout.addStretch(1)

        # Right side options (non-scale related)
        self.right_options_panel = QWidget()
        right_layout = QVBoxLayout(self.right_options_panel)
        right_layout.setContentsMargins(6, 6, 6, 6)

        options_group = QGroupBox("Fusion parameters")
        options_layout = QVBoxLayout(options_group)

        self.grayscaleCheckbox = QCheckBox("B/W background")
        self.edgeHighlightCheckbox = QCheckBox("Edge highlight visible IR")
        self.edgeHighlightCheckbox.setChecked(True)
        self.edgeHighlightCheckbox.stateChanged.connect(lambda _=None: self.updateIRImage(0))
        self.edge_highlight_color = QColor(0, 0, 0)
        self.edgeColorButton = QPushButton("Edge color...")
        self.edgeColorButton.clicked.connect(self.choose_edge_highlight_color)
        self.edgeColorSwatch = QLabel()
        self.edgeColorSwatch.setFixedSize(22, 14)
        self.edgeColorSwatch.setFrameShape(QFrame.Shape.Box)
        self.edgeColorSwatch.setLineWidth(1)
        edge_color_row = QHBoxLayout()
        edge_color_row.addWidget(self.edgeColorButton)
        edge_color_row.addWidget(self.edgeColorSwatch)
        edge_color_row.addStretch(1)

        self.modeComboBox = QComboBox()
        self.modeComboBox.setMinimumWidth(220)
        self.opacitySlider = QSlider(Qt.Orientation.Horizontal)
        self.opacitySlider.setRange(0, 100)
        self.opacitySlider.setValue(100)

        options_layout.addWidget(self.grayscaleCheckbox)
        options_layout.addWidget(QLabel("Blend mode:"))
        options_layout.addWidget(self.modeComboBox)
        options_layout.addWidget(QLabel("Opacity:"))
        options_layout.addWidget(self.opacitySlider)
        options_layout.addWidget(self.edgeHighlightCheckbox)
        options_layout.addLayout(edge_color_row)
        options_layout.addStretch(1)

        right_layout.addWidget(options_group)
        right_layout.addStretch(1)

        # Main dialog layout
        root_layout = QVBoxLayout(self)
        content_layout = QHBoxLayout()
        content_layout.addWidget(self.left_scale_panel, 0)
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.addWidget(self.view, 1)
        center_layout.addWidget(self.temp_scale_widget, 0)
        content_layout.addWidget(center_panel, 1)
        content_layout.addWidget(self.right_options_panel, 0)
        root_layout.addLayout(content_layout, 1)

        self.buttonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        root_layout.addWidget(self.buttonBox)

        # Load images
        self.rgb_crop_path = tt.full_rgb_crop_path(img_object)
        colorPixmap = QPixmap(self.rgb_crop_path)
        thermalPixmap = QPixmap(self.ir_path)

        # Create custom graphics items
        self.colorImageItem = CustomGraphicsItem(colorPixmap)
        self.thermalImageItem = CustomGraphicsItem(thermalPixmap, target_size=colorPixmap.size())

        # Add items to scene
        self.colorImageItem.setZValue(0)
        self.thermalImageItem.setZValue(1)
        self.scene.addItem(self.colorImageItem)
        self.scene.addItem(self.thermalImageItem)

        # Fusion Mode ComboBox
        modes = ['SourceOver',
                 'Screen',
                 'Multiply',
                 'Overlay',
                 'Darken',
                 'Lighten',
                 'ColorBurn',
                 'HardLight',
                 'SoftLight',
                 ]
        for mode in modes:
            self.modeComboBox.addItem(mode)
        self.modeComboBox.currentTextChanged.connect(self.changeFusionMode)

        self.opacitySlider.setRange(0, 100)
        self.opacitySlider.setValue(100)
        self.opacitySlider.valueChanged.connect(self.changeOpacity)

        self.changeFusionMode(self.modeComboBox.currentText())
        self.changeOpacity(self.opacitySlider.value())

        # actions
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        self.grayscaleCheckbox.stateChanged.connect(self.toggleGrayscale)

        self._update_edge_color_swatch()
        self.sync_scale_edits_from_sliders()
        self.updateIRImage(0)

    def changeFusionMode(self, mode):
        mode_complete = 'CompositionMode_' + mode
        blend_mode = QPainter.CompositionMode.__members__[mode_complete]
        self.thermalImageItem.composition_mode = blend_mode
        self.thermalImageItem.update()

    def changeOpacity(self, value):
        self.thermalImageItem.opacity = value / 100.0
        self.thermalImageItem.update()

    def showEvent(self, event):
        super().showEvent(event)
        self.fitItemsInView()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Auto-fit during resize only when the user has not manually zoomed.
        if not self.view._user_zoomed:
            self.view.reset_to_fit()

    def fitItemsInView(self):
        pixmap_size = self.colorImageItem.pixmap.size()
        pixmap_width = pixmap_size.width()
        pixmap_height = pixmap_size.height()
        if pixmap_width <= 0 or pixmap_height <= 0:
            return

        self.colorImageItem.setScale(1.0)
        self.thermalImageItem.setScale(1.0)
        self.colorImageItem.setPos(0, 0)
        self.thermalImageItem.setPos(0, 0)
        self.scene.setSceneRect(0, 0, pixmap_width, pixmap_height)
        self.view.reset_to_fit()

    def recolorIRImage(self, value):
        min_temp = self.range_slider_map.lowerValue() / 100.0  # Adjust if you used scaling
        max_temp = self.range_slider_map.upperValue() / 100.0
        if max_temp <= min_temp:
            max_temp = min_temp + 1e-6

        # edit labels
        self.label_max_2.setText(f'{str(max_temp)} °C')
        self.label_min_2.setText(f'{str(min_temp)} °C')

        # compute new normalized temperature
        thermal_normalized = (self.temperatures - min_temp) / (max_temp - min_temp)

        # get colormap
        if self.colormap_name in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(self.n_colors)
            custom_cmap = all_cmaps[self.colormap_name]
        else:
            custom_cmap = cm.get_cmap(self.colormap_name, self.n_colors)

        thermal_cmap = custom_cmap(thermal_normalized)
        thermal_cmap = np.uint8(thermal_cmap * 255)

        img_thermal = Image.fromarray(thermal_cmap[:, :, [0, 1, 2]])
        img_thermal.save(self.dest_path_preview)
        self.ir_path = self.dest_path_preview

        self.updateTemperatureScale()
        self.updateIRImage(0)

    def updateIRImage(self, value):
        min_temp = self.range_slider_shown.lowerValue() / 100.0  # Adjust if you used scaling
        max_temp = self.range_slider_shown.upperValue() / 100.0

        # edit labels
        self.label_max.setText(f'{str(max_temp)} °C')
        self.label_min.setText(f'{str(min_temp)} °C')

        # Load the IR image and convert to NumPy array
        ir_image = QImage(self.ir_path)
        ir_image = ir_image.convertToFormat(QImage.Format.Format_ARGB32)
        # Convert QImage to a 4-channel NumPy array (RGBA)
        ir_array = qimage2ndarray.byte_view(ir_image)

        # Ensure that the array has 4 channels (RGBA)
        if ir_array.shape[2] == 3:
            # Add an alpha channel if it's missing
            alpha_channel = np.full((ir_array.shape[0], ir_array.shape[1], 1), 255, dtype=np.uint8)
            ir_array = np.concatenate((ir_array, alpha_channel), axis=2)

        elif ir_array.shape[2] == 4:
            # Swap red and blue channels
            ir_array = ir_array[..., [2, 1, 0, 3]]  # BGR to RGB

        # Create a mask where temperatures are outside the range
        mask = ~((self.temperatures >= min_temp) & (self.temperatures <= max_temp))

        # Apply the mask to the alpha channel, setting those pixels to transparent
        ir_array[..., 3] = np.where(mask, 0, ir_array[..., 3])

        # Edge highlight directly on thermal layer (keeps perfect alignment).
        if self.edgeHighlightCheckbox.isChecked():
            visible_mask = (~mask).astype(np.uint8) * 255
            kernel = np.ones((3, 3), np.uint8)
            boundary = cv2.morphologyEx(visible_mask, cv2.MORPH_GRADIENT, kernel)
            edge_pixels = (boundary > 0) & (ir_array[..., 3] > 0)
            c = self.edge_highlight_color
            ir_array[edge_pixels, 0] = c.red()
            ir_array[edge_pixels, 1] = c.green()
            ir_array[edge_pixels, 2] = c.blue()
            ir_array[edge_pixels, 3] = 255

        # Convert the modified array back to QImage and then to QPixmap
        updated_image = qimage2ndarray.array2qimage(ir_array, normalize=False)
        updated_pixmap = QPixmap.fromImage(updated_image)

        # Update the item
        self.thermalImageItem.setPixmap(updated_pixmap)
        self.thermalImageItem.update()
        self.updateTemperatureScale()

    def updateTemperatureScale(self):
        map_min = self.range_slider_map.lowerValue() / 100.0
        map_max = self.range_slider_map.upperValue() / 100.0
        shown_min = self.range_slider_shown.lowerValue() / 100.0
        shown_max = self.range_slider_shown.upperValue() / 100.0
        self.temp_scale_widget.set_scale_data(
            shown_min,
            shown_max,
            map_min,
            map_max,
            self.colormap_name,
            self.n_colors,
        )
        self.sync_scale_edits_from_sliders()

    def sync_scale_edits_from_sliders(self):
        map_min = self.range_slider_map.lowerValue() / 100.0
        map_max = self.range_slider_map.upperValue() / 100.0
        shown_min = self.range_slider_shown.lowerValue() / 100.0
        shown_max = self.range_slider_shown.upperValue() / 100.0

        edits = [
            (self.edit_map_min, map_min),
            (self.edit_map_max, map_max),
            (self.edit_visible_min, shown_min),
            (self.edit_visible_max, shown_max),
        ]
        for edit, value in edits:
            with QtCore.QSignalBlocker(edit):
                edit.setText(f"{value:.2f}")

    def on_scale_edits_changed(self):
        try:
            map_min = float(self.edit_map_min.text())
            map_max = float(self.edit_map_max.text())
            vis_min = float(self.edit_visible_min.text())
            vis_max = float(self.edit_visible_max.text())
        except ValueError:
            self.sync_scale_edits_from_sliders()
            return

        if map_max <= map_min:
            map_max = map_min + 0.01
        if vis_max < vis_min:
            vis_min, vis_max = vis_max, vis_min

        vis_min = max(map_min, min(map_max, vis_min))
        vis_max = max(map_min, min(map_max, vis_max))

        map_min_s = self.scale_temperature(map_min)
        map_max_s = self.scale_temperature(map_max)
        vis_min_s = self.scale_temperature(vis_min)
        vis_max_s = self.scale_temperature(vis_max)

        self.range_slider_map.setMinimum(map_min_s)
        self.range_slider_map.setMaximum(map_max_s)
        self.range_slider_shown.setMinimum(map_min_s)
        self.range_slider_shown.setMaximum(map_max_s)

        self.range_slider_map.setLowerValue(map_min_s)
        self.range_slider_map.setUpperValue(map_max_s)
        self.range_slider_shown.setLowerValue(vis_min_s)
        self.range_slider_shown.setUpperValue(vis_max_s)

        self.recolorIRImage(0)

    def scale_temperature(self, temp):
        return int(temp * 100)  # Scaling factor of 100

    def _update_edge_color_swatch(self):
        c = self.edge_highlight_color
        self.edgeColorSwatch.setStyleSheet(
            f"background-color: rgb({c.red()}, {c.green()}, {c.blue()});"
        )

    def choose_edge_highlight_color(self):
        chosen = QColorDialog.getColor(self.edge_highlight_color, self, "Select edge highlight color")
        if not chosen.isValid():
            return
        self.edge_highlight_color = chosen
        self._update_edge_color_swatch()
        self.updateIRImage(0)

    def get_custom_legend_params(self):
        """Legend params for custom image display/export in main viewer."""
        shown_min = self.range_slider_shown.lowerValue() / 100.0
        shown_max = self.range_slider_shown.upperValue() / 100.0
        map_min = self.range_slider_map.lowerValue() / 100.0
        map_max = self.range_slider_map.upperValue() / 100.0
        return {
            "axis_min": float(self.img_object.tmin),
            "axis_max": float(self.img_object.tmax),
            "shown_min": float(shown_min),
            "shown_max": float(shown_max),
            "map_min": float(map_min),
            "map_max": float(map_max),
            "colormap": self.colormap_name,
            "n_colors": int(self.n_colors),
        }

    def toggleGrayscale(self):
        if self.grayscaleCheckbox.isChecked():
            # Convert to grayscale
            gray_pixmap = self.colorImageItem.pixmap.toImage().convertToFormat(QImage.Format.Format_Grayscale8)
            self.colorImageItem.setPixmap(QPixmap.fromImage(gray_pixmap), rescale=False)
        else:
            # Restore original color image
            colorPixmap = QPixmap(self.rgb_crop_path)
            self.colorImageItem.setPixmap(colorPixmap, rescale=False)
        self.colorImageItem.update()

    def _build_main_style_legend_pixmap(self, target_height: int):
        """Build legend pixmap identical to main custom-image viewer legend."""
        params = self.get_custom_legend_params()
        return wid.build_fusion_legend_pixmap(params, temp_unit='C', target_height=target_height)

    def exportComposedImage(self, output_path, include_legend=True):
        """
        Export the composed image (fused color and infrared images) to the specified output path.
        """
        # Determine the size of the composed image
        width = self.colorImageItem.pixmap.width()
        height = self.colorImageItem.pixmap.height()
        legend_pixmap = None

        if include_legend:
            try:
                legend_pixmap = self._build_main_style_legend_pixmap(int(height * (2 / 3)))
            except Exception:
                legend_pixmap = None

        margin = 20 if legend_pixmap is not None and not legend_pixmap.isNull() else 0
        legend_w = legend_pixmap.width() if legend_pixmap is not None and not legend_pixmap.isNull() else 0
        out_width = width + margin + legend_w

        # Create an empty QImage with the size of the final composed image
        composed_image = QImage(out_width, height, QImage.Format.Format_ARGB32)
        composed_image.fill(QtCore.Qt.GlobalColor.transparent)  # Start with a transparent image

        # Initialize a QPainter to draw on the composed QImage
        painter = QPainter(composed_image)

        # Draw the color image first
        painter.drawPixmap(0, 0, self.colorImageItem.pixmap)

        # Set the composition mode (e.g., Overlay, Multiply, etc.) and opacity
        painter.setCompositionMode(self.thermalImageItem.composition_mode)
        painter.setOpacity(self.thermalImageItem.opacity)

        # Draw the infrared image with the appropriate blending mode
        painter.drawPixmap(0, 0, self.thermalImageItem.pixmap)

        # Draw compact legend on the right side (same general placement as main save image).
        if legend_pixmap is not None and not legend_pixmap.isNull():
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            painter.setOpacity(1.0)
            painter.drawPixmap(width + margin, 0, legend_pixmap)

        # End the painter
        painter.end()

        if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
            composed_image.save(output_path, 'JPEG', 100)
        else:
            composed_image.save(output_path)  # PNG is lossless by default
        composed_image.save(output_path)


class AlignmentDialog(QDialog):
    def __init__(self, img_object, temp_folder, theta=None):
        super().__init__()

        # images to process
        # copy images to temp folder
        self.img_object = img_object
        self.temp_folder = temp_folder
        self.ir_path = os.path.join(temp_folder, 'IR.JPG')
        self.rgb_path = os.path.join(temp_folder, 'RGB.JPG')
        copyfile(img_object.path, self.ir_path)

        tt.prepare_alignment_ir(self.img_object, self.temp_folder)

        self._align_cv_rgb = tt.read_rgb_for_processing(self.img_object)
        tt.cv_write_all_path(self._align_cv_rgb, self.rgb_path, extension='JPG')
        self._align_cv_ir = tt.cv_read_all_path(self.ir_path)
        # Cache IR edges once (IR image does not change during slider moves)
        self._align_lines_ir = tt.create_lines(self._align_cv_ir, mode=3)
        self._align_lines_ir_canny = tt.create_lines(self._align_cv_ir, mode=1)
        self._align_rgb_dest = None
        self._align_lines_rgb = None
        self._align_lines_rgb_canny = None

        # get focal and center points
        """
        self.F = F
        self.CX = 320
        self.CY = 256
        self.d_mat = d_mat
        """

        # Initial theta values
        # Residual lens coefficient is independent of the XML calibration.
        self.theta = list(tt.lens_alignment.alignment_theta(img_object) if theta is None else
                          tt.lens_alignment.normalize_theta(theta, getattr(img_object, 'lens_deformation', 0.0)))

        # Setup UI
        self.setWindowTitle("Thermal Image Processor")
        self.setGeometry(100, 100, 800, 800)

        # Main layout
        layout = QVBoxLayout(self)

        top_layout = QHBoxLayout()
        layout.addLayout(top_layout)

        # Graphics view
        self.graphics_view = ImageGraphicsView(
            pan_buttons=(Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton)
        )
        self.graphics_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        top_layout.addWidget(self.graphics_view, 1)
        self.scene = QGraphicsScene()
        self.graphics_view.setScene(self.scene)
        self._preview_view_initialized = False

        # Sliders and Labels for parameters
        self.sliders = []
        self.labels = []
        self._sync_guard = False
        self._param_specs = [
            {"name": "zoom", "min": 0.5, "max": 3.0, "scale": 500, "decimals": 3},
            {"name": "y-offset", "min": -100.0, "max": 100.0, "scale": 10, "decimals": 1},
            {"name": "x-offset", "min": -100.0, "max": 100.0, "scale": 10, "decimals": 1},
            {"name": "Lens deformation", "min": -0.25, "max": 0.25, "scale": 10000, "decimals": 4},
        ]
        self._min_edits = []
        self._value_edits = []
        self._max_edits = []

        def make_float_edit(decimals: int):
            le = QLineEdit()
            le.setFixedWidth(90)
            validator = QtGui.QDoubleValidator(-1e9, 1e9, decimals)
            validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
            validator.setLocale(QtCore.QLocale.c())
            le.setValidator(validator)
            return le

        for i, spec in enumerate(self._param_specs):
            label = QLabel(f"{spec['name']}: {self.theta[i]}")
            if i == 3:
                label.setToolTip('Negative: barrel · Positive: pincushion · Zero: XML calibration only. '
                                'Additional IR-to-RGB radial correction; temperatures are unchanged.')
            self.labels.append(label)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(int(round(spec["min"] * spec["scale"])))
            slider.setMaximum(int(round(spec["max"] * spec["scale"])))
            slider.setValue(int(round(self.theta[i] * spec["scale"])))
            slider.valueChanged.connect(lambda value, x=i: self._on_slider_changed(x, value))
            self.sliders.append(slider)

            min_edit = make_float_edit(spec["decimals"])
            value_edit = make_float_edit(spec["decimals"])
            max_edit = make_float_edit(spec["decimals"])

            min_edit.editingFinished.connect(lambda x=i: self._on_limit_edit_finished(x))
            max_edit.editingFinished.connect(lambda x=i: self._on_limit_edit_finished(x))
            value_edit.editingFinished.connect(lambda x=i: self._on_value_edit_finished(x))

            self._min_edits.append(min_edit)
            self._value_edits.append(value_edit)
            self._max_edits.append(max_edit)

            row = QGridLayout()
            row.setColumnStretch(1, 1)
            row.addWidget(label, 0, 0)
            row.addWidget(slider, 0, 1, 1, 5)
            row.addWidget(QLabel("Min"), 1, 0)
            row.addWidget(min_edit, 1, 1)
            row.addWidget(QLabel("Value"), 1, 2)
            row.addWidget(value_edit, 1, 3)
            row.addWidget(QLabel("Max"), 1, 4)
            row.addWidget(max_edit, 1, 5)
            layout.addLayout(row)

            self._sync_param_widgets(i, update_slider=True)

        layers_group = QGroupBox("Layers")
        layers_layout = QVBoxLayout(layers_group)
        layers_group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        layers_group.setMinimumWidth(260)
        layers_group.setMaximumWidth(340)
        self.layers_table = QTableWidget(2, 3)
        self.layers_table.setHorizontalHeaderLabels(["Visible", "Layer", "Style"])
        self.layers_table.verticalHeader().setVisible(False)
        self.layers_table.horizontalHeader().setStretchLastSection(True)
        self.layers_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.layers_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.layers_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._layer_rows = {
            "RGB": 0,
            "Thermal": 1,
        }

        def _make_visible_checkbox(checked: bool):
            cb = QCheckBox()
            cb.setChecked(checked)
            cb.stateChanged.connect(lambda _=None: self.update_preview())
            w = QWidget()
            l = QHBoxLayout(w)
            l.setContentsMargins(0, 0, 0, 0)
            l.setAlignment(Qt.AlignmentFlag.AlignCenter)
            l.addWidget(cb)
            return w, cb

        def _make_style_combo(default_text: str):
            combo = QComboBox()
            combo.addItems(["Lines (Sobel)", "Lines (Canny)", "Black & white", "Tint"])
            combo.setCurrentText(default_text)
            combo.currentIndexChanged.connect(lambda _=None: self.update_preview())
            return combo

        rgb_vis_w, self.rgb_visible_cb = _make_visible_checkbox(True)
        th_vis_w, self.th_visible_cb = _make_visible_checkbox(True)

        self.layers_table.setCellWidget(self._layer_rows["RGB"], 0, rgb_vis_w)
        self.layers_table.setItem(self._layer_rows["RGB"], 1, QTableWidgetItem("RGB"))
        self.rgb_style_combo = _make_style_combo("Tint")
        self.layers_table.setCellWidget(self._layer_rows["RGB"], 2, self.rgb_style_combo)

        self.layers_table.setCellWidget(self._layer_rows["Thermal"], 0, th_vis_w)
        self.layers_table.setItem(self._layer_rows["Thermal"], 1, QTableWidgetItem("Thermal"))
        self.th_style_combo = _make_style_combo("Tint")
        self.layers_table.setCellWidget(self._layer_rows["Thermal"], 2, self.th_style_combo)

        self.layers_table.resizeColumnsToContents()
        layers_layout.addWidget(self.layers_table)
        top_layout.addWidget(layers_group, 0)

        controls_layout = QHBoxLayout()
        self.live_checkbox = QCheckBox("Live processing")
        self.live_checkbox.setChecked(False)
        self.point_match_button = QPushButton("Point-to-point matching...")
        self.point_match_button.clicked.connect(self._open_point_to_point_matching)
        self.align_button = QPushButton("Align")
        self.align_button.clicked.connect(self._on_align_clicked)
        controls_layout.addWidget(self.live_checkbox)
        controls_layout.addWidget(self.point_match_button)
        controls_layout.addStretch(1)
        controls_layout.addWidget(self.align_button)
        layout.addLayout(controls_layout)

        # Optimize button
        self.optimize_button = QPushButton('Optimize with points…')
        self.optimize_button.clicked.connect(self.optimize)
        layout.addWidget(self.optimize_button)

        # Button box for OK and Cancel
        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("OK")
        self.cancel_button = QPushButton("Cancel")
        button_layout.addWidget(self.ok_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

        # Connect buttons to their actions
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

        # Load and process initial images
        self.process_images(write_files=False)

    def _on_align_clicked(self):
        self.process_images(write_files=True)

    def _open_point_to_point_matching(self):
        dialog = PointToPointAlignmentDialog(
            self.img_object,
            self.temp_folder,
            self._align_cv_rgb,
            self._align_cv_ir,
            theta=list(self.theta),
            parent=self,
        )
        if not dialog.exec():
            return

        self.theta = list(dialog.theta)
        for index, value in enumerate(self.theta):
            slider_value = self._float_to_slider(index, value)
            slider = self.sliders[index]
            if slider_value < slider.minimum():
                slider.setMinimum(slider_value)
            if slider_value > slider.maximum():
                slider.setMaximum(slider_value)
            self._sync_param_widgets(index, update_slider=True)
        self.process_images(write_files=False)

    def _float_to_slider(self, index, value):
        spec = self._param_specs[index]
        return int(round(float(value) * spec["scale"]))

    def _slider_to_float(self, index, value):
        spec = self._param_specs[index]
        return float(value) / spec["scale"]

    def _sync_param_widgets(self, index, update_slider=False):
        if self._sync_guard:
            return
        self._sync_guard = True
        try:
            spec = self._param_specs[index]
            v = float(self.theta[index])
            self.labels[index].setText(f"{spec['name']}: {v}")

            with QtCore.QSignalBlocker(self._min_edits[index]):
                self._min_edits[index].setText(f"{self._slider_to_float(index, self.sliders[index].minimum()):.{spec['decimals']}f}")
            with QtCore.QSignalBlocker(self._max_edits[index]):
                self._max_edits[index].setText(f"{self._slider_to_float(index, self.sliders[index].maximum()):.{spec['decimals']}f}")
            with QtCore.QSignalBlocker(self._value_edits[index]):
                self._value_edits[index].setText(f"{v:.{spec['decimals']}f}")

            if update_slider:
                with QtCore.QSignalBlocker(self.sliders[index]):
                    self.sliders[index].setValue(self._float_to_slider(index, v))
        finally:
            self._sync_guard = False

    def _on_slider_changed(self, index, value):
        self.theta[index] = self._slider_to_float(index, value)
        self._sync_param_widgets(index, update_slider=False)
        if self.live_checkbox.isChecked():
            self.process_images()

    def _on_limit_edit_finished(self, index):
        if self._sync_guard:
            return
        spec = self._param_specs[index]
        min_text = self._min_edits[index].text().strip()
        max_text = self._max_edits[index].text().strip()
        try:
            min_v = float(min_text)
            max_v = float(max_text)
        except ValueError:
            self._sync_param_widgets(index, update_slider=False)
            return
        if min_v >= max_v:
            self._sync_param_widgets(index, update_slider=False)
            return
        if not np.isfinite([min_v, max_v]).all() or index == 3 and (min_v < -.25 or max_v > .25):
            self._sync_param_widgets(index, update_slider=False)
            return

        min_i = self._float_to_slider(index, min_v)
        max_i = self._float_to_slider(index, max_v)

        with QtCore.QSignalBlocker(self.sliders[index]):
            self.sliders[index].setMinimum(min_i)
            self.sliders[index].setMaximum(max_i)

            cur_i = self._float_to_slider(index, self.theta[index])
            cur_i = max(min_i, min(max_i, cur_i))
            self.sliders[index].setValue(cur_i)
            self.theta[index] = self._slider_to_float(index, cur_i)

        self._sync_param_widgets(index, update_slider=False)

    def _on_value_edit_finished(self, index):
        if self._sync_guard:
            return
        txt = self._value_edits[index].text().strip()
        try:
            v = float(txt)
        except ValueError:
            self._sync_param_widgets(index, update_slider=False)
            return

        min_v = self._slider_to_float(index, self.sliders[index].minimum())
        max_v = self._slider_to_float(index, self.sliders[index].maximum())
        v = max(min_v, min(max_v, v))

        self.theta[index] = v
        self._sync_param_widgets(index, update_slider=True)
        if self.live_checkbox.isChecked():
            self.process_images()

    def optimize(self):
        self._open_point_to_point_matching()

    def convert_np_img_to_qimage(self, img):
        """Converts a numpy array image to QImage."""
        if img.ndim == 3:  # Color image
            h, w, ch = img.shape
            bytes_per_line = ch * w
            qimage = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        else:  # Grayscale image
            h, w = img.shape
            qimage = QImage(img.data, w, h, QImage.Format.Format_Grayscale8)
        return qimage

    def process_images(self, write_files=False):
        # Image processing placeholder
        print(f"Processing with theta: {self.theta}")
        # This should call your actual image processing code
        mse, rgb_dest, lines_rgb, lines_ir = tt.process_th_image_with_zoom(
            self.img_object,
            self.temp_folder,
            self.theta,
            prepare_ir=False,
            profile=False,
            cv_rgb=self._align_cv_rgb,
            cv_ir=self._align_cv_ir,
            cached_lines_ir=self._align_lines_ir,
            write_files=write_files,
            return_arrays=True,
        )

        self._align_rgb_dest = rgb_dest
        self._align_lines_rgb = lines_rgb
        self._align_lines_ir = lines_ir
        # RGB Canny edges depend on the current transform; compute only when needed.
        rgb_style = self.rgb_style_combo.currentText() if hasattr(self, "rgb_style_combo") else "Tint"
        if rgb_style in ("Lines (Canny)",):
            self._align_lines_rgb_canny = tt.create_lines(rgb_dest, mode=1)
        else:
            self._align_lines_rgb_canny = None

        self.update_preview()

    def update_preview(self):
        """Update the display using existing temp folder artifacts (no heavy processing)."""
        if self._align_rgb_dest is None:
            return

        rgb_visible = self.rgb_visible_cb.isChecked() if hasattr(self, "rgb_visible_cb") else True
        th_visible = self.th_visible_cb.isChecked() if hasattr(self, "th_visible_cb") else True
        rgb_style = self.rgb_style_combo.currentText() if hasattr(self, "rgb_style_combo") else "Tint"
        th_style = self.th_style_combo.currentText() if hasattr(self, "th_style_combo") else "Tint"

        rgb_img = self._align_rgb_dest
        h, w = rgb_img.shape[:2]
        rgb_gray = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)

        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        def _apply_screen(dst_rgb: np.ndarray, src_rgb: np.ndarray) -> np.ndarray:
            dst = dst_rgb.astype(np.uint16)
            src = src_rgb.astype(np.uint16)
            out = 255 - ((255 - dst) * (255 - src) // 255)
            return out.astype(np.uint8)

        def _ensure_size_gray(gray: np.ndarray) -> np.ndarray:
            if gray.shape[0] != h or gray.shape[1] != w:
                return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
            return gray

        def _ensure_size_rgb(rgb: np.ndarray) -> np.ndarray:
            if rgb.shape[0] != h or rgb.shape[1] != w:
                return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            return rgb

        def _ensure_uint8_gray(gray: np.ndarray) -> np.ndarray:
            gray = _ensure_size_gray(gray)
            if gray.dtype == np.uint8:
                return gray
            g = gray.astype(np.float32)
            g_min = float(np.nanmin(g)) if g.size else 0.0
            g_max = float(np.nanmax(g)) if g.size else 0.0
            if not np.isfinite(g_min) or not np.isfinite(g_max) or g_max <= g_min:
                return np.zeros((h, w), dtype=np.uint8)
            g = (g - g_min) * (255.0 / (g_max - g_min))
            return np.clip(g, 0, 255).astype(np.uint8)

        def _is_lines_sobel(style: str) -> bool:
            return style in ("Lines", "Lines (Sobel)")

        def _is_lines_canny(style: str) -> bool:
            return style == "Lines (Canny)"

        if rgb_visible:
            if _is_lines_sobel(rgb_style) or _is_lines_canny(rgb_style):
                if _is_lines_canny(rgb_style):
                    lines_rgb = self._align_lines_rgb_canny
                    if lines_rgb is None:
                        # Style might have been changed without re-processing. Compute edges from current rgb_dest.
                        lines_rgb = tt.create_lines(rgb_img, mode=1)
                        self._align_lines_rgb_canny = lines_rgb
                else:
                    lines_rgb = self._align_lines_rgb

                if lines_rgb is None:
                    lines_rgb = np.zeros_like(rgb_gray)
                else:
                    lines_rgb = _ensure_uint8_gray(lines_rgb)

                overlay = np.zeros((h, w, 3), dtype=np.uint8)
                overlay[..., 1] = lines_rgb
                overlay[..., 2] = lines_rgb
                canvas = np.clip(
                    canvas.astype(np.uint16) + overlay.astype(np.uint16),
                    0,
                    255,
                ).astype(np.uint8)
            elif rgb_style == "Black & white":
                canvas = np.dstack([rgb_gray, rgb_gray, rgb_gray])
            else:  # Tint
                canvas = np.dstack([
                    np.zeros_like(rgb_gray),
                    rgb_gray,
                    rgb_gray,
                ])

        if th_visible:
            if _is_lines_sobel(th_style) or _is_lines_canny(th_style):
                if _is_lines_canny(th_style):
                    lines_ir = getattr(self, "_align_lines_ir_canny", None)
                else:
                    lines_ir = self._align_lines_ir

                if lines_ir is None:
                    lines_ir = np.zeros((h, w), dtype=np.uint8)
                else:
                    lines_ir = _ensure_uint8_gray(lines_ir)

                if not rgb_visible:
                    canvas = np.zeros((h, w, 3), dtype=np.uint8)

                overlay = np.zeros((h, w, 3), dtype=np.uint8)
                overlay[..., 0] = lines_ir
                canvas = np.clip(
                    canvas.astype(np.uint16) + overlay.astype(np.uint16),
                    0,
                    255,
                ).astype(np.uint8)
            else:
                ir_img = self._align_cv_ir
                if ir_img is None:
                    ir_gray = np.zeros((h, w), dtype=np.uint8)
                else:
                    ir_img = _ensure_size_rgb(ir_img)
                    ir_gray = cv2.cvtColor(ir_img, cv2.COLOR_BGR2GRAY)

                if th_style == "Black & white":
                    th_rgb = np.dstack([ir_gray, ir_gray, ir_gray])
                else:  # Tint
                    th_rgb = np.dstack([
                        ir_gray,
                        np.zeros_like(ir_gray),
                        np.zeros_like(ir_gray),
                    ])

                if rgb_visible:
                    canvas = _apply_screen(canvas, th_rgb)
                else:
                    canvas = th_rgb

        qimage = self.convert_np_img_to_qimage(canvas)
        self.scene.clear()
        pixmap = QPixmap.fromImage(qimage)
        self.scene.addItem(QGraphicsPixmapItem(pixmap))
        self.scene.setSceneRect(QRectF(pixmap.rect()))
        if not self._preview_view_initialized:
            self.graphics_view.mark_content_changed()
            self._preview_view_initialized = True


class _OrthoRoiView(ImageGraphicsView):
    leftClicked = pyqtSignal(QPointF)
    rightClicked = pyqtSignal()
    rectChanged = pyqtSignal(QRectF)
    rectFinished = pyqtSignal(QRectF)

    def __init__(self, parent=None):
        super().__init__(
            parent,
            pan_buttons=(Qt.MouseButton.MiddleButton,),
            auto_fit=True,
            zoom_factor=1.15,
        )
        self._mode_provider = lambda: "polygon"
        self._rect_anchor = None
        self._rect_active = False

    def set_mode_provider(self, provider):
        self._mode_provider = provider

    def mousePressEvent(self, event):
        mode = self._mode_provider()
        if mode == "rectangle":
            if event.button() == Qt.MouseButton.LeftButton:
                self._rect_anchor = self.mapToScene(event.pos())
                self._rect_active = True
                r = QRectF(self._rect_anchor, self._rect_anchor).normalized()
                self.rectChanged.emit(r)
        else:
            if event.button() == Qt.MouseButton.LeftButton:
                self.leftClicked.emit(self.mapToScene(event.pos()))
            elif event.button() == Qt.MouseButton.RightButton:
                self.rightClicked.emit()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._rect_active and self._rect_anchor is not None:
            p = self.mapToScene(event.pos())
            r = QRectF(self._rect_anchor, p).normalized()
            self.rectChanged.emit(r)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._rect_active and event.button() == Qt.MouseButton.LeftButton and self._rect_anchor is not None:
            p = self.mapToScene(event.pos())
            r = QRectF(self._rect_anchor, p).normalized()
            self.rectFinished.emit(r)
            self._rect_anchor = None
            self._rect_active = False
        super().mouseReleaseEvent(event)


class OrthoRoiDialog(QtWidgets.QDialog):
    """Draw ROI on aligned orthomosaic with polygon or rectangle selection."""

    def __init__(self, rgb_bgr, thermal_gray=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Define orthomosaic ROI")
        self.resize(1200, 860)

        self._rgb_full = self._ensure_rgb_uint8(rgb_bgr)
        self._th_full = self._ensure_gray_uint8(thermal_gray) if thermal_gray is not None else None
        self._full_h, self._full_w = self._rgb_full.shape[:2]
        self._rotation_deg = 0.0
        self._selection_mode = "polygon"
        self._display_to_original_affine = None
        self._rot_shape_hw = (self._full_h, self._full_w)

        self._points_disp = []
        self._closed = False
        self._point_items = []
        self._poly_item = None
        self._rect_item = None
        self._rect_disp = None

        root = QVBoxLayout(self)
        top_controls = QHBoxLayout()
        top_controls.addWidget(QLabel("Selection:"))
        self.combo_mode = QComboBox(self)
        self.combo_mode.addItems(["Polygon", "Rectangle"])
        top_controls.addWidget(self.combo_mode)
        top_controls.addWidget(QLabel("Rotation angle (deg):"))
        self.edit_rotation = QLineEdit("0.0", self)
        dv_rot = QDoubleValidator(-360.0, 360.0, 6, self)
        dv_rot.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.edit_rotation.setValidator(dv_rot)
        self.edit_rotation.setFixedWidth(90)
        self.btn_apply_rotation = QPushButton("Apply")
        top_controls.addWidget(self.edit_rotation)
        top_controls.addWidget(self.btn_apply_rotation)
        top_controls.addStretch(1)
        root.addLayout(top_controls)

        self.info_label = QLabel("")
        root.addWidget(self.info_label)

        self.scene = QGraphicsScene(self)
        self.view = _OrthoRoiView(self)
        self.view.setScene(self.scene)
        self.view.set_mode_provider(lambda: self._selection_mode)
        root.addWidget(self.view, 1)
        self.view.leftClicked.connect(self._on_left_click)
        self.view.rightClicked.connect(self._on_right_click)
        self.view.rectChanged.connect(self._on_rect_changed)
        self.view.rectFinished.connect(self._on_rect_finished)
        QtCore.QTimer.singleShot(0, self._fit_initial)
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        self.btn_apply_rotation.clicked.connect(lambda: self._apply_rotation(reset_selection=True, show_error=True))
        self.edit_rotation.returnPressed.connect(lambda: self._apply_rotation(reset_selection=True, show_error=True))

        controls = QHBoxLayout()
        root.addLayout(controls)
        self.btn_clear_last = QPushButton("Clear last point")
        self.btn_clear_all = QPushButton("Clear all")
        controls.addStretch(1)
        controls.addWidget(self.btn_clear_last)
        controls.addWidget(self.btn_clear_all)
        self.btn_clear_last.clicked.connect(self._clear_last_point)
        self.btn_clear_all.clicked.connect(self._clear_all_points)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        root.addWidget(self.button_box)
        self._refresh_display(reset_selection=True)

    @staticmethod
    def _ensure_rgb_uint8(img):
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Unsupported RGB shape: {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    @staticmethod
    def _ensure_gray_uint8(img):
        arr = np.asarray(img)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
            elif arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            elif arr.shape[2] == 1:
                arr = arr[:, :, 0]
            else:
                raise ValueError(f"Unsupported thermal shape: {arr.shape}")
        elif arr.ndim != 2:
            raise ValueError(f"Unsupported thermal shape: {arr.shape}")
        if arr.dtype != np.uint8:
            arrf = arr.astype(np.float32)
            finite = np.isfinite(arrf)
            if not np.any(finite):
                return np.zeros(arr.shape[:2], dtype=np.uint8)
            mn = float(np.min(arrf[finite]))
            mx = float(np.max(arrf[finite]))
            if mx <= mn:
                return np.zeros(arr.shape[:2], dtype=np.uint8)
            arr = np.asarray(np.clip((arrf - mn) / (mx - mn), 0.0, 1.0) * 255.0, dtype=np.uint8)
        return np.ascontiguousarray(arr)

    @staticmethod
    def _downscale_for_ui(arr, max_dim=2048):
        h, w = arr.shape[:2]
        if (h * w) <= 1_000_000:
            return arr
        m = max(h, w)
        if m <= max_dim:
            return arr
        scale = float(max_dim) / float(m)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _build_display_image(rgb_bgr, th_gray):
        if th_gray is None:
            return rgb_bgr
        th_resized = cv2.resize(th_gray, (rgb_bgr.shape[1], rgb_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        th_color = cv2.applyColorMap(th_resized, cv2.COLORMAP_INFERNO)
        return cv2.addWeighted(rgb_bgr, 0.55, th_color, 0.45, 0.0)

    def _fit_initial(self):
        self.view.resetTransform()
        self.view.fit_scene()

    def _set_info_text(self):
        if self._selection_mode == "rectangle":
            self.info_label.setText("Press OK to use the full image, or drag a rectangle to select an ROI.")
        else:
            self.info_label.setText("Press OK to use the full image, or draw a polygon (left click points, right click to close).")
        self.info_label.setToolTip('Set an angle and click Apply to rotate the selection view. '
                                   'Transparent and NoData pixels are always excluded from thermal analysis.')

    @staticmethod
    def _compute_rotation_affine(src_h, src_w, angle_deg):
        center = (float(src_w) / 2.0, float(src_h) / 2.0)
        m = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
        cos = abs(m[0, 0])
        sin = abs(m[0, 1])
        new_w = max(1, int(round(src_h * sin + src_w * cos)))
        new_h = max(1, int(round(src_h * cos + src_w * sin)))
        m[0, 2] += (new_w / 2.0) - center[0]
        m[1, 2] += (new_h / 2.0) - center[1]
        return m, new_h, new_w

    @staticmethod
    def _affine_to_3x3(m2x3):
        m3 = np.eye(3, dtype=np.float64)
        m3[:2, :] = np.asarray(m2x3, dtype=np.float64)
        return m3

    @staticmethod
    def _compute_display_to_original_affine(rot_affine, rot_shape_hw, disp_shape_hw):
        rot_h, rot_w = rot_shape_hw
        disp_h, disp_w = disp_shape_hw
        sx = float(disp_w) / max(1.0, float(rot_w))
        sy = float(disp_h) / max(1.0, float(rot_h))
        s = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        a_orig_to_rot = OrthoRoiDialog._affine_to_3x3(rot_affine)
        a_orig_to_disp = s @ a_orig_to_rot
        a_disp_to_orig = np.linalg.inv(a_orig_to_disp)
        return a_disp_to_orig[:2, :]

    def _refresh_display(self, reset_selection=True):
        rot_affine, rot_h, rot_w = self._compute_rotation_affine(self._full_h, self._full_w, self._rotation_deg)
        rgb_rot = cv2.warpAffine(
            self._rgb_full,
            rot_affine,
            (rot_w, rot_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        th_rot = None
        if self._th_full is not None:
            th_rot = cv2.warpAffine(
                self._th_full,
                rot_affine,
                (rot_w, rot_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        display = self._build_display_image(rgb_rot, th_rot)
        self._display = self._downscale_for_ui(display, max_dim=2048)
        self._disp_h, self._disp_w = self._display.shape[:2]
        self._rot_shape_hw = (rot_h, rot_w)
        self._display_to_original_affine = self._compute_display_to_original_affine(
            rot_affine, (rot_h, rot_w), (self._disp_h, self._disp_w)
        )

        arr_show = cv2.cvtColor(self._display, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            arr_show.data,
            arr_show.shape[1],
            arr_show.shape[0],
            arr_show.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        self.scene.clear()
        self.scene.addPixmap(QPixmap.fromImage(qimg))

        if reset_selection:
            self._points_disp.clear()
            self._closed = False
            self._point_items = []
            self._poly_item = None
            self._rect_disp = None
            self._rect_item = None
        self._redraw_polygon()
        self._redraw_rectangle()
        self._set_info_text()
        QtCore.QTimer.singleShot(0, self._fit_initial)

    @staticmethod
    def _parse_rotation_text(text):
        txt = str(text).strip().replace(",", ".")
        if txt == "":
            return 0.0
        return float(txt)

    def _apply_rotation(self, reset_selection=True, show_error=True):
        text = self.edit_rotation.text().strip()
        try:
            self._rotation_deg = self._parse_rotation_text(text)
        except ValueError:
            if show_error:
                QMessageBox.warning(self, "Invalid angle", "Please enter a valid rotation angle (float).")
            self._rotation_deg = 0.0
        self.edit_rotation.setText(f"{self._rotation_deg:.6f}".rstrip("0").rstrip(".") if self._rotation_deg != 0 else "0.0")
        self._refresh_display(reset_selection=reset_selection)

    def _on_mode_changed(self, _index):
        self._selection_mode = "polygon" if self.combo_mode.currentIndex() == 0 else "rectangle"
        self._points_disp.clear()
        self._closed = False
        self._rect_disp = None
        self._redraw_polygon()
        self._redraw_rectangle()
        self._set_info_text()

    def _clamp_scene_point(self, p):
        x = float(np.clip(p.x(), 0.0, self._disp_w - 1))
        y = float(np.clip(p.y(), 0.0, self._disp_h - 1))
        return QPointF(x, y)

    def _on_left_click(self, p):
        if self._selection_mode != "polygon":
            return
        if self._closed:
            return
        pt = self._clamp_scene_point(p)
        self._points_disp.append(pt)
        self._redraw_polygon()

    def _on_right_click(self):
        if self._selection_mode != "polygon":
            return
        if len(self._points_disp) >= 3:
            self._closed = True
            self._redraw_polygon()
            self.info_label.setText("ROI polygon closed. Press OK to apply mask, or clear to redraw.")
        else:
            self.info_label.setText("Need at least 3 points to close polygon.")

    def _on_rect_changed(self, rect):
        if self._selection_mode != "rectangle":
            return
        self._rect_disp = self._clip_rect(rect)
        self._redraw_rectangle()

    def _on_rect_finished(self, rect):
        if self._selection_mode != "rectangle":
            return
        self._rect_disp = self._clip_rect(rect)
        self._redraw_rectangle()

    def _clip_rect(self, rect):
        x1 = float(np.clip(rect.left(), 0.0, self._disp_w - 1))
        y1 = float(np.clip(rect.top(), 0.0, self._disp_h - 1))
        x2 = float(np.clip(rect.right(), 0.0, self._disp_w - 1))
        y2 = float(np.clip(rect.bottom(), 0.0, self._disp_h - 1))
        out = QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized()
        return out

    def _clear_last_point(self):
        if self._selection_mode == "rectangle":
            self._rect_disp = None
            self._redraw_rectangle()
            return
        if self._points_disp:
            self._points_disp.pop()
            self._closed = False
            self._redraw_polygon()

    def _clear_all_points(self):
        self._points_disp.clear()
        self._closed = False
        self._rect_disp = None
        self._redraw_polygon()
        self._redraw_rectangle()
        self._set_info_text()

    def _redraw_polygon(self):
        for item in self._point_items:
            if item.scene() is not None:
                self.scene.removeItem(item)
        self._point_items = []
        if self._poly_item is not None and self._poly_item.scene() is not None:
            self.scene.removeItem(self._poly_item)
        self._poly_item = None

        pen_point = QPen(QColor(255, 80, 80))
        pen_point.setWidth(2)
        brush_point = QBrush(QColor(255, 220, 220, 200))
        for idx, pt in enumerate(self._points_disp, start=1):
            r = 5.0
            circ = self.scene.addEllipse(pt.x() - r, pt.y() - r, 2 * r, 2 * r, pen_point, brush_point)
            txt = self.scene.addText(str(idx))
            configure_annotation_item(circ)
            configure_annotation_item(txt)
            txt.setDefaultTextColor(QColor(255, 50, 50))
            txt.setPos(pt.x() + r + 2, pt.y() - r - 2)
            self._point_items.extend([circ, txt])

        if len(self._points_disp) >= 2:
            poly = QPolygonF(self._points_disp)
            if self._closed:
                poly.append(self._points_disp[0])
            pen_poly = QPen(QColor(255, 255, 0))
            pen_poly.setWidth(2)
            self._poly_item = self.scene.addPolygon(poly, pen_poly, QBrush(Qt.BrushStyle.NoBrush))
            configure_annotation_item(self._poly_item)

    def _redraw_rectangle(self):
        if self._rect_item is not None and self._rect_item.scene() is not None:
            self.scene.removeItem(self._rect_item)
        self._rect_item = None
        if self._rect_disp is None:
            return
        pen_rect = QPen(QColor(255, 255, 0))
        pen_rect.setWidth(2)
        brush = QBrush(QColor(255, 255, 0, 40))
        self._rect_item = self.scene.addRect(self._rect_disp, pen_rect, brush)
        configure_annotation_item(self._rect_item)

    def accept(self):
        had_roi = bool(self._rect_disp is not None) or bool(len(self._points_disp) > 0)
        try:
            typed_angle = self._parse_rotation_text(self.edit_rotation.text())
        except ValueError:
            QMessageBox.warning(self, "Invalid angle", "Please enter a valid rotation angle (float).")
            return
        if abs(float(typed_angle) - float(self._rotation_deg)) > 1e-9:
            self._apply_rotation(reset_selection=True, show_error=True)
            if had_roi:
                QMessageBox.information(
                    self,
                    "Angle applied",
                    "Rotation angle has been applied. Please redraw the ROI on the rotated image, then validate.",
                )
                return

        if not self._points_disp and self._rect_disp is None:
            super().accept()
            return
        if self._selection_mode == "rectangle":
            if self._rect_disp is None or self._rect_disp.width() < 2 or self._rect_disp.height() < 2:
                QMessageBox.warning(self, "Invalid ROI", "Please draw a rectangle ROI.")
                return
        else:
            if len(self._points_disp) < 3 or not self._closed:
                QMessageBox.warning(
                    self,
                    "Invalid ROI",
                    "Please draw a polygon ROI with at least 3 points and close it with right click.",
                )
                return
        super().accept()

    def get_mask(self, target_hw):
        target_h, target_w = target_hw
        if not self._points_disp and self._rect_disp is None:
            return np.ones((target_h, target_w), dtype=np.uint8)
        mask_disp = np.zeros((self._disp_h, self._disp_w), dtype=np.uint8)

        if self._selection_mode == "rectangle":
            if self._rect_disp is None:
                return np.zeros((target_h, target_w), dtype=np.uint8)
            x1 = int(np.clip(round(float(self._rect_disp.left())), 0, self._disp_w - 1))
            y1 = int(np.clip(round(float(self._rect_disp.top())), 0, self._disp_h - 1))
            x2 = int(np.clip(round(float(self._rect_disp.right())), 0, self._disp_w - 1))
            y2 = int(np.clip(round(float(self._rect_disp.bottom())), 0, self._disp_h - 1))
            xa, xb = min(x1, x2), max(x1, x2)
            ya, yb = min(y1, y2), max(y1, y2)
            cv2.rectangle(mask_disp, (xa, ya), (xb, yb), color=1, thickness=-1)
        else:
            if len(self._points_disp) < 3:
                return np.zeros((target_h, target_w), dtype=np.uint8)
            pts = []
            for p in self._points_disp:
                x = int(np.clip(round(float(p.x())), 0, self._disp_w - 1))
                y = int(np.clip(round(float(p.y())), 0, self._disp_h - 1))
                pts.append([x, y])
            cv2.fillPoly(mask_disp, [np.asarray(pts, dtype=np.int32)], 1)

        if self._display_to_original_affine is None:
            return np.zeros((target_h, target_w), dtype=np.uint8)
        mask = cv2.warpAffine(
            mask_disp,
            np.asarray(self._display_to_original_affine, dtype=np.float64),
            (int(self._full_w), int(self._full_h)),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        mask = np.asarray(mask > 0, dtype=np.uint8)
        if mask.shape[:2] != (target_h, target_w):
            mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        return mask


class OrthoImportDialog(QtWidgets.QDialog):
    """Dialog to configure orthomosaic import."""

    def __init__(self, folder_path, image_files, parent=None):
        super().__init__(parent)
        self.folder_path = folder_path
        self.image_files = list(image_files)

        self.setWindowTitle("Import orthomosaics")
        self.setMinimumWidth(560)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Folder: {folder_path}"))

        form = QFormLayout()
        self.combo_rgb = QComboBox()
        self.combo_th = QComboBox()
        self.combo_rgb.addItem('None — thermal only', '')
        for name in self.image_files:
            self.combo_rgb.addItem(name, name)
        self.combo_th.addItems(self.image_files)
        form.addRow("RGB orthomosaic (optional):", self.combo_rgb)
        form.addRow("Thermal orthomosaic:", self.combo_th)

        self.check_aligned = QCheckBox("Orthos are aligned and have the same resolution")
        self.check_aligned.setChecked(True)
        self.check_georef = QCheckBox("Orthos are georeferenced")
        form.addRow("", self.check_aligned)
        form.addRow("", self.check_georef)

        self.combo_th_type = QComboBox()
        self.combo_th_type.addItems([
            "Raw thermal TIFF (embedded temperatures)",
            "White hot image (PNG/TIFF/JPG)",
        ])
        form.addRow("Thermal source type:", self.combo_th_type)

        self.edit_tmin = QLineEdit()
        self.edit_tmax = QLineEdit()
        dv = QDoubleValidator(-1000.0, 5000.0, 3, self)
        dv.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.edit_tmin.setValidator(dv)
        self.edit_tmax.setValidator(dv)
        self.edit_tmin.setText("20.0")
        self.edit_tmax.setText("60.0")
        form.addRow("White-hot min temp (C):", self.edit_tmin)
        form.addRow("White-hot max temp (C):", self.edit_tmax)

        layout.addLayout(form)

        self.label_note = QLabel(
            "RGB is optional. Transparent and NoData pixels are excluded from measurements."
        )
        self.label_note.setToolTip('Use a raw temperature TIFF or a white-hot PNG/TIFF/JPG. '
                                   'For a white-hot image, enter the original temperature range in °C. '
                                   'Black and white pixels without transparency remain valid temperatures.')
        self.label_note.setWordWrap(True)
        layout.addWidget(self.label_note)

        self.buttonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        layout.addWidget(self.buttonBox)

        self.combo_th_type.currentIndexChanged.connect(self._sync_controls)
        self.combo_rgb.currentIndexChanged.connect(self._sync_controls)
        self.combo_th.currentIndexChanged.connect(self._suggest_thermal_type)
        self._suggest_thermal_type()
        self._sync_controls()

    def _suggest_thermal_type(self, *_):
        if os.path.splitext(self.combo_th.currentText())[1].lower() in ('.png', '.jpg', '.jpeg'):
            self.combo_th_type.setCurrentIndex(1)

    def _sync_controls(self, *_):
        white_hot = self.combo_th_type.currentIndex() == 1
        self.edit_tmin.setEnabled(white_hot)
        self.edit_tmax.setEnabled(white_hot)
        self.check_aligned.setEnabled(bool(self.combo_rgb.currentData()))

    def accept(self):
        rgb_name = self.combo_rgb.currentData()
        th_name = self.combo_th.currentText()
        if not th_name:
            QMessageBox.warning(self, "Invalid selection", "Please select a Thermal file. RGB is optional.")
            return
        if rgb_name == th_name:
            QMessageBox.warning(self, "Invalid selection", "RGB and Thermal files must be different.")
            return

        if self.combo_th_type.currentIndex() == 1:
            try:
                tmin = float(self.edit_tmin.text())
                tmax = float(self.edit_tmax.text())
            except ValueError:
                QMessageBox.warning(self, "Invalid temperatures", "Please provide valid min/max temperatures.")
                return
            if not np.isfinite([tmin, tmax]).all() or tmax <= tmin:
                QMessageBox.warning(self, "Invalid temperatures", "Max temperature must be greater than min.")
                return
        super().accept()

    def get_options(self):
        th_type = "raw_tiff" if self.combo_th_type.currentIndex() == 0 else "white_hot"
        rgb_name = self.combo_rgb.currentData()
        opts = {
            "rgb_path": os.path.join(self.folder_path, rgb_name) if rgb_name else '',
            "thermal_path": os.path.join(self.folder_path, self.combo_th.currentText()),
            "aligned_same_resolution": not rgb_name or self.check_aligned.isChecked(),
            "georeferenced": self.check_georef.isChecked(),
            "thermal_type": th_type,
            "white_hot_tmin": None,
            "white_hot_tmax": None,
        }
        if th_type == "white_hot":
            opts["white_hot_tmin"] = float(self.edit_tmin.text())
            opts["white_hot_tmax"] = float(self.edit_tmax.text())
        return opts


class _OrthoPointView(ImageGraphicsView):
    pointClicked = pyqtSignal(QPointF)

    def __init__(self, parent=None):
        super().__init__(
            parent,
            pan_buttons=(Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton),
            auto_fit=True,
            zoom_factor=1.15,
        )
        self._zoom = 1.0

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pointClicked.emit(self.mapToScene(event.pos()))
        super().mousePressEvent(event)


class OrthoAlignmentDialog(QtWidgets.QDialog):
    """Point-based orthomosaic alignment with independent viewers."""

    def __init__(self, rgb_bgr, thermal_gray, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Align orthomosaics")
        self.resize(1300, 860)

        self.rgb_full = self._ensure_rgb_uint8(rgb_bgr)
        self.th_full = self._ensure_gray_uint8(thermal_gray)
        self.rgb_disp = self._downscale_for_ui(self.rgb_full)
        self.th_disp = self._downscale_for_ui(self.th_full)

        self.rgb_h_full, self.rgb_w_full = self.rgb_full.shape[:2]
        self.th_h_full, self.th_w_full = self.th_full.shape[:2]
        self.rgb_h_disp, self.rgb_w_disp = self.rgb_disp.shape[:2]
        self.th_h_disp, self.th_w_disp = self.th_disp.shape[:2]

        self.rgb_points = []  # original RGB coords
        self.th_points = []   # original thermal coords
        self._rgb_markers = []
        self._th_markers = []
        self._affine = None

        root = QVBoxLayout(self)
        split = QHBoxLayout()
        root.addLayout(split, 1)

        self.rgb_scene = QGraphicsScene(self)
        self.th_scene = QGraphicsScene(self)
        self.rgb_view = _OrthoPointView(self)
        self.th_view = _OrthoPointView(self)
        self.rgb_view.setScene(self.rgb_scene)
        self.th_view.setScene(self.th_scene)
        self.rgb_view.pointClicked.connect(lambda p: self._add_point("rgb", p))
        self.th_view.pointClicked.connect(lambda p: self._add_point("th", p))

        split.addWidget(self._build_panel("RGB orthomosaic", self.rgb_view))
        split.addWidget(self._build_panel("Thermal orthomosaic", self.th_view))

        self._set_scene_image(self.rgb_scene, self.rgb_disp, rgb=True)
        self._set_scene_image(self.th_scene, self.th_disp, rgb=False)
        self._initial_fit_done = False
        QtCore.QTimer.singleShot(0, self._fit_views_initial)

        controls = QHBoxLayout()
        root.addLayout(controls)
        self.info_label = QLabel("Add at least 3 matching points on each image (left-click). Right-drag to pan, wheel to zoom.")
        controls.addWidget(self.info_label, 1)

        self.btn_clear_last = QPushButton("Clear last pair")
        self.btn_clear_all = QPushButton("Clear all")
        self.btn_align = QPushButton("Align")
        controls.addWidget(self.btn_clear_last)
        controls.addWidget(self.btn_clear_all)
        controls.addWidget(self.btn_align)

        self.btn_clear_last.clicked.connect(self._clear_last_pair)
        self.btn_clear_all.clicked.connect(self._clear_all_points)
        self.btn_align.clicked.connect(self._align_and_preview)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        root.addWidget(button_box)

    @staticmethod
    def _ensure_rgb_uint8(img):
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = cv2.cvtColor(arr[:, :, 0].astype(np.uint8), cv2.COLOR_GRAY2BGR)
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Unsupported RGB array shape: {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    @staticmethod
    def _ensure_gray_uint8(img):
        arr = np.asarray(img)
        if arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
            elif arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            elif arr.shape[2] == 1:
                arr = arr[:, :, 0]
            else:
                raise ValueError(f"Unsupported thermal array shape: {arr.shape}")
        elif arr.ndim != 2:
            raise ValueError(f"Unsupported thermal array shape: {arr.shape}")
        if arr.dtype != np.uint8:
            arr_f = arr.astype(np.float32)
            mn = float(np.nanmin(arr_f)) if arr_f.size else 0.0
            mx = float(np.nanmax(arr_f)) if arr_f.size else 1.0
            if not np.isfinite(mn) or not np.isfinite(mx) or mx <= mn:
                arr = np.zeros(arr.shape[:2], dtype=np.uint8)
            else:
                arr = np.asarray(np.clip((arr_f - mn) / (mx - mn), 0.0, 1.0) * 255.0, dtype=np.uint8)
        return np.ascontiguousarray(arr)

    @staticmethod
    def _downscale_for_ui(arr, max_dim=2048):
        h, w = arr.shape[:2]
        m = max(h, w)
        if m <= max_dim:
            return arr
        scale = float(max_dim) / float(m)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _build_panel(self, title, view):
        box = QGroupBox(title, self)
        lay = QVBoxLayout(box)
        lay.addWidget(view)
        return box

    def _fit_views_initial(self):
        if self._initial_fit_done:
            return
        self.rgb_view.resetTransform()
        self.th_view.resetTransform()
        self.rgb_view.fit_scene()
        self.th_view.fit_scene()
        self._initial_fit_done = True

    def _set_scene_image(self, scene, arr, rgb=True):
        scene.clear()
        if rgb:
            arr_show = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            fmt = QImage.Format.Format_RGB888
        else:
            arr_show = arr
            fmt = QImage.Format.Format_Grayscale8
        qimg = QImage(arr_show.data, arr_show.shape[1], arr_show.shape[0], arr_show.strides[0], fmt).copy()
        scene.addPixmap(QPixmap.fromImage(qimg))

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._fit_views_initial)

    def _add_marker(self, scene, x, y, idx):
        r = 8.0
        pen = QPen(QColor(255, 60, 60))
        pen.setWidth(2)
        brush = QBrush(QColor(255, 220, 220, 180))
        circ = scene.addEllipse(x - r, y - r, 2 * r, 2 * r, pen, brush)
        txt = scene.addText(str(idx))
        configure_annotation_item(circ)
        configure_annotation_item(txt)
        txt.setDefaultTextColor(QColor(255, 40, 40))
        txt.setPos(x + r + 2, y - r - 2)
        return (circ, txt)

    def _add_point(self, which, scene_point):
        if which == "rgb":
            x = float(np.clip(scene_point.x(), 0, self.rgb_w_disp - 1))
            y = float(np.clip(scene_point.y(), 0, self.rgb_h_disp - 1))
            x_o = x * self.rgb_w_full / max(1, self.rgb_w_disp)
            y_o = y * self.rgb_h_full / max(1, self.rgb_h_disp)
            self.rgb_points.append((x_o, y_o))
            self._rgb_markers.append(self._add_marker(self.rgb_scene, x, y, len(self.rgb_points)))
        else:
            x = float(np.clip(scene_point.x(), 0, self.th_w_disp - 1))
            y = float(np.clip(scene_point.y(), 0, self.th_h_disp - 1))
            x_o = x * self.th_w_full / max(1, self.th_w_disp)
            y_o = y * self.th_h_full / max(1, self.th_h_disp)
            self.th_points.append((x_o, y_o))
            self._th_markers.append(self._add_marker(self.th_scene, x, y, len(self.th_points)))
        self._update_info()

    def _update_info(self):
        self.info_label.setText(
            f"RGB points: {len(self.rgb_points)} | Thermal points: {len(self.th_points)}. "
            "Need >=3 and equal counts."
        )

    def _remove_marker_pair(self, markers):
        if not markers:
            return
        circ, txt = markers.pop()
        for item in (circ, txt):
            if item is not None and item.scene() is not None:
                item.scene().removeItem(item)

    def _clear_last_pair(self):
        if self.rgb_points:
            self.rgb_points.pop()
            self._remove_marker_pair(self._rgb_markers)
        if self.th_points:
            self.th_points.pop()
            self._remove_marker_pair(self._th_markers)
        self._affine = None
        self._update_info()

    def _clear_all_points(self):
        self.rgb_points.clear()
        self.th_points.clear()
        while self._rgb_markers:
            self._remove_marker_pair(self._rgb_markers)
        while self._th_markers:
            self._remove_marker_pair(self._th_markers)
        self._affine = None
        self._update_info()

    @staticmethod
    def _show_preview(parent, rgb_disp, th_disp, affine_disp):
        h_r, w_r = rgb_disp.shape[:2]
        th_warped = cv2.warpAffine(th_disp, affine_disp, (w_r, h_r), flags=cv2.INTER_LINEAR, borderValue=0)
        th_color = cv2.applyColorMap(th_warped, cv2.COLORMAP_INFERNO)
        preview = cv2.addWeighted(rgb_disp, 0.45, th_color, 0.55, 0.0)

        dlg = QDialog(parent)
        dlg.setWindowTitle("Alignment preview")
        dlg.resize(1000, 700)
        lay = QVBoxLayout(dlg)
        lbl = QLabel()
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(lbl, 1)
        btn = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btn.rejected.connect(dlg.reject)
        btn.accepted.connect(dlg.accept)
        lay.addWidget(btn)

        rgb_show = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb_show.data, rgb_show.shape[1], rgb_show.shape[0], rgb_show.strides[0], QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        lbl.setPixmap(pix.scaled(lbl.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

        def _resize(_e):
            lbl.setPixmap(pix.scaled(lbl.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        dlg.resizeEvent = _resize
        dlg.exec()

    def _align_and_preview(self):
        if len(self.rgb_points) < 3 or len(self.th_points) < 3 or len(self.rgb_points) != len(self.th_points):
            QMessageBox.warning(self, "Not enough points", "Add at least 3 matching points on each image (same count).")
            return

        src = np.asarray(self.th_points, dtype=np.float32).reshape(-1, 1, 2)
        dst = np.asarray(self.rgb_points, dtype=np.float32).reshape(-1, 1, 2)
        affine, _inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if affine is None:
            QMessageBox.warning(self, "Alignment failed", "Could not estimate alignment from selected points.")
            return
        self._affine = affine
        sx_r = self.rgb_w_disp / max(1.0, float(self.rgb_w_full))
        sy_r = self.rgb_h_disp / max(1.0, float(self.rgb_h_full))
        sx_t = self.th_w_disp / max(1.0, float(self.th_w_full))
        sy_t = self.th_h_disp / max(1.0, float(self.th_h_full))

        sr = np.array([[sx_r, 0, 0], [0, sy_r, 0], [0, 0, 1]], dtype=np.float64)
        st_inv = np.array([[1.0 / max(sx_t, 1e-9), 0, 0], [0, 1.0 / max(sy_t, 1e-9), 0], [0, 0, 1]], dtype=np.float64)
        a = np.eye(3, dtype=np.float64)
        a[:2, :] = affine
        a_disp = sr @ a @ st_inv
        self._show_preview(self, self.rgb_disp, self.th_disp, a_disp[:2, :])

    @classmethod
    def transform_temperature_matrix(cls, temp_matrix, target_hw, params):
        from tools.orthomosaic import resample_temperature
        return resample_temperature(temp_matrix, target_hw, affine=params.get('affine_matrix', []))

    @classmethod
    def transform_valid_mask(cls, src_shape_hw, target_hw, params):
        src_h, src_w = src_shape_hw
        target_h, target_w = target_hw
        affine = np.asarray(params.get("affine_matrix", []), dtype=np.float64)
        if affine.shape != (2, 3):
            raise ValueError("Missing or invalid affine_matrix in alignment params")
        src = np.ones((int(src_h), int(src_w)), dtype=np.uint8)
        mask = cv2.warpAffine(
            src,
            affine,
            (int(target_w), int(target_h)),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return mask

    def accept(self):
        if self._affine is None:
            QMessageBox.warning(self, "Alignment not computed", "Press 'Align' first, then validate with OK.")
            return
        super().accept()

    def get_params(self):
        if self._affine is None:
            return {}
        return {"affine_matrix": self._affine.tolist()}


class PointToPointAlignmentDialog(QtWidgets.QDialog):
    """Estimate zoom, offsets and optional residual radial lens deformation."""

    _PAIR_COLORS = [
        QColor(255, 70, 70),
        QColor(70, 210, 255),
        QColor(255, 210, 60),
        QColor(120, 255, 120),
        QColor(220, 100, 255),
        QColor(255, 150, 60),
        QColor(80, 255, 220),
        QColor(255, 110, 190),
    ]

    def __init__(self, img_object, temp_folder, rgb_bgr, ir_bgr, theta, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Point-to-point matching")
        self.resize(1400, 900)

        self.img_object = img_object
        self.temp_folder = temp_folder
        self.theta = list(tt.lens_alignment.normalize_theta(theta, getattr(img_object, 'lens_deformation', 0.0)))
        self.rgb_full = OrthoAlignmentDialog._ensure_rgb_uint8(rgb_bgr)
        self.ir_full = OrthoAlignmentDialog._ensure_rgb_uint8(ir_bgr)
        self.rgb_disp = OrthoAlignmentDialog._downscale_for_ui(self.rgb_full)
        self.ir_disp = OrthoAlignmentDialog._downscale_for_ui(self.ir_full)

        self.rgb_h_full, self.rgb_w_full = self.rgb_full.shape[:2]
        self.ir_h_full, self.ir_w_full = self.ir_full.shape[:2]
        self.rgb_h_disp, self.rgb_w_disp = self.rgb_disp.shape[:2]
        self.ir_h_disp, self.ir_w_disp = self.ir_disp.shape[:2]

        self.rgb_points = []
        self.ir_points = []
        self._rgb_markers = []
        self._ir_markers = []
        self._residual_items = []
        self._fit_result = None

        root = QVBoxLayout(self)
        instruction = QLabel(
            "Click one point in RGB, then the corresponding point in IR. "
            "Use features visible in both images and distribute points across the frame. "
            "Right-drag to pan and use the mouse wheel to zoom."
        )
        instruction.setWordWrap(True)
        root.addWidget(instruction)

        lens_controls = QHBoxLayout()
        lens_controls.addWidget(QLabel('Lens deformation'))
        self.lens_spin = QDoubleSpinBox(self)
        self.lens_spin.setRange(-.25, .25)
        self.lens_spin.setDecimals(4)
        self.lens_spin.setSingleStep(.005)
        self.lens_spin.setValue(self.theta[3])
        self.lens_spin.setToolTip('Negative: barrel · Positive: pincushion · Zero: XML calibration only')
        lens_controls.addWidget(self.lens_spin)
        self.optimize_lens_cb = QCheckBox('Optimize lens deformation', self)
        self.optimize_lens_cb.setChecked(True)
        lens_controls.addWidget(self.optimize_lens_cb)
        lens_controls.addWidget(InfoTipButton(
            'This single coefficient adds radial deformation after the XML IR calibration. '
            'Negative adds barrel deformation; positive adds pincushion deformation. '
            'The coefficient is the fractional radial displacement at the IR frame corners.\n'
            'Lens optimization needs at least 4 pairs, preferably 6–10 near both the centre and edges. '
            'Uncheck optimization to keep a manually chosen value and fit only zoom/offsets. '
            'Raw temperatures and annotation coordinates stay unchanged.', self,
            name='Lens alignment information'))
        lens_controls.addStretch()
        root.addLayout(lens_controls)

        self.viewer_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.viewer_splitter.setChildrenCollapsible(False)
        root.addWidget(self.viewer_splitter, 1)
        self.rgb_scene = QGraphicsScene(self)
        self.ir_scene = QGraphicsScene(self)
        self.rgb_view = _OrthoPointView(self)
        self.ir_view = _OrthoPointView(self)
        for view in (self.rgb_view, self.ir_view):
            # Ignore the scene-derived size hint: both image placeholders must
            # receive equal space even when RGB has many more source pixels.
            view.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
            view.setMinimumSize(280, 240)
        self.rgb_view.setScene(self.rgb_scene)
        self.ir_view.setScene(self.ir_scene)
        self.rgb_view.pointClicked.connect(lambda p: self._add_point("rgb", p))
        self.ir_view.pointClicked.connect(lambda p: self._add_point("ir", p))
        self.rgb_panel = self._build_panel("RGB image", self.rgb_view)
        self.ir_panel = self._build_panel("Undistorted infrared image", self.ir_view)
        self.viewer_splitter.addWidget(self.rgb_panel)
        self.viewer_splitter.addWidget(self.ir_panel)
        self.viewer_splitter.setStretchFactor(0, 1)
        self.viewer_splitter.setStretchFactor(1, 1)
        self.viewer_splitter.setSizes([1, 1])

        self._set_scene_image(self.rgb_scene, self.rgb_disp)
        self._set_scene_image(self.ir_scene, self.ir_disp)
        self._initial_fit_done = False
        QtCore.QTimer.singleShot(0, self._equalize_viewer_panels)
        QtCore.QTimer.singleShot(0, self._fit_views_initial)

        self.info_label = QLabel()
        root.addWidget(self.info_label)
        self.result_label = QLabel("Alignment has not been calculated yet.")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.result_label)

        controls = QHBoxLayout()
        root.addLayout(controls)
        self.btn_clear_last = QPushButton("Remove last pair")
        self.btn_clear_all = QPushButton("Clear all")
        self.btn_align = QPushButton("Align")
        self.btn_preview = QPushButton("Preview overlay")
        self.btn_preview.setEnabled(False)
        controls.addWidget(self.btn_clear_last)
        controls.addWidget(self.btn_clear_all)
        controls.addStretch(1)
        controls.addWidget(self.btn_align)
        controls.addWidget(self.btn_preview)

        self.btn_clear_last.clicked.connect(self._clear_last_pair)
        self.btn_clear_all.clicked.connect(self._clear_all_points)
        self.btn_align.clicked.connect(self._align_and_preview)
        self.btn_preview.clicked.connect(self._show_alignment_preview)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.apply_button = self.button_box.button(QDialogButtonBox.StandardButton.Ok)
        self.apply_button.setText("Apply alignment")
        self.apply_button.setEnabled(False)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        root.addWidget(self.button_box)
        self.lens_spin.valueChanged.connect(self._on_lens_settings_changed)
        self.optimize_lens_cb.toggled.connect(self._on_lens_settings_changed)
        self._update_info()

    def _on_lens_settings_changed(self, *_):
        self.theta[3] = self.lens_spin.value()
        self._invalidate_fit()
        self._update_info()

    @staticmethod
    def _build_panel(title, view):
        box = QGroupBox(title)
        box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(box)
        layout.addWidget(view)
        return box

    def _equalize_viewer_panels(self):
        available = max(2, self.viewer_splitter.width() - self.viewer_splitter.handleWidth())
        half = available // 2
        self.viewer_splitter.setSizes([half, available - half])

    @staticmethod
    def _set_scene_image(scene, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        scene.addPixmap(QPixmap.fromImage(qimg))
        scene.setSceneRect(0, 0, rgb.shape[1], rgb.shape[0])

    def _fit_views_initial(self):
        if self._initial_fit_done:
            return
        self.rgb_view.resetTransform()
        self.ir_view.resetTransform()
        self.rgb_view.fit_scene()
        self.ir_view.fit_scene()
        self._initial_fit_done = True

    def _pair_color(self, pair_index):
        return self._PAIR_COLORS[pair_index % len(self._PAIR_COLORS)]

    def _add_marker(self, scene, x, y, pair_index):
        color = self._pair_color(pair_index)
        radius = 7.0
        pen = QPen(color)
        pen.setWidth(3)
        brush = QBrush(QColor(color.red(), color.green(), color.blue(), 90))
        circle = scene.addEllipse(
            x - radius,
            y - radius,
            radius * 2,
            radius * 2,
            pen,
            brush,
        )
        text_item = scene.addText(str(pair_index + 1))
        configure_annotation_item(circle)
        configure_annotation_item(text_item)
        text_item.setDefaultTextColor(color)
        text_item.setPos(x + radius + 2, y - radius - 4)
        circle.setZValue(10)
        text_item.setZValue(11)
        return circle, text_item

    @staticmethod
    def _remove_marker(scene, marker):
        if marker is None:
            return
        for item in marker:
            if item is not None and item.scene() is scene:
                scene.removeItem(item)

    def _invalidate_fit(self):
        self._fit_result = None
        self.apply_button.setEnabled(False)
        self.btn_preview.setEnabled(False)
        self.result_label.setText("Points changed. Press Align to calculate a new proposal.")
        self._clear_residual_items()

    def _add_point(self, which, scene_point):
        expected = "rgb" if len(self.rgb_points) == len(self.ir_points) else "ir"
        if which != expected:
            requested = "RGB" if expected == "rgb" else "infrared"
            self.info_label.setText(f"Select the next point in the {requested} image.")
            return

        target_scene = self.rgb_scene if which == "rgb" else self.ir_scene
        if not target_scene.sceneRect().contains(scene_point):
            self._update_info()
            return
        self._invalidate_fit()
        if which == "rgb":
            x = float(np.clip(scene_point.x(), 0, self.rgb_w_disp - 1))
            y = float(np.clip(scene_point.y(), 0, self.rgb_h_disp - 1))
            full_point = (
                x * self.rgb_w_full / max(1, self.rgb_w_disp),
                y * self.rgb_h_full / max(1, self.rgb_h_disp),
            )
            pair_index = len(self.rgb_points)
            self.rgb_points.append(full_point)
            self._rgb_markers.append(self._add_marker(self.rgb_scene, x, y, pair_index))
        else:
            x = float(np.clip(scene_point.x(), 0, self.ir_w_disp - 1))
            y = float(np.clip(scene_point.y(), 0, self.ir_h_disp - 1))
            full_point = (
                x * self.ir_w_full / max(1, self.ir_w_disp),
                y * self.ir_h_full / max(1, self.ir_h_disp),
            )
            pair_index = len(self.ir_points)
            self.ir_points.append(full_point)
            self._ir_markers.append(self._add_marker(self.ir_scene, x, y, pair_index))
        self._update_info()

    def _update_info(self):
        complete = min(len(self.rgb_points), len(self.ir_points))
        if len(self.rgb_points) > len(self.ir_points):
            next_text = f"Select infrared point {len(self.rgb_points)}."
        else:
            next_text = f"Select RGB point {len(self.rgb_points) + 1}."
        minimum = 4 if self.optimize_lens_cb.isChecked() else 3
        ready = complete >= minimum and len(self.rgb_points) == len(self.ir_points)
        requirement = "Ready to align." if ready else f"At least {minimum} complete pairs are required."
        self.info_label.setText(
            f"Complete pairs: {complete}. {next_text} {requirement}"
        )
        self.btn_align.setEnabled(
            ready
        )
        self.btn_clear_last.setEnabled(bool(self.rgb_points or self.ir_points))
        self.btn_clear_all.setEnabled(bool(self.rgb_points or self.ir_points))

    def _clear_last_pair(self):
        self._invalidate_fit()
        if len(self.rgb_points) > len(self.ir_points):
            self.rgb_points.pop()
            self._remove_marker(self.rgb_scene, self._rgb_markers.pop())
        elif self.rgb_points and self.ir_points:
            self.rgb_points.pop()
            self.ir_points.pop()
            self._remove_marker(self.rgb_scene, self._rgb_markers.pop())
            self._remove_marker(self.ir_scene, self._ir_markers.pop())
        self._update_info()

    def _clear_all_points(self):
        self._invalidate_fit()
        while self._rgb_markers:
            self._remove_marker(self.rgb_scene, self._rgb_markers.pop())
        while self._ir_markers:
            self._remove_marker(self.ir_scene, self._ir_markers.pop())
        self.rgb_points.clear()
        self.ir_points.clear()
        self._update_info()

    def _clear_residual_items(self):
        while self._residual_items:
            item = self._residual_items.pop()
            if item is not None and item.scene() is self.ir_scene:
                self.ir_scene.removeItem(item)

    def _draw_residuals(self):
        self._clear_residual_items()
        if self._fit_result is None:
            return
        predicted = self._fit_result["predicted_ir_points"]
        errors = self._fit_result["errors"]
        inliers = self._fit_result["inlier_mask"]
        sx = self.ir_w_disp / max(1.0, float(self.ir_w_full))
        sy = self.ir_h_disp / max(1.0, float(self.ir_h_full))
        for index, (selected, proposed) in enumerate(zip(self.ir_points, predicted)):
            x1, y1 = selected[0] * sx, selected[1] * sy
            x2, y2 = proposed[0] * sx, proposed[1] * sy
            color = QColor(80, 255, 100) if bool(inliers[index]) else QColor(255, 70, 70)
            pen = QPen(color)
            pen.setWidth(2)
            line = self.ir_scene.addLine(x1, y1, x2, y2, pen)
            radius = 4.0
            predicted_marker = self.ir_scene.addEllipse(
                x2 - radius,
                y2 - radius,
                radius * 2,
                radius * 2,
                pen,
                QBrush(Qt.BrushStyle.NoBrush),
            )
            configure_annotation_item(line)
            configure_annotation_item(predicted_marker)
            tooltip = f"Pair {index + 1}: {float(errors[index]):.2f} IR pixels"
            line.setToolTip(tooltip)
            predicted_marker.setToolTip(tooltip)
            line.setZValue(8)
            predicted_marker.setZValue(9)
            self._residual_items.extend([line, predicted_marker])

    def _coverage_warning(self):
        points = np.asarray(self.rgb_points, dtype=np.float64)
        span_x = float(np.ptp(points[:, 0])) / max(1.0, float(self.rgb_w_full))
        span_y = float(np.ptp(points[:, 1])) / max(1.0, float(self.rgb_h_full))
        if span_x < 0.2 or span_y < 0.2:
            return " Point coverage is narrow; add points farther apart for a more reliable fit."
        return ""

    def _align_and_preview(self):
        minimum = 4 if self.optimize_lens_cb.isChecked() else 3
        if len(self.rgb_points) < minimum or len(self.rgb_points) != len(self.ir_points):
            QMessageBox.warning(
                self,
                "Not enough points",
                f"Add at least {minimum} complete RGB/infrared point pairs.",
            )
            return
        try:
            result = tt.fit_rgb_to_ir_alignment(
                self.rgb_points,
                self.ir_points,
                self.rgb_full.shape[:2],
                self.ir_full.shape[:2],
                initial_theta=self.theta,
                optimize_lens=self.optimize_lens_cb.isChecked(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Alignment failed", str(exc))
            return
        if not result["success"]:
            QMessageBox.warning(self, "Alignment failed", result["message"])
            return

        self._fit_result = result
        self.theta = [float(v) for v in result["theta"]]
        with QtCore.QSignalBlocker(self.lens_spin):
            self.lens_spin.setValue(self.theta[3])
        inlier_count = int(np.count_nonzero(result["inlier_mask"]))
        total = len(self.rgb_points)
        self.result_label.setText(
            f"Proposed alignment — zoom: {self.theta[0]:.5f}, "
            f"x-offset: {self.theta[2]:.2f}, y-offset: {self.theta[1]:.2f}. "
            f"Lens deformation: {self.theta[3]:+.4f}. "
            f"RMS: {result['rms']:.2f} px; inlier RMS: {result['inlier_rms']:.2f} px; "
            f"maximum: {result['max_error']:.2f} px; points used: {inlier_count}/{total}."
            + self._coverage_warning()
            + (' Lens correction reached its safety limit; check correspondences.'
               if result.get('lens_at_limit') else '')
        )
        self._draw_residuals()
        self.apply_button.setEnabled(True)
        self.btn_preview.setEnabled(True)
        self._show_alignment_preview()

    def _show_alignment_preview(self):
        if self._fit_result is None:
            return
        try:
            _mse, aligned_rgb, _lines_rgb, _lines_ir = tt.process_th_image_with_zoom(
                self.img_object,
                self.temp_folder,
                self.theta,
                prepare_ir=False,
                cv_rgb=self.rgb_full,
                cv_ir=self.ir_full,
                write_files=False,
                return_arrays=True,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Preview failed", str(exc))
            return

        if aligned_rgb.shape[:2] != self.ir_full.shape[:2]:
            aligned_rgb = cv2.resize(
                aligned_rgb,
                (self.ir_w_full, self.ir_h_full),
                interpolation=cv2.INTER_AREA,
            )
        ir_gray = cv2.cvtColor(self.ir_full, cv2.COLOR_BGR2GRAY)
        ir_color = cv2.applyColorMap(ir_gray, cv2.COLORMAP_INFERNO)
        blend = cv2.addWeighted(aligned_rgb, 0.55, ir_color, 0.45, 0.0)

        ir_edges = tt.create_lines(self.ir_full, bil=False, mode=1)
        edge_overlay = aligned_rgb.copy()
        edge_overlay[ir_edges > 0] = (255, 0, 255)
        cv2.putText(blend, "RGB / IR blend", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(edge_overlay, "IR edges on RGB", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        preview = np.hstack((blend, edge_overlay))
        preview = OrthoAlignmentDialog._downscale_for_ui(preview, max_dim=2200)

        preview_dialog = QDialog(self)
        preview_dialog.setWindowTitle("Point-to-point alignment preview")
        preview_dialog.resize(1200, 760)
        layout = QVBoxLayout(preview_dialog)
        label = QLabel()
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label, 1)
        metrics = QLabel(self.result_label.text())
        metrics.setWordWrap(True)
        layout.addWidget(metrics)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(preview_dialog.reject)
        layout.addWidget(buttons)

        rgb_preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb_preview.data,
            rgb_preview.shape[1],
            rgb_preview.shape[0],
            rgb_preview.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(qimg)

        def update_pixmap():
            label.setPixmap(
                pixmap.scaled(
                    label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

        def resize_event(event):
            update_pixmap()
            QDialog.resizeEvent(preview_dialog, event)

        preview_dialog.resizeEvent = resize_event
        QtCore.QTimer.singleShot(0, update_pixmap)
        preview_dialog.exec()

    def accept(self):
        if self._fit_result is None:
            QMessageBox.warning(
                self,
                "Alignment not calculated",
                "Press Align and review the proposed alignment before applying it.",
            )
            return
        super().accept()


class DialogSelectImages(QtWidgets.QDialog):
    def __init__(self, img_list, preselect_indices=None, parent=None):
        super().__init__(parent)

        self.img_list = list(img_list)
        self.list_model = QtGui.QStandardItemModel()

        self.setWindowTitle("Select images")
        layout = QVBoxLayout(self)

        self.listView = QtWidgets.QListView()
        self.listView.setModel(self.list_model)
        self.listView.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(self.listView)

        self.buttonBox = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        layout.addWidget(self.buttonBox)

        for img_name in self.img_list:
            item = QtGui.QStandardItem(str(img_name))
            self.list_model.appendRow(item)

        if preselect_indices is None:
            return

        selection_model = self.listView.selectionModel()
        for idx in preselect_indices:
            if idx < 0 or idx >= len(self.img_list):
                continue
            model_index = self.list_model.index(idx, 0)
            selection_model.select(model_index, QtCore.QItemSelectionModel.SelectionFlag.Select)

    def get_selected_indices(self):
        selected_indexes = self.listView.selectedIndexes()
        return sorted({index.row() for index in selected_indexes})


def _configure_export_dialog_controls(dialog, rgb_undistort_default=False, *,
                                      annotations_available=None):
    """Normalize export controls shared by single and batch dialogs."""
    dialog.spinBox.setMinimumWidth(84)
    dialog.spinBox.setMinimum(1)
    dialog.spinBox.setMaximumWidth(120)
    dialog.spinBox.setAlignment(Qt.AlignmentFlag.AlignCenter)
    dialog.spinBox.setSuffix(" x")
    dialog.spinBox.setToolTip("Integer scale applied to exported infrared images")
    if hasattr(dialog, "label_3"):
        dialog.label_3.hide()

    rgb_checkbox = dialog.checkBox_undis_rgb
    rgb_checkbox.setChecked(bool(rgb_undistort_default))

    def update_rgb_undistort_visibility(_checked=False):
        has_rgb_export = any(
            checkbox.isChecked()
            for checkbox in (
                dialog.checkBox_exp_rgb,
                dialog.checkBox_exp_crop,
                dialog.checkBox_exp_side,
            )
        )
        rgb_checkbox.setVisible(has_rgb_export)
        rgb_checkbox.setEnabled(has_rgb_export)

    for checkbox in (
        dialog.checkBox_exp_rgb,
        dialog.checkBox_exp_crop,
        dialog.checkBox_exp_side,
    ):
        checkbox.toggled.connect(update_rgb_undistort_visibility)
    update_rgb_undistort_visibility()

    annotations = dialog.checkBox_annotations
    annotations.setVisible(annotations_available is not None)
    annotations.setEnabled(bool(annotations_available))
    if annotations_available is False:
        annotations.setToolTip('There are no visible annotations on the current image.')
    # Measurements use the calibrated, undistorted thermal coordinate system.
    # Preserve the user's plain-export choice when annotations are turned off.
    plain_undistort = [dialog.checkBox_undis.isChecked()]

    def update_annotation_coordinates(checked):
        if checked:
            plain_undistort[0] = dialog.checkBox_undis.isChecked()
            dialog.checkBox_undis.setChecked(True)
            dialog.checkBox_undis.setEnabled(False)
            dialog.checkBox_undis.setToolTip('Annotations require the calibrated thermal coordinate system.')
        else:
            dialog.checkBox_undis.setEnabled(True)
            dialog.checkBox_undis.setChecked(plain_undistort[0])
            dialog.checkBox_undis.setToolTip('')

    annotations.toggled.connect(update_annotation_coordinates)


class DialogSingleImageExport(QtWidgets.QDialog):
    """Batch-style export dialog dedicated to current image only."""

    def __init__(self, default_folder, parameters_style, parameters_temp, parameters_radiometric, parent=None,
                 rgb_undistort_default=False, annotations_available=True):
        super().__init__(parent)
        basepath = str(config.BASE_DIR)
        basename = 'export_dialog'
        uifile = os.path.join(basepath, 'ui/%s.ui' % basename)
        loadUi(uifile, self)

        self.setWindowTitle("Export current image")

        self.comboBox_naming.addItems(['Rename files', 'Keep IR names', 'Match IR with RGB names'])
        self.comboBox_img_format.addItems(['PNG', 'JPG'])
        self.comboBox_export_mode.addItems(['Use current image settings', 'Use individual image settings'])
        _configure_export_dialog_controls(self, rgb_undistort_default,
                                          annotations_available=annotations_available)

        # Hide multi-image selection widgets (single active image only)
        self.listView.hide()
        if hasattr(self, "gridLayout"):
            self.gridLayout.setColumnStretch(0, 1)
            self.gridLayout.setColumnStretch(1, 0)
        self.resize(760, 640)

        # Button actions
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        # Set initial parameters
        desc = (f'Palette parameters: \n'
                f'- palette: {parameters_style[0]}')
        self.label_current_settings.setText(desc)
        self.lineEdit.setText(default_folder)

        # Browse folder button
        self.pushButton.clicked.connect(self.browse_folder)

    def browse_folder(self):
        folder_path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder_path:
            self.lineEdit.setText(folder_path)


class DialogBatchExport(QtWidgets.QDialog):
    """
    Dialog that allows the user to choose batch export options.
    """

    def __init__(self, img_list, default_folder, parameters_style, parameters_temp, parameters_radiometric,
                 parent=None, rgb_undistort_default=False, preselect_indices=None):
        super().__init__(parent)
        basepath = str(config.BASE_DIR)
        basename = 'export_dialog'
        uifile = os.path.join(basepath, 'ui/%s.ui' % basename)
        loadUi(uifile, self)

        self.comboBox_naming.addItems(['Rename files', 'Keep IR names', 'Match IR with RGB names'])
        self.comboBox_img_format.addItems(['PNG', 'JPG'])
        self.comboBox_export_mode.addItems(['Use current image settings', 'Use individual image settings'])
        _configure_export_dialog_controls(self, rgb_undistort_default)

        # ListView Setup
        self.img_list = img_list
        self.list_model = QtGui.QStandardItemModel()
        self.listView.setModel(self.list_model)

        # Enable multi-selection mode (Shift+Click, Ctrl+Click supported)
        self.listView.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)

        self.populate_list_view(preselect_indices)
        self.listView.selectionModel().selectionChanged.connect(self._update_export_selection)
        self._update_export_selection()

        # Button actions
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        # Set initial parameters
        desc = (f'Palette parameters: \n'
                f'- palette: {parameters_style[0]}')
        self.label_current_settings.setText(desc)
        self.lineEdit.setText(default_folder)

        # Browse folder button
        self.pushButton.clicked.connect(self.browse_folder)

    def populate_list_view(self, preselect_indices=None):
        """
        Populate pictures; retain global row indices even for a partial selection.
        """
        for img_name in self.img_list:
            item = QtGui.QStandardItem(img_name)
            item.setEditable(False)
            self.list_model.appendRow(item)

        if preselect_indices is None:
            self.listView.selectAll()
        else:
            selection = self.listView.selectionModel()
            valid_rows = sorted({row for row in preselect_indices if 0 <= row < len(self.img_list)})
            for row in valid_rows:
                selection.select(self.list_model.index(row, 0), QtCore.QItemSelectionModel.SelectionFlag.Select)
            if valid_rows:
                index = self.list_model.index(valid_rows[0], 0)
                selection.setCurrentIndex(index, QtCore.QItemSelectionModel.SelectionFlag.NoUpdate)
                self.listView.scrollTo(index)

    def get_selected_indices(self):
        """
        Get indices of selected images.
        """
        selected_indexes = self.listView.selectedIndexes()
        return sorted(index.row() for index in selected_indexes)

    def _update_export_selection(self, *_):
        count = len(self.get_selected_indices())
        self.setWindowTitle(f'Batch export — {count} pictures selected')
        self.buttonBox.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setEnabled(count > 0)

    def accept(self):
        if self.get_selected_indices():
            super().accept()

    def browse_folder(self):
        """
        Open a QFileDialog to select a folder.
        """
        folder_path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder_path:
            self.lineEdit.setText(folder_path)


class DialogOptions(QtWidgets.QDialog):
    """
    Dialog that allows the user to choose application options (e.g. temperature unit).
    """

    def __init__(self, current_temp_unit='C', parent=None):
        super().__init__(parent)
        basepath = str(config.BASE_DIR)
        uifile = os.path.join(basepath, 'ui/options_dialog.ui')
        loadUi(uifile, self)

        self.comboBox_temp_unit.addItems(['°C (Celsius)', '°F (Fahrenheit)'])
        if current_temp_unit == 'F':
            self.comboBox_temp_unit.setCurrentIndex(1)
        else:
            self.comboBox_temp_unit.setCurrentIndex(0)

    def get_temp_unit(self):
        return 'F' if self.comboBox_temp_unit.currentIndex() == 1 else 'C'


class DialogEdgeOptions(QtWidgets.QDialog):
    """
    Dialog that allows the user to choose advances thermography options
    """

    def __init__(self, parameters, parent=None):
        QtWidgets.QDialog.__init__(self)
        basepath = str(config.BASE_DIR)
        basename = 'edge_options'
        uifile = os.path.join(basepath, 'ui/%s.ui' % basename)
        loadUi(uifile, self)
        self.comboBox_blur_size.addItems([str(3), str(5), str(7)])
        self.comboBox_color.addItems(list(tt.BGR_COLORS.keys()))
        self.comboBox_method.addItems(tt.EDGE_METHODS)

        # button actions
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        self.checkBox.stateChanged.connect(self.toggle_combo)

        # set initial parameters
        self.parameters = parameters
        self.set_ini_param()
        self.toggle_combo()

    def set_ini_param(self):
        # Set initial values for combo boxes if parameters are provided
        self.comboBox_method.setCurrentIndex(self.parameters[0])

        index = self.comboBox_color.findText(self.parameters[1], QtCore.Qt.MatchFlag.MatchFixedString)
        if index >= 0:
            self.comboBox_color.setCurrentIndex(index)

        if self.parameters[2]:
            self.checkBox_bil.setChecked(True)
        else:
            self.checkBox_bil.setChecked(False)

        if self.parameters[3]:
            self.checkBox.setChecked(True)
        else:
            self.checkBox.setChecked(False)

        index = self.comboBox_blur_size.findText(str(self.parameters[4]), QtCore.Qt.MatchFlag.MatchFixedString)
        if index >= 0:
            self.comboBox_blur_size.setCurrentIndex(index)

        op_value = self.parameters[5]
        self.horizontalSlider.setValue(int(op_value * 100))

    def toggle_combo(self):
        if self.checkBox.isChecked():
            self.comboBox_blur_size.setEnabled(True)
        else:
            self.comboBox_blur_size.setEnabled(False)

# ReportConfigDialog
class TextInputDialog(QtWidgets.QDialog):
    """Dialog for entering text content for report sections."""
    def __init__(self, title, initial_text="", placeholder="", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(500)
        self.setMinimumHeight(300)
        
        layout = QVBoxLayout(self)
        
        # Text editor
        self.text_edit = QTextEdit()
        self.text_edit.setText(initial_text)
        self.text_edit.setPlaceholderText(placeholder)
        layout.addWidget(self.text_edit)
        
        # Buttons
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
    
    def get_text(self):
        return self.text_edit.toPlainText()


class ReportConfigDialog(QtWidgets.QDialog):
    """Dialog for configuring report generation settings."""
    def __init__(self, parent=None, images=None):
        super().__init__(parent)
        self.setWindowTitle('Report Configuration')
        self.setMinimumWidth(600)
        self.setMinimumHeight(600)  # Reduced height
        
        # Store the image list
        self.images = images or []
        
        # Initialize text content
        self.objectives_content = "Survey the site for heat loss and insulation issues."
        self.site_conditions_content = "Sunny, 15°C, no wind. Location: Brussels."
        self.flight_details_content = "Drone: DJI Mavic 2; Altitude: 50m; Duration: 20 min."
        
        # Create layout
        layout = QVBoxLayout(self)
        
        # Style selection
        style_group = QGroupBox("Report Style")
        style_layout = QVBoxLayout()
        
        self.style_combo = QComboBox()
        self.style_combo.addItems(['modern_blue', 'classic_gray', 'dark_elegant', 'vibrant_thermal'])
        style_layout.addWidget(QLabel("Select a style template:"))
        style_layout.addWidget(self.style_combo)
        
        # Add title and subtitle fields
        style_layout.addWidget(QLabel("Report Title:"))
        self.title_edit = QLineEdit("Infrared Survey Report")
        style_layout.addWidget(self.title_edit)
        
        style_layout.addWidget(QLabel("Report Subtitle (optional):"))
        self.subtitle_edit = QLineEdit()
        style_layout.addWidget(self.subtitle_edit)
        
        style_group.setLayout(style_layout)
        layout.addWidget(style_group)
        
        # Report sections - now with buttons
        sections_group = QGroupBox("Report Content")
        sections_layout = QGridLayout()
        
        # Row 0: Objectives
        sections_layout.addWidget(QLabel("Objectives:"), 0, 0)
        self.objectives_preview = QLabel(self.get_preview_text(self.objectives_content))
        self.objectives_preview.setWordWrap(True)
        sections_layout.addWidget(self.objectives_preview, 0, 1)
        self.objectives_button = QPushButton("Edit...")
        self.objectives_button.clicked.connect(self.edit_objectives)
        sections_layout.addWidget(self.objectives_button, 0, 2)
        
        # Row 1: Site conditions
        sections_layout.addWidget(QLabel("Site and Conditions:"), 1, 0)
        self.site_conditions_preview = QLabel(self.get_preview_text(self.site_conditions_content))
        self.site_conditions_preview.setWordWrap(True)
        sections_layout.addWidget(self.site_conditions_preview, 1, 1)
        self.site_conditions_button = QPushButton("Edit...")
        self.site_conditions_button.clicked.connect(self.edit_site_conditions)
        sections_layout.addWidget(self.site_conditions_button, 1, 2)
        
        # Row 2: Flight details
        sections_layout.addWidget(QLabel("Flight Details:"), 2, 0)
        self.flight_details_preview = QLabel(self.get_preview_text(self.flight_details_content))
        self.flight_details_preview.setWordWrap(True)
        sections_layout.addWidget(self.flight_details_preview, 2, 1)
        self.flight_details_button = QPushButton("Edit...")
        self.flight_details_button.clicked.connect(self.edit_flight_details)
        sections_layout.addWidget(self.flight_details_button, 2, 2)
        
        # Set column stretch
        sections_layout.setColumnStretch(1, 1)  # Make the preview column expandable
        
        sections_group.setLayout(sections_layout)
        layout.addWidget(sections_group)
        
        # Image Selection
        images_group = QGroupBox("Images to Include")
        images_layout = QVBoxLayout()
        
        # Add description label
        images_layout.addWidget(QLabel("Select images to include in the report:"))
        
        # Create list view for image selection
        self.list_view = QtWidgets.QListView()
        self.list_model = QtGui.QStandardItemModel()
        self.list_view.setModel(self.list_model)
        
        # Enable multi-selection mode
        self.list_view.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        
        # Set a reasonable size for the list view
        self.list_view.setMinimumHeight(150)
        
        # Add select all/none buttons
        selection_buttons_layout = QHBoxLayout()
        self.select_all_button = QPushButton("Select All")
        self.select_none_button = QPushButton("Select None")
        self.select_all_button.clicked.connect(self.list_view.selectAll)
        self.select_none_button.clicked.connect(self.list_view.clearSelection)
        selection_buttons_layout.addWidget(self.select_all_button)
        selection_buttons_layout.addWidget(self.select_none_button)
        
        # Add to layout
        images_layout.addWidget(self.list_view)
        images_layout.addLayout(selection_buttons_layout)
        images_group.setLayout(images_layout)
        layout.addWidget(images_group)
        
        # Output path
        output_group = QGroupBox("Output Settings")
        output_layout = QHBoxLayout()
        
        self.output_path = QLineEdit()
        self.output_path.setText("my_report.docx")
        output_layout.addWidget(QLabel("Output File:"))
        output_layout.addWidget(self.output_path)
        
        self.browse_button = QPushButton("Browse...")
        self.browse_button.clicked.connect(self.browse_output_path)
        output_layout.addWidget(self.browse_button)
        
        output_group.setLayout(output_layout)
        layout.addWidget(output_group)
        
        # Include summary checkbox
        self.include_summary = QCheckBox("Include summary of findings")
        self.include_summary.setChecked(True)
        layout.addWidget(self.include_summary)
        
        # Populate the image list if images are provided
        self.populate_image_list()
        
        # Buttons
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
        
        # Set window icon if available
        try:
            self.setWindowIcon(QIcon(res.find('img/app_icon.png')))
        except:
            pass
    
    def browse_output_path(self):
        """Open a file dialog to select the output path for the report."""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Report As",
            self.output_path.text(),
            "Word Documents (*.docx)"
        )
        if file_path:
            # Add .docx extension if not present
            if not file_path.lower().endswith('.docx'):
                file_path += '.docx'
            self.output_path.setText(file_path)
    
    def populate_image_list(self):
        """Populate the list view with available images."""
        # Clear the model first
        self.list_model.clear()
        
        # Add each image to the list
        for i, img in enumerate(self.images):
            # Try to get a descriptive name for the image
            if hasattr(img, 'path') and img.path:
                _, filename = os.path.split(img.path)
                display_name = f"Image {i}: {filename}"
            else:
                display_name = f"Image {i}"
            
            # Check if the image should be included in the report based on its property
            include_in_report = getattr(img, 'include_in_report', True)
                
            item = QtGui.QStandardItem(display_name)
            item.setCheckable(True)
            item.setCheckState(Qt.CheckState.Checked if include_in_report else Qt.CheckState.Unchecked)
            self.list_model.appendRow(item)
    
    def get_selected_image_indices(self):
        """Get indices of selected images."""
        selected_indices = []
        for i in range(self.list_model.rowCount()):
            item = self.list_model.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected_indices.append(i)
        return selected_indices
    
    def get_preview_text(self, text, max_length=50):
        """Create a preview of the text content."""
        if len(text) > max_length:
            return text[:max_length] + "..."
        return text
    
    def edit_objectives(self):
        """Open dialog to edit objectives."""
        dialog = TextInputDialog(
            "Edit Objectives", 
            self.objectives_content, 
            "Enter the objectives of the thermal survey...",
            self
        )
        if dialog.exec():
            self.objectives_content = dialog.get_text()
            self.objectives_preview.setText(self.get_preview_text(self.objectives_content))
    
    def edit_site_conditions(self):
        """Open dialog to edit site conditions."""
        dialog = TextInputDialog(
            "Edit Site and Conditions", 
            self.site_conditions_content, 
            "Enter details about the site and weather conditions...",
            self
        )
        if dialog.exec():
            self.site_conditions_content = dialog.get_text()
            self.site_conditions_preview.setText(self.get_preview_text(self.site_conditions_content))
    
    def edit_flight_details(self):
        """Open dialog to edit flight details."""
        dialog = TextInputDialog(
            "Edit Flight Details", 
            self.flight_details_content, 
            "Enter details about the drone and flight parameters...",
            self
        )
        if dialog.exec():
            self.flight_details_content = dialog.get_text()
            self.flight_details_preview.setText(self.get_preview_text(self.flight_details_content))
    
    def get_report_config(self):
        """Return the report configuration as a dictionary."""
        subtitle = self.subtitle_edit.text().strip()
        return {
            'objectives_text': self.objectives_content,
            'site_conditions_text': self.site_conditions_content,
            'flight_details_text': self.flight_details_content,
            'style_template': self.style_combo.currentText(),
            'output_path': self.output_path.text(),
            'include_summary': self.include_summary.isChecked(),
            'images_to_include': self.get_selected_image_indices(),
            'report_title': self.title_edit.text(),
            'report_subtitle': subtitle if subtitle else None
        }

# MeasLineDialog
class MeasLineDialog(QtWidgets.QDialog):
    def __init__(self, data, temp_unit='C', *, polyline=None, parent=None):
        QtWidgets.QDialog.__init__(self, parent)
        basepath = str(config.BASE_DIR)
        basename = 'meas_dialog_2d'
        uifile = os.path.join(basepath, 'ui/%s.ui' % basename)
        loadUi(uifile, self)

        self.setWindowTitle('Polyline Measurement' if polyline is not None else 'Line Measurement')
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        screen = self.screen().availableGeometry()
        self.resize(min(1100, int(screen.width() * .94)), min(700, int(screen.height() * .9)))
        self.horizontalLayout.setStretch(0, 1)
        self.temp_unit = temp_unit
        self.polyline = polyline

        self.data = data
        self.y_values = np.asarray(data, dtype=float)
        if self.y_values.ndim != 1 or not np.any(np.isfinite(self.y_values)):
            raise ValueError('No valid temperatures are available for this profile')
        self.x_values = polyline.sample_distances if polyline is not None else np.arange(len(self.y_values))

        self.highlights = self.create_highlights()

        # Assuming a DPI of 100
        dpi = 100
        width, height = 400 / dpi, 300 / dpi  # Convert pixel dimensions to inches

        # Plotting Area
        self.figure = Figure(figsize=(width, height), dpi=dpi, constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.setMinimumSize(min(350, int(screen.width() * .4)), min(280, int(screen.height() * .4)))
        self.verticalLayout_2.addWidget(self.canvas, 1)

        ax = self.figure.add_subplot()
        self.axes = ax

        # Plot main temperature line
        ax.plot(self.x_values, self.y_values, color='#1f77b4', linewidth=2, label='Temperature')

        # Plot local maxima
        if hasattr(self, 'local_max_idx') and len(self.local_max_idx) > 0:
            max_x = self.x_values[self.local_max_idx]
            max_y = self.y_values[self.local_max_idx]
            ax.plot(max_x, max_y, 'o', color='red', markersize=7, label='Local Maxima',
                    markeredgecolor='black', markeredgewidth=0.5)

        # Plot local minima
        if hasattr(self, 'local_min_idx') and len(self.local_min_idx) > 0:
            min_x = self.x_values[self.local_min_idx]
            min_y = self.y_values[self.local_min_idx]
            ax.plot(min_x, min_y, 'o', color='blue', markersize=7, label='Local Minima',
                    markeredgecolor='black', markeredgewidth=0.5)

        self.segment_boundaries = []
        if polyline is not None:
            for number, (distance, index) in enumerate(zip(polyline.vertex_distances, polyline.vertex_indices), 1):
                boundary = ax.axvline(distance, color='#7253a6', linestyle='--', linewidth=1.3,
                                      alpha=.8, label='Vertices / segment breaks' if number == 1 else None)
                self.segment_boundaries.append(boundary)
                ax.text(distance, .96 if number % 2 else .89, f'P{number}',
                        transform=ax.get_xaxis_transform(), ha='center', va='top', color='#5c388b',
                        fontsize=9, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8, 'pad': 1.5})
                ax.plot(distance, self.y_values[index], 's', color='#ffbf47', markersize=6,
                        markeredgecolor='#5a4316', zorder=5)
            for segment, (start, end) in enumerate(zip(polyline.vertex_distances[:-1], polyline.vertex_distances[1:]), 1):
                if segment % 2:
                    ax.axvspan(start, end, color='#1f77b4', alpha=.05)
                ax.text((start + end) / 2, .025, f'S{segment}', transform=ax.get_xaxis_transform(),
                        ha='center', va='bottom', color='#64748b', fontsize=8)
            ax.margins(x=.03, y=.15)

        # Convert y-axis ticks to display unit
        if self.temp_unit == 'F':
            import matplotlib.ticker as mticker
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(
                lambda y, _: f"{y * 9.0 / 5.0 + 32.0:.1f}"))

        # Aesthetics
        ax.set_xlabel('Distance along polyline [IR pixels]' if polyline is not None else 'Length [pixels]', fontsize=10)
        ax.set_ylabel(f"Temperature [{self._unit_suffix()}]", fontsize=10)
        ax.tick_params(axis='both', which='major', labelsize=9)
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
        ax.set_facecolor('#fafafa')

        # Remove top and right spines
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)

        # Move bottom/left spines outward slightly for clarity
        ax.spines['bottom'].set_position(('outward', 5))
        ax.spines['left'].set_position(('outward', 5))

        # Keep the legend above the axes. ``constrained_layout`` reserves the
        # required figure margin, so data can never be hidden by the legend.
        _handles, labels = ax.get_legend_handles_labels()
        self.legend = ax.legend(
            loc='lower center',
            bbox_to_anchor=(0.5, 1.02),
            ncol=max(1, min(3, len(labels))),
            fontsize=9,
            frameon=True,
            facecolor='white',
            edgecolor='black',
            framealpha=0.9,
            borderpad=1,
            labelspacing=0.5
        )
        self.canvas.mpl_connect('resize_event', self._resize_profile_legend)
        self._legend_columns = max(1, min(3, len(labels)))
        self._resize_profile_legend()

        # add table model for data
        self.model = wid.TableModel(self.highlights)
        self.tableView.setModel(self.model)

        # add matplotlib toolbar
        toolbar = NavigationToolbar2QT(self.canvas, self)
        self.verticalLayout_2.addWidget(toolbar)

        # button actions
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        self.create_connections()

    def _resize_profile_legend(self, event=None):
        # External legends wrap at narrow widths instead of squeezing the axes
        # or extending past the figure. Re-evaluate after Qt's initial layout.
        count = len(self.axes.get_legend_handles_labels()[1])
        columns = max(1, min(count, 3, self.canvas.width() // 240))
        if columns != self._legend_columns:
            # Matplotlib's set_ncols only changes metadata; rebuilding the
            # legend is required to actually reflow its packed layout.
            self.legend = self.axes.legend(loc='lower center', bbox_to_anchor=(.5, 1.02),
                ncol=columns, fontsize=9, frameon=True, facecolor='white', edgecolor='black',
                framealpha=.9, borderpad=.5, labelspacing=.5)
            self._legend_columns = columns
        self.canvas.draw_idle()

    def create_connections(self):
        pass

    @staticmethod
    def _display_temp(t, unit='C'):
        if unit == 'F':
            return t * 9.0 / 5.0 + 32.0
        return t

    def _unit_suffix(self):
        return '°F' if self.temp_unit == 'F' else '°C'

    def create_highlights(self):
        # Basic stats
        finite = self.y_values[np.isfinite(self.y_values)]
        self.tmax = np.max(finite)
        self.tmin = np.min(finite)
        self.tmean = np.mean(finite)

        suffix = self._unit_suffix()
        highlights = [
            [f'Max. Temp. [{suffix}]', f"{self._display_temp(self.tmax, self.temp_unit):.2f}"],
            [f'Min. Temp. [{suffix}]', f"{self._display_temp(self.tmin, self.temp_unit):.2f}"],
            [f'Average Temp. [{suffix}]', f"{self._display_temp(self.tmean, self.temp_unit):.2f}"]
        ]

        # --- Local extrema using utility function ---
        self.local_max_idx, self.local_min_idx = tt.find_local_extrema(self.y_values, order=20, max_points=4)

        for i, idx in enumerate(self.local_max_idx):
            location = f'{self.x_values[idx]:.1f} IR px' if self.polyline is not None else str(idx)
            highlights.append([f"Local Max {i + 1} @ {location}", f"{self._display_temp(self.y_values[idx], self.temp_unit):.2f}"])

        for i, idx in enumerate(self.local_min_idx):
            location = f'{self.x_values[idx]:.1f} IR px' if self.polyline is not None else str(idx)
            highlights.append([f"Local Min {i + 1} @ {location}", f"{self._display_temp(self.y_values[idx], self.temp_unit):.2f}"])

        return highlights


def _area_display_surface(data, region_mask=None, max_dim=48):
    """Bound the plotted mesh; preserve polygon holes instead of filling them."""
    data = np.asarray(data, dtype=np.float32)
    if not data.size:
        return data
    if region_mask is None:
        finite = data[np.isfinite(data)]
        fill = float(finite.mean()) if finite.size else 0.
        data = np.nan_to_num(data, nan=fill, posinf=fill, neginf=fill)
        factor = min(1., max_dim / max(data.shape))
        return zoom(data, (factor, factor), order=1) if factor < 1 else data
    mask = np.asarray(region_mask, dtype=bool)
    valid = mask & np.isfinite(data)
    factor = min(1., max_dim / max(data.shape))
    shape = (max(2, round(data.shape[1] * factor)), max(2, round(data.shape[0] * factor)))
    values = np.where(valid, data, 0)
    if shape != (data.shape[1], data.shape[0]):
        interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
        weights = cv2.resize(valid.astype(np.float32), shape, interpolation=interpolation)
        values = cv2.resize(values, shape, interpolation=interpolation)
        # Preserve narrow regions at the bounded mesh resolution too. A cell
        # is outside only when none of its native pixels belong to the area.
        mask = cv2.resize(mask.astype(np.float32), shape, interpolation=interpolation) > 0
        data = np.divide(values, weights, out=np.full(values.shape, np.nan, np.float32), where=weights > 0)
        data[~mask] = np.nan
        return data
    return np.where(valid, data, np.nan)


class _AreaSummaryModel(wid.TableModel):
    """Readable display precision, with exact values retained in tooltips/data."""
    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        value = self._data[index.row()][index.column()]
        if role == Qt.ItemDataRole.ToolTipRole:
            return str(value)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int((Qt.AlignmentFlag.AlignRight if index.column() == 1 else Qt.AlignmentFlag.AlignLeft)
                       | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.DisplayRole and index.column() == 1:
            if isinstance(value, (int, np.integer)):
                return f'{value:,}'
            try:
                return f'{float(value):.2f}'
            except (TypeError, ValueError):
                return str(value)
        return super().data(index, role)


def _configure_area_summary(table, highlights):
    model = _AreaSummaryModel(highlights)
    table.setModel(model)
    table.horizontalHeader().hide()
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    # The .ui template fixes the panel to 250px. Grow only when the current
    # screen font/values need it; never tie widget sizes to image dimensions.
    metrics = table.fontMetrics()
    width = sum(max(metrics.horizontalAdvance(str(model.data(model.index(row, column))))
                    for row in range(len(highlights))) + 20 for column in (0, 1)) + 2 * table.frameWidth()
    table.setMinimumWidth(max(250, width))
    table.setMaximumWidth(max(250, width))
    return model


def _remove_area_placeholder_spacers(layout):
    for index in reversed(range(layout.count())):
        if layout.itemAt(index).spacerItem() is not None:
            layout.takeAt(index)


class Meas3dDialog_simple(QtWidgets.QDialog):
    def __init__(self, rect_annot, temp_unit='C'):
        QtWidgets.QDialog.__init__(self)
        basepath = str(config.BASE_DIR)
        basename = 'meas_dialog_3d_simple'
        uifile = os.path.join(basepath, 'ui/%s.ui' % basename)
        loadUi(uifile, self)

        self.temp_unit = temp_unit
        suffix = '°F' if temp_unit == 'F' else '°C'
        self.setWindowTitle('Area Measurement')
        self.matplot_c = wid.MplCanvas_project3d(self)
        self.ax = self.matplot_c.figure.add_subplot(projection='3d')  # add subplot, retrieve axis object
        self.ax.view_init(elev=70, azim=-45, roll=0)
        self.ax.set_zlabel(f'Temperature [{suffix}]')

        self.data = rect_annot.data_roi * 1.8 + 32 if temp_unit == 'F' else rect_annot.data_roi
        self._region_mask = getattr(rect_annot, 'region_mask', None)
        self._surface_source = self.data
        self.highlights = rect_annot.compute_highlights(temp_unit=temp_unit)

        # add table model for data
        self.model = _configure_area_summary(self.tableView, self.highlights)

        # add matplotlib toolbar
        _remove_area_placeholder_spacers(self.verticalLayout)
        toolbar = NavigationToolbar2QT(self.matplot_c, self)
        self.verticalLayout.addWidget(toolbar)
        self.verticalLayout.addWidget(self.matplot_c, 1)

        # button actions
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        self.create_connections()

    def create_connections(self):
        pass

    def surface_from_image_matplot(self, colormap, n_colors, col_low, col_high):
        self.data = _area_display_surface(self._surface_source, self._region_mask)
        if not np.isfinite(self.data).any():
            return

        # Step 2: Colormap operation
        if colormap in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(n_colors)
            custom_cmap = all_cmaps[colormap]
        else:
            custom_cmap = cm.get_cmap(colormap, n_colors)

        if col_high != 'c':
            custom_cmap.set_over(col_high)
        if col_low != 'c':
            custom_cmap.set_under(col_low)

        # Step 3: Create meshgrid for plotting
        xx, yy = np.mgrid[0:self.data.shape[0], 0:self.data.shape[1]]

        # Clear the existing plot before plotting new data to avoid memory issues
        self.ax.clear()

        # Step 4: Plot surface
        self.ax.plot_surface(xx, yy, self.data, rstride=1, cstride=1, linewidth=0, cmap=custom_cmap)

        # Step 5: Set aspect ratio correction
        # Adjust the axis limits to match the aspect ratio of the data
        self.ax.set_xlim(0, self.data.shape[0])
        self.ax.set_ylim(0, self.data.shape[1])
        z_min = float(np.nanmin(self.data))
        z_max = float(np.nanmax(self.data))
        if z_max <= z_min:
            eps = max(1e-3, abs(z_min) * 1e-6)
            z_max = z_min + eps
        self.ax.set_zlim(z_min, z_max)

        self.ax.set_xticks([])  # Remove X-axis ticks
        self.ax.set_yticks([])  # Remove Y-axis ticks
        suffix = '°F' if self.temp_unit == 'F' else '°C'
        self.ax.set_zlabel(f'Temperature [{suffix}]')

        # Calculate the Z scaling factor to match the maximum extent of the X or Y axis
        max_data_dim = max(self.data.shape[0], self.data.shape[1])
        z_extent = float(z_max - z_min)

        if z_extent > 0:  # To prevent division by zero if data is constant
            z_scaling_factor = max_data_dim / z_extent
        else:
            z_scaling_factor = 1

        # Set the box aspect ratio to ensure Z-axis matches the X and Y axes proportionally
        z_aspect = max(1e-3, z_scaling_factor * z_extent)
        self.ax.set_box_aspect((self.data.shape[0], self.data.shape[1], z_aspect))

        # Step 6: Draw the figure
        self.matplot_c.figure.canvas.draw_idle()


class Meas3dDialog(QtWidgets.QDialog):
    def __init__(self, rect_annot, temp_unit='C'):
        QtWidgets.QDialog.__init__(self)
        basepath = str(config.BASE_DIR)
        basename = 'meas_dialog_3d'
        uifile = os.path.join(basepath, 'ui/%s.ui' % basename)
        loadUi(uifile, self)

        self.temp_unit = temp_unit
        suffix = '°F' if temp_unit == 'F' else '°C'
        self.setWindowTitle('Area Measurement')
        self.matplot_c = wid.MplCanvas_project3d(self)
        self.ax = self.matplot_c.figure.add_subplot(projection='3d')  # add subplot, retrieve axis object
        self.ax.view_init(elev=70, azim=-45, roll=0)
        self.ax.set_zlabel(f'Temperature [{suffix}]')

        self.data = rect_annot.data_roi * 1.8 + 32 if temp_unit == 'F' else rect_annot.data_roi
        self._region_mask = getattr(rect_annot, 'region_mask', None)
        self._surface_source = self.data
        self.highlights = rect_annot.compute_highlights(temp_unit=temp_unit)

        # create dualviewer
        _remove_area_placeholder_spacers(self.verticalLayout)
        self.dual_view = wid.DualViewer()
        self.verticalLayout.addWidget(self.dual_view, 1)

        # add table model for data
        self.model = _configure_area_summary(self.tableView, self.highlights)

        # add matplotlib toolbar
        _remove_area_placeholder_spacers(self.verticalLayout_3)
        toolbar = NavigationToolbar2QT(self.matplot_c, self)
        self.verticalLayout_3.addWidget(toolbar)
        self.verticalLayout_3.addWidget(self.matplot_c, 1)

        # button actions
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

        self.create_connections()

    def create_connections(self):
        pass

    def surface_from_image_matplot(self, colormap, n_colors, col_low, col_high):
        self.data = _area_display_surface(self._surface_source, self._region_mask)
        if not np.isfinite(self.data).any():
            return

        # Step 2: Colormap operation
        if colormap in tt.LIST_CUSTOM_NAMES:
            all_cmaps = tt.get_all_custom_cmaps(n_colors)
            custom_cmap = all_cmaps[colormap]
        else:
            custom_cmap = cm.get_cmap(colormap, n_colors)

        if col_high != 'c':
            custom_cmap.set_over(col_high)
        if col_low != 'c':
            custom_cmap.set_under(col_low)

        # Step 3: Create meshgrid for plotting
        xx, yy = np.mgrid[0:self.data.shape[0], 0:self.data.shape[1]]

        # Clear the existing plot before plotting new data to avoid memory issues
        self.ax.clear()

        # Step 4: Plot surface
        self.ax.plot_surface(xx, yy, self.data, rstride=1, cstride=1, linewidth=0, cmap=custom_cmap)

        # Step 5: Set aspect ratio correction
        # Adjust the axis limits to match the aspect ratio of the data
        self.ax.set_xlim(0, self.data.shape[0])
        self.ax.set_ylim(0, self.data.shape[1])
        z_min = float(np.nanmin(self.data))
        z_max = float(np.nanmax(self.data))
        if z_max <= z_min:
            eps = max(1e-3, abs(z_min) * 1e-6)
            z_max = z_min + eps
        self.ax.set_zlim(z_min, z_max)

        self.ax.set_xticks([])  # Remove X-axis ticks
        self.ax.set_yticks([])  # Remove Y-axis ticks
        suffix = '°F' if self.temp_unit == 'F' else '°C'
        self.ax.set_zlabel(f'Temperature [{suffix}]')

        # Calculate the Z scaling factor to match the maximum extent of the X or Y axis
        max_data_dim = max(self.data.shape[0], self.data.shape[1])
        z_extent = float(z_max - z_min)

        if z_extent > 0:
            z_scaling_factor = max_data_dim / z_extent
        else:
            z_scaling_factor = 1

        # Set the box aspect ratio to ensure Z-axis matches the X and Y axes proportionally
        z_aspect = max(1e-3, z_scaling_factor * z_extent)
        self.ax.set_box_aspect((self.data.shape[0], self.data.shape[1], z_aspect))

        # Step 6: Draw the figure
        self.matplot_c.figure.canvas.draw_idle()


class ZoomableGraphicsView(ImageGraphicsView):
    def __init__(self, parent=None):
        super().__init__(
            parent,
            pan_buttons=(Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton),
            auto_fit=True,
            zoom_factor=1.25,
        )


class DetectionDialog(QDialog):
    box_exported = pyqtSignal(QGraphicsRectItem)  # Signal to return the bounding box coordinates

    def __init__(self, image_path, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.ontology = {}
        self.rect_items = []  # To store the QGraphicsRectItems
        self.class_denominations = []
        self.setWindowTitle("Object Detection Control")

        # QGraphicsView and Scene for displaying the image
        self.graphics_view = ZoomableGraphicsView()
        self.scene = QGraphicsScene()
        self.graphics_view.setScene(self.scene)

        # Load the image into the graphics view
        self.load_image(self.image_path)

        # List widget to display detection classes
        self.class_list = QListWidget()

        # TreeView to display detections grouped by class (on the right side)
        self.tree_view = QTreeView()
        self.model = QStandardItemModel()
        self.model.setHorizontalHeaderLabels(["Detections"])
        self.tree_view.setModel(self.model)

        # Enable custom context menu for the TreeView
        self.tree_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree_view.customContextMenuRequested.connect(self.open_context_menu)

        # Connect selection change to a method to highlight the corresponding rectangle
        self.tree_view.selectionModel().selectionChanged.connect(self.on_tree_selection_changed)

        # LineEdit for class input
        self.class_input = QLineEdit()
        self.class_input.setPlaceholderText("Enter class name")

        # Button to add class
        self.add_class_button = QPushButton("Add Class")
        self.add_class_button.clicked.connect(self.add_class)

        # Button to run segmentation
        self.run_button = QPushButton("Run Detection")
        self.run_button.clicked.connect(self.run_segmentation)
        self.run_button.setEnabled(False)  # Initially disabled

        # Button to close dialog
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)  # or self.reject()



        # Layouts: Split left and right sections
        left_layout = QVBoxLayout()
        class_layout = QHBoxLayout()
        class_layout.addWidget(self.class_input)
        class_layout.addWidget(self.add_class_button)
        left_layout.addWidget(self.graphics_view)
        left_layout.addWidget(self.class_list)
        left_layout.addLayout(class_layout)
        left_layout.addWidget(self.run_button)
        # Add to layout
        left_layout.addWidget(self.close_button)

        main_layout = QHBoxLayout()
        main_layout.addLayout(left_layout)  # All widgets on the left side
        main_layout.addWidget(self.tree_view)  # TreeView on the right side

        self.setLayout(main_layout)

    def load_image(self, image_path):
        # Load the image into the QGraphicsScene
        pixmap = QPixmap(image_path)
        self.image_item = QGraphicsPixmapItem(pixmap)
        self.scene.clear()  # Clear any previous items
        self.scene.addItem(self.image_item)

        # Convert QRect to QRectF for setSceneRect
        self.graphics_view.setSceneRect(QRectF(pixmap.rect()))
        self.graphics_view.mark_content_changed()

    def add_class(self):
        class_name = self.class_input.text().strip()
        if class_name and class_name not in self.ontology:
            self.ontology[class_name] = class_name
            self.class_list.addItem(class_name)
            self.class_input.clear()
            self.class_denominations.append(class_name)

            # Enable the Run Detection button if there's at least one class
            if len(self.ontology) > 0:
                self.run_button.setEnabled(True)

    def run_segmentation(self):
        if not self.ontology:
            print("No classes to detect!")
            return

        # Assuming GroundingDINO and CaptionOntology are set up
        results = ai.run_g_dino(self.image_path, self.ontology)

        # Plot the results on the image using the GroundingDINO results and your plotting function
        self.plot_results(results)

    def plot_results(self, detections):
        """
        Plot bounding boxes and populate the TreeView with the results.
        Group detections by class.
        """
        self.rect_items.clear()  # Clear previous detection rectangles
        self.model.clear()  # Clear the tree view model

        pixmap = self.image_item.pixmap()
        image_width = pixmap.width()
        image_height = pixmap.height()

        # Dictionary to store the class items in the tree
        class_items = {}

        global_index_counter = 0

        # Loop over detections and group by class
        for idx, detection in enumerate(detections):
            box = detection[0]  # Bounding box coordinates
            confidence = detection[2]  # Confidence score
            class_number = detection[3]  # Class number

            # Create the bounding box rectangle
            x_min = box[0]
            y_min = box[1]
            x_max = box[2]
            y_max = box[3]
            rect = QRectF(x_min, y_min, x_max - x_min, y_max - y_min)

            # Set the color based on the class number
            pen_color = CLASS_COLORS.get(class_number, QColor(0, 0, 0))  # Default to black
            pen = QPen(pen_color)
            pen.setWidth(5)

            rect_item = QGraphicsRectItem(rect)
            rect_item.setPen(pen)
            configure_annotation_item(rect_item, minimum_pen_width=2.0)

            self.scene.addItem(rect_item)
            self.rect_items.append(rect_item)  # Store the rectangle for later highlighting

            # Get class name for the current detection (you can customize this as needed)
            class_to_be_used = self.class_denominations[class_number]
            class_name = f"{class_to_be_used}"  # Example class name

            # Create the class item if it doesn't already exist
            if class_name not in class_items:
                class_item = QStandardItem(class_name)
                class_items[class_name] = class_item
                self.model.appendRow(class_item)

            # Add detection under the corresponding class
            detection_item = QStandardItem(f"Detection {idx + 1}")
            confidence_item = QStandardItem(f"Confidence: {confidence:.2f}")

            # Store the global index in the detection item using UserRole
            detection_item.setData(global_index_counter, Qt.ItemDataRole.UserRole)

            # Add children (confidence) to detection item
            detection_item.appendRow(confidence_item)

            # Add the detection item to the class item
            class_items[class_name].appendRow(detection_item)

            # Increment the global index counter
            global_index_counter += 1

        # Refit the view to account for the bounding boxes
        self.graphics_view.fit_scene()
        self.model.setHorizontalHeaderLabels(["Detections"])

    def open_context_menu(self, position: QPoint):
        """
        Open context menu when right-clicking on a detection or class in the tree view.
        """
        index = self.tree_view.indexAt(position)
        if not index.isValid():
            return

        item = self.model.itemFromIndex(index)

        # Create context menu
        context_menu = QMenu(self)

        # Check if it's a top-level class item (has no parent)
        if not index.parent().isValid():
            export_all_action = QAction("Export all boxes", self)
            export_all_action.triggered.connect(lambda: self.export_all_boxes(index))
            context_menu.addAction(export_all_action)
        else:
            export_action = QAction("Export this box", self)
            export_action.triggered.connect(lambda: self.export_box(index))
            context_menu.addAction(export_action)

        context_menu.exec(self.tree_view.viewport().mapToGlobal(position))

    def export_all_boxes(self, index):
        """
        Export all bounding boxes under the selected class.
        """
        class_item = self.model.itemFromIndex(index)
        if not class_item:
            return

        for row in range(class_item.rowCount()):
            detection_item = class_item.child(row)
            global_index = detection_item.data(Qt.ItemDataRole.UserRole)

            if global_index is not None and 0 <= global_index < len(self.rect_items):
                rect_item = self.rect_items[global_index]

                # Emit each rect one by one (you can batch this too if needed)
                self.box_exported.emit(rect_item)

        # self.accept()  # Close dialog after exporting all
    def export_box(self, index):
        """
        Export the bounding box coordinates for the selected detection.
        """
        # Walk up if user clicked on "Confidence" item (child)
        while index.isValid() and index.data(Qt.ItemDataRole.UserRole) is None:
            index = index.parent()

        global_index = index.data(Qt.ItemDataRole.UserRole)

        if global_index is not None and isinstance(global_index, int):
            if 0 <= global_index < len(self.rect_items):
                selected_item = self.rect_items[global_index]

                # Emit the item
                self.box_exported.emit(selected_item)

                # self.accept()

    def on_tree_selection_changed(self, selected, deselected):
        """
        Highlight the corresponding rectangle when a detection or class is selected in the tree view.
        """
        # Clear previous bold rectangles
        for rect_item in self.rect_items:
            rect_item.setPen(make_cosmetic_pen(QPen(rect_item.pen().color(), 5)))

        # Get the index of the selected item
        selected_index = selected.indexes()[0] if selected.indexes() else None
        print(selected_index)
        if not selected_index:
            return

        # Get the QStandardItem from the selected index
        selected_item = self.model.itemFromIndex(selected_index)

        # Check if the selected item has the global index stored (valid only for detection items)
        global_index = selected_item.data(Qt.ItemDataRole.UserRole)
        print(global_index)
        if global_index is not None and isinstance(global_index, int):
            # If the selected item is a detection, highlight its rectangle
            if 0 <= global_index < len(self.rect_items):
                rect_item = self.rect_items[global_index]
                pen = QPen(rect_item.pen().color())
                pen.setWidth(20)  # Make the rectangle outline bold
                rect_item.setPen(make_cosmetic_pen(pen))
        elif not selected_index.parent().isValid():  # This is a top-level (class) item
            class_item = self.model.itemFromIndex(selected_index)
            # Iterate through all children (detections) of the class and highlight their rectangles
            for row in range(class_item.rowCount()):
                detection_item = class_item.child(row)  # Get the detection item
                global_index = detection_item.data(Qt.ItemDataRole.UserRole)  # Get the stored global index

                if global_index is not None and 0 <= global_index < len(self.rect_items):
                    rect_item = self.rect_items[global_index]
                    pen = QPen(rect_item.pen().color())
                    pen.setWidth(20)  # Make the rectangle outline bold
                    rect_item.setPen(make_cosmetic_pen(pen))


class CustomPaletteDialog(QDialog):
    """Dialog that allows the user to design a custom color palette for thermal image rendering."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Create Custom Color Palette")
        self.setMinimumSize(600, 500)

        # Store color steps
        self.color_steps = []

        # Main layout
        layout = QVBoxLayout(self)

        # Palette name
        name_layout = QHBoxLayout()
        name_label = QLabel("Palette Name:")
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Enter a unique name for your palette")
        name_layout.addWidget(name_label)
        name_layout.addWidget(self.name_edit)
        layout.addLayout(name_layout)

        # Color steps list
        layout.addWidget(QLabel("Color Steps:"))

        # Table for color steps
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["Position (%)", "Color", ""])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(2, 100)
        layout.addWidget(self.table)

        # Add/Remove buttons
        btn_layout = QHBoxLayout()
        self.add_btn = QPushButton("Add Color Step")
        self.add_btn.clicked.connect(self.add_color_step)
        self.remove_btn = QPushButton("Remove Selected")
        self.remove_btn.clicked.connect(self.remove_color_step)
        btn_layout.addWidget(self.add_btn)
        btn_layout.addWidget(self.remove_btn)
        layout.addLayout(btn_layout)

        # Preview section
        preview_layout = QVBoxLayout()
        preview_layout.addWidget(QLabel("Preview:"))
        self.preview_label = QLabel()
        self.preview_label.setMinimumHeight(50)
        self.preview_label.setStyleSheet("border: 1px solid #cccccc;")
        preview_layout.addWidget(self.preview_label)
        layout.addLayout(preview_layout)

        # Button box
        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

        # Add default color steps (black to white gradient)
        self.add_default_color_steps()

    def add_default_color_steps(self):
        """Add default color steps (black to white gradient)"""
        self.add_color_step_at(0, QColor(0, 0, 0))  # Black at 0%
        self.add_color_step_at(50, QColor(255, 0, 0))  # Red at 50%
        self.add_color_step_at(100, QColor(255, 255, 0))  # Yellow at 100%
        self.update_preview()

    def add_color_step(self):
        """Add a new color step with color picker"""
        # Default to 50% if no steps exist, otherwise add in the middle of the range
        if self.table.rowCount() == 0:
            position = 50
        else:
            position = 50  # Default middle position

        color = QColorDialog.getColor(QColor(255, 255, 255), self, "Select Color")
        if color.isValid():
            self.add_color_step_at(position, color)
            self.update_preview()

    def add_color_step_at(self, position, color):
        """Add a color step at the specified position with the given color"""
        row = self.table.rowCount()
        self.table.insertRow(row)

        # Position spinner (0-100%)
        position_spinner = QSpinBox()
        position_spinner.setRange(0, 100)
        position_spinner.setValue(position)
        position_spinner.setSuffix("%")
        position_spinner.valueChanged.connect(self.update_preview)
        self.table.setCellWidget(row, 0, position_spinner)

        # Color button
        color_btn = QPushButton()
        color_btn.setStyleSheet(f"background-color: {color.name()}; min-height: 25px;")
        color_btn.clicked.connect(lambda: self.choose_color(row))
        self.table.setCellWidget(row, 1, color_btn)

        # Remove button
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(lambda: self.remove_row(row))
        self.table.setCellWidget(row, 2, remove_btn)

        # Store the color
        color_btn.color = color

    def choose_color(self, row):
        """Open color picker for a specific row"""
        color_btn = self.table.cellWidget(row, 1)
        current_color = color_btn.color

        color = QColorDialog.getColor(current_color, self, "Select Color")
        if color.isValid():
            color_btn.setStyleSheet(f"background-color: {color.name()}; min-height: 25px;")
            color_btn.color = color
            self.update_preview()

    def remove_row(self, row):
        """Remove a specific row"""
        self.table.removeRow(row)
        self.update_preview()

    def remove_color_step(self):
        """Remove the selected color step"""
        selected_rows = self.table.selectionModel().selectedRows()
        if selected_rows:
            for row in sorted([index.row() for index in selected_rows], reverse=True):
                self.table.removeRow(row)
            self.update_preview()

    def update_preview(self):
        """Update the preview gradient based on current color steps"""
        if self.table.rowCount() < 2:
            return

        # Get all positions and colors
        steps = []
        for row in range(self.table.rowCount()):
            position = self.table.cellWidget(row, 0).value() / 100.0  # Convert to 0-1 range
            color = self.table.cellWidget(row, 1).color
            steps.append((position, color))

        # Sort by position
        steps.sort(key=lambda x: x[0])

        # Create gradient
        gradient = QLinearGradient(0, 0, self.preview_label.width(), 0)
        for pos, color in steps:
            gradient.setColorAt(pos, color)

        # Create pixmap with gradient
        pixmap = QPixmap(self.preview_label.width(), self.preview_label.height())
        painter = QPainter(pixmap)
        painter.fillRect(0, 0, pixmap.width(), pixmap.height(), gradient)
        painter.end()

        self.preview_label.setPixmap(pixmap)

    def resizeEvent(self, event):
        """Handle resize event to update preview"""
        super().resizeEvent(event)
        self.update_preview()

    def get_palette_data(self):
        """Get the palette data in the format needed for thermal_tools"""
        if self.table.rowCount() < 2:
            return None

        name = self.name_edit.text().strip()
        if not name:
            name = "Custom_Palette"

        # Get all positions and colors
        steps = []
        for row in range(self.table.rowCount()):
            position = self.table.cellWidget(row, 0).value() / 100.0  # Convert to 0-1 range
            color = self.table.cellWidget(row, 1).color
            # Convert to RGB tuple format (0-255)
            rgb = (color.red(), color.green(), color.blue())
            steps.append((position, rgb))

        # Sort by position
        steps.sort(key=lambda x: x[0])

        # Extract just the RGB values in order
        colors = [rgb for _, rgb in steps]

        return {
            'name': name,
            'colors': colors
        }
