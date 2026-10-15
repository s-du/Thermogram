"""
Thermogram - Thermal Image Processing Application

A comprehensive application for processing and analyzing thermal images captured by DJI drones.
Provides tools for visualization, measurement, and analysis of thermal data.

Author: sdu@bbri.be

TODO:
- Allow the user to define a custom folder - OK
- Allow to import only thermal pictures - OK
- Implement 'context' dialog --> Drone info + location

"""

# Windows must initialize PyTorch's optional native runtime before Qt. Loading
# the SAM2 model remains lazy; a missing/broken optional runtime never prevents
# the rest of the application from starting.
from utils.native_runtime import preload_optional_torch
preload_optional_torch()

# Qt imports
from PyQt6.QtGui import *  # modified from PySide6.QtGui to PyQt6.QtGui
from PyQt6.QtWidgets import *  # modified from PySide6.QtWidgets to PyQt6.QtWidgets
from PyQt6.QtCore import *  # modified from PySide6.QtCore to PyQt6.QtCore
from PyQt6 import uic

# Standard library imports
import os
import json
import copy
import time
import hashlib
import cv2
import numpy as np
from pathlib import Path
from multiprocessing import freeze_support
from functools import wraps
from collections import Counter
from dataclasses import replace
from PIL import Image
from matplotlib import cm as mpl_cm
import matplotlib.colors as mpl_colors
from matplotlib import colormaps as mpl_colormaps

# Custom libraries
from gui import widgets as wid
import resources as res
from gui import dialogs as dia
from gui.import_dialog import FolderImportDialog, ImportBuildWorker, ImportSourceDialog
from gui.analytics_dialog import AnalyticsDialog
from gui.measurement_inspector import MeasurementInspector
from gui.view_export import compose_view, ViewExportWorker

from tools import thermal_tools as tt
from tools.orthomosaic import load_temperature_raster, resample_temperature
from tools.report_tools import create_word_report
from utils.config import config, thermal_config
from utils.logger import info, error, debug, warning
from utils.exceptions import ThermogramError, FileOperationError
from utils.ui import annotation_export_layout, apply_application_font
from utils.temperature_legend import horizontal_legend_width
from utils.toolbar import configure_main_toolbar
from utils.picture_navigation import PictureNavigationWidget
from utils.annotations import measurement_items, render_annotation_overlay
from tools.import_catalog import compact_image_metadata
from tools.processing_cache import cache_for_image
from utils.background import LatestJobRunner
from gui.project_ui import ProjectController
from tools.project_store import ensure_annotation_items


_TIMING_ENABLED = str(os.environ.get("THERMOGRAM_TIMING", "")).strip().lower() in {"1", "true", "yes", "on"}


def _tlog(message: str):
    if _TIMING_ENABLED:
        print(f"[timing] {message}")


class _PerfTimer:
    def __init__(self, label: str):
        self.label = label
        self.t0 = time.perf_counter()

    def stop(self, extra: str = ""):
        dt_ms = (time.perf_counter() - self.t0) * 1000
        if extra:
            _tlog(f"{self.label}: {dt_ms:.1f} ms ({extra})")
        else:
            _tlog(f"{self.label}: {dt_ms:.1f} ms")

# PARAMETERS
# Application constants
APP_VERSION = config.APP_VERSION
APP_FOLDER = config.APP_FOLDER

# Names
ORIGIN_THERMAL_IMAGES_NAME = config.ORIGIN_THERMAL_IMAGES_NAME
RGB_ORIGINAL_NAME = config.RGB_ORIGINAL_NAME
RGB_CROPPED_NAME = config.RGB_CROPPED_NAME
ORIGIN_TH_FOLDER = config.ORIGIN_TH_FOLDER
RGB_CROPPED_FOLDER = config.RGB_CROPPED_FOLDER
PROC_TH_FOLDER = config.PROC_TH_FOLDER
CUSTOM_IMAGES_FOLDER = config.CUSTOM_IMAGES_FOLDER

RECT_MEAS_NAME = config.RECT_MEAS_NAME
POINT_MEAS_NAME = config.POINT_MEAS_NAME
LINE_MEAS_NAME = config.LINE_MEAS_NAME
POLYLINE_MEAS_NAME = config.POLYLINE_MEAS_NAME
POLYGON_MEAS_NAME = config.POLYGON_MEAS_NAME
SEGMENTATION_MEAS_NAME = config.SEGMENTATION_MEAS_NAME
MEASUREMENT_FIELDS = {
    RECT_MEAS_NAME: 'meas_rect_list', POINT_MEAS_NAME: 'meas_point_list',
    LINE_MEAS_NAME: 'meas_line_list', POLYLINE_MEAS_NAME: 'meas_polyline_list',
    POLYGON_MEAS_NAME: 'meas_polygon_list',
    SEGMENTATION_MEAS_NAME: 'meas_segmentation_list',
}

VIEWS = config.VIEWS
LEGEND = config.LEGEND

EDGE_COLOR = thermal_config.EDGE_COLOR
EDGE_BLUR_SIZE = thermal_config.EDGE_BLUR_SIZE
EDGE_METHOD = thermal_config.EDGE_METHOD
EDGE_OPACITY = thermal_config.EDGE_OPACITY
N_COLORS = thermal_config.N_COLORS


# FUNCTIONS
def get_next_available_folder(base_folder, app_folder_base_name=APP_FOLDER):
    # Start with the initial folder name (i.e., 'IRLab_1')
    folder_number = 1
    while True:
        # Construct the folder name with the current number
        app_folder = os.path.join(base_folder, f"{app_folder_base_name}{folder_number}")

        # Check if the folder already exists
        if not os.path.exists(app_folder):
            # If it doesn't exist, return the folder name
            return app_folder

        # Increment the folder number and try again
        folder_number += 1


def add_item_in_tree(parent, line):
    item = QStandardItem(line)
    parent.appendRow(item)


def add_icon(img_source, pushButton_object):
    """
    Function to add an icon to a pushButton
    """
    pushButton_object.setIcon(QIcon(img_source))


def analysis_tool_status(label):
    """Close an active drawing tool and restore idle instructions after a dialog."""
    def decorate(function):
        # QAction.triggered emits a checked boolean. A variadic wrapper hides
        # the tool's no-argument signature from Qt, so explicitly declare the
        # slot payload; direct Python calls still keep their original arguments.
        @pyqtSlot()
        @wraps(function)
        def run(window, *args, **kwargs):
            window.hand_pan()
            window.update_progress(text=f'{label}: tool open')
            try:
                return function(window, *args, **kwargs)
            finally:
                window.hand_pan()
        return run
    return decorate


# CLASSES
class SplashScreen(QSplashScreen):
    """A splash screen displayed during application startup."""

    def __init__(self) -> None:
        """Initialize the splash screen with the application splash image."""
        try:
            splash_path = res.find('img/splash_thermogram.png')
            if not os.path.exists(splash_path):
                error("Splash image not found")
                raise FileOperationError(f"Splash image not found at: {splash_path}")

            pixmap = QPixmap(splash_path)

            # Create splash screen first (super init)
            super().__init__(pixmap)

            # Now safe to access device pixel ratio
            dpr = self.devicePixelRatioF()
            self.setFixedSize(pixmap.size() / dpr)  # Scale the window size appropriately
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint)

            debug("Splash screen initialized successfully")
        except Exception as e:
            error(f"Failed to initialize splash screen: {str(e)}")
            raise ThermogramError("Could not create splash screen") from e


class DroneIrWindow(QMainWindow):
    """Main application window for the IR Lab application.

    Handles the primary user interface and functionality for thermal image processing,
    including image loading, visualization, measurements, and analysis tools.

    Attributes:
        ...
    """

    def __init__(self, parent=None):
        """Initialize the main window and set up the user interface.

        Args:
            parent: Optional parent widget

        Raises:
            ThermogramError: If initialization fails
            FileOperationError: If required UI files are not found
        """
        super(DroneIrWindow, self).__init__(parent)

        # Load the UI file
        ui_file = Path(config.UI_DIR) / 'main_window.ui'
        if not ui_file.exists():
            error(f"UI file not found: {ui_file}")
            raise FileOperationError(f"UI file not found: {ui_file}")

        info(f"Loading UI file: {ui_file}")
        uic.loadUi(str(ui_file), self)

        # Style selection state
        app_style = QApplication.instance().style() if QApplication.instance() is not None else None
        self.default_qt_style_name = app_style.objectName() if app_style is not None else ""
        self.selected_style_mode = "qt_named"  # qt_default | fusion | custom_qss | qt_named
        self.selected_qt_style_name = self.default_qt_style_name

        # Initialize status
        self.update_progress(nb=100, text="Status: Choose image folder")

        # Set up thread pool for background tasks
        self.__pool = QThreadPool()
        self.__pool.setMaxThreadCount(3)
        debug(f"Thread pool initialized with {self.__pool.maxThreadCount()} threads")

        # Initialize core components
        self.initialize_variables()
        self.initialize_tree_view()

        # Edge detection settings
        self.edges = False
        self.edge_color = EDGE_COLOR
        self.edge_blur = False
        self.edge_bil = True
        self.edge_blur_size = EDGE_BLUR_SIZE
        self.edge_method = EDGE_METHOD
        self.edge_opacity = EDGE_OPACITY

        # Other options
        self.skip_update = False

        # Initialize combo box content
        self._setup_combo_boxes()

        # Set up UI components
        self._setup_ui_components()

        # create connections (signals)
        self.create_connections()

        # Add icons to buttons
        self.add_all_icons()

        if hasattr(self, "actionFlight_map"):
            self.actionFlight_map.setEnabled(False)
        self.project = ProjectController(self)

    # BASIC SETUP _________________________________________________________________
    def _setup_combo_boxes(self) -> None:
        """Initialize and populate combo boxes with their respective items."""
        try:
            # Initialize color limit options
            self._out_of_lim = tt.OUT_LIM
            self._out_of_matp = tt.OUT_LIM_MATPLOT

            self._img_post = tt.POST_PROCESS
            self._colormap_list = tt.COLORMAPS
            self._view_list = copy.deepcopy(VIEWS)

            # Set up legend combobox
            self.comboBox_legend_type.clear()
            self.comboBox_legend_type.addItems(LEGEND)

            # Set up colormap combobox
            wid.populate_colormap_combobox(
                self.comboBox_palette,
                tt.COLORMAP_NAMES,
                self._colormap_list,
                selected_index=0,
            )

            # Set up edge style combobox
            self.comboBox_edge_overlay_selection.clear()
            self.comboBox_edge_overlay_selection.addItems(tt.EDGE_STYLE_NAMES)
            self.comboBox_edge_overlay_selection.setCurrentIndex(0)

            # Set up color limit combo boxes
            self.comboBox_colors_low.clear()
            self.comboBox_colors_low.addItems(self._out_of_lim)
            self.comboBox_colors_low.setCurrentIndex(0)
            self.comboBox_colors_high.clear()
            self.comboBox_colors_high.addItems(self._out_of_lim)
            self.comboBox_colors_high.setCurrentIndex(0)

            self.comboBox_view.addItems(self._view_list)
            self.comboBox_post.addItems(self._img_post)
            from tools.isotherms import CONTOUR_TOOLTIPS
            self.comboBox_post.setToolTip('Visual post-processing only; measurement temperatures are unchanged.')
            for mode, tip in CONTOUR_TOOLTIPS.items():
                self.comboBox_post.setItemData(self._img_post.index(mode), tip, Qt.ItemDataRole.ToolTipRole)

            debug("Combo boxes initialized successfully")

        except Exception as e:
            error(f"Failed to initialize combo boxes: {str(e)}")
            raise ThermogramError("Failed to initialize combo boxes") from e

    def _setup_ui_components(self) -> None:
        """Initialize and set up UI components."""
        try:
            # Group dock widgets

            self.tabifyDockWidget(self.dockWidget, self.dockWidget_2)
            self.dockWidget.raise_()  # Make the first dock widget visible by default

            self._rearrange_docks()
            self._enable_scroll_for_docks()
            self._setup_ortho_action()
            self._setup_picture_navigation()
            self._setup_polygon_action()
            self._setup_analytics_action()
            self._setup_smart_segmentation_action()

            # Set up range slider
            self.range_slider = wid.QRangeSlider(tt.COLORMAPS[0])
            self.range_slider.setEnabled(False)
            self.range_slider.setLowerValue(0)
            self.range_slider.setUpperValue(20)
            self.range_slider.setMinimum(0)
            self.range_slider.setMaximum(20)
            self.range_slider.setFixedHeight(45)

            # Add range slider to layout
            self.horizontalLayout_slider.addWidget(self.range_slider)

            # Sliders options
            self.slider_sensitive = True

            # Create validator for qlineedit
            onlyInt = QIntValidator()
            onlyInt.setRange(0, 999)
            self.lineEdit_colors.setValidator(onlyInt)
            self.n_colors = N_COLORS  # default number of colors
            self.lineEdit_colors.setText(str(N_COLORS))

            # Add actions to action group (mutually exclusive functions)
            ag = QActionGroup(self)
            ag.setExclusive(True)
            ag.addAction(self.actionRectangle_meas)
            ag.addAction(self.actionHand_selector)
            ag.addAction(self.actionSpot_meas)
            ag.addAction(self.actionLine_meas)
            ag.addAction(self.actionPolyline_meas)
            ag.addAction(self.actionPolygon_meas)
            self.pushButton_delete_polylines = QPushButton(self)
            self.pushButton_delete_polylines.setFixedSize(32, 32)
            self.pushButton_delete_polylines.setIconSize(QSize(22, 22))
            self.pushButton_delete_polylines.setToolTip('Delete all polyline measurements')
            self.pushButton_delete_polylines.setEnabled(False)
            self.horizontalLayout_16.addWidget(self.pushButton_delete_polylines)
            self.pushButton_delete_polygons = QPushButton(self)
            self.pushButton_delete_polygons.setObjectName('pushButton_delete_polygons')
            self.pushButton_delete_polygons.setFixedSize(32, 32)
            self.pushButton_delete_polygons.setIconSize(QSize(22, 22))
            self.pushButton_delete_polygons.setToolTip('Delete all polygon measurements')
            self.pushButton_delete_polygons.setEnabled(False)
            self.horizontalLayout_16.addWidget(self.pushButton_delete_polygons)
            self.pushButton_delete_segmentations = QPushButton(self)
            self.pushButton_delete_segmentations.setFixedSize(32, 32)
            self.pushButton_delete_segmentations.setIconSize(QSize(22, 22))
            self.pushButton_delete_segmentations.setToolTip('Delete all smart segmentation measurements')
            self.pushButton_delete_segmentations.setEnabled(False)
            self.horizontalLayout_16.addWidget(self.pushButton_delete_segmentations)
            self.pushButton_hide_markers = QPushButton(self)
            self.pushButton_hide_markers.setObjectName('pushButton_hide_markers')
            self.pushButton_hide_markers.setFixedSize(32, 32)
            self.pushButton_hide_markers.setIconSize(QSize(22, 22))
            self.pushButton_hide_markers.setCheckable(True)
            self.pushButton_hide_markers.setToolTip('Hide all temperature markers (keep measurement shapes and vertices)')
            self.pushButton_hide_markers.setAccessibleName('Hide all temperature markers')
            self.pushButton_hide_markers.setEnabled(False)
            self.horizontalLayout_16.insertWidget(1, self.pushButton_hide_markers)

            # Set up photo viewers
            self.viewer = wid.PhotoViewer(self)
            self.verticalLayout_8.addWidget(self.viewer)
            self.dual_viewer = wid.DualViewer()
            self.verticalLayout_10.addWidget(self.dual_viewer)

            # Reuse the RGB-side header selector instead of adding a footer.
            self.comboBox_dual_rgb_resolution = self.comboBox_view_3
            self.comboBox_dual_rgb_resolution.setEnabled(True)
            self.comboBox_dual_rgb_resolution.setMaximumWidth(16777215)
            self.comboBox_dual_rgb_resolution.setMinimumWidth(190)
            self.comboBox_dual_rgb_resolution.setToolTip("RGB crop resolution and display processing")
            self.comboBox_dual_rgb_resolution.addItems([
                "Fast (resized crop)",
                "Full resolution crop",
                "Black & White",
                "Edge detection (Sobel)",
            ])
            self.comboBox_view_2.setMaximumWidth(16777215)
            self.comboBox_view_2.addItem("Thermal image")

        except Exception as e:
            error(f"Failed to initialize UI components: {str(e)}")
            raise ThermogramError("Failed to initialize UI components") from e

    def _setup_picture_navigation(self) -> None:
        """Move picture controls into a resizable, hideable left navigation dock."""
        self.picture_navigation = PictureNavigationWidget(self)
        self.navigation_dock = QDockWidget('Pictures', self)
        self.navigation_dock.setObjectName('pictureNavigationDock')
        self.navigation_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea |
                                             Qt.DockWidgetArea.RightDockWidgetArea)
        self.navigation_dock.setWidget(self.picture_navigation)
        self.navigation_dock.setMinimumWidth(250)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.navigation_dock)

        # Reuse the existing controls and their connections; do not duplicate
        # navigation state or leave an empty header over the central viewer.
        self.verticalLayout_3.removeItem(self.horizontalLayout_8)
        self.horizontalLayout_8.setParent(None)
        self.picture_navigation.content_layout.insertLayout(0, self.horizontalLayout_8)
        for button, tooltip in ((self.pushButton_left, 'Previous picture'),
                                (self.pushButton_right, 'Next picture')):
            button.setFixedSize(32, 32)
            button.setToolTip(tooltip)
        self.comboBox_img.setMaximumWidth(16777215)
        self.comboBox_img.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.comboBox_img.setToolTip('Go to a picture by filename')
        self.comboBox_img.setModel(self.picture_navigation.model)
        self.comboBox_img.setIconSize(QSize(40, 30))
        self.picture_navigation.openPicture.connect(self._open_navigation_picture)
        self.picture_navigation.exportSelection.connect(
            lambda rows: self.batch_export(preselect_indices=rows))
        action = self.navigation_dock.toggleViewAction()
        action.setText('Picture navigation')
        self.menuview.addAction(action)

    def _populate_picture_navigation(self):
        with QSignalBlocker(self.comboBox_img):
            self.picture_navigation.set_images(self.images, self.ir_imgs,
                                                export_enabled=not self.is_ortho_mode)
            if self.images:
                self.comboBox_img.setCurrentIndex(self.active_image)
                self.picture_navigation.set_active(self.active_image)
        self.pushButton_left.setEnabled(bool(self.images) and self.active_image > 0)
        self.pushButton_right.setEnabled(bool(self.images) and self.active_image < len(self.images) - 1)

    def _open_navigation_picture(self, row):
        if not 0 <= row < len(self.images) or row == self.active_image:
            return
        self.comboBox_img.setCurrentIndex(row)

    def _refresh_navigation_annotations(self):
        if hasattr(self, 'picture_navigation'):
            self.picture_navigation.model.refresh_annotations(self.active_image)

    def _setup_polygon_action(self):
        self.actionPolygon_meas = QAction('Polygon meas.', self)
        self.actionPolygon_meas.setObjectName('actionPolygon_meas')
        self.actionPolygon_meas.setCheckable(True)
        self.actionPolygon_meas.setEnabled(False)
        self.actionPolygon_meas.setToolTip('Measure a polygon area: left-click vertices, right-click to close')
        actions = self.toolBar.actions()
        self.toolBar.insertAction(actions[actions.index(self.actionPolyline_meas) + 1], self.actionPolygon_meas)

    def _setup_smart_segmentation_action(self):
        self.actionSmart_segmentation = QAction('Smart segmentation', self)
        self.actionSmart_segmentation.setObjectName('actionSmart_segmentation')
        self.actionSmart_segmentation.setToolTip('SAM2 box segmentation on IR or RGB wide · creates a thermal area measurement')
        self.actionSmart_segmentation.setEnabled(False)
        self.toolBar.insertAction(self.actionAnalytics, self.actionSmart_segmentation)

    @analysis_tool_status('Smart segmentation')
    def smart_segmentation(self, _checked=False):
        if self.work_image is None or self.work_image.raw_data_undis is None:
            return
        from gui.smart_segmentation_dialog import SmartSegmentationDialog
        image = self.work_image
        # The segmentation dialog always uses thermal pixels, even when invoked
        # from RGB/PiP/custom views. Never feed an overlay or annotation render.
        dialog = SmartSegmentationDialog(image, None, self)
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result is not None:
                if self.work_image is image and image in self.images:
                    self.add_smart_segmentation(dialog.result)
        finally:
            dialog.deleteLater()

    def add_smart_segmentation(self, result):
        self.tabWidget.setCurrentIndex(0)
        self.comboBox_view.setCurrentIndex(0)
        self.update_img_preview(synchronous=True)
        pixels = self._preview_buffer
        if pixels is None:
            pixels = tt.cv_read_all_path(self.dest_path_post)
        if pixels is None or tuple(self.work_image.raw_data_undis.shape) != tuple(result.thermal_shape):
            raise ValueError('The thermal image changed while segmentation was running')
        height, width = pixels.shape[:2]
        ih, iw = result.thermal_shape
        points = [QPointF(x * width / iw, y * height / ih) for x, y in result.vertices]
        path = QPainterPath(points[0])
        for point in points[1:]:
            path.lineTo(point)
        path.closeSubpath()
        path_item = QGraphicsPathItem(path)
        path_item.setPen(self.viewer.pen_meas)
        annotation = tt.SmartSegMeas(path_item, points)
        annotation.segmentation_mask = result.mask.copy()
        annotation.segmentation_origin = result.origin
        annotation.segmentation_shape = result.thermal_shape
        annotation.segmentation_metadata = dict(result.metadata)
        annotation.has_rgb = False
        roi_ir, _ = annotation.compute_data(annotation.get_coord_from_item(annotation.main_item),
                                             self.work_image.raw_data_undis, '', pixels)
        annotation.has_rgb = self.has_rgb
        annotation.compute_highlights(self.temp_unit)
        annotation.create_items(self.temp_unit)
        image = self.work_image
        image.nb_meas_segmentation = getattr(image, 'nb_meas_segmentation', 0) + 1
        annotation.name = f'segmentation_measure_{image.nb_meas_segmentation}'
        if not hasattr(image, 'meas_segmentation_list'):
            image.meas_segmentation_list = []
        image.meas_segmentation_list.append(annotation)
        # Return to the thermal viewer: the new geometry lives in IR coordinates.
        self.retrace_items()
        self.select_annotation(annotation)
        self._show_rectangle_measurement(annotation, roi_ir, pixels.shape[:2])

    def _setup_analytics_action(self):
        self.actionAnalytics = QAction('Analytics', self)
        self.actionAnalytics.setObjectName('actionAnalytics')
        self.actionAnalytics.setToolTip('Project-wide measurement statistics and histogram comparisons')
        self.actionAnalytics.setEnabled(False)
        # Keep the measurement tools together, without joining their exclusive
        # drawing-mode action group. Analytics also works in RGB/dual views.
        actions = self.toolBar.actions()
        after_measurements = actions[actions.index(self.actionPolygon_meas) + 1]
        self.toolBar.insertAction(after_measurements, self.actionAnalytics)

    @analysis_tool_status('Analytics')
    def show_analytics(self, _checked=False):
        if not self.images:
            return
        dialog = AnalyticsDialog(self.images, self.ir_imgs, self.temp_unit, self)
        dialog.locateAnnotation.connect(self._locate_analytics_annotation)
        dialog.exec()
        dialog.deleteLater()

    def _locate_analytics_annotation(self, image_index, annotation):
        if not 0 <= image_index < len(self.images):
            return
        if image_index != self.active_image:
            self.comboBox_img.setCurrentIndex(image_index)
        # Failed SDK navigation restores the old image; never select an item
        # belonging to the failed capture in that viewer.
        if self.work_image is not self.images[image_index]:
            return
        self.tabWidget.setCurrentIndex(0)
        self.comboBox_view.setCurrentIndex(0)
        self.show_processing_tab('Measurements')
        self.select_annotation(annotation)

    def _setup_ortho_action(self) -> None:
        """Create and place orthomosaic loading action in File menu/toolbar."""
        self.actionLoad_orthomosaic = QAction("Load Ortho Folder", self)
        self.actionLoad_orthomosaic.setToolTip("Load a thermal orthomosaic, optionally paired with RGB")
        if hasattr(self, "menuFile") and self.menuFile is not None:
            self.menuFile.insertAction(self.actionSave_current_view, self.actionLoad_orthomosaic)
        if hasattr(self, "toolBar") and self.toolBar is not None:
            self.toolBar.insertAction(self.actionReset_all, self.actionLoad_orthomosaic)

    def _enable_scroll_for_docks(self) -> None:
        """Wrap each dock content in a scroll area for small screens."""
        dock_names = [
            "dockWidget",
            "dockWidget_2",
            "dockWidget_3",
            "dockWidget_radio",
            "dockWidget_edge",
            "dockWidget_4",
        ]

        for dock_name in dock_names:
            dock = getattr(self, dock_name, None)
            if dock is None:
                continue

            content = dock.widget()
            if content is None:
                continue

            if isinstance(content, QTabWidget):
                continue  # Processing tabs each own their scroll behavior.

            # Skip if already wrapped.
            if isinstance(content, QScrollArea):
                content.setWidgetResizable(True)
                content.setFrameShape(QFrame.Shape.NoFrame)
                content.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
                content.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
                continue

            scroll = QScrollArea(dock)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            scroll.setWidget(content)
            dock.setWidget(scroll)

    def _rearrange_docks(self) -> None:
        """Group docks on right and consolidate controls into Temperature dock."""
        temp_layout = getattr(self, 'verticalLayout_2', None)
        palette_layout = getattr(self, 'verticalLayout_4', None)
        radio_layout = getattr(self, 'verticalLayout_12', None)
        options_layout = getattr(self, 'verticalLayout_17', None)

        def _drain_items(src_layout: QLayout) -> list:
            drained = []
            if src_layout is None:
                return drained
            while src_layout.count() > 0:
                item = src_layout.takeAt(0)
                if item is not None:
                    drained.append(item)
            return drained

        def _item_key(item) -> str:
            if item is None:
                return ""
            if item.widget() is not None:
                return item.widget().objectName() or ""
            if item.layout() is not None:
                return item.layout().objectName() or ""
            return ""

        def _add_item(dst_layout: QLayout, item) -> None:
            if item is None:
                return
            if item.widget() is not None:
                dst_layout.addWidget(item.widget())
            elif item.layout() is not None:
                dst_layout.addLayout(item.layout())

        if temp_layout is not None:
            temp_items = _drain_items(temp_layout)
            palette_items = _drain_items(palette_layout)
            radio_items = _drain_items(radio_layout)
            visual_items = _drain_items(options_layout)

            all_items = temp_items + palette_items + radio_items + visual_items

            temp_range_keys = {
                "checkBox_keep_temp",
                "horizontalLayout_2",
                "horizontalLayout",
                "horizontalLayout_slider",
                "horizontalLayout_14",
                "layout_histo",
                "pushButton_apply_temp_all",
            }
            palette_keys = {
                "checkBox_keep_palette",
                "pushButton_add_custom_palette",
                "comboBox_palette",
                "horizontalLayout_4",
                "horizontalLayout_5",
                "horizontalLayout_6",
                "horizontalLayout_7",
                "pushButton_apply_palette_all",
            }
            radio_keys = {
                "checkBox_keep_radiometric",
                "horizontalLayout_11",
                "horizontalLayout_12",
                "horizontalLayout_13",
                "pushButton_adjust_refl_temp",
                "pushButton_apply_radio_all",
            }
            visual_keys = {
                "pushButton_heatflow",
                "checkBox_legend",
                "label_12",
                "comboBox_legend_type",
            }

            section_map = {
                "range": [],
                "palette": [],
                "radio": [],
                "visual": [],
            }
            leftovers = []

            for item in all_items:
                key = _item_key(item)
                if not key:
                    continue
                if key in temp_range_keys:
                    section_map["range"].append(item)
                elif key in palette_keys:
                    section_map["palette"].append(item)
                elif key in radio_keys:
                    section_map["radio"].append(item)
                elif key in visual_keys:
                    section_map["visual"].append(item)
                else:
                    leftovers.append(item)

            group_specs = [
                ("Temperature range", "range"),
                ("Palette", "palette"),
                ("Radiometric", "radio"),
                ("Visual", "visual"),
            ]

            for title, section_key in group_specs:
                group = QGroupBox(title, self.dockWidget)
                group_layout = QVBoxLayout(group)
                for item in section_map[section_key]:
                    _add_item(group_layout, item)
                if group_layout.count() > 0:
                    temp_layout.addWidget(group)

            # Keep unknown items visible rather than dropping them.
            for item in leftovers:
                _add_item(temp_layout, item)

            temp_layout.addStretch(1)

        # Remove docks whose content has been merged into Temperature.
        for merged_dock_name in ("dockWidget_2", "dockWidget_4", "dockWidget_radio"):
            merged_dock = getattr(self, merged_dock_name, None)
            if merged_dock is not None:
                self.removeDockWidget(merged_dock)
                merged_dock.hide()

        self._setup_processing_dock()

    def _setup_processing_dock(self):
        """One dock title with distinct processing, measurement and image-note tabs."""
        diagnostics = QWidget()
        diagnostics.setObjectName('diagnosticsTab')
        diagnostic_layout = QVBoxLayout(diagnostics)
        self.diagnostics_image_name = QLabel('No picture selected')
        self.diagnostics_image_name.setWordWrap(True)
        diagnostic_layout.addWidget(self.diagnostics_image_name)
        # Keep the existing editor and signals: remarks still belong to images,
        # and remain compatible with project saves and report generation.
        for widget in (self.label_11, self.plainTextEdit_remarks, self.checkBox_report):
            self.verticalLayout.removeWidget(widget)
            diagnostic_layout.addWidget(widget)
        self.label_11.setText('Image remarks')
        self.plainTextEdit_remarks.setPlaceholderText('Notes about this picture…')
        self.plainTextEdit_remarks.setToolTip('Saved with the current picture, not with the selected measurement.')
        self.plainTextEdit_remarks.setMinimumHeight(140)
        self.plainTextEdit_remarks.setEnabled(False)
        self.checkBox_report.setEnabled(False)
        diagnostic_layout.addStretch(1)

        self.measurement_inspector = MeasurementInspector(self)
        self.measurement_splitter = QSplitter(Qt.Orientation.Vertical)
        self.measurement_splitter.setObjectName('measurementSplitter')
        self.verticalLayout.removeWidget(self.treeView)
        self.measurement_splitter.addWidget(self.treeView)
        self.measurement_splitter.addWidget(self.measurement_inspector)
        self.measurement_splitter.setChildrenCollapsible(False)
        self.measurement_splitter.setStretchFactor(0, 1)
        self.measurement_splitter.setStretchFactor(1, 3)
        self.treeView.setMinimumHeight(110)
        self.verticalLayout.addWidget(self.measurement_splitter, 1)
        self.horizontalLayout_16.setContentsMargins(0, 0, 0, 0)
        self.horizontalLayout_16.setAlignment(Qt.AlignmentFlag.AlignLeft)

        temperature = self.dockWidget.widget()
        measurements = self.dockWidget_3.widget()
        edge = self.dockWidget_edge.widget()
        self.processing_tabs = QTabWidget(self)
        self.processing_tabs.setObjectName('processingTabs')
        self.processing_tabs.setDocumentMode(True)
        self.processing_tabs.setUsesScrollButtons(True)
        for title, page in (('Temperature', temperature), ('Measurements', measurements),
                            ('Edge mix', edge), ('Diagnostics', diagnostics)):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(page)
            self.processing_tabs.addTab(scroll, title)
        self.dockWidget.setWidget(self.processing_tabs)
        self.dockWidget.setWindowTitle('Processing/Analysis')
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dockWidget)
        for dock in (self.dockWidget_3, self.dockWidget_edge):
            self.removeDockWidget(dock)
            dock.hide()
        self.dockWidget.show()

    def show_processing_tab(self, title):
        for index in range(self.processing_tabs.count()):
            if self.processing_tabs.tabText(index) == title:
                self.processing_tabs.setCurrentIndex(index)
                break
        self.dockWidget.show()
        self.dockWidget.raise_()

    def initialize_variables(self):
        """Initialize instance variables with default values.

        Sets up various flags and variables used throughout the application for
        tracking state, image properties, and user settings.
        """
        try:
            if not hasattr(self, '_navigation_jobs'):
                self._navigation_jobs = LatestJobRunner(self)
                self._preview_jobs = LatestJobRunner(self)
                self._prefetch_jobs = LatestJobRunner(self)
                self._area_pool = QThreadPool(self)
                self._area_pool.setMaxThreadCount(2)
            for runner in (self._navigation_jobs, self._preview_jobs, self._prefetch_jobs):
                runner.invalidate()
            for runner in getattr(self, '_area_jobs', set()):
                runner.invalidate()
            self._dual_rgb_request_id = getattr(self, '_dual_rgb_request_id', 0) + 1
            self._dual_rgb_pending = None
            for cache in {getattr(image, 'processing_cache', None) for image in getattr(self, 'images', [])}:
                if cache is not None:
                    cache.close()
            self._preview_buffer = None
            self._preview_buffer_key = None
            self._navigation_target = None
            self.dest_path_post = ''
            self._set_processing_busy(False) if hasattr(self, 'viewer') else None
            # Set bool variables
            self.has_rgb = True  # does the dataset have RGB image
            self.rgb_shown = False
            self.correct_rgb_distortion = False
            self.save_colormap_info = True  # TODO make use of it... if True, the colormap and temperature options will be stored for each picture

            # Set path variables
            self.custom_images = []
            self.custom_image_legend_params = []
            self.list_rgb_paths = []
            self.list_ir_paths = []
            self.list_z_paths = []
            self.ir_folder = ''
            self.rgb_folder = ''
            self.preview_folder = ''

            # Set other variables
            self.colormap = None
            self.number_custom_pic = 0

            # Image lists
            self.ir_imgs = ''
            self.rgb_imgs = ''
            self.n_imgs = len(self.ir_imgs)
            self.nb_sets = 0

            # Cache for generated preview files (thermal render) to speed up switching
            self._preview_cache_files = []

            # list images classes (where to store all measurements and annotations)
            self.images = []
            self.work_image = None
            if hasattr(self, 'measurement_inspector'):
                self.measurement_inspector.clear()
                self._update_diagnostics_state()

            # histogram
            self.hist_canvas = None

            self.current_view = 0
            self.is_ortho_mode = False
            self.ortho_georeferenced = False
            self.ortho_aligned_same_resolution = True
            self._views_default = copy.deepcopy(VIEWS)
            self._views_ortho = [v for i, v in enumerate(VIEWS) if i != 2]

            # Temperature display unit ('C' or 'F')
            self.temp_unit = 'C'

            # Default thermal options:
            self.thermal_param = {'emissivity': thermal_config.DEFAULT_EMISSIVITY,
                                  'distance': thermal_config.DEFAULT_DISTANCE,
                                  'humidity': thermal_config.DEFAULT_HUMIDITY,
                                  'reflection': thermal_config.DEFAULT_REFLECTION}

            self.lineEdit_emissivity.setText(str(round(self.thermal_param['emissivity'], 2)))
            self.lineEdit_distance.setText(str(round(self.thermal_param['distance'], 2)))
            self.lineEdit_refl_temp.setText(str(round(self.thermal_param['reflection'], 2)))

            # Image iterator to know which image is active
            self.active_image = 0

            debug("Variables initialized successfully")

        except Exception as e:
            error(f"Failed to initialize variables: {str(e)}")
            raise ThermogramError(f"Failed to initialize application: {str(e)}") from e

    def store_variables(self):
        pass

    def initialize_tree_view(self):
        """Initialize the tree view for displaying image measurements and annotations.

        Sets up the tree view model and configures its appearance and behavior.
        The tree view is used to display hierarchical data about measurements
        and annotations made on the thermal images.
        """
        try:
            # Create model (for the tree structure)
            if not hasattr(self, 'model'):
                self.model = QStandardItemModel(self)
                self.treeView.setModel(self.model)
                self.treeView.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                self.treeView.customContextMenuRequested.connect(self.onContextMenu)
                self.model.itemChanged.connect(self._measurement_visibility_changed)
                self.treeView.selectionModel().currentChanged.connect(self._measurement_selection_changed)
                self.treeView.selectionModel().selectionChanged.connect(self._measurement_selection_changed)
                self.treeView.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
                self.treeView.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
                self.treeView.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
                self._syncing_annotation_selection = False
            self._rebuild_measurement_tree()
        except Exception as e:
            error(f"Failed to initialize tree view: {str(e)}")
            raise ThermogramError("Failed to initialize tree view") from e

    def create_connections(self):
        """Create signal-slot connections for UI elements.

        Connects various UI elements (buttons, menus, etc.) to their corresponding
        handler methods. This sets up the interactive behavior of the application.
        """
        try:
            # IO actions
            self.actionLoad_folder.triggered.connect(self.load_folder_phase1)
            if hasattr(self, "actionLoad_orthomosaic"):
                self.actionLoad_orthomosaic.triggered.connect(self.load_orthomosaic_phase1)
            self.actionReset_all.triggered.connect(lambda: self.project.reset_requested())
            self.actionToggle_stylesheet.triggered.connect(self.toggle_stylesheet)
            self.actionOptions.triggered.connect(self.open_options)
            self.actionDrone_catalogue.triggered.connect(lambda checked=False: self.open_drone_catalogue())
            self.actionGlobal_refl_adjust.triggered.connect(self.global_adjust_refl_temp)

            # Processing actions
            self.actionRectangle_meas.triggered.connect(self.rectangle_meas)
            self.actionSpot_meas.triggered.connect(self.point_meas)
            self.actionLine_meas.triggered.connect(self.line_meas)
            self.actionPolyline_meas.triggered.connect(self.polyline_meas)
            self.actionPolygon_meas.triggered.connect(self.polygon_meas)
            self.actionAnalytics.triggered.connect(self.show_analytics)
            self.actionSmart_segmentation.triggered.connect(self.smart_segmentation)
            self.actionHand_selector.triggered.connect(self.hand_pan)
            self.action3D_temperature.triggered.connect(self.show_viz_threed)
            self.actionFind_maxima.triggered.connect(self.find_maxima)
            self.actionDetect_object.triggered.connect(self.detect_object)
            self.actionCompose.triggered.connect(self.compose_pic)
            self.actionCreate_edge_mix.triggered.connect(self.create_edge_mix)

            # Export action
            self.actionSave_current_view.triggered.connect(self.save_current_view)
            self.actionSave_Image.triggered.connect(self.save_image)
            self.actionProcess_all.triggered.connect(self.batch_export)
            self.actionCreate_anim.triggered.connect(self.export_anim)
            self.actionCreate_Report.triggered.connect(self.create_report)

            if hasattr(self, "actionFlight_map"):
                self.actionFlight_map.triggered.connect(self.show_flight_map)

            # Other actions
            self.actionInfo.triggered.connect(self.show_info)
            self.actionRadiometric_parameters.triggered.connect(self.show_radio_dock)
            self.actionEdge_Mix.triggered.connect(self.show_edge_dock)

            # Viewers
            self.viewer.endDrawing_rect_meas.connect(self.add_rect_meas)
            self.viewer.endDrawing_point_meas.connect(self.add_point_meas)
            self.viewer.endDrawing_line_meas.connect(self.add_line_meas)
            self.viewer.endDrawing_polyline_meas.connect(self.add_polyline_meas)
            self.viewer.endDrawing_polygon_meas.connect(self.add_polygon_meas)
            self.viewer.toolHint.connect(lambda text: self.update_progress(text=text))
            self.viewer.toolCancelled.connect(self.hand_pan)
            self.viewer.annotationClicked.connect(self._viewer_annotation_clicked)
            self.viewer.photoChanged.connect(self._sync_session_actions)
            self.dual_viewer.imagesChanged.connect(self._sync_session_actions)

            # PushButtons
            self.pushButton_left.clicked.connect(lambda: self.update_img_to_preview('minus'))
            self.pushButton_right.clicked.connect(lambda: self.update_img_to_preview('plus'))
            self.pushButton_estimate.clicked.connect(self.estimate_temp)
            self.pushButton_adjust_refl_temp.clicked.connect(self.adjust_refl_temp_from_previous)
            self.pushButton_meas_color.clicked.connect(self.change_meas_color)
            self.pushButton_hide_markers.toggled.connect(self.hide_temperature_markers)
            self.pushButton_match.clicked.connect(self.image_matching)
            self.pushButton_edge_options.clicked.connect(self.edge_options)
            self.pushButton_delete_points.clicked.connect(lambda: self.remove_annotations('point'))
            self.pushButton_delete_lines.clicked.connect(lambda: self.remove_annotations('line'))
            self.pushButton_delete_polylines.clicked.connect(lambda: self.remove_annotations('polyline'))
            self.pushButton_delete_polygons.clicked.connect(lambda: self.remove_annotations('polygon'))
            self.pushButton_delete_segmentations.clicked.connect(lambda: self.remove_annotations('segmentation'))
            self.pushButton_delete_area.clicked.connect(lambda: self.remove_annotations('area'))
            self.pushButton_reset_range.clicked.connect(self.reset_temp_range)
            self.pushButton_heatflow.clicked.connect(self.viz_heatflow)
            self.pushButton_optimhisto.clicked.connect(self.optimal_range)
            self.pushButton_apply_temp_all.clicked.connect(self.apply_temp_settings_to_all)
            self.pushButton_apply_palette_all.clicked.connect(self.apply_palette_settings_to_all)
            self.pushButton_apply_radio_all.clicked.connect(self.apply_radiometric_settings_to_all)
            self.pushButton_add_custom_palette.clicked.connect(self.add_palette)

            # Dropdowns Comboboxes
            self.comboBox_palette.currentIndexChanged.connect(self.update_img_preview)
            self.comboBox_colors_low.currentIndexChanged.connect(self.update_img_preview)
            self.comboBox_colors_high.currentIndexChanged.connect(self.update_img_preview)
            self.comboBox_post.currentIndexChanged.connect(self.update_img_preview)
            self.comboBox_img.currentIndexChanged.connect(lambda: self.update_img_to_preview('other'))
            self.comboBox_view.currentIndexChanged.connect(self.update_img_preview)
            self.comboBox_edge_overlay_selection.currentIndexChanged.connect(self.change_edge_style)
            self.comboBox_legend_type.currentIndexChanged.connect(self.update_img_preview)
            self.comboBox_dual_rgb_resolution.currentIndexChanged.connect(self.on_dual_rgb_resolution_changed)

            # Line edits
            self.lineEdit_min_temp.editingFinished.connect(self.adapt_slider_values)
            self.lineEdit_max_temp.editingFinished.connect(self.adapt_slider_values)
            self.lineEdit_colors.editingFinished.connect(self.update_img_preview)
            self.lineEdit_emissivity.editingFinished.connect(self.define_thermal_parameters)
            self.lineEdit_distance.editingFinished.connect(self.define_thermal_parameters)
            self.lineEdit_refl_temp.editingFinished.connect(self.define_thermal_parameters)

            # Double slider
            self.range_slider.lowerValueChanged.connect(self.change_line_edits)
            self.range_slider.upperValueChanged.connect(self.change_line_edits)

            # Checkboxes
            self.checkBox_legend.stateChanged.connect(self.toggle_legend)
            self.checkBox_edges.stateChanged.connect(self.activate_edges)
            if hasattr(self, 'checkBox_report'):
                self.checkBox_report.stateChanged.connect(self.toggle_report_inclusion)
                
            # Remarks text edit
            if hasattr(self, 'plainTextEdit_remarks'):
                self.plainTextEdit_remarks.textChanged.connect(self.save_remarks)

            # tab widget
            self.tabWidget.currentChanged.connect(self.on_tab_change)

        except Exception as e:
            error(f"Failed to create UI connections: {str(e)}")
            raise ThermogramError("Failed to create UI connections") from e

    # THERMAL PARAMETERS FUNCTIONS __________________________________________________________________________
    def define_thermal_parameters(self):
        try:
            # Store original values to restore if validation fails
            original_thermal_param = copy.deepcopy(self.thermal_param)

            em = float(self.lineEdit_emissivity.text())
            # check if value is acceptable
            if em < 0.1 or em > 1:
                self.lineEdit_emissivity.setText(str(round(self.thermal_param['emissivity'], 2)))
                raise ValueError
            else:
                self.thermal_param['emissivity'] = em

            dist = float(self.lineEdit_distance.text())
            if dist < 1 or dist > 25:
                self.lineEdit_distance.setText(str(round(self.thermal_param['distance'], 1)))
                raise ValueError
            else:
                self.thermal_param['distance'] = dist

            refl_temp = float(self.lineEdit_refl_temp.text())
            if refl_temp < -40 or refl_temp > 500:
                self.lineEdit_refl_temp.setText(str(round(self.thermal_param['reflection'], 1)))
                raise ValueError
            else:
                self.thermal_param['reflection'] = refl_temp

            # Apply the new radiometric parameters directly to the current image
            self.work_image.update_data_from_param(copy.deepcopy(self.thermal_param))

            # Update slider and line edits with the new temperature range
            tmin, tmax, tmin_shown, tmax_shown = self.work_image.get_temp_data()
            self.slider_sensitive = False
            self.lineEdit_min_temp.setText(str(round(self.display_temp(tmin_shown), 2)))
            self.lineEdit_max_temp.setText(str(round(self.display_temp(tmax_shown), 2)))
            self.range_slider.setMinimum(int(self.display_temp(tmin) * 100))
            self.range_slider.setMaximum(int(self.display_temp(tmax) * 100))
            self.range_slider.setLowerValue(self.display_temp(tmin_shown) * 100)
            self.range_slider.setUpperValue(self.display_temp(tmax_shown) * 100)
            self.slider_sensitive = True

            self.refresh_measurements_from_raw_data()
            self.retrace_items()
            self.update_img_preview()

        except ValueError:
            QMessageBox.warning(self, "Warning",
                                "Oops! Some of the values are not valid!")
            self.thermal_param = original_thermal_param

    # TEMPERATURE RANGE _________________________________________________________________
    def adapt_slider_values(self):
        """Update temperature range based on slider values.

        Updates the temperature range display and image visualization based on
        the current values of the LineEdits. Includes validation to ensure
        values stay within valid bounds.
        """
        # Temporarily disable slider sensitivity to avoid feedback loops
        try:
            # Temporarily disable slider sensitivity to avoid loops
            self.slider_sensitive = False

            # Get current temperature values from Linedits (in display units)
            tmin_display = float(self.lineEdit_min_temp.text())
            tmax_display = float(self.lineEdit_max_temp.text())

            # Check boundaries validity
            if not self.skip_update:
                if tmax_display <= tmin_display:
                    QMessageBox.warning(self, "Warning",
                                        "Oops! A least one of the temperatures is not valid.  Try again...")

                    self.lineEdit_min_temp.setText(str(round(self.display_temp(self.work_image.tmin_shown), 2)))
                    self.lineEdit_max_temp.setText(str(round(self.display_temp(self.work_image.tmax_shown), 2)))
                    return

            # Expand slider min/max so handles stay visible even if user types
            # temperatures outside the image's natural range
            new_min = int(min(tmin_display * 100, self.range_slider.minimum()))
            new_max = int(max(tmax_display * 100, self.range_slider.maximum()))
            self.range_slider.setMinimum(new_min)
            self.range_slider.setMaximum(new_max)

            # Adapt sliders (slider works in display units * 100)
            self.range_slider.setLowerValue(tmin_display * 100)
            self.range_slider.setUpperValue(tmax_display * 100)
            debug(f"Temperature range updated: {tmin_display:.1f} - {tmax_display:.1f} {self.temp_unit_suffix()}")

        except Exception as e:
            error(f"Error updating temperature range: {str(e)}")
            self.lineEdit_min_temp.setText(str(round(self.display_temp(self.work_image.tmin_shown), 2)))
            self.lineEdit_max_temp.setText(str(round(self.display_temp(self.work_image.tmax_shown), 2)))
        finally:
            # Re-enable slider sensitivity
            self.slider_sensitive = True
            self.update_img_preview()

    def change_line_edits(self, value):
        if self.slider_sensitive:
            tmin = self.range_slider.lowerValue() / 100.0  # Adjust if you used scaling
            tmax = self.range_slider.upperValue() / 100.0

            self.lineEdit_min_temp.setText(str(round(tmin, 2)))
            self.lineEdit_max_temp.setText(str(round(tmax, 2)))

            self.update_img_preview()

    def optimal_range(self):
        self.slider_sensitive = False
        tmin_shown, tmax_shown = self.work_image.compute_optimal_temp_range()
        tmin_d = self.display_temp(tmin_shown)
        tmax_d = self.display_temp(tmax_shown)
        self.lineEdit_min_temp.setText(str(round(tmin_d, 2)))
        self.lineEdit_max_temp.setText(str(round(tmax_d, 2)))

        # Expand slider min/max so handles stay visible
        new_min = int(min(tmin_d * 100, self.range_slider.minimum()))
        new_max = int(max(tmax_d * 100, self.range_slider.maximum()))
        self.range_slider.setMinimum(new_min)
        self.range_slider.setMaximum(new_max)

        self.range_slider.setLowerValue(tmin_d * 100)
        self.range_slider.setUpperValue(tmax_d * 100)
        self.slider_sensitive = True
        self.update_img_preview()

    def reset_temp_range(self):
        """Reset the temperature range to the full range of the current image.

        Updates the temperature range slider and display to show the full
        temperature range of the current thermal image. This resets any user-defined
        temperature range limits.
        """
        try:
            self.slider_sensitive = False
            self.work_image.update_data_from_param(copy.deepcopy(self.work_image.thermal_param))
            tmin, tmax, _, _ = self.work_image.get_temp_data()
            # Fill values lineedits (in display units)
            tmin_d = self.display_temp(tmin)
            tmax_d = self.display_temp(tmax)
            self.lineEdit_min_temp.setText(str(round(tmin_d, 2)))
            self.lineEdit_max_temp.setText(str(round(tmax_d, 2)))
            # Set min/max before handle values so handles are always within range
            self.range_slider.setMinimum(int(tmin_d * 100))
            self.range_slider.setMaximum(int(tmax_d * 100))
            self.range_slider.setLowerValue(tmin_d * 100)
            self.range_slider.setUpperValue(tmax_d * 100)

            debug(f"Temperature range reset to {tmin_d:.1f} - {tmax_d:.1f} {self.temp_unit_suffix()}")

        except Exception as e:
            error(f"Failed to reset temperature range: {str(e)}")
            raise ThermogramError("Failed to reset temperature range") from e
        finally:
            self.slider_sensitive = True
            self.update_img_preview()

    def estimate_temp(self):
        ref_pic_name = QFileDialog.getOpenFileName(self, 'Open file',
                                                   self.ir_folder, "Image files (*.jpg *.JPG *.gif)")
        img_path = ref_pic_name[0]
        if img_path != '':
            tmin, tmax = tt.compute_delta(img_path, self.thermal_param)
            self.lineEdit_min_temp.setText(str(round(self.display_temp(tmin), 2)))
            self.lineEdit_max_temp.setText(str(round(self.display_temp(tmax), 2)))

        self.update_img_preview()

    def adjust_refl_temp_from_previous(self):
        """Adjust the reflective temperature of the current image so that its
        temperature distribution matches the previous image's distribution."""
        if self.active_image == 0:
            QMessageBox.warning(self, "Warning",
                                "There is no previous image to match against.")
            return

        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

            # Get the previous image and ensure its data is loaded
            prev_image = self.images[self.active_image - 1]
            prev_image.ensure_data_loaded(reset_shown_values=False)
            ref_raw_data = prev_image.raw_data_undis

            # Run the optimisation
            optimal_refl = self.work_image.find_matching_refl_temp(ref_raw_data)

            # Apply the new reflective temperature
            self.thermal_param['reflection'] = optimal_refl
            self.work_image.update_data_from_param(copy.deepcopy(self.thermal_param))

            # Update UI
            self.lineEdit_refl_temp.setText(str(round(optimal_refl, 2)))
            tmin, tmax, tmin_shown, tmax_shown = self.work_image.get_temp_data()
            self.slider_sensitive = False
            self.lineEdit_min_temp.setText(str(round(self.display_temp(tmin_shown), 2)))
            self.lineEdit_max_temp.setText(str(round(self.display_temp(tmax_shown), 2)))
            self.range_slider.setMinimum(int(self.display_temp(tmin) * 100))
            self.range_slider.setMaximum(int(self.display_temp(tmax) * 100))
            self.range_slider.setLowerValue(self.display_temp(tmin_shown) * 100)
            self.range_slider.setUpperValue(self.display_temp(tmax_shown) * 100)
            self.slider_sensitive = True

            self.refresh_measurements_from_raw_data()
            self.retrace_items()
            self.update_img_preview()

            debug(f"Reflective temperature adjusted to {optimal_refl:.2f} °C "
                  f"(matching image {self.active_image - 1})")

        except Exception as e:
            error(f"Failed to adjust reflective temperature: {str(e)}")
            QMessageBox.warning(self, "Error",
                                f"Failed to adjust reflective temperature:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

    def global_adjust_refl_temp(self):
        """Sequentially adjust the reflective temperature of every image so that
        each image's temperature distribution matches the previous one.

        Image 1 is kept as-is.  Image 2 is tuned to match image 1, image 3 to
        match image 2, and so on.
        """
        n = len(self.images)
        if n < 2:
            QMessageBox.warning(self, "Warning",
                                "At least two images are required for global adjustment.")
            return

        reply = QMessageBox.question(
            self, "Global Refl. Temp. Adjustment",
            f"This will sequentially adjust the reflected temperature for "
            f"{n - 1} image(s), using each previous image as reference.\n\n"
            f"Proceed?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

            # Make sure image 0 has its data loaded
            self.images[0].ensure_data_loaded(reset_shown_values=False)

            adjusted = []
            for i in range(1, n):
                prev_img = self.images[i - 1]
                cur_img = self.images[i]

                # Ensure both images have data
                prev_img.ensure_data_loaded(reset_shown_values=False)
                cur_img.ensure_data_loaded(reset_shown_values=False)

                ref_raw_data = prev_img.raw_data_undis

                # Find optimal reflective temperature
                optimal_refl = cur_img.find_matching_refl_temp(ref_raw_data)

                # Apply it
                new_param = dict(cur_img.thermal_param)
                new_param['reflection'] = optimal_refl
                cur_img.update_data_from_param(new_param)
                self.refresh_measurements_from_raw_data(cur_img)

                adjusted.append((i, optimal_refl))
                debug(f"Global refl. adjust: image {i} -> refl={optimal_refl:.2f} °C")

            # Refresh the currently displayed image
            self.work_image = self.images[self.active_image]
            self.thermal_param = copy.deepcopy(self.work_image.thermal_param)
            self.lineEdit_refl_temp.setText(str(round(self.thermal_param['reflection'], 2)))

            tmin, tmax, tmin_shown, tmax_shown = self.work_image.get_temp_data()
            self.slider_sensitive = False
            self.lineEdit_min_temp.setText(str(round(self.display_temp(tmin_shown), 2)))
            self.lineEdit_max_temp.setText(str(round(self.display_temp(tmax_shown), 2)))
            self.range_slider.setMinimum(int(self.display_temp(tmin) * 100))
            self.range_slider.setMaximum(int(self.display_temp(tmax) * 100))
            self.range_slider.setLowerValue(self.display_temp(tmin_shown) * 100)
            self.range_slider.setUpperValue(self.display_temp(tmax_shown) * 100)
            self.slider_sensitive = True

            self.retrace_items()
            self.update_img_preview()

            summary = "\n".join(f"  Image {idx}: {refl:.2f} °C" for idx, refl in adjusted)
            info(f"Global refl. temp. adjustment complete:\n{summary}")
            QMessageBox.information(
                self, "Done",
                f"Reflected temperature adjusted for {len(adjusted)} image(s).\n\n{summary}")

        except Exception as e:
            error(f"Global refl. temp. adjustment failed: {str(e)}")
            QMessageBox.warning(self, "Error",
                                f"Global adjustment failed:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

    def apply_temp_settings_to_all(self):
        """Apply the current image's temperature display settings to all loaded images."""
        try:
            tmin_display = float(self.lineEdit_min_temp.text())
            tmax_display = float(self.lineEdit_max_temp.text())

            # Convert from display unit back to Celsius for internal storage
            tmin_c = self.to_celsius(tmin_display)
            tmax_c = self.to_celsius(tmax_display)

            for img in self.images:
                img.tmin_shown = tmin_c
                img.tmax_shown = tmax_c

            info(f"Applied temperature settings ({tmin_display:.2f} - {tmax_display:.2f} {self.temp_unit_suffix()}) to all {len(self.images)} images")
            QMessageBox.information(self, "Done",
                                   f"Temperature range ({tmin_display:.2f} – {tmax_display:.2f} {self.temp_unit_suffix()}) "
                                   f"applied to all {len(self.images)} images.")
        except Exception as e:
            error(f"Failed to apply temperature settings to all: {str(e)}")
            QMessageBox.warning(self, "Error",
                                f"Failed to apply temperature settings:\n{str(e)}")

    def apply_palette_settings_to_all(self):
        """Apply the current image's palette/colormap settings to all loaded images."""
        try:
            self.compile_user_values()

            colormap = self.work_image.colormap
            n_colors = self.work_image.n_colors
            col_high = self.work_image.user_lim_col_high
            col_low = self.work_image.user_lim_col_low
            post_process = self.work_image.post_process

            for img in self.images:
                img.colormap = colormap
                img.n_colors = n_colors
                img.user_lim_col_high = col_high
                img.user_lim_col_low = col_low
                img.post_process = post_process

            info(f"Applied palette settings (colormap={colormap}) to all {len(self.images)} images")
            QMessageBox.information(self, "Done",
                                   f"Palette settings (colormap: {colormap}) "
                                   f"applied to all {len(self.images)} images.")
        except Exception as e:
            error(f"Failed to apply palette settings to all: {str(e)}")
            QMessageBox.warning(self, "Error",
                                f"Failed to apply palette settings:\n{str(e)}")

    def apply_radiometric_settings_to_all(self):
        """Apply the current radiometric parameters to all loaded images."""
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            params = copy.deepcopy(self.thermal_param)

            for img in self.images:
                img.update_data_from_param(copy.deepcopy(params))
                self.refresh_measurements_from_raw_data(img)

            # Refresh the active callouts, histogram and preview immediately;
            # inactive images keep their updated samples for analytics/export.
            self.switch_image_data()
            self.update_img_preview()

            info(f"Applied radiometric settings to all {len(self.images)} images: {params}")
            QMessageBox.information(self, "Done",
                                   f"Radiometric settings (emissivity={params['emissivity']}, "
                                   f"distance={params['distance']}, "
                                   f"reflection={params['reflection']}) "
                                   f"applied to all {len(self.images)} images.")
        except Exception as e:
            error(f"Failed to apply radiometric settings to all: {str(e)}")
            QMessageBox.warning(self, "Error",
                                f"Failed to apply radiometric settings:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()

    # PALETTE _________________________________________________________________
    def add_palette(self):
        """
        Opens a dialog to create a custom color palette and adds it to the available palettes.
        The user can define color steps and preview the palette before saving it.
        """
        from gui.dialogs import CustomPaletteDialog
        import matplotlib.colors as mcol
        import numpy as np

        # Create and show the custom palette dialog
        dialog = CustomPaletteDialog(self)
        if dialog.exec():
            # Get the palette data from the dialog
            palette_data = dialog.get_palette_data()
            if not palette_data:
                self.statusbar.showMessage("Invalid palette data", 3000)
                return

            palette_name = palette_data['name']
            colors = palette_data['colors']

            # Check if the name already exists
            if palette_name in tt.LIST_CUSTOM_NAMES or palette_name in tt.COLORMAP_NAMES:
                # Add a suffix to make it unique
                i = 1
                original_name = palette_name
                while palette_name in tt.LIST_CUSTOM_NAMES or palette_name in tt.COLORMAP_NAMES:
                    palette_name = f"{original_name}_{i}"
                    i += 1

                info(f"Renamed palette to '{palette_name}' to avoid name collision")

            # Add the new palette to the global lists
            tt.LIST_CUSTOM_NAMES.append(palette_name)
            tt.COLORMAP_NAMES.append(palette_name)
            tt.COLORMAPS.append(palette_name)

            # Create and register the new colormap
            tt.register_custom_cmap(palette_name, colors)

            # Find the index of the new palette and select it
            new_index = tt.COLORMAP_NAMES.index(palette_name)
            wid.populate_colormap_combobox(
                self.comboBox_palette,
                tt.COLORMAP_NAMES,
                self._colormap_list,
                selected_index=new_index,
            )
            self.update_img_preview()

            # Show success message
            self.statusbar.showMessage(f"Custom palette '{palette_name}' created successfully", 3000)
            info(f"Created custom palette: {palette_name}")

    # ANNOTATIONS _________________________________________________________________
    def viz_heatflow(self):
        tt.create_vector_plot(self.work_image)

    def _get_current_rgb_path_for_measurements(self):
        """Use the aligned full crop for ROI extraction, regardless of view mode."""
        if not self.has_rgb or self.work_image is None:
            return ''
        try:
            return tt.full_rgb_crop_path(self.work_image)
        except (OSError, ValueError) as exc:
            warning(f"Could not load full RGB crop for measurements: {exc}")
            return ''

    def _get_scene_to_raw_scale(self):
        """Return (sx, sy) mapping from displayed scene pixels to raw thermal pixels."""
        if self.work_image is None or self.work_image.raw_data_undis is None:
            return 1.0, 1.0
        raw_h, raw_w = self.work_image.raw_data_undis.shape[:2]
        scene_w = scene_h = 0

        try:
            if hasattr(self.viewer, "scene_image") and self.viewer.scene_image is not None:
                scene_w = int(self.viewer.scene_image.width())
                scene_h = int(self.viewer.scene_image.height())
        except Exception:
            scene_w = scene_h = 0

        if scene_w <= 0 or scene_h <= 0:
            try:
                pm = self.viewer._photo.pixmap() if hasattr(self.viewer, "_photo") else None
                if pm is not None and not pm.isNull():
                    scene_w = int(pm.width())
                    scene_h = int(pm.height())
            except Exception:
                pass

        if scene_w <= 0 or scene_h <= 0:
            return 1.0, 1.0

        sx = float(raw_w) / float(scene_w)
        sy = float(raw_h) / float(scene_h)
        return sx, sy

    def add_rect_meas(self, rect_item):
        """Store exact thermal measurements immediately; prepare native RGB asynchronously."""
        annotation = tt.RectMeas(rect_item)
        pixels = self._preview_buffer
        if pixels is None:
            pixels = tt.cv_read_all_path(self.dest_path_post)
        annotation.has_rgb = False
        coords = annotation.get_coord_from_item(rect_item)
        roi_ir, _ = annotation.compute_data(coords, self.work_image.raw_data_undis, '', pixels)
        if roi_ir is None or not roi_ir.size or not np.asarray(annotation.data_roi).size:
            QMessageBox.warning(self, 'Invalid Rectangle', 'The selected rectangle is outside the thermal image bounds or too small.')
            self.hand_pan()
            return
        annotation.has_rgb = self.has_rgb
        annotation.compute_highlights(temp_unit=self.temp_unit)
        annotation.create_items(temp_unit=self.temp_unit)
        for item in annotation.ellipse_items + annotation.text_items:
            self.viewer.add_item_from_annot(item)
        self.work_image.nb_meas_rect += 1
        annotation.name = 'rect_measure_' + str(self.work_image.nb_meas_rect)
        self.work_image.meas_rect_list.append(annotation)
        self._refresh_navigation_annotations()
        category = self.model.findItems(RECT_MEAS_NAME)[0]
        self._append_measurement_to_tree(category, annotation)
        self.treeView.expandAll()
        self._show_rectangle_measurement(annotation, roi_ir, pixels.shape[:2])
        self.hand_pan()

    def _show_rectangle_measurement(self, annotation, roi_ir=None, ir_shape=None):
        image = self.work_image
        pixels = self._preview_buffer
        if pixels is None:
            pixels = tt.cv_read_all_path(self.dest_path_post)
        if pixels is None:
            return
        coords = annotation.get_coord_from_item(annotation.main_item)
        if roi_ir is None:
            had_rgb = annotation.has_rgb
            saved_roi = annotation.roi_rgb
            annotation.has_rgb = False
            try:
                roi_ir, _ = annotation.compute_data(coords, image.raw_data_undis, '', pixels)
            finally:
                annotation.has_rgb = had_rgb
                annotation.roi_rgb = saved_roi
        if roi_ir is None or not roi_ir.size:
            return
        ir_shape = ir_shape or pixels.shape[:2]
        polygon = isinstance(annotation, tt.PolygonMeas)
        dialog = (dia.Meas3dDialog(annotation, temp_unit=self.temp_unit) if self.has_rgb or polygon else
                  dia.Meas3dDialog_simple(annotation, temp_unit=self.temp_unit))
        if polygon:
            dialog.setWindowTitle('Polygon Area Measurement')
        if isinstance(annotation, tt.SmartSegMeas):
            dialog.setWindowTitle('Smart Segmentation Area Measurement')
        if self.has_rgb:
            key = tt.rgb_cache_key(image)
            key_points = annotation.vertices if polygon else coords
            key = (key, tuple((point.x(), point.y()) for point in key_points), tuple(ir_shape))
            thermal = wid.DualViewer._load_display_pixmap(roi_ir)
            status = QLabel('Preparing native-resolution RGB area…', dialog)
            dialog.verticalLayout.addWidget(status)
            blank = QPixmap(thermal.size())
            blank.fill(self.palette().window().color())
            dialog.dual_view.load_images_from_pixmaps(blank, thermal)
            def apply_roi(rgb):
                field = ('meas_segmentation_list' if isinstance(annotation, tt.SmartSegMeas)
                         else 'meas_polygon_list' if polygon else 'meas_rect_list')
                if image not in self.images or annotation not in getattr(image, field, []):
                    return
                annotation.roi_rgb = rgb
                annotation._rgb_roi_key = key
                from PyQt6 import sip
                if not sip.isdeleted(dialog):
                    dialog.dual_view.load_images_from_pixmaps(
                        wid.DualViewer._load_display_pixmap(rgb, max_dim=None), thermal)
                    status.setText('Native-resolution RGB area')
            cached = annotation.roi_rgb if getattr(annotation, '_rgb_roi_key', None) == key else None
            if cached is not None:
                apply_roi(cached)
            else:
                snapshot = copy.copy(image)
                area_snapshot = copy.copy(annotation)
                points = [(point.x(), point.y()) for point in coords]
                def prepare_roi():
                    rgb = tt.full_rgb_crop(snapshot)
                    if polygon:
                        return area_snapshot.crop_pixels(rgb, (ir_shape[1], ir_shape[0]))
                    height, width = rgb.shape[:2]
                    first, last = [QPointF(x * width / ir_shape[1], y * height / ir_shape[0]) for x, y in points]
                    x1, y1, x2, y2 = tt.RectMeas._normalized_clipped_rect(first, last, width, height)
                    return rgb[y1:y2, x1:x2].copy()
                runner = LatestJobRunner(self, pool=self._area_pool)
                # Keep the small worker alive until its result is committed,
                # even if the user closes the dialog before RGB finishes.
                if not hasattr(self, '_area_jobs'):
                    self._area_jobs = set()
                self._area_jobs.add(runner)
                runner.idle.connect(lambda: self._area_jobs.discard(runner))
                runner.idle.connect(runner.deleteLater)
                def finished(rgb):
                    try:
                        apply_roi(rgb)
                    finally:
                        self._area_jobs.discard(runner)
                        runner.deleteLater()
                def failed(exc):
                    from PyQt6 import sip
                    if not sip.isdeleted(dialog):
                        status.setText(f'RGB area unavailable: {exc}')
                    self._area_jobs.discard(runner)
                    runner.deleteLater()
                runner.submit(prepare_roi, finished, failed)
        elif polygon:
            thermal = wid.DualViewer._load_display_pixmap(roi_ir)
            blank = QPixmap(thermal.size())
            blank.fill(self.palette().window().color())
            dialog.dual_view.load_images_from_pixmaps(blank, thermal)
            dialog.verticalLayout.addWidget(QLabel('IR-only capture — no RGB image is available', dialog))
        dialog.surface_from_image_matplot(image.colormap, image.n_colors,
                                          image.user_lim_col_low, image.user_lim_col_high)
        dialog.exec()
        dialog.deleteLater()

    def add_line_meas(self, line_item):
        # create annotation (object)
        new_line_annot = tt.LineMeas(line_item)

        # compute stuff
        sx, sy = self._get_scene_to_raw_scale()
        new_line_annot.compute_data(self.work_image.raw_data_undis, scale_x=sx, scale_y=sy)
        new_line_annot.compute_highlights()
        new_line_annot.create_items(temp_unit=self.temp_unit)
        for item in new_line_annot.spot_items + new_line_annot.text_items:
            self.viewer.add_item_from_annot(item)

        self.work_image.nb_meas_line += 1
        desc = 'line_measure_' + str(self.work_image.nb_meas_line)
        new_line_annot.name = desc

        # add annotation to the image annotation list
        self.work_image.meas_line_list.append(new_line_annot)
        self._refresh_navigation_annotations()

        line_cat = self.model.findItems(LINE_MEAS_NAME)
        self._append_measurement_to_tree(line_cat[0], new_line_annot)

        # bring data figure
        dialog = dia.MeasLineDialog(new_line_annot.data_roi, temp_unit=self.temp_unit, parent=self)
        if dialog.exec():
            pass

        self.hand_pan()

    def add_polyline_meas(self, path_item, vertices):
        annotation = tt.PolylineMeas(path_item, vertices)
        try:
            sx, sy = self._get_scene_to_raw_scale()
            annotation.compute_data(self.work_image.raw_data_undis, scale_x=sx, scale_y=sy)
            annotation.compute_highlights()
            annotation.create_items(temp_unit=self.temp_unit)
        except ValueError as exc:
            if path_item.scene() is self.viewer.scene():
                self.viewer.scene().removeItem(path_item)
            self.hand_pan()
            QMessageBox.warning(self, 'Invalid polyline', str(exc))
            return
        self.work_image.nb_meas_polyline += 1
        annotation.name = f'polyline_measure_{self.work_image.nb_meas_polyline}'
        self.work_image.meas_polyline_list.append(annotation)
        for item in [annotation.main_item, *annotation.spot_items, *annotation.text_items]:
            if item.scene() is not self.viewer.scene():
                self.viewer.add_item_from_annot(item)
        self._refresh_navigation_annotations()
        category = self.model.findItems(POLYLINE_MEAS_NAME)[0]
        self._append_measurement_to_tree(category, annotation)
        self.treeView.expandAll()
        self.hand_pan()
        self._show_polyline_measurement(annotation)

    def _show_polyline_measurement(self, annotation):
        from gui.polyline_dialog import PolylineMeasurementDialog
        dialog = PolylineMeasurementDialog(annotation, self._ensure_current_preview_file(),
                                            self.work_image.raw_data_undis.shape,
                                            temp_unit=self.temp_unit, parent=self)
        dialog.exec()

    def add_polygon_meas(self, path_item, vertices):
        try:
            annotation = tt.PolygonMeas(path_item, vertices)
            pixels = self._preview_buffer
            if pixels is None:
                pixels = tt.cv_read_all_path(self.dest_path_post)
            annotation.has_rgb = False
            roi_ir, _ = annotation.compute_data(annotation.get_coord_from_item(path_item),
                                                 self.work_image.raw_data_undis, '', pixels)
            annotation.has_rgb = self.has_rgb
            annotation.compute_highlights(temp_unit=self.temp_unit)
            annotation.create_items(temp_unit=self.temp_unit)
        except ValueError as exc:
            if path_item.scene() is self.viewer.scene():
                self.viewer.scene().removeItem(path_item)
            self.hand_pan()
            QMessageBox.warning(self, 'Invalid polygon', str(exc))
            return
        self.work_image.nb_meas_polygon = getattr(self.work_image, 'nb_meas_polygon', 0) + 1
        annotation.name = f'polygon_measure_{self.work_image.nb_meas_polygon}'
        if not hasattr(self.work_image, 'meas_polygon_list'):
            self.work_image.meas_polygon_list = []
        self.work_image.meas_polygon_list.append(annotation)
        for item in [annotation.main_item, *annotation.ellipse_items, *annotation.text_items]:
            if item.scene() is not self.viewer.scene():
                self.viewer.add_item_from_annot(item)
        self._refresh_navigation_annotations()
        self._append_measurement_to_tree(self.model.findItems(POLYGON_MEAS_NAME)[0], annotation)
        self.hand_pan()
        self._show_rectangle_measurement(annotation, roi_ir, pixels.shape[:2])

    def add_point_meas(self, qpointf):
        # create annotation (object)
        new_pt_annot = tt.PointMeas(qpointf)
        sx, sy = self._get_scene_to_raw_scale()
        new_pt_annot.compute_data(self.work_image.raw_data_undis, scale_x=sx, scale_y=sy)
        new_pt_annot.create_items(temp_unit=self.temp_unit)
        self.viewer.add_item_from_annot(new_pt_annot.ellipse_item)
        self.viewer.add_item_from_annot(new_pt_annot.text_item)

        # create description name
        self.work_image.nb_meas_point += 1
        desc = 'spot_measure_' + str(self.work_image.nb_meas_point)
        new_pt_annot.name = desc

        # add annotation to the image annotation list
        self.work_image.meas_point_list.append(new_pt_annot)
        self._refresh_navigation_annotations()

        point_cat = self.model.findItems(POINT_MEAS_NAME)
        self._append_measurement_to_tree(point_cat[0], new_pt_annot)
        self.hand_pan()

    # measurements methods
    def rectangle_meas(self):
        """Activate rectangle measurement mode."""
        try:
            if self.actionRectangle_meas.isChecked():
                # Activate drawing tool
                self.viewer.set_measurement_mode('rect')
        except Exception as e:
            error(f"Failed to activate rectangle measurement: {str(e)}")

    def point_meas(self):
        """Activate point measurement mode."""
        try:
            if self.actionSpot_meas.isChecked():
                # Activate drawing tool
                self.viewer.set_measurement_mode('point')
        except Exception as e:
            error(f"Failed to activate point measurement: {str(e)}")

    def line_meas(self):
        """Activate line measurement mode."""
        try:
            if self.actionLine_meas.isChecked():
                # Activate drawing tool
                self.viewer.set_measurement_mode('line')
        except Exception as e:
            error(f"Failed to activate line measurement: {str(e)}")

    def polyline_meas(self):
        if self.actionPolyline_meas.isChecked():
            self.viewer.set_measurement_mode('polyline')

    def polygon_meas(self):
        if self.actionPolygon_meas.isChecked():
            self.viewer.set_measurement_mode('polygon')

    def remove_annotations(self, type):
        if type == 'point':
            self.images[self.active_image].meas_point_list = []
        elif type == 'line':
            self.images[self.active_image].meas_line_list = []
        elif type == 'area':
            self.images[self.active_image].meas_rect_list = []
        elif type == 'polyline':
            self.images[self.active_image].meas_polyline_list = []
        elif type == 'polygon':
            self.images[self.active_image].meas_polygon_list = []
        elif type == 'segmentation':
            self.images[self.active_image].meas_segmentation_list = []

        self.retrace_items()

    def retrace_items(self):
        if self.work_image is not None:
            if getattr(self.work_image, '_measurement_data_dirty', False):
                self.refresh_measurements_from_raw_data()
            ensure_annotation_items(self.work_image, self.temp_unit)
        selected = self._selected_measurements()
        primary = self.viewer.selected_annotation
        self.viewer.clean_scene()
        self._refresh_navigation_annotations()
        self._rebuild_measurement_tree()
        annotations = self._current_annotations()
        for annotation in annotations:
            for group in measurement_items(annotation):
                for item in group:
                    if item is not None:
                        self.viewer.add_item_from_annot(item)
        self.viewer.register_annotations(annotations)
        self.select_annotations(selected, primary)
        self._update_diagnostics_state()

    def _current_annotations(self):
        return [annotation for field in MEASUREMENT_FIELDS.values()
                for annotation in getattr(self.work_image, field, [])]

    def _category_preferences(self):
        if self.work_image is None:
            return {}
        if not hasattr(self.work_image, 'measurement_category_visibility'):
            self.work_image.measurement_category_visibility = {}
        return self.work_image.measurement_category_visibility

    def _rebuild_measurement_tree(self):
        self._syncing_annotation_selection = True
        try:
            with QSignalBlocker(self.model):
                self.model.clear()
                self._annotation_tree_items = {}
                self.model.setHorizontalHeaderLabels(['Measurement data'])
                for category_name, field in MEASUREMENT_FIELDS.items():
                    category = QStandardItem(category_name)
                    category.setEditable(False)
                    category.setCheckable(True)
                    category.setToolTip('Show/hide all measurements in this category')
                    category.setCheckState(Qt.CheckState.Checked if self._category_preferences().get(category_name, True)
                                           else Qt.CheckState.Unchecked)
                    self.model.appendRow(category)
                    for annotation in getattr(self.work_image, field, []):
                        self._add_measurement_tree_item(category, annotation)
                    self._update_category_check_state(category)
            self.treeView.expandAll()
        finally:
            self._syncing_annotation_selection = False

    def _add_measurement_tree_item(self, category, annotation):
        item = QStandardItem(annotation.name)
        item.annotation = annotation
        item.setEditable(False)
        item.setCheckable(True)
        item.setCheckState(Qt.CheckState.Checked if getattr(annotation, 'visible', True) else Qt.CheckState.Unchecked)
        item.setToolTip('Check to show; select to highlight; right-click for details or deletion')
        category.appendRow(item)
        self._annotation_tree_items[id(annotation)] = item

    def _append_measurement_to_tree(self, category, annotation):
        # New measurements respect a category that has explicitly been hidden.
        annotation.visible = category.checkState() != Qt.CheckState.Unchecked
        with QSignalBlocker(self.model):
            self._add_measurement_tree_item(category, annotation)
            self._update_category_check_state(category)
        self.viewer.register_annotations(self._current_annotations())
        self.treeView.expandAll()

    def _update_category_check_state(self, category):
        states = [category.child(row).checkState() for row in range(category.rowCount())]
        if states:
            category.setCheckState(states[0] if all(state == states[0] for state in states)
                                   else Qt.CheckState.PartiallyChecked)

    def _measurement_visibility_changed(self, item):
        if not item.isCheckable():
            return
        with QSignalBlocker(self.model):
            if item.parent() is None:
                visible = item.checkState() != Qt.CheckState.Unchecked
                self._category_preferences()[item.text()] = visible
                for row in range(item.rowCount()):
                    child = item.child(row)
                    child.annotation.visible = visible
                    child.setCheckState(Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked)
            else:
                item.annotation.visible = item.checkState() == Qt.CheckState.Checked
                self._update_category_check_state(item.parent())
                if item.parent().checkState() != Qt.CheckState.PartiallyChecked:
                    self._category_preferences()[item.parent().text()] = item.parent().checkState() == Qt.CheckState.Checked
        self.viewer.apply_annotation_visibility()

    def _selected_measurements(self):
        selected = []
        seen = set()
        current_ids = {id(annotation) for annotation in self._current_annotations()}
        for index in self.treeView.selectionModel().selectedRows():
            item = self.model.itemFromIndex(index)
            candidates = ([item.annotation] if hasattr(item, 'annotation') else
                          [item.child(row).annotation for row in range(item.rowCount())])
            for annotation in candidates:
                identity = id(annotation)
                if identity in current_ids and identity not in seen:
                    seen.add(identity)
                    selected.append(annotation)
        return selected

    def _measurement_selection_changed(self, *_):
        if self._syncing_annotation_selection:
            return
        selected = self._selected_measurements()
        item = self.model.itemFromIndex(self.treeView.currentIndex())
        primary = getattr(item, 'annotation', None)
        self.viewer.set_selected_annotations(selected, primary)
        self._update_measurement_inspector(selected)

    def _update_measurement_inspector(self, selected=None):
        if hasattr(self, 'measurement_inspector'):
            self.measurement_inspector.set_selection(self.work_image,
                self._selected_measurements() if selected is None else selected, self.temp_unit)

    def _viewer_annotation_clicked(self, annotation):
        modifiers = QApplication.keyboardModifiers()
        if annotation is not None and modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            selected = self._selected_measurements()
            if modifiers & Qt.KeyboardModifier.ControlModifier and any(a is annotation for a in selected):
                selected = [a for a in selected if a is not annotation]
            elif not any(a is annotation for a in selected):
                selected.append(annotation)
            self.select_annotations(selected, annotation)
        else:
            self.select_annotation(annotation)

    def select_annotation(self, annotation):
        self.select_annotations([] if annotation is None else [annotation], annotation)

    def select_annotations(self, annotations, primary=None):
        self._syncing_annotation_selection = True
        try:
            items = [self._annotation_tree_items[id(annotation)] for annotation in annotations
                     if id(annotation) in self._annotation_tree_items]
            selection = self.treeView.selectionModel()
            selection.clear()
            for item in items:
                selection.select(item.index(), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
            if items:
                item = next((item for item in items if item.annotation is primary), items[0])
                selection.setCurrentIndex(item.index(), QItemSelectionModel.SelectionFlag.NoUpdate)
                self.treeView.scrollTo(item.index())
            selected = [item.annotation for item in items]
            self.viewer.set_selected_annotations(selected, primary)
        finally:
            self._syncing_annotation_selection = False
        self._update_measurement_inspector(selected)

    def hide_temperature_markers(self, hidden):
        self.viewer.temperature_markers_hidden = hidden
        self.viewer.apply_annotation_visibility()
        self.pushButton_hide_markers.setToolTip('Show all temperature markers' if hidden else
                                               'Hide all temperature markers (keep measurement shapes and vertices)')

    def refresh_measurements_from_raw_data(self, image=None):
        """Refresh all numeric samples; only build callouts for the active image."""
        from tools.measurement_refresh import refresh_measurement_data
        image = self.work_image if image is None else image
        if image is None:
            return
        if refresh_measurement_data(image, self.temp_unit) and image is self.work_image:
            ensure_annotation_items(image, self.temp_unit)
        if image is self.work_image:
            self._update_measurement_inspector()

    def change_meas_color(self):
        self.viewer.change_meas_color()
        self.switch_image_data()

    # ANNOTATION CONTEXT MENU IN TREEVIEW _________________________________________________
    def onContextMenu(self, point):
        print("Context menu requested at:", point)  # Debug print
        # Get the index of the item that was clicked
        index = self.treeView.indexAt(point)
        if not index.isValid():
            return

        item = self.model.itemFromIndex(index)

        # Check if the clicked item is a second level item (annotation object)
        if item and item.parent() and item.parent().text() in MEASUREMENT_FIELDS:
            # Create Context Menu
            contextMenu = QMenu(self.treeView)  # Use None as parent if self.treeView causes issues

            deleteAction = contextMenu.addAction("Delete Annotation")
            showAction = contextMenu.addAction("Show Annotation")

            # Connect actions to methods
            deleteAction.triggered.connect(lambda: self.deleteAnnotation(item))
            showAction.triggered.connect(lambda: self.showAnnotation(item))

            # Display the menu
            global_point = self.treeView.viewport().mapToGlobal(point)
            contextMenu.exec(global_point)

    def deleteAnnotation(self, item):
        categories = MEASUREMENT_FIELDS
        field = categories.get(item.parent().text()) if item.parent() is not None else None
        for index, annotation in enumerate(getattr(self.work_image, field, []) if field else []):
            if annotation.name == item.text():
                getattr(self.work_image, field).pop(index)
                self.retrace_items()
                return

    def showAnnotation(self, item):
        # Implement the logic to show the annotation
        lookup_text = item.text()
        print(f"Deleting annotation: {lookup_text}")

        if item.parent() is not None and item.parent().text() == SEGMENTATION_MEAS_NAME:
            for annotation in getattr(self.work_image, 'meas_segmentation_list', []):
                if annotation.name == lookup_text:
                    self._show_rectangle_measurement(annotation)
                    return
            return

        if item.parent() is not None and item.parent().text() == POLYGON_MEAS_NAME:
            for annotation in getattr(self.work_image, 'meas_polygon_list', []):
                if annotation.name == lookup_text:
                    self._show_rectangle_measurement(annotation)
                    return
            return

        if item.parent() is not None and item.parent().text() == POLYLINE_MEAS_NAME:
            for annotation in getattr(self.work_image, 'meas_polyline_list', []):
                if annotation.name == lookup_text:
                    self._show_polyline_measurement(annotation)
                    return
            return

        if 'line' in lookup_text:
            for i, annot in enumerate(self.images[self.active_image].meas_line_list):
                if annot.name == lookup_text:
                    interest = self.images[self.active_image].meas_line_list[i]

                    # bring data 2d figure
                    dialog = dia.MeasLineDialog(interest.data_roi, temp_unit=self.temp_unit, parent=self)
                    if dialog.exec():
                        pass
        if 'rect' in lookup_text:
            for annotation in self.work_image.meas_rect_list:
                if annotation.name == lookup_text:
                    self._show_rectangle_measurement(annotation)
                    return

        if 'spot' in lookup_text:
            for i, annot in enumerate(self.images[self.active_image].meas_point_list):
                if annot.name == lookup_text:
                    interest = self.images[self.active_image].meas_point_list[i]

        # show dialog:

    # LOAD AND SAVE ACTIONS ______________________________________________________________________________
    def toggle_report_inclusion(self, state):
        """Update the current image's include_in_report property based on checkbox state"""
        if self.work_image is not None:
            self.work_image.include_in_report = (state == Qt.CheckState.Checked or state == Qt.CheckState.Checked.value)
            
    def save_remarks(self):
        """Save the remarks text to the current image"""
        if self.work_image is not None and hasattr(self, 'plainTextEdit_remarks'):
            self.work_image.remarks = self.plainTextEdit_remarks.toPlainText()

    def _update_diagnostics_state(self):
        if not hasattr(self, 'diagnostics_image_name'):
            return
        image = self.work_image
        self.plainTextEdit_remarks.setEnabled(image is not None)
        self.checkBox_report.setEnabled(image is not None)
        self.diagnostics_image_name.setText(Path(image.path).name if image is not None else 'No picture selected')
        if image is None:
            with QSignalBlocker(self.plainTextEdit_remarks), QSignalBlocker(self.checkBox_report):
                self.plainTextEdit_remarks.clear()
                self.checkBox_report.setChecked(False)
            
    def update_image_info_label(self):
        """Update the image info label with EXIF data from the current image"""
        if not hasattr(self, 'work_image') or not hasattr(self, 'label_img_info'):
            return
            
        # Get EXIF data
        exif_data = self.work_image.exif
        
        # Format the information to display
        info_text = "<b>Image Information:</b><br>"
        
        # Add filename
        if hasattr(self.work_image, 'path') and self.work_image.path:
            _, filename = os.path.split(self.work_image.path)
            info_text += f"<b>File:</b> {filename}<br>"
        
        # Try to extract common EXIF tags
        try:
            # Common EXIF tags and their IDs
            tags_to_display = {
                271: "Make",            # Camera manufacturer
                272: "Model",           # Camera model
                306: "DateTime",        # Date and time
                36867: "DateTimeOriginal",  # Original date and time
                37377: "ShutterSpeed",  # Shutter speed
                37378: "Aperture",      # Aperture
                37379: "BrightnessValue", # Brightness
                37380: "ExposureCompensation", # Exposure bias
                37383: "MeteringMode",  # Metering mode
                37385: "Flash",         # Flash
                37386: "FocalLength",   # Focal length
                41728: "FileSource",    # File source
                41729: "SceneType"      # Scene type
            }
            
            for tag_id, tag_name in tags_to_display.items():
                if tag_id in exif_data:
                    value = exif_data[tag_id]
                    # Format certain values
                    if tag_id == 37377:  # ShutterSpeed
                        if value > 0:
                            value = f"1/{int(2**value)}"
                    elif tag_id == 37378:  # Aperture
                        value = f"f/{round(2**(value/2), 1)}"
                    elif tag_id == 37386:  # FocalLength
                        value = f"{value}mm"
                        
                    info_text += f"<b>{tag_name}:</b> {value}<br>"
        except Exception as e:
            info_text += f"<i>Error reading EXIF data: {str(e)}</i><br>"
        
        # Add thermal information
        info_text += f"<b>Temperature Range:</b> {self.display_temp(self.work_image.tmin):.1f}{self.temp_unit_suffix()} to {self.display_temp(self.work_image.tmax):.1f}{self.temp_unit_suffix()}<br>"
        
        # Set the text to the label
        self.label_img_info.setText(info_text)
        self.label_img_info.setTextFormat(Qt.TextFormat.RichText)
    
    def create_report(self):
        # Check if there are images to include in the report
        if not self.images:
            QMessageBox.warning(self, "No Images", "There are no images to include in the report.")
            return
            
        # Open the report configuration dialog
        from gui.dialogs import ReportConfigDialog
        dialog = ReportConfigDialog(self, images=self.images)
        
        # If the dialog is accepted, create the report
        if dialog.exec():
            # Get the configuration from the dialog
            config = dialog.get_report_config()
            
            # Create a folder for annotated images
            import os
            import tempfile
            annotated_images_folder = os.path.join(self.custom_images_folder, "report_images")
            if not os.path.exists(annotated_images_folder):
                os.makedirs(annotated_images_folder)
            
            # Save the current state to restore later
            current_image_index = self.active_image
            
            # Get the selected images
            images_to_include = config.get('images_to_include', [])
            if not images_to_include:
                QMessageBox.warning(self, "No Images Selected", "Please select at least one image to include in the report.")
                return
                
            try:
                # Dictionary to store annotated image paths
                annotated_image_paths = [None] * len(self.images)
                
                # For each selected image, switch to it, save the annotated view, and store the path
                for idx in images_to_include:
                    # Switch to this image
                    self.active_image = idx
                    self.work_image = self.images[idx]
                    self.update_img_preview(refresh_dual=True, synchronous=True)
                    
                    # Save the current view with annotations
                    annotated_filename = f"annotated_image_{idx}.png"
                    annotated_path = os.path.join(annotated_images_folder, annotated_filename)
                    self.save_image(folder=annotated_images_folder, filename=annotated_filename)
                    
                    # Store the path for the report
                    annotated_image_paths[idx] = annotated_path
                
                # Restore the original image
                self.active_image = current_image_index
                self.work_image = self.images[current_image_index]
                self.update_img_preview(refresh_dual=True)
                
                # Create the report with the configured settings and annotated images
                from tools.report_tools import create_word_report
                create_word_report(
                    output_path=config['output_path'],
                    objectives_text=config['objectives_text'],
                    site_conditions_text=config['site_conditions_text'],
                    flight_details_text=config['flight_details_text'],
                    processed_images=self.images,
                    images_to_include=images_to_include,
                    style_template=config['style_template'],
                    include_summary=config['include_summary'],
                    annotated_image_paths=annotated_image_paths,
                    report_title=config.get('report_title', 'Infrared Survey Report'),
                    report_subtitle=config.get('report_subtitle')
                )
                
                # Show success message
                QMessageBox.information(
                    self, 
                    "Report Created", 
                    f"Report successfully created at:\n{config['output_path']}"
                )
                
                # Open the folder containing the report
                import os
                import subprocess
                folder_path = os.path.dirname(os.path.abspath(config['output_path']))
                if os.path.exists(folder_path):
                    subprocess.Popen(f'explorer "{folder_path}"')
                    
            except Exception as e:
                # Show error message if report creation fails
                QMessageBox.critical(
                    self, 
                    "Error Creating Report", 
                    f"An error occurred while creating the report:\n{str(e)}"
                )

    def export_anim(self):
        # select folder
        # Define the starting directory
        starting_directory = self.app_folder  # Change this to the desired starting path

        # Open the file selection dialog for multiple images
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Images",
            starting_directory,
            "Images (*.png *.xpm *.jpg *.jpeg *.bmp *.tiff *.gif)"  # File filter to select image types
        )

        # If the user selects files, update the label
        if files:
            print(files)
            self.update_progress(nb=20, text="Status: Video creation!")
            video_dir = self.app_folder  # Adjust the path to your video's folder
            video_file = "animation_thermal.mp4"  # Adjust to your video file name if needed
            video_path = os.path.join(video_dir, video_file)

            tt.create_video(files, video_path, 3)

            self.update_progress(nb=100, text="Continue analyses!")

            msg_box = QMessageBox()
            msg_box.setWindowTitle("Video Location")
            msg_box.setText(f"Your video is located here:\n{video_path}")

            msg_box.exec()

    @staticmethod
    def _list_ortho_candidates(folder_path):
        valid_ext = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
        out = []
        for name in sorted(os.listdir(folder_path)):
            full = os.path.join(folder_path, name)
            if not os.path.isfile(full):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in valid_ext:
                out.append(name)
        return out

    @staticmethod
    def _load_whitehot_or_raw_temperature(path, thermal_type, tmin=None, tmax=None):
        return load_temperature_raster(path, thermal_type, tmin, tmax)

    @staticmethod
    def _temp_matrix_to_preview_gray(temp_matrix):
        mat = np.asarray(temp_matrix, dtype=np.float32)
        if mat.size == 0:
            return np.zeros((32, 32), dtype=np.uint8)
        finite = np.isfinite(mat)
        if not finite.any():
            return np.zeros(mat.shape[:2], dtype=np.uint8)
        lo = float(mat[finite].min())
        hi = float(mat[finite].max())
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return np.zeros(mat.shape[:2], dtype=np.uint8)
        norm = np.clip((mat - lo) / (hi - lo), 0.0, 1.0)
        return np.asarray(np.where(finite, norm * 255.0, 0), dtype=np.uint8)

    def _get_display_safe_path(self, src_path, cache_tag, max_dim=2048):
        """Return a downscaled display-safe image path for huge rasters."""
        if not src_path or not os.path.exists(src_path):
            return src_path
        if not self.is_ortho_mode:
            return src_path

        try:
            cv_img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
            if cv_img is None:
                return src_path
            if cv_img.ndim == 2:
                h, w = cv_img.shape
            else:
                h, w = cv_img.shape[:2]
            # Cropped ortho under ~1 MP can be displayed at native resolution.
            if (h * w) <= 1_000_000:
                return src_path
            if max(h, w) <= max_dim:
                return src_path

            cache_path = os.path.join(self.preview_folder, f"{cache_tag}_display_{max_dim}.jpg")
            if os.path.exists(cache_path):
                return cache_path

            scale = float(max_dim) / float(max(h, w))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            resized = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(cache_path, resized)
            self._preview_cache_files.append(cache_path)
            return cache_path
        except Exception:
            return src_path

    def _render_ortho_preview(self, img, dest_path, max_dim=2048):
        """Render fast display preview for orthomosaic thermal view."""
        raw = np.asarray(img.raw_data_undis, dtype=np.float32)
        if raw.ndim != 2 or raw.size == 0:
            return False

        h, w = raw.shape[:2]
        # For cropped orthos under ~1 MP, keep full-resolution preview.
        if (h * w) > 1_000_000 and max(h, w) > max_dim:
            scale = float(max_dim) / float(max(h, w))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            raw_small = resample_temperature(raw, (new_h, new_w), interpolation=cv2.INTER_AREA)
        else:
            raw_small = raw

        finite = np.isfinite(raw_small)
        valid_mask = getattr(img, "ortho_valid_mask", None)
        if valid_mask is not None:
            vm = np.asarray(valid_mask)
            if vm.shape[:2] != raw.shape[:2]:
                vm = cv2.resize(vm.astype(np.uint8), (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST)
            if raw_small.shape[:2] != vm.shape[:2]:
                vm = cv2.resize(vm.astype(np.uint8), (raw_small.shape[1], raw_small.shape[0]), interpolation=cv2.INTER_NEAREST)
            finite = finite & (vm > 0)
        if not np.any(finite):
            return False
        finite_vals = raw_small[finite]

        tmin = float(getattr(img, "tmin_shown", np.nanmin(finite_vals)))
        tmax = float(getattr(img, "tmax_shown", np.nanmax(finite_vals)))
        if not np.isfinite(tmin):
            tmin = float(np.nanmin(finite_vals))
        if not np.isfinite(tmax):
            tmax = float(np.nanmax(finite_vals))
        if tmax <= tmin:
            tmax = tmin + 1e-6

        norm = (raw_small - tmin) / (tmax - tmin)
        n_colors = max(2, int(getattr(img, "n_colors", 256)))
        cmap_name = getattr(img, "colormap", "inferno")
        if cmap_name in tt.LIST_CUSTOM_NAMES:
            cmap = tt.get_all_custom_cmaps(n_colors)[cmap_name]
        else:
            base_cmap = mpl_colormaps.get_cmap(cmap_name)
            cmap = base_cmap.resampled(n_colors) if hasattr(base_cmap, "resampled") else mpl_cm.get_cmap(cmap_name, n_colors)

        rgb = np.asarray(cmap(np.clip(norm, 0.0, 1.0))[..., :3] * 255.0, dtype=np.uint8)
        rgb[~finite] = np.array([255, 255, 255], dtype=np.uint8)

        low_color = getattr(img, "user_lim_col_low", "c")
        high_color = getattr(img, "user_lim_col_high", "c")
        if low_color != 'c':
            c = np.asarray(mpl_colors.to_rgb(low_color), dtype=np.float32) * 255.0
            rgb[norm < 0.0] = c.astype(np.uint8)
        if high_color != 'c':
            c = np.asarray(mpl_colors.to_rgb(high_color), dtype=np.float32) * 255.0
            rgb[norm > 1.0] = c.astype(np.uint8)

        rgba = np.dstack((rgb, np.where(finite, 255, 0).astype(np.uint8)))
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        tt.cv_write_all_path(bgra, dest_path)
        self._preview_cache_files.append(dest_path)
        return True

    def load_orthomosaic_phase1(self):
        """Load a thermal ortho, with optional RGB, into an ortho-mode project."""
        folder = str(QFileDialog.getExistingDirectory(self, "Select orthomosaic directory"))
        if not folder:
            return

        candidates = self._list_ortho_candidates(folder)
        if not candidates:
            QMessageBox.warning(self, "Invalid folder", "Select a folder containing a thermal orthomosaic.")
            return

        import_dialog = dia.OrthoImportDialog(folder, candidates, parent=self)
        if not import_dialog.exec():
            return
        opts = import_dialog.get_options()

        rgb_path = opts["rgb_path"]
        thermal_path = opts["thermal_path"]
        cv_rgb = tt.cv_read_all_path(rgb_path) if rgb_path else None
        if rgb_path and (cv_rgb is None or cv_rgb.size == 0):
            QMessageBox.warning(self, "Invalid RGB", "Could not read selected RGB orthomosaic.")
            return

        try:
            temp_matrix = self._load_whitehot_or_raw_temperature(
                thermal_path,
                opts["thermal_type"],
                opts["white_hot_tmin"],
                opts["white_hot_tmax"],
            )
        except Exception as e:
            QMessageBox.warning(self, "Invalid thermal ortho", f"Could not parse thermal orthomosaic:\n{e}")
            return

        rgb_h, rgb_w = cv_rgb.shape[:2] if cv_rgb is not None else temp_matrix.shape
        if cv_rgb is not None and opts["aligned_same_resolution"]:
            if temp_matrix.shape[:2] != (rgb_h, rgb_w):
                temp_matrix = resample_temperature(temp_matrix, (rgb_h, rgb_w))
        elif cv_rgb is not None:
            thermal_preview = self._temp_matrix_to_preview_gray(temp_matrix)
            align_dialog = dia.OrthoAlignmentDialog(cv_rgb, thermal_preview, parent=self)
            if not align_dialog.exec():
                return
            params = align_dialog.get_params()
            temp_matrix = dia.OrthoAlignmentDialog.transform_temperature_matrix(
                temp_matrix,
                (rgb_h, rgb_w),
                params,
            )
        valid_mask = np.isfinite(temp_matrix)

        # Explicit ROI masking to remove background zones (e.g., white no-data borders).
        roi_preview = self._temp_matrix_to_preview_gray(temp_matrix)
        roi_dialog = dia.OrthoRoiDialog(cv_rgb if cv_rgb is not None else roi_preview,
                                       roi_preview if cv_rgb is not None else None, parent=self)
        if not roi_dialog.exec():
            return
        roi_mask = roi_dialog.get_mask((rgb_h, rgb_w))
        if roi_mask is None or roi_mask.shape[:2] != (rgb_h, rgb_w):
            QMessageBox.warning(self, "Invalid ROI", "ROI mask generation failed.")
            return

        valid_mask = (valid_mask & (np.asarray(roi_mask) > 0)).astype(np.uint8)
        temp_matrix = np.asarray(temp_matrix, dtype=np.float32)
        temp_matrix[valid_mask == 0] = np.nan
        if not np.isfinite(temp_matrix).any():
            QMessageBox.warning(self, "Invalid ROI", "ROI removed all thermal pixels. Please import again and draw a larger ROI.")
            return

        # Crop to the user's ROI, not to the valid-data footprint. With no ROI,
        # retain the full raster and its transparent borders. Row/column scans
        # avoid two full arrays of pixel coordinates for large orthomosaics.
        ys = np.flatnonzero(np.any(roi_mask, axis=1))
        xs = np.flatnonzero(np.any(roi_mask, axis=0))
        if ys.size == 0 or xs.size == 0:
            QMessageBox.warning(self, "Invalid ROI", "ROI removed all thermal pixels. Please import again and draw a larger ROI.")
            return
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
        if cv_rgb is not None:
            cv_rgb = np.ascontiguousarray(cv_rgb[y0:y1, x0:x1])
        temp_matrix = np.ascontiguousarray(temp_matrix[y0:y1, x0:x1], dtype=np.float32)
        valid_mask = np.ascontiguousarray(valid_mask[y0:y1, x0:x1], dtype=np.uint8)
        rgb_h, rgb_w = temp_matrix.shape[:2]

        if not self.project.confirm_discard():
            return
        # Build project folders for consistent outputs/caches.
        app_folder = get_next_available_folder(folder)
        json_file = os.path.join(app_folder, 'data.json')
        original_folder = os.path.join(app_folder, ORIGIN_TH_FOLDER)
        crop_folder = os.path.join(app_folder, RGB_CROPPED_FOLDER)
        custom_folder = os.path.join(app_folder, CUSTOM_IMAGES_FOLDER)
        preview_folder = os.path.join(app_folder, 'preview')
        for p in (
            app_folder, original_folder, crop_folder, custom_folder, preview_folder,
        ):
            try:
                os.makedirs(p, exist_ok=True)
            except OSError as exc:
                QMessageBox.warning(self, 'Cannot prepare orthomosaic', str(exc))
                return

        # Persist cropped orthos for lighter downstream I/O.
        rgb_path_cropped = os.path.join(app_folder, "ortho_rgb_cropped.png") if cv_rgb is not None else ''
        thermal_path_cropped = os.path.join(app_folder, "ortho_thermal_cropped.tif")
        try:
            if cv_rgb is not None:
                tt.cv_write_all_path(cv_rgb, rgb_path_cropped)
            tt.cv_write_all_path(temp_matrix, thermal_path_cropped, extension='tif')
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(self, 'Cannot prepare orthomosaic', str(exc))
            return
        rgb_path = rgb_path_cropped
        thermal_path = thermal_path_cropped

        metadata = {
            "Project type": "orthomosaic",
            "rgb_path": rgb_path,
            "thermal_path": thermal_path,
            "rgb_path_original": opts["rgb_path"],
            "thermal_path_original": opts["thermal_path"],
            "aligned_same_resolution": opts["aligned_same_resolution"],
            "georeferenced": opts["georeferenced"],
            "thermal_type": opts["thermal_type"],
            "white_hot_tmin": opts["white_hot_tmin"],
            "white_hot_tmax": opts["white_hot_tmax"],
        }
        try:
            with open(json_file, 'w', encoding='utf-8') as stream:
                json.dump(metadata, stream, indent=2)
        except OSError as exc:
            QMessageBox.warning(self, 'Cannot prepare orthomosaic', str(exc))
            return

        image = tt.OrthoProcessedIm(
            thermal_path,
            rgb_path,
            temp_matrix,
            georeferenced=opts["georeferenced"],
            valid_mask=valid_mask,
        )

        self.full_reset()
        self.main_folder, self.app_folder, self.json_file = folder, app_folder, json_file
        self.original_th_img_folder, self.rgb_crop_img_folder = original_folder, crop_folder
        self.custom_images_folder, self.preview_folder = custom_folder, preview_folder
        self.is_ortho_mode = True
        self.ortho_georeferenced = bool(opts["georeferenced"])
        self.ortho_aligned_same_resolution = bool(opts["aligned_same_resolution"])
        self.has_rgb = bool(rgb_path)
        self.images = [image]
        self.work_image = image
        self.active_image = 0
        self.ir_imgs = [os.path.basename(thermal_path)]
        self.rgb_imgs = [os.path.basename(rgb_path)] if rgb_path else []
        self.n_imgs = 1
        self.list_ir_paths = [thermal_path]
        self.list_rgb_paths = [rgb_path]
        self.list_z_paths = []

        if self.hist_canvas is None:
            self.hist_canvas = self.work_image.create_temperature_histogram_canvas()
            self.layout_histo.addWidget(self.hist_canvas)

        tmin, tmax, tmin_shown, tmax_shown = self.work_image.get_temp_data()
        self.lineEdit_min_temp.setText(str(round(self.display_temp(tmin_shown), 2)))
        self.lineEdit_max_temp.setText(str(round(self.display_temp(tmax_shown), 2)))
        self.range_slider.setMinimum(int(self.display_temp(tmin) * 100))
        self.range_slider.setMaximum(int(self.display_temp(tmax) * 100))
        self.range_slider.setLowerValue(self.display_temp(tmin_shown) * 100)
        self.range_slider.setUpperValue(self.display_temp(tmax_shown) * 100)

        self.update_combo_view()
        self._populate_picture_navigation()
        self.comboBox_view.setCurrentIndex(0)
        self.load_folder_phase2(skip_update_list=True)
        self.update_img_preview(refresh_dual=True)
        self.update_progress(nb=100, text="Status: Orthomosaic loaded")
        self.project.new_session()

    def load_folder_phase1(self):
        """Review a metadata catalog before changing the current project."""
        initial_sources = getattr(self, '_last_import_sources', None)
        while True:
            source_dialog = ImportSourceDialog(self, initial_sources=initial_sources)
            if not source_dialog.exec():
                source_dialog.deleteLater()
                return
            sources = source_dialog.sources()
            source_dialog.deleteLater()
            initial_sources = sources
            folder = sources.project_folder
            review = FolderImportDialog(folder, self, sources=sources)
            accepted = review.exec()
            sources = replace(sources, include_subfolders=bool(review.recursive.isChecked()))
            initial_sources = sources
            if review.change_sources_requested:
                review.deleteLater()
                continue
            if not accepted:
                review.deleteLater()
                return
            captures = review.selected_captures()
            correct_rgb = review.rgb_correction.isChecked()
            review.deleteLater()
            break
        if not captures:
            return
        if not self.project.confirm_discard():
            return
        app_folder = get_next_available_folder(folder)
        crop_folder = os.path.join(app_folder, RGB_CROPPED_FOLDER)
        busy = QProgressDialog('Preparing camera calibrations and image objects…', 'Cancel', 0, 0, self)
        busy.setWindowTitle('Prepare import')
        busy.setWindowModality(Qt.WindowModality.WindowModal)
        prepared, failures = [], []
        worker = ImportBuildWorker(captures, crop_folder, correct_rgb)
        def ready(_, images):
            if worker.cancelled.is_set():
                return
            prepared.extend(images)
            busy.accept()
        def failed(_, message):
            if worker.cancelled.is_set():
                return
            failures.append(message)
            busy.reject()
        worker.signals.ready.connect(ready)
        worker.signals.failed.connect(failed)
        worker.signals.message.connect(busy.setLabelText)
        busy.canceled.connect(worker.cancelled.set)
        busy.canceled.connect(busy.reject)
        self.__pool.start(worker)
        outcome = busy.exec()
        worker.cancelled.set()
        worker.signals.ready.disconnect(ready)
        worker.signals.failed.disconnect(failed)
        worker.signals.message.disconnect(busy.setLabelText)
        busy.deleteLater()
        if failures:
            QMessageBox.warning(self, 'Import failed', failures[0])
        if outcome != QDialog.DialogCode.Accepted or not prepared:
            return
        # Commit only after a valid selection and successful preparation. A
        # cancelled scan/import leaves the existing project and sources intact.
        try:
            for path in (app_folder, crop_folder, os.path.join(app_folder, ORIGIN_TH_FOLDER),
                         os.path.join(app_folder, CUSTOM_IMAGES_FOLDER)):
                os.makedirs(path, exist_ok=True)
            dictionary = {
                'schema_version': 2, 'Drone models': sorted({capture.model for capture in captures}),
                'Drone model': prepared[0].drone_model.name if len({capture.model for capture in captures}) == 1 else 'Mixed cameras',
                'Number of image pairs': str(len(prepared)),
                'rgb_paths': [image.rgb_path_original for image in prepared],
                'ir_paths': [image.path for image in prepared],
                'zoom_paths': [path for image in prepared for path in image.zoom_paths],
                'captures': [image.source_metadata for image in prepared],
                'correct_rgb_distortion': correct_rgb,
                'import_sources': {'layout': sources.layout, 'folders': dict(sources.roots),
                                   'include_subfolders': sources.include_subfolders},
            }
            json_file = os.path.join(app_folder, 'data.json')
            with open(json_file, 'w', encoding='utf-8') as file:
                json.dump(dictionary, file, indent=2)
        except OSError as exc:
            QMessageBox.warning(self, 'Cannot create project', str(exc))
            return
        self.full_reset()
        self._last_import_sources = sources
        self.main_folder, self.app_folder, self.json_file = folder, app_folder, json_file
        self.original_th_img_folder = os.path.join(app_folder, ORIGIN_TH_FOLDER)
        self.rgb_crop_img_folder = crop_folder
        self.custom_images_folder = os.path.join(app_folder, CUSTOM_IMAGES_FOLDER)
        self.correct_rgb_distortion = correct_rgb
        self.images = prepared
        self.list_ir_paths = dictionary['ir_paths']
        # Empty slots are intentional: correspondence is per capture, never
        # reconstructed by zipping independently sorted lists.
        self.list_rgb_paths = dictionary['rgb_paths']
        self.list_z_paths = dictionary['zoom_paths']
        self.load_folder_phase2()
        self.project.new_session()

    def _sync_current_image_capabilities(self):
        """RGB tools and calibration aliases follow the image, not the folder."""
        image = self.work_image
        self.actionSmart_segmentation.setEnabled(getattr(image, 'raw_data_undis', None) is not None
                                                 and not getattr(self, '_busy_widgets', []))
        self.has_rgb = bool(image and (getattr(image, 'rgb_path_original', '') or
                                      getattr(image, 'is_ortho', False) and getattr(image, 'rgb_path', '')))
        if image is not None and hasattr(image, 'drone_model'):
            self.drone_model = image.drone_model
            self.ir_undistorder = getattr(image, 'undistorder_ir', None)
        for widget in (self.checkBox_edges, self.pushButton_edge_options, self.actionCompose,
                       self.actionCreate_edge_mix, self.actionDetect_object, self.tab_2,
                       self.comboBox_dual_rgb_resolution):
            widget.setEnabled(self.has_rgb)
        self.pushButton_match.setEnabled(self.has_rgb and not self.is_ortho_mode)
        self.edges = self.checkBox_edges.isChecked() and self.has_rgb
        if not self.has_rgb and self.tabWidget.currentIndex() == 1:
            self.tabWidget.setCurrentIndex(0)
        rgb_indices = (1,) if self.is_ortho_mode else (1, 2)
        if not self.has_rgb and self.comboBox_view.currentIndex() in rgb_indices:
            with QSignalBlocker(self.comboBox_view):
                self.comboBox_view.setCurrentIndex(0)
        for index in rgb_indices:
            item = self.comboBox_view.model().item(index)
            if item is not None:
                item.setEnabled(self.has_rgb)
        if not self.has_rgb:
            self._dual_rgb_request_id = getattr(self, '_dual_rgb_request_id', 0) + 1
            self._dual_rgb_pending = None
        self._sync_session_actions()

    def _sync_session_actions(self, *_):
        """Session actions reflect live data, never a stale pre-render snapshot."""
        project = getattr(self, 'project', None)
        busy = bool(getattr(self, '_busy_widgets', []) or
                    getattr(self, '_navigation_target', None) is not None or
                    getattr(project, 'busy', False) or getattr(project, 'restoring', False))
        has_picture = (self.dual_viewer.has_images() if self.tabWidget.currentIndex() == 1
                       else self.viewer.has_photo())
        has_session = bool(self.images or self.work_image is not None or has_picture or
                           getattr(project, 'tracked', False))
        self.actionSave_Image.setEnabled(has_picture and not busy)
        self.actionSave_current_view.setEnabled(has_picture and not busy)
        self.actionReset_all.setEnabled(has_session and not busy)

    def load_folder_phase2(self, skip_update_list=False):
        """Execute phase 2 of folder loading process for thermal images.

        Handles the second phase of loading a new folder of thermal images,
        including image list updates, UI initialization, and enabling relevant
        controls.
        """

        if not skip_update_list:
            t_phase2 = _PerfTimer("load_folder_phase2")
            # Get list to main window
            t_list = _PerfTimer("update_img_list")
            self.update_img_list()
            t_list.stop()
            self.viewer.fitInView()
            t_phase2.stop()

        # Activate buttons and options

        #   dock widgets
        self.lineEdit_max_temp.setEnabled(True)
        self.lineEdit_min_temp.setEnabled(True)
        self.lineEdit_distance.setEnabled(not self.is_ortho_mode)
        self.lineEdit_emissivity.setEnabled(not self.is_ortho_mode)
        self.lineEdit_refl_temp.setEnabled(not self.is_ortho_mode)
        self.pushButton_estimate.setEnabled(True)
        self.pushButton_adjust_refl_temp.setEnabled(not self.is_ortho_mode)
        self.pushButton_apply_radio_all.setEnabled(not self.is_ortho_mode)
        self.pushButton_reset_range.setEnabled(True)
        self.pushButton_optimhisto.setEnabled(True)
        if hasattr(self, "checkBox_keep_radiometric"):
            self.checkBox_keep_radiometric.setEnabled(not self.is_ortho_mode)

        self.comboBox_palette.setEnabled(True)
        self.lineEdit_colors.setEnabled(True)
        self.comboBox_colors_low.setEnabled(True)
        self.comboBox_colors_high.setEnabled(True)
        self.comboBox_post.setEnabled(True)
        self.range_slider.setEnabled(True)

        #   image navigation
        self.dockWidget.setEnabled(True)
        self.pushButton_right.setEnabled(self.active_image < len(self.images) - 1)
        self.pushButton_left.setEnabled(self.active_image > 0)
        self.comboBox_view.setEnabled(True)
        self.comboBox_img.setEnabled(True)

        #   other buttons
        self.pushButton_heatflow.setEnabled(True)
        self.pushButton_apply_temp_all.setEnabled(True)
        self.pushButton_apply_palette_all.setEnabled(True)
        self.pushButton_delete_area.setEnabled(True)
        self.pushButton_delete_points.setEnabled(True)
        self.pushButton_delete_lines.setEnabled(True)
        self.pushButton_delete_polylines.setEnabled(True)
        self.pushButton_delete_polygons.setEnabled(True)
        self.pushButton_delete_segmentations.setEnabled(True)
        self.pushButton_hide_markers.setEnabled(True)

        # Enable action
        self.actionHand_selector.setEnabled(True)
        self.actionHand_selector.setChecked(True)

        self.actionRectangle_meas.setEnabled(True)
        self.actionSpot_meas.setEnabled(True)
        self.actionLine_meas.setEnabled(True)
        self.actionPolyline_meas.setEnabled(True)
        self.actionPolygon_meas.setEnabled(True)
        self.action3D_temperature.setEnabled(True)
        self.actionAnalytics.setEnabled(bool(self.images))
        self.actionSmart_segmentation.setEnabled(bool(self.images))
        self.actionFind_maxima.setEnabled(True)
        self.actionProcess_all.setEnabled(not self.is_ortho_mode)
        self.actionCreate_anim.setEnabled(True)
        self.actionSave_Image.setEnabled(True)
        self.actionCreate_Report.setEnabled(not self.is_ortho_mode)
        self.actionGlobal_refl_adjust.setEnabled(not self.is_ortho_mode)

        if hasattr(self, "actionFlight_map"):
            self.actionFlight_map.setEnabled(True)

        # RGB condition
        self._sync_current_image_capabilities()

        print('all action enabled!')

    def show_flight_map(self):
        if not self.images:
            QMessageBox.warning(self, "No Images", "Load images before opening flight data.")
            return

        try:
            from gui.dialogs import MapDialog
        except Exception as e:
            QMessageBox.critical(self, "Flight data error", f"Could not load Flight data: {str(e)}")
            return

        dlg = MapDialog(self, images=self.images, initial_index=self.active_image)
        dlg.exec()

    def toggle_thermal_actions(self, enable=True):
        if not enable:
            self.hand_pan()
            self.actionRectangle_meas.setEnabled(False)
            self.actionSpot_meas.setEnabled(False)
            self.actionLine_meas.setEnabled(False)
            self.actionPolyline_meas.setEnabled(False)
            self.actionPolygon_meas.setEnabled(False)
            self.action3D_temperature.setEnabled(False)
            self.actionFind_maxima.setEnabled(False)
            self.actionCompose.setEnabled(False)
            self.dockWidget.setEnabled(False)
        else:
            self.actionRectangle_meas.setEnabled(True)
            self.actionSpot_meas.setEnabled(True)
            self.actionLine_meas.setEnabled(True)
            self.actionPolyline_meas.setEnabled(bool(self.images) and self.tabWidget.currentIndex() == 0)
            self.actionPolygon_meas.setEnabled(bool(self.images) and self.tabWidget.currentIndex() == 0)
            self.action3D_temperature.setEnabled(True)
            self.actionFind_maxima.setEnabled(True)
            self.actionCompose.setEnabled(self.has_rgb)
            self.dockWidget.setEnabled(True)

    def update_img_list(self):
        """Update the list of images and initialize image processing classes.

        Updates the internal list of thermal and RGB images, and initializes
        the necessary image processing classes for each image pair. This method
        is called after loading a new folder of images.

        Raises:
            ThermogramError: If there's an error updating the image list
            FileOperationError: If required image files are not found
        """
        try:
            self.ir_folder = self.main_folder
            self.rgb_folder = self.rgb_crop_img_folder
            self.rgb_imgs = [os.path.basename(image.rgb_path) for image in self.images]

            # list thermal images (no physical copies; keep original files)
            self.ir_imgs = [os.path.basename(p) for p in self.list_ir_paths]
            repeated_names = Counter(name.casefold() for name in self.ir_imgs)
            self.ir_imgs = [os.path.relpath(path, self.main_folder) if repeated_names[name.casefold()] > 1 else name
                            for path, name in zip(self.list_ir_paths, self.ir_imgs)]
            self.n_imgs = len(self.ir_imgs)

            if self.n_imgs > 1:
                self.pushButton_right.setEnabled(True)

            self.update_progress(nb=100, text=f'finalizing')

            # Define active image
            self.active_image = 0
            self.work_image = self.images[self.active_image]
            self._sync_current_image_capabilities()

            # create histogram
            if self.hist_canvas is None:
                self.hist_canvas = self.work_image.create_temperature_histogram_canvas()
                self.layout_histo.addWidget(self.hist_canvas)

            # Create temporary folder
            self.preview_folder = os.path.join(self.app_folder, 'preview')
            if not os.path.exists(self.preview_folder):
                os.mkdir(self.preview_folder)

            # Quickly compute temperature delta on first image
            tmin, tmax, tmin_shown, tmax_shown = self.work_image.get_temp_data()

            self.lineEdit_min_temp.setText(str(round(self.display_temp(tmin_shown), 2)))
            self.lineEdit_max_temp.setText(str(round(self.display_temp(tmax_shown), 2)))

            self.update_img_preview()
            self._populate_picture_navigation()

            # Final progress
            self.update_progress(nb=100, text="Status: You can now process thermal images!")

        except Exception as e:
            error(f"Failed to update image list: {str(e)}")
            raise ThermogramError(f"Failed to update image list: {str(e)}") from e

    def save_current_view(self, checked=False):
        """One filename dialog; snapshot thermal pixels and encode asynchronously."""
        if not self.actionSave_current_view.isEnabled():
            return None
        source = getattr(self.work_image, 'path', '')
        folder = getattr(self, '_view_export_directory', '') or getattr(self, 'main_folder', '')
        default = str(Path(folder) / (f'{Path(source).stem}_view.png' if source else 'current_view.png'))
        path, selected_filter = QFileDialog.getSaveFileName(
            self, 'Save current view', default, 'PNG image (*.png);;JPEG image (*.jpg *.jpeg)')
        if not path:
            return None
        if not Path(path).suffix:
            path += '.jpg' if selected_filter.startswith('JPEG') else '.png'
            if Path(path).exists() and QMessageBox.question(self, 'Replace image?',
                    f'{Path(path).name} already exists. Replace it?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return None
        try:
            if Path(path).suffix.casefold() not in ('.png', '.jpg', '.jpeg'):
                raise ValueError('Choose a PNG or JPEG filename')
            thermal = self._current_thermal_export_image()
            overlay = None
            if self.work_image is not None:
                if getattr(self.work_image, '_measurement_data_dirty', False):
                    self.refresh_measurements_from_raw_data()
                ensure_annotation_items(self.work_image, self.temp_unit)
                raw = self.work_image.raw_data_undis
                native_size = ((raw.shape[1], raw.shape[0]) if raw is not None else
                               getattr(self.work_image, 'dim_undis_ir', None) or (thermal.width(), thermal.height()))
                overlay = render_annotation_overlay(self._current_annotations(), native_size,
                    (thermal.width(), thermal.height()),
                    temperature_markers_hidden=self.viewer.temperature_markers_hidden)
            legend = self._current_thermal_export_legend(thermal)
            snapshot = compose_view(thermal, overlay, legend)
            worker = ViewExportWorker(snapshot, path)
            if not hasattr(self, '_view_export_jobs'):
                self._view_export_jobs = set()
            self._view_export_jobs.add(worker)
            worker.signals.finished.connect(lambda saved, message: self._view_export_finished(worker, saved, message))
            self._view_export_directory = str(Path(path).parent)
            self.statusbar.showMessage('Saving current view…')
            self.__pool.start(worker)
            return path
        except Exception as exc:
            QMessageBox.warning(self, 'Cannot save current view', str(exc))
            return None

    def _current_thermal_export_image(self):
        if self.work_image is not None and self._preview_buffer is not None:
            return wid.DualViewer._load_display_image(self._preview_buffer, max_dim=None)
        # The single viewer may show RGB or a custom composition. Never
        # mistake those pixels for the thermal image in a quick thermal export.
        if self.work_image is None or self.comboBox_view.currentIndex() == 0:
            if self.viewer.has_photo():
                return self.viewer._photo.pixmap().toImage().copy()
        for item in self.dual_viewer.scene2.items():
            if isinstance(item, QGraphicsPixmapItem) and not item.pixmap().isNull():
                return item.pixmap().toImage().copy()
        raise ValueError('The thermal preview is not ready. Open the thermal image and try again.')

    def _current_thermal_export_legend(self, thermal, *, include_hidden=False):
        if not include_hidden and not self.checkBox_legend.isChecked():
            return None
        if self.work_image is None:
            label = self.viewer.legendLabel
            pixmap = label.pixmap() if label is not None else None
            if pixmap is not None and not pixmap.isNull():
                return pixmap.toImage().copy()
            return None
        # Re-render at the actual export size in every view. Enlarging the
        # QLabel's small bitmap produces blurred text even in lossless PNGs.
        image = self.work_image
        params = dict(tmin=image.tmin_shown, tmax=image.tmax_shown, colormap=image.colormap,
                      n_colors=image.n_colors, col_high=image.user_lim_col_high, col_low=image.user_lim_col_low)
        pixels = tt.build_export_legend_image(params, self._current_legend_type(), image.raw_data_undis,
            self.temp_unit, target_height=max(180, round(thermal.height() * .72)),
            target_width=horizontal_legend_width(thermal.width()))
        return wid.DualViewer._load_display_image(pixels, max_dim=None)

    def _view_export_finished(self, worker, path, message):
        self._view_export_jobs.discard(worker)
        worker.signals.finished.disconnect()
        worker.image = QImage()  # Release the frozen raster promptly after encoding.
        if message:
            self.statusbar.showMessage('Could not save current view', 5000)
            QMessageBox.warning(self, 'Cannot save current view', message)
        else:
            self.statusbar.showMessage(f'Saved current view: {path}', 6000)

    def save_image(self, folder='', filename='current_view.jpg', include_measurements=None, include_legend=None, save_format=None):
        """Save current view (programmatic) or launch single-image export dialog."""
        try:
            from PyQt6.QtCore import QRectF, QSize
            from PyQt6.QtGui import QImage, QPainter
            from PyQt6.QtWidgets import QMessageBox
            from PyQt6.QtCore import Qt
            import os

            def save_with_white_background(image: QImage, path: str):
                bg_image = QImage(image.size(), QImage.Format.Format_ARGB32_Premultiplied)
                bg_image.fill(Qt.GlobalColor.white)
                painter = QPainter(bg_image)
                painter.drawImage(0, 0, image)
                painter.end()
                bg_image.save(path, 'JPEG', 100)

            # Main-menu call: use full export dialog equivalent to batch export for one image.
            if not folder:
                if self.work_image is None:
                    # A standalone/custom viewer image can still be saved even
                    # when it has no radiometric image object/export settings.
                    if self.viewer.has_photo():
                        path, _ = QFileDialog.getSaveFileName(
                            self, 'Save current view', 'current_view.png',
                            'PNG image (*.png);;JPEG image (*.jpg *.jpeg)')
                        if not path:
                            return None
                        output_folder, output_name = os.path.split(os.path.abspath(path))
                        return self.save_image(output_folder, output_name,
                                               include_measurements=True,
                                               include_legend=self.checkBox_legend.isChecked())
                    QMessageBox.warning(self, "No image", "Load an image before exporting.")
                    return None

                self.colormap, self.n_colors, self.user_lim_col_high, self.user_lim_col_low, self.post_process = self.work_image.get_colormap_data()
                tmin, tmax, tmin_shown, tmax_shown = self.work_image.get_temp_data()
                parameters_style = [self.colormap, self.n_colors, self.user_lim_col_high, self.user_lim_col_low,
                                    self.post_process]
                parameters_temp = [tmin, tmax, tmin_shown, tmax_shown]
                parameters_radio = self.work_image.thermal_param

                desc = f'{PROC_TH_FOLDER}_{self.colormap}_{str(round(tmin_shown, 0))}_{str(round(tmax_shown, 0))}_{self.post_process}_single'
                self.last_out_folder = os.path.join(self.app_folder, desc)
                if not os.path.exists(self.last_out_folder):
                    os.mkdir(self.last_out_folder)

                dialog = dia.DialogSingleImageExport(self.last_out_folder, parameters_style, parameters_temp,
                                                     parameters_radio, parent=self,
                                                     rgb_undistort_default=getattr(
                                                         self.work_image,
                                                         "correct_rgb_distortion",
                                                         False,
                                                     ),
                                                     annotations_available=any(
                                                         getattr(a, 'visible', True)
                                                         for a in self._current_annotations()))
                if not dialog.exec():
                    return None

                list_ir_export = []
                list_rgb_export = []
                undis = dialog.checkBox_undis.isChecked()
                zoom = dialog.spinBox.value()
                if dialog.checkBox_exp_ir.isChecked():
                    list_ir_export.append('IR')
                if dialog.checkBox_exp_tif.isChecked():
                    list_ir_export.append('IR_TIF')
                if dialog.checkBox_exp_picpic.isChecked():
                    list_ir_export.append('PICPIC')
                if dialog.checkBox_exp_rgb.isChecked():
                    list_rgb_export.append('RGB')
                if dialog.checkBox_exp_crop.isChecked():
                    list_rgb_export.append('RGB_CROP')
                if dialog.checkBox_exp_side.isChecked():
                    list_rgb_export.append('SIDE_BY_SIDE')
                include_legend = dialog.checkBox_legend.isChecked()
                include_annotations = dialog.checkBox_annotations.isChecked()
                remove_exif = dialog.checkBox.isChecked() if hasattr(dialog, "checkBox") else False
                undistort_rgb = bool(list_rgb_export) and dialog.checkBox_undis_rgb.isChecked()

                if not list_ir_export and not list_rgb_export:
                    QMessageBox.warning(self, "No export selected", "Please select at least one export type.")
                    return None

                format_idx = dialog.comboBox_img_format.currentIndex()
                if format_idx == 0:
                    format = 'PNG'
                elif format_idx == 1:
                    format = 'JPG'
                else:
                    format = 'PNG'

                selected_option = dialog.comboBox_naming.currentIndex()
                if selected_option == 0:
                    naming_type = 'rename'
                elif selected_option == 1:
                    naming_type = 'keep_ir'
                elif selected_option == 2:
                    naming_type = 'match_rgb'
                else:
                    naming_type = 'rename'

                out_folder = dialog.lineEdit.text().strip()
                if not out_folder:
                    QMessageBox.warning(self, "Invalid output folder", "Please select an output folder.")
                    return None
                os.makedirs(out_folder, exist_ok=True)
                individual_settings = dialog.comboBox_export_mode.currentIndex() == 1

                annotation_overlay = None
                if include_annotations:
                    if getattr(self.work_image, '_measurement_data_dirty', False):
                        self.refresh_measurements_from_raw_data()
                    ensure_annotation_items(self.work_image, self.temp_unit)
                    raw_h, raw_w = self.work_image.raw_data_undis.shape[:2]
                    annotation_overlay = render_annotation_overlay(
                        self._current_annotations(), (raw_w, raw_h),
                        (int(raw_w * zoom), int(raw_h * zoom)),
                        temperature_markers_hidden=self.viewer.temperature_markers_hidden)

                worker_1 = tt.RunnerDJI(5, 100, out_folder, [self.work_image], self.work_image, self.checkBox_edges.isChecked(),
                                        self.edge_params, individual_settings=individual_settings,
                                        undis=undis, zoom=zoom, naming_type=naming_type,
                                        file_format=format,
                                         list_of_ir_export=list_ir_export, list_of_rgb_export=list_rgb_export,
                                         include_legend=include_legend, remove_exif=remove_exif,
                                         undistort_rgb=undistort_rgb,
                                         legend_type=self._current_legend_type(),
                                         temp_unit=self.temp_unit,
                                         annotation_overlay=annotation_overlay)
                worker_1.signals.progressed.connect(lambda value: self.update_progress(value))
                worker_1.signals.messaged.connect(lambda string: self.update_progress(text=string))
                worker_1.signals.failed.connect(self._export_failed)

                worker_1.signals.finished.connect(self.process_all_phase2)
                self.__pool.start(worker_1)
                return out_folder

            # Programmatic call: keep legacy one-shot "current view" save.
            if include_measurements is None:
                include_measurements = True
            if include_legend is None:
                include_legend = True

            selected_format = save_format

            photo_pixmap = self.viewer._photo.pixmap() if hasattr(self.viewer, "_photo") else None
            if photo_pixmap is not None and not photo_pixmap.isNull():
                scene_rect = QRectF(photo_pixmap.rect())
                self.viewer._scene.setSceneRect(scene_rect)
            else:
                scene_rect = self.viewer._scene.sceneRect()
            content_width = int(scene_rect.width())
            content_height = int(scene_rect.height())

            # Handle legend
            legend_label = getattr(self.viewer, 'legendLabel', None)
            legend_pixmap = None
            legend_width = 0
            legend_height = 0
            legend_below = False

            if include_legend and legend_label and legend_label.pixmap() is not None:
                if self.work_image is not None and self._current_legend_type() == 'compact':
                    original_pixmap = QPixmap.fromImage(self._current_thermal_export_legend(
                        QSize(content_width, content_height), include_hidden=True))
                else:
                    original_pixmap = QPixmap(legend_label.pixmap())
                # Export geometry is native image pixels, not desktop DPI.
                original_pixmap.setDevicePixelRatio(1.0)
                legend_below = original_pixmap.width() >= original_pixmap.height() * 2
                if legend_below:
                    # The compact legend is horizontal: keep it below the
                    # image and scale relative to image width.
                    target_width = horizontal_legend_width(content_width)
                    scaled_pixmap = original_pixmap.scaledToWidth(
                        target_width,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                else:
                    # Preserve the legacy side placement for vertical styles.
                    target_height = int(content_height * (2 / 3))
                    scaled_pixmap = original_pixmap.scaledToHeight(
                        target_height,
                        Qt.TransformationMode.SmoothTransformation
                    )
                legend_pixmap = scaled_pixmap
                legend_width = scaled_pixmap.width()
                legend_height = scaled_pixmap.height()

            # Calculate total canvas size
            margin = 20 if legend_pixmap else 0
            if legend_below:
                total_width = max(content_width, legend_width)
                total_height = content_height + margin + legend_height
            else:
                total_width = content_width + legend_width + margin
                total_height = content_height

            image = QImage(QSize(total_width, total_height), QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(Qt.GlobalColor.transparent)

            # Paint scene
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

            if include_measurements:
                with annotation_export_layout(self.viewer._scene,
                                              QTransform.fromTranslate(-scene_rect.x(), -scene_rect.y()),
                                              transient_items=self.viewer.transient_annotation_items):
                    self.viewer._scene.render(painter, QRectF(0, 0, content_width, content_height), scene_rect)
            else:
                if photo_pixmap is not None and not photo_pixmap.isNull():
                    painter.drawPixmap(0, 0, photo_pixmap)

            if legend_pixmap:
                if legend_below:
                    legend_x = (total_width - legend_width) // 2
                    painter.drawPixmap(legend_x, content_height + margin, legend_pixmap)
                else:
                    painter.drawPixmap(content_width + margin, 0, legend_pixmap)

            painter.end()

            # Save for programmatic path only
            file_path = os.path.join(folder, filename)

            if file_path:
                if not os.path.splitext(file_path)[1]:
                    default_ext = '.jpg' if str(selected_format).upper() == 'JPG' else '.png'
                    file_path = file_path + default_ext
                if file_path.lower().endswith(('.jpg', '.jpeg')):
                    save_with_white_background(image, file_path)
                else:
                    image.save(file_path, 'PNG')
                return file_path

        except Exception as e:
            error(f"Failed to save image: {str(e)}")
            raise ThermogramError(f"Failed to save image: {str(e)}") from e

    def batch_export(self, checked=False, *, preselect_indices=None):
        """Open batch export for all pictures, or preselect the navigation selection."""
        try:
            if not self.images or self.work_image is None or self.is_ortho_mode:
                return
            # Get all processing parameters from current image
            self.colormap, self.n_colors, self.user_lim_col_high, self.user_lim_col_low, self.post_process = self.work_image.get_colormap_data()
            tmin, tmax, tmin_shown, tmax_shown = self.work_image.get_temp_data()
            parameters_style = [self.colormap, self.n_colors, self.user_lim_col_high, self.user_lim_col_low,
                                self.post_process]
            parameters_temp = [tmin, tmax, tmin_shown, tmax_shown]
            parameters_radio = self.work_image.thermal_param

            # Launch dialog
            desc = f'{PROC_TH_FOLDER}_{self.colormap}_{str(round(tmin_shown, 0))}_{str(round(tmax_shown, 0))}_{self.post_process}_image-set_{self.nb_sets}'

            # Create output folder
            self.last_out_folder = os.path.join(self.app_folder, desc)
            if not os.path.exists(self.last_out_folder):
                os.mkdir(self.last_out_folder)

            dialog = dia.DialogBatchExport(self.ir_imgs, self.last_out_folder, parameters_style, parameters_temp,
                                           parameters_radio, parent=self,
                                           rgb_undistort_default=getattr(
                                               self.work_image,
                                               "correct_rgb_distortion",
                                               False,
                                           ), preselect_indices=preselect_indices)
            missing_rgb = sum(not getattr(image, 'rgb_path_original', '') for image in self.images)
            if missing_rgb:
                dialog.label_current_settings.setText(dialog.label_current_settings.text() +
                    f'\n{missing_rgb} IR-only captures: RGB/crop/side-by-side/PiP outputs are skipped for these.')
            for row, image in enumerate(self.images):
                item = dialog.list_model.item(row)
                item.setToolTip(f'{getattr(image, "path", "")}\n{compact_image_metadata(image)}')

            if dialog.exec():
                # Get selected images indices
                selected_indices = dialog.get_selected_indices()
                selected_images = [self.images[i] for i in selected_indices]  # Retrieve selected images

                # Get user options
                list_ir_export = []
                list_rgb_export = []
                undis = dialog.checkBox_undis.isChecked()
                zoom = dialog.spinBox.value()
                if dialog.checkBox_exp_ir.isChecked():
                    list_ir_export.append('IR')
                if dialog.checkBox_exp_tif.isChecked():
                    list_ir_export.append('IR_TIF')
                if dialog.checkBox_exp_picpic.isChecked():
                    list_ir_export.append('PICPIC')
                if dialog.checkBox_exp_rgb.isChecked():
                    list_rgb_export.append('RGB')
                if dialog.checkBox_exp_crop.isChecked():
                    list_rgb_export.append('RGB_CROP')
                if dialog.checkBox_exp_side.isChecked():
                    list_rgb_export.append('SIDE_BY_SIDE')
                include_legend = dialog.checkBox_legend.isChecked()
                remove_exif = dialog.checkBox.isChecked() if hasattr(dialog, "checkBox") else False
                undistort_rgb = bool(list_rgb_export) and dialog.checkBox_undis_rgb.isChecked()

                # Determining file format
                format_idx = dialog.comboBox_img_format.currentIndex()
                if format_idx == 0:
                    format = 'PNG'
                elif format_idx == 1:
                    format = 'JPG'

                # Determine naming_type based on the selected option
                selected_option = dialog.comboBox_naming.currentIndex()
                if selected_option == 0:
                    naming_type = 'rename'
                elif selected_option == 1:
                    naming_type = 'keep_ir'
                elif selected_option == 2:
                    naming_type = 'match_rgb'

                out_folder = dialog.lineEdit.text()
                individual_settings = dialog.comboBox_export_mode.currentIndex() == 1

                worker_1 = tt.RunnerDJI(5, 100, out_folder, selected_images, self.work_image, self.checkBox_edges.isChecked(),
                                        self.edge_params, individual_settings=individual_settings,
                                        undis=undis, zoom=zoom, naming_type=naming_type,
                                        file_format=format,
                                        list_of_ir_export=list_ir_export, list_of_rgb_export=list_rgb_export,
                                        include_legend=include_legend, remove_exif=remove_exif,
                                        undistort_rgb=undistort_rgb,
                                        legend_type=self._current_legend_type(),
                                        temp_unit=self.temp_unit)
                worker_1.signals.progressed.connect(lambda value: self.update_progress(value))
                worker_1.signals.messaged.connect(lambda string: self.update_progress(text=string))
                worker_1.signals.failed.connect(self._export_failed)

                self.__pool.start(worker_1)
                worker_1.signals.finished.connect(self.process_all_phase2)

        except Exception as e:
            error(f"Batch export failed: {str(e)}")
            raise ThermogramError(f"Batch export failed: {str(e)}") from e

    def process_all_phase2(self):
        self.update_progress(nb=100, text="Status: Continue analyses!")

    def _export_failed(self, message):
        self.update_progress(nb=100, text='Status: Export failed')
        QMessageBox.warning(self, 'Export failed', message)

    def full_reset(self):
        """
        Reset all model parameters (image and categories)
        """
        previous_skip_state = self.skip_update
        self.skip_update = True

        # Remove histogram widget
        if hasattr(self, 'hist_canvas') and self.hist_canvas is not None:
            self.layout_histo.removeWidget(self.hist_canvas)
            self.hist_canvas.deleteLater()
            self.hist_canvas = None

        # Reset internal state and tree view
        self.initialize_variables()
        self.initialize_tree_view()
        self._populate_picture_navigation()

        # Clean graphics scene
        self.viewer.clean_complete()
        self.dual_viewer.refresh()
        self.dual_viewer.clear_legend()

        # Clear image combobox
        self.comboBox_img.clear()

        # Reset temperature line edits
        self.lineEdit_min_temp.clear()
        self.lineEdit_max_temp.clear()

        # Reset range slider to defaults
        self.slider_sensitive = False
        self.range_slider.setMinimum(0)
        self.range_slider.setMaximum(20)
        self.range_slider.setLowerValue(0)
        self.range_slider.setUpperValue(20)
        self.range_slider.setEnabled(False)
        self.slider_sensitive = True

        # Reset palette / color comboboxes to first item
        self.comboBox_palette.setCurrentIndex(0)
        self.comboBox_colors_low.setCurrentIndex(0)
        self.comboBox_colors_high.setCurrentIndex(0)
        self.comboBox_post.setCurrentIndex(0)
        self.comboBox_view.setCurrentIndex(0)
        self.comboBox_legend_type.setCurrentIndex(0)
        if hasattr(self, "comboBox_dual_rgb_resolution"):
            self.comboBox_dual_rgb_resolution.setCurrentIndex(0)
        self.lineEdit_colors.setText(str(N_COLORS))

        # Reset edge detection state
        self.edges = False
        self.edge_color = EDGE_COLOR
        self.edge_blur = False
        self.edge_bil = True
        self.edge_blur_size = EDGE_BLUR_SIZE
        self.edge_method = EDGE_METHOD
        self.edge_opacity = EDGE_OPACITY
        if hasattr(self, 'checkBox_edges'):
            self.checkBox_edges.setChecked(False)

        # Disable actions and widgets that require loaded images
        self.lineEdit_max_temp.setEnabled(False)
        self.lineEdit_min_temp.setEnabled(False)
        self.lineEdit_distance.setEnabled(False)
        self.lineEdit_emissivity.setEnabled(False)
        self.lineEdit_refl_temp.setEnabled(False)
        self.pushButton_estimate.setEnabled(False)
        self.pushButton_adjust_refl_temp.setEnabled(False)
        self.pushButton_apply_radio_all.setEnabled(False)
        self.pushButton_reset_range.setEnabled(False)
        self.pushButton_optimhisto.setEnabled(False)
        self.pushButton_heatflow.setEnabled(False)
        self.pushButton_apply_temp_all.setEnabled(False)
        self.pushButton_apply_palette_all.setEnabled(False)
        self.pushButton_delete_area.setEnabled(False)
        self.pushButton_delete_points.setEnabled(False)
        self.pushButton_delete_lines.setEnabled(False)
        self.pushButton_delete_polylines.setEnabled(False)
        self.pushButton_delete_polygons.setEnabled(False)
        self.pushButton_delete_segmentations.setEnabled(False)
        self.pushButton_hide_markers.setChecked(False)
        self.pushButton_hide_markers.setEnabled(False)
        self.pushButton_right.setEnabled(False)
        self.pushButton_left.setEnabled(False)
        self.pushButton_match.setEnabled(False)
        self.pushButton_edge_options.setEnabled(False)

        self.comboBox_palette.setEnabled(False)
        self.lineEdit_colors.setEnabled(False)
        self.comboBox_colors_low.setEnabled(False)
        self.comboBox_colors_high.setEnabled(False)
        self.comboBox_post.setEnabled(False)
        self.comboBox_view.setEnabled(False)
        self.comboBox_img.setEnabled(False)

        self.actionRectangle_meas.setEnabled(False)
        self.actionSpot_meas.setEnabled(False)
        self.actionLine_meas.setEnabled(False)
        self.actionPolyline_meas.setEnabled(False)
        self.actionPolygon_meas.setEnabled(False)
        self.action3D_temperature.setEnabled(False)
        self.actionAnalytics.setEnabled(False)
        self.actionSmart_segmentation.setEnabled(False)
        self.actionFind_maxima.setEnabled(False)
        self.actionProcess_all.setEnabled(False)
        self.actionCreate_anim.setEnabled(False)
        self.actionCreate_Report.setEnabled(False)
        self.actionSave_Image.setEnabled(False)
        self.actionCompose.setEnabled(False)
        self.actionCreate_edge_mix.setEnabled(False)
        self.actionDetect_object.setEnabled(False)
        self.actionHand_selector.setEnabled(False)
        self.actionGlobal_refl_adjust.setEnabled(False)

        if hasattr(self, 'checkBox_edges'):
            self.checkBox_edges.setEnabled(False)
        if hasattr(self, 'tab_2'):
            self.tab_2.setEnabled(False)
        if hasattr(self, 'actionFlight_map'):
            self.actionFlight_map.setEnabled(False)

        # Reset status bar
        self.update_progress(nb=100, text="Status: Choose image folder")
        self.skip_update = previous_skip_state
        if hasattr(self, 'project'):
            self.project.reset()
        self._sync_session_actions()

    # IMAGE ALIGNMENT __________________________________________________________
    def image_matching(self):
        if self.work_image is None or not self.has_rgb:
            return
        temp_folder = os.path.join(self.app_folder, 'temp')
        if not os.path.exists(temp_folder):
            os.mkdir(temp_folder)

        # get work images
        rgb_path = self.work_image.rgb_path_original
        ir_path = self.work_image.path

        zoom = self.work_image.zoom
        y_off = self.work_image.y_offset
        x_off = self.work_image.x_offset
        lens = getattr(self.work_image, 'lens_deformation', 0.0)

        print(f'Here are the work values! zoom:{zoom}, y offset:{y_off}, x offset: {x_off}')

        dialog = dia.AlignmentDialog(self.work_image, temp_folder, theta=[zoom, y_off, x_off, lens])
        if dialog.exec():
            zoom, y_off, x_off, lens = tt.lens_alignment.normalize_theta(dialog.theta, lens)

            # Alignment is camera-specific. Never propagate a transform from
            # one model to a different model in a mixed project.
            eligible = [i for i, im in enumerate(self.images) if im.rgb_path_original
                        and im.drone_model.name == self.work_image.drone_model.name]
            img_names = []
            for i in eligible:
                im = self.images[i]
                try:
                    img_names.append(os.path.basename(im.path))
                except Exception:
                    img_names.append(str(im.path))

            selector = dia.DialogSelectImages(img_names, preselect_indices=[eligible.index(self.active_image)], parent=self)
            selector.setWindowTitle(f'Apply alignment · {self.work_image.drone_model.name} RGB captures only')
            if not selector.exec():
                self.update_img_preview(refresh_dual=True)
                return

            selected = [eligible[i] for i in selector.get_selected_indices()]
            if not selected:
                self.update_img_preview(refresh_dual=True)
                return

            for idx in selected:
                if idx < 0 or idx >= len(self.images):
                    continue
                self.images[idx].zoom = zoom
                source_size = getattr(self.work_image, 'source_metadata', {}).get('rgb_size')
                target_size = getattr(self.images[idx], 'source_metadata', {}).get('rgb_size')
                scale_x = target_size[0] / source_size[0] if source_size and target_size else 1
                scale_y = target_size[1] / source_size[1] if source_size and target_size else 1
                self.images[idx].y_offset = y_off * scale_y
                self.images[idx].x_offset = x_off * scale_x
                self.images[idx].lens_deformation = float(lens)
                self.images[idx].rgb_preview_path = ''
            # Crops regenerate on demand, not for every selected image now.
            if hasattr(self, 'project'):
                self.project.mark_dirty()
            self.miniat_finish()

    def miniat_finish(self):
        self.update_progress(nb=100, text='Ready...')
        self.update_img_preview(refresh_dual=True)

    def on_dual_rgb_resolution_changed(self):
        if self.skip_update or self.work_image is None or not self.has_rgb:
            return
        try:
            ir_preview_path = self._preview_buffer
            if ir_preview_path is not None:
                self._load_dual_preview(ir_preview_path, preserve_navigation=True)
            else:
                self.update_img_preview(refresh_dual=True, synchronous=True)
        except Exception as exc:
            warning(f"Could not update Dual View RGB display: {exc}")

    def _dual_rgb_display_mode(self):
        return ("color", "full", "grayscale", "sobel")[
            self.comboBox_dual_rgb_resolution.currentIndex()
        ]

    def _load_dual_preview(self, ir_path, preserve_navigation=False, rgb_mode=None):
        """Show a lightweight crop immediately, and upgrade on a background worker."""
        request_id = getattr(self, "_dual_rgb_request_id", 0) + 1
        self._dual_rgb_request_id = request_id
        self._dual_rgb_pending = None
        preview = cache_for_image(self.work_image).get(tt.rgb_cache_key(self.work_image, preview=True))
        needs_preview = preview is None
        if needs_preview:
            placeholder = QPixmap(640, 512)
            placeholder.fill(self.palette().window().color())
            painter = QPainter(placeholder)
            painter.setPen(self.palette().text().color())
            painter.drawText(placeholder.rect(), Qt.AlignmentFlag.AlignCenter, 'Preparing matched RGB preview…')
            painter.end()
            self.dual_viewer.load_images_from_pixmaps(
                placeholder, wid.DualViewer._load_display_pixmap(ir_path), preserve_navigation=preserve_navigation)
        else:
            self.dual_viewer.load_images_from_pixmaps(
                wid.DualViewer._load_display_pixmap(preview), wid.DualViewer._load_display_pixmap(ir_path),
                preserve_navigation=preserve_navigation)
        mode = rgb_mode or self._dual_rgb_display_mode()
        if mode == "color" and not needs_preview:
            return
        # Snapshot alignment values: editing alignment while a worker runs must
        # not cause a partially old/partially new crop to be published.
        self._dual_rgb_pending = (request_id, self.work_image, copy.copy(self.work_image), ir_path, mode)
        self.statusbar.showMessage("Preparing matched RGB preview…" if mode == 'color' else "Preparing full-resolution RGB view…")
        self._start_dual_rgb_preview()

    def _start_dual_rgb_preview(self):
        if getattr(self, "_dual_rgb_worker", None) is not None:
            return
        request = getattr(self, "_dual_rgb_pending", None)
        if request is None:
            return
        self._dual_rgb_pending = None
        if self.work_image is not request[1] or request[0] != self._dual_rgb_request_id or not self.has_rgb:
            return
        worker = wid.FullRGBPreviewWorker(request[2], request[4])
        self._dual_rgb_worker = worker
        worker.signals.ready.connect(lambda image: self._accept_dual_rgb_preview(request, image))
        worker.signals.failed.connect(lambda message: self._dual_rgb_preview_failed(request, message))
        worker.signals.finished.connect(self._finish_dual_rgb_preview)
        self.__pool.start(worker)

    def _accept_dual_rgb_preview(self, request, image):
        if request[0] != self._dual_rgb_request_id or self.work_image is not request[1] or not self.has_rgb:
            return
        thermal = wid.DualViewer._load_display_pixmap(request[3])
        if request[4] == 'color':
            request[1].rgb_preview_path = getattr(request[2], 'rgb_preview_path', '')
        self.dual_viewer.load_images_from_pixmaps(
            QPixmap.fromImage(image), thermal, preserve_navigation=True
        )
        self.statusbar.showMessage("Ready", 1500)
        self.project.dual_ready()

    def _dual_rgb_preview_failed(self, request, message):
        if request[0] == self._dual_rgb_request_id and self.work_image is request[1]:
            warning(f"Could not prepare full RGB view: {message}")
            self.statusbar.showMessage(f"Full RGB view unavailable: {message}", 5000)
            self.project.preview_failed()

    def _finish_dual_rgb_preview(self):
        self._dual_rgb_worker = None
        # Only the latest pending request is processed when the user browses
        # rapidly; there is never one full-resolution job per dataset image.
        self._start_dual_rgb_preview()

    @analysis_tool_status('Custom overlay')
    def compose_pic(self):
        self.work_image.nb_custom_imgs += 1
        _, img_name = os.path.split(self.work_image.path)
        
        os.makedirs(self.custom_images_folder, exist_ok=True)
        capture_id = hashlib.sha256(os.path.abspath(self.work_image.path).encode()).hexdigest()[:10]
        dest_path_temp = os.path.join(self.custom_images_folder,
                                     img_name[:-4] + f'_{capture_id}_custom{self.work_image.nb_custom_imgs}.PNG')
        dialog = dia.ImageFusionDialog(self.work_image, self._ensure_current_preview_file(), dest_path_temp)
        if dialog.exec():
            qm = QMessageBox
            reply = qm.question(self, '', "Do you want to save the picture on the hard drive?",
                                qm.StandardButton.Yes | qm.StandardButton.No)

            if reply == qm.StandardButton.Yes:

                file_path, _ = QFileDialog.getSaveFileName(
                    None, "Save Image", "", "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg *.JPEG)"
                )

                # Save the image if a file path was provided, using high-quality settings for JPEG
                if file_path:
                    dialog.exportComposedImage(file_path)

            # add custom image to list
            dialog.exportComposedImage(dest_path_temp, include_legend=False)
            legend_params = dialog.get_custom_legend_params()
            self.custom_images.append(dest_path_temp)
            self.custom_image_legend_params.append(legend_params)
            self.work_image.custom_images.append(dest_path_temp)
            self.work_image.custom_image_legend_params.append(legend_params)

            self.update_combo_view()
        else:
            self.work_image.nb_custom_imgs -= 1

    @analysis_tool_status('Create edge mix')
    def create_edge_mix(self):
        """Create and save a visual fusion without changing dataset processing."""
        if self.work_image is None or not self.has_rgb:
            return
        from gui.edge_fusion_dialog import EdgeFusionDialog
        edge_params = [self.edge_method, self.edge_color, self.edge_bil, self.edge_blur,
                       self.edge_blur_size, self.edge_opacity]
        dialog = EdgeFusionDialog(self.work_image, edge_params, self,
                                  include_legend=self.checkBox_legend.isChecked(),
                                  legend_type=self._current_legend_type(), temp_unit=self.temp_unit)
        if dialog.exec() and dialog.saved_path:
            self.statusbar.showMessage(f"Edge mix saved: {dialog.saved_path}", 10000)
        dialog.deleteLater()

    # EDGE OVERLAY _______________________________________________________________
    def activate_edges(self):
        if self.checkBox_edges.isChecked() and self.has_rgb:
            self.edges = True
        else:
            self.edges = False

        self.update_img_preview()

    def edge_options(self):
        """
        # edge options
        self.edge_color = 'white'
        self.edge_blur = True
        self.edge_blur_size = 3
        self.edge_method = 1
        self.edge_opacity = 0.7

        """

        # lauch dialog
        edge_params = [self.edge_method, self.edge_color, self.edge_bil, self.edge_blur, self.edge_blur_size,
                       self.edge_opacity]
        dialog = dia.DialogEdgeOptions(edge_params)
        if dialog.exec():

            self.edge_color = dialog.comboBox_color.currentText()
            self.edge_method = dialog.comboBox_method.currentIndex()
            self.edge_bil = dialog.checkBox_bil.isChecked()
            self.edge_blur = dialog.checkBox.isChecked()
            self.edge_blur_size = int(dialog.comboBox_blur_size.currentText())
            self.edge_opacity = dialog.horizontalSlider.value() / 100

            print(
                f'new edge parameters \n {self.edge_color} \n {self.edge_method} \n {self.edge_blur} \n {self.edge_blur_size}')

            # update preview
            if self.checkBox_edges.isChecked():
                self.update_img_preview()

    def change_edge_style(self):
        """Handles changes in the edge overlay style selection combobox."""
        selected_style = self.comboBox_edge_overlay_selection.currentText()

        if selected_style == "Custom":
            self.pushButton_edge_options.setEnabled(True)
            # Optional: Maybe revert to last custom settings if needed, or do nothing
            # until the user clicks the options button. For now, we do nothing.
            if self.checkBox_edges.isChecked():
                self.update_img_preview()
        else:
            self.pushButton_edge_options.setEnabled(False)
            if selected_style in tt.PREDEFINED_EDGE_STYLES:
                style_params = tt.PREDEFINED_EDGE_STYLES[selected_style]
                self.edge_method = style_params["method"]
                self.edge_color = style_params["color"]
                self.edge_bil = style_params["bil"]
                self.edge_blur = style_params["blur"]
                self.edge_blur_size = style_params["blur_size"]
                self.edge_opacity = style_params["opacity"]

                info(f"Applied predefined edge style: {selected_style}")
                # Update preview if edges are active
                if self.checkBox_edges.isChecked():
                    self.update_img_preview()
            else:
                error(f"Selected style '{selected_style}' not found in predefined styles.")

    # VISUALIZE __________________________________________________________________
    def toggle_legend(self):
        self.viewer.toggleLegendVisibility()
        if hasattr(self, 'dual_viewer'):
            self.dual_viewer.set_legend_visible(self.viewer.legendLabel.isVisible())

    def _current_legend_type(self):
        legend_modes = {
            'Compact horizontal': 'compact',
            'Matplotlib style': 'colorbar',
            'Histogram': 'histo',
        }
        return legend_modes.get(
            self.comboBox_legend_type.currentText(),
            'compact',
        )

    @analysis_tool_status('3D temperature')
    def show_viz_threed(self):
        from tools import thermal_3d_refactored as t3d
        t3d.run_viz_app(self.work_image.raw_data_undis, self.work_image.colormap,
                        self.work_image.user_lim_col_high, self.work_image.user_lim_col_low, self.work_image.n_colors,
                        self.work_image.tmin_shown, self.work_image.tmax_shown)

    @analysis_tool_status('Minima/maxima detection')
    def find_maxima(self):
        dialog = dia.HotSpotDialog(self._ensure_current_preview_file(), self.work_image.raw_data_undis,
                                  parent=self, temp_unit=self.temp_unit)
        dialog.spot_exported.connect(self.receive_spot_measurements)
        dialog.exec()

    def receive_spot_measurements(self, points: list):
        for point in points:
            self.add_point_meas(point)

    def update_combo_view(self):
        if self.is_ortho_mode:
            self._view_list = copy.deepcopy(self._views_ortho)
        else:
            self._view_list = copy.deepcopy(self._views_default)
        print(self._view_list)
        for i in range(self.work_image.nb_custom_imgs):
            self._view_list.append(f'Custom_img_{i + 1}')

        self.comboBox_view.clear()
        self.comboBox_view.addItems(self._view_list)

    # CHANGE AND VIEW IMAGE ___________________________________________________
    def compile_user_temps_values(self):
        tmin_display = float(self.lineEdit_min_temp.text())
        tmax_display = float(self.lineEdit_max_temp.text())

        # Convert from display unit back to Celsius for internal storage
        self.work_image.tmin_shown = self.to_celsius(tmin_display)
        self.work_image.tmax_shown = self.to_celsius(tmax_display)

    def compile_user_values(self):
        if self.work_image is None:
            return

        # colormap
        i = self.comboBox_palette.currentIndex()
        if i < 0 or i >= len(self._colormap_list):
            return
        self.work_image.colormap = self._colormap_list[i]

        try:
            self.work_image.n_colors = int(self.lineEdit_colors.text())
        except:
            self.work_image.n_colors = 256

        #   temp limits (line edits are in display units, convert back to °C)
        try:
            tmin_display = float(self.lineEdit_min_temp.text())
            tmax_display = float(self.lineEdit_max_temp.text())

            # Convert from display unit back to Celsius for internal storage
            self.work_image.tmin_shown = self.to_celsius(tmin_display)
            self.work_image.tmax_shown = self.to_celsius(tmax_display)

        except ValueError as e:
            if not self.skip_update:  # Only show warning if not in the middle of an update
                QMessageBox.warning(self, "Warning",
                                    "Oops! A least one of the temperatures is not valid. Try again...")
                self.lineEdit_min_temp.setText(str(round(self.display_temp(self.work_image.tmin_shown), 2)))
                self.lineEdit_max_temp.setText(str(round(self.display_temp(self.work_image.tmax_shown), 2)))

        #   out of limits color
        i = self.comboBox_colors_low.currentIndex()
        self.work_image.user_lim_col_low = self._out_of_matp[i]

        i = self.comboBox_colors_high.currentIndex()
        self.work_image.user_lim_col_high = self._out_of_matp[i]

        #   post process operation
        k = self.comboBox_post.currentIndex()
        self.work_image.post_process = self._img_post[k]

    def switch_image_data(self):
        """
        When the shown picture is changed (adapt measurements and user colormap for this picture)
        order:
        - Parameters
        - Temp
        - Palette
        """
        if not self.images:
            self.work_image = None
            return

        if self.active_image < 0:
            self.active_image = 0
        elif self.active_image >= len(self.images):
            self.active_image = len(self.images) - 1

        # Validate/load before changing viewer ownership or UI state. A bad
        # source must not strand the app on a new object with the old photo.
        candidate = self.images[self.active_image]
        old_param = copy.deepcopy(candidate.get_thermal_param())
        radio_updated = self.checkBox_keep_radiometric.isChecked() and any(
            old_param[key] != self.thermal_param.get(key) for key in old_param)
        if radio_updated:
            candidate.update_data_from_param(copy.deepcopy(self.thermal_param))
        else:
            candidate.ensure_data_loaded(reset_shown_values=True)
        self.skip_update = True
        # load stored data
        self.work_image = candidate
        self._sync_current_image_capabilities()
        self.custom_images = list(getattr(self.work_image, "custom_images", []))
        self.custom_image_legend_params = list(getattr(self.work_image, "custom_image_legend_params", []))

        if not self.checkBox_keep_radiometric.isChecked():
            # load radiometric parameters from image and set the lineedit texts
            self.thermal_param = copy.deepcopy(self.work_image.get_thermal_param())

            self.lineEdit_emissivity.setText(str(round(self.thermal_param['emissivity'], 2)))
            self.lineEdit_distance.setText(str(round(self.thermal_param['distance'], 2)))
            self.lineEdit_refl_temp.setText(str(round(self.thermal_param['reflection'], 2)))
        if radio_updated or getattr(self.work_image, '_measurement_data_dirty', False):
            self.refresh_measurements_from_raw_data()

        if not self.checkBox_keep_temp.isChecked():
            tmin, tmax, tmin_shown, tmax_shown = self.work_image.get_temp_data()

            # fill values lineedits (in display units)
            self.lineEdit_min_temp.setText(str(round(self.display_temp(tmin_shown), 2)))
            self.lineEdit_max_temp.setText(str(round(self.display_temp(tmax_shown), 2)))
            # Set min/max before handle values so handles are always within range
            self.range_slider.setMinimum(int(self.display_temp(tmin) * 100))
            self.range_slider.setMaximum(int(self.display_temp(tmax) * 100))
            self.range_slider.setLowerValue(self.display_temp(tmin_shown) * 100)
            self.range_slider.setUpperValue(self.display_temp(tmax_shown) * 100)

        else:
            # set tmin and tmax shown on pictures:
            self.compile_user_temps_values()

        # if 'keep parameters' is not checked, change all parameters according to stored data
        if not self.checkBox_keep_palette.isChecked():
            self.colormap, self.n_colors, self.user_lim_col_high, self.user_lim_col_low, self.post_process = self.work_image.get_colormap_data()

            # find correspondances in comboboxes
            a = self._colormap_list.index(self.colormap)
            b = self._out_of_matp.index(self.user_lim_col_high)
            c = self._out_of_matp.index(self.user_lim_col_low)
            d = self._img_post.index(self.post_process)

            # adapt combos
            self.comboBox_palette.setCurrentIndex(a)
            self.comboBox_colors_high.setCurrentIndex(b)
            self.comboBox_colors_low.setCurrentIndex(c)
            self.comboBox_post.setCurrentIndex(d)
            self.lineEdit_colors.setText(str(self.n_colors))
            self.range_slider.setHandleColorsFromColormap(self.colormap)

        # load custom views for the selected image
        self.update_combo_view()
        
        # Update report inclusion checkbox if it exists
        if hasattr(self, 'checkBox_report'):
            self.checkBox_report.blockSignals(True)
            self.checkBox_report.setChecked(getattr(self.work_image, 'include_in_report', True))
            self.checkBox_report.blockSignals(False)
            
        # Update remarks field if it exists
        if hasattr(self, 'plainTextEdit_remarks'):
            self.plainTextEdit_remarks.blockSignals(True)
            self.plainTextEdit_remarks.setPlainText(getattr(self.work_image, 'remarks', ""))
            self.plainTextEdit_remarks.blockSignals(False)
            
        # Update image info label if it exists
        if hasattr(self, 'label_img_info'):
            self.update_image_info_label()

        # clean measurements and annotations
        self.retrace_items()
        self.skip_update = False

    def _set_processing_busy(self, busy):
        busy = bool(busy or getattr(self, '_navigation_target', None) is not None)
        if busy:
            if not getattr(self, '_busy_widgets', None):
                widgets = [self.viewer, self.treeView, self.actionSave_Image, self.actionReset_all, self.actionCompose,
                           self.actionFind_maxima, self.action3D_temperature, self.actionCreate_edge_mix,
                           self.actionDetect_object, self.actionSmart_segmentation, self.pushButton_match]
                self._busy_widgets = [(widget, widget.isEnabled()) for widget in widgets]
            for widget, _ in self._busy_widgets:
                widget.setEnabled(False)
        else:
            for widget, enabled in getattr(self, '_busy_widgets', []):
                widget.setEnabled(enabled)
            self._busy_widgets = []
            self._sync_current_image_capabilities()
        self._sync_session_actions()

    def update_img_to_preview(self, direction):
        """Prepare cold captures off-thread; only the latest selection is committed."""
        if not self.images:
            return
        self.hand_pan()
        cursor = self._navigation_target if self._navigation_target is not None else self.active_image
        if direction == 'minus':
            target = max(0, cursor - 1)
        elif direction == 'plus':
            target = min(len(self.images) - 1, cursor + 1)
        else:
            target = max(0, min(len(self.images) - 1, self.comboBox_img.currentIndex()))
        with QSignalBlocker(self.comboBox_img):
            self.comboBox_img.setCurrentIndex(target)
        self.picture_navigation.set_active(target)
        self.pushButton_left.setEnabled(target > 0)
        self.pushButton_right.setEnabled(target < len(self.images) - 1)
        self._navigation_target = target
        self._navigation_jobs.invalidate()
        self._preview_jobs.invalidate()
        self._dual_rgb_request_id += 1
        self._dual_rgb_pending = None
        candidate = self.images[target]
        if not hasattr(candidate, 'ensure_data_loaded'):
            # Already-loaded legacy/orthomosaic objects need no SDK preparation.
            self._complete_image_switch(target, candidate)
            return
        desired = dict(self.thermal_param if self.checkBox_keep_radiometric.isChecked()
                       else candidate.get_thermal_param())
        changed = desired != candidate.get_thermal_param()
        fresh = (getattr(candidate, '_raw_key', None) is None or
                 candidate._raw_key == candidate.raw_cache_key(desired))
        if getattr(candidate, 'has_data', False) and not changed and fresh:
            self._complete_image_switch(target, candidate)
            return
        snapshot = copy.copy(candidate)
        self._set_processing_busy(True)
        self.statusbar.showMessage('Loading thermal capture…')
        def prepare():
            if changed:
                snapshot.update_data_from_param(desired)
            else:
                snapshot.ensure_data_loaded(reset_shown_values=False)
            snapshot.exif  # parse capture metadata off-thread as well
            return snapshot
        def ready(loaded):
            if target >= len(self.images) or self.images[target] is not candidate:
                return
            latest_params = dict(self.thermal_param if self.checkBox_keep_radiometric.isChecked()
                                 else candidate.get_thermal_param())
            if latest_params != loaded.get_thermal_param():
                self.update_img_to_preview('selection')
                return
            for name in ('raw_data', 'raw_data_undis', 'has_data', '_raw_key', 'dim_undis_ir',
                         'thermal_param', 'tmin', 'tmax', 'tmin_shown', 'tmax_shown', '_exif',
                         '_measurement_data_dirty'):
                if hasattr(loaded, name):
                    setattr(candidate, name, getattr(loaded, name))
            self._complete_image_switch(target, candidate)
        self._navigation_jobs.submit(prepare, ready, self._image_switch_failed)

    def _image_switch_failed(self, exc):
        self._navigation_target = None
        self.skip_update = False
        self._set_processing_busy(False)
        with QSignalBlocker(self.comboBox_img):
            self.comboBox_img.setCurrentIndex(self.active_image)
        self.picture_navigation.set_active(self.active_image)
        self.pushButton_left.setEnabled(self.active_image > 0)
        self.pushButton_right.setEnabled(self.active_image < len(self.images) - 1)
        QMessageBox.warning(self, 'Cannot load thermal capture', str(exc))

    def _complete_image_switch(self, target, candidate):
        previous_active, previous_image = self.active_image, self.work_image
        self.active_image = target
        try:
            self.switch_image_data()
        except Exception as exc:
            self.active_image, self.work_image = previous_active, previous_image
            self._image_switch_failed(exc)
            return
        self._navigation_target = None
        self._preview_buffer = None
        self.dest_path_post = ''
        if previous_image is not candidate and hasattr(previous_image, 'release_data'):
            previous_image.release_data()
        self._set_processing_busy(False)
        self.update_img_preview()
        self.pushButton_left.setEnabled(target > 0)
        self.pushButton_right.setEnabled(target < len(self.images) - 1)

    def _ensure_current_preview_file(self):
        """Legacy file bridge; normal viewing/measurements stay entirely in RAM."""
        if self._preview_buffer is None:
            if self.work_image is None:
                return self.dest_path_post
            params = (self.edge_method, self.edge_color, self.edge_bil, self.edge_blur,
                      self.edge_blur_size, self.edge_opacity)
            self.work_image.ensure_data_loaded(reset_shown_values=False)
            if self.is_ortho_mode:
                path = os.path.join(self.preview_folder, 'ortho_preview.PNG')
                self._render_ortho_preview(self.work_image, path, max_dim=2048)
                self._preview_buffer = tt.cv_read_all_path(path)
            else:
                self._preview_buffer = tt.thermal_preview_array(self.work_image, self.edges, params)
            self._preview_buffer_key = tt.thermal_preview_key(self.work_image, self.edges, params)
        self.dest_path_post = cache_for_image(self.work_image).materialize(
            self._preview_buffer_key, self._preview_buffer)
        return self.dest_path_post

    def create_th_img_preview(self, refresh_dual=False, synchronous=False):
        if self.work_image is None:
            return
        self.compile_user_values()
        image = self.work_image
        if synchronous:
            image.ensure_data_loaded(reset_shown_values=False)
        edge_params = (self.edge_method, self.edge_color, self.edge_bil, self.edge_blur,
                       self.edge_blur_size, self.edge_opacity)
        self.edge_params = list(edge_params)
        # Orthomosaics retain their specialized, bounded display renderer.
        if self.is_ortho_mode:
            path = os.path.join(self.preview_folder, 'ortho_preview.PNG')
            self._render_ortho_preview(image, path, max_dim=2048)
            self._preview_jobs.invalidate()
            self._accept_thermal_preview(image, tt.cv_read_all_path(path),
                                         tt.thermal_preview_key(image, self.edges, edge_params), refresh_dual)
            return
        key = tt.thermal_preview_key(image, self.edges, edge_params)
        cached = (tt.thermal_preview_array(image, self.edges, edge_params) if synchronous else
                  cache_for_image(image).get(key))
        self._preview_jobs.invalidate()
        if cached is not None:
            self._accept_thermal_preview(image, cached, key, refresh_dual)
            return
        snapshot = copy.copy(image)
        edges = self.edges
        self.statusbar.showMessage('Rendering thermal preview…')
        self._set_processing_busy(True)
        self._preview_jobs.submit(
            lambda: tt.thermal_preview_array(snapshot, edges, edge_params),
            lambda pixels: self._accept_thermal_preview(image, pixels, key, refresh_dual),
            lambda exc: self._thermal_preview_failed(image, exc))

    def _thermal_preview_failed(self, image, exc):
        if self.work_image is not image:
            return
        self._set_processing_busy(False)
        self.statusbar.showMessage(f'Could not render thermal preview: {exc}', 8000)
        self.project.preview_failed()

    def _accept_thermal_preview(self, image, pixels, key, refresh_dual):
        if self.work_image is not image:
            return
        self._preview_buffer, self._preview_buffer_key = pixels, key
        cache_for_image(image).put(key, pixels)
        self.dest_path_post = ''
        self.range_slider.setHandleColorsFromColormap(image.colormap)
        self.viewer.setPhoto(wid.DualViewer._load_display_pixmap(pixels))
        self._set_processing_busy(False)
        if self.fit_in_view:
            self.viewer.fitInView()
        self.viewer.set_thermal_data(image.raw_data_undis)
        self.viewer.setupLegendLabel(image, legend_type=self._current_legend_type())
        self.retrace_items()
        if self.has_rgb:
            if refresh_dual:
                self.dual_viewer.refresh()
            self._load_dual_preview(wid.DualViewer._load_display_image(pixels),
                                    rgb_mode='color' if self.tabWidget.currentIndex() != 1 else None)
            self.dual_viewer.set_legend_pixmap(self.viewer.legendLabel.pixmap(),
                                             visible=self.checkBox_legend.isChecked())
        else:
            self.dual_viewer.clear_legend()
        if not self.checkBox_legend.isChecked():
            self.viewer.toggleLegendVisibility()
        image.update_temperature_histogram(self.hist_canvas, temp_unit=self.temp_unit)
        self.statusbar.showMessage('Ready', 1000)
        self.project.view_ready()
        # Warm only the next raw raster. No full RGB decoding or file generation
        # during import/prefetch, and never an unbounded queue for large folders.
        if not self.is_ortho_mode and self.active_image + 1 < len(self.images):
            following = copy.copy(self.images[self.active_image + 1])
            if self.checkBox_keep_radiometric.isChecked():
                following.thermal_param = dict(self.thermal_param)
            self._prefetch_jobs.submit(lambda: following.ensure_data_loaded(reset_shown_values=False),
                                       lambda _: None, lambda _: None)

    def update_img_preview(self, refresh_dual=False, synchronous=False):
        self.viewer.set_thermal_data([])
        if self.skip_update:  # allows to skip image update
            return
        if self.work_image is None:
            return
        self._preview_jobs.invalidate()
        self._set_processing_busy(False)
        self._sync_current_image_capabilities()

        """
        Update what is shown in the viewer
        """
        # fetch user choices
        v = self.comboBox_view.currentIndex()
        if v == 0 and self.current_view == 0:
            self.fit_in_view = False
        else:
            self.fit_in_view = True
        self.current_view = copy.deepcopy(v)

        if v == 1 or (not self.is_ortho_mode and v == 2):
            self._preview_jobs.invalidate()
            snapshot = copy.copy(self.work_image)
            image = self.work_image
            edge_params = (self.edge_method, self.edge_color, self.edge_bil, self.edge_blur,
                           self.edge_blur_size, self.edge_opacity)
            edges = self.edges
            ortho_path = os.path.join(self.preview_folder, 'ortho_preview.PNG') if self.is_ortho_mode else None
            self._set_processing_busy(True)
            self.toggle_thermal_actions(enable=False)
            self.statusbar.showMessage('Preparing RGB view…')
            def prepare():
                if ortho_path:
                    self._render_ortho_preview(snapshot, ortho_path, max_dim=2048)
                    thermal = tt.cv_read_all_path(ortho_path)
                else:
                    thermal = tt.thermal_preview_array(snapshot, edges, edge_params)
                if v == 1:
                    pixels = tt.full_rgb_crop(snapshot)
                else:
                    pixels = tt.insert_th_in_rgb_fast(snapshot, thermal, None, snapshot, 'JPG')
                return pixels, thermal
            def ready(result):
                if self.work_image is not image or self.comboBox_view.currentIndex() != v:
                    return
                pixels, thermal = result
                self._preview_buffer = thermal
                self._preview_buffer_key = tt.thermal_preview_key(snapshot, edges, edge_params)
                self.viewer.setPhoto(wid.DualViewer._load_display_pixmap(pixels, max_dim=None if v == 1 else 2048))
                self.viewer.fitInView()
                self.viewer.clean_scene()
                self.viewer.clearLegend()
                self.viewer.set_thermal_data([])
                self._set_processing_busy(False)
                self.statusbar.showMessage('Ready', 1000)
                self.project.view_ready()
            if synchronous:
                ready(prepare())
            else:
                self._preview_jobs.submit(prepare, ready, lambda exc: self._thermal_preview_failed(image, exc))


        elif (not self.is_ortho_mode and v > 2) or (self.is_ortho_mode and v > 1):  # custom compositions
            custom_idx = v - (2 if self.is_ortho_mode else 3)
            self.viewer.setPhoto(QPixmap(self.custom_images[custom_idx]))
            # scale view
            self.viewer.fitInView()

            self.viewer.clean_scene()
            if self.checkBox_legend.isChecked():
                params_list = getattr(self.work_image, "custom_image_legend_params", [])
                if 0 <= custom_idx < len(params_list) and isinstance(params_list[custom_idx], dict):
                    self.viewer.setupFusionLegendLabel(params_list[custom_idx])
                else:
                    self.viewer.setupLegendLabel(self.work_image, legend_type='compact')
            else:
                self.viewer.clearLegend()

            # add annotations
            self.retrace_items()

            self.toggle_thermal_actions(enable=False)
            self.project.view_ready()

        else:  # IR picture
            self.toggle_thermal_actions(enable=True)
            self.create_th_img_preview(refresh_dual=refresh_dual, synchronous=synchronous)

    # AI METHODS __________________________________________________________________________
    @analysis_tool_status('Object detection')
    def detect_object(self):
        if self.work_image:
            dialog = dia.DetectionDialog(tt.full_rgb_crop_path(self.work_image), self)
            dialog.box_exported.connect(self.prepare_box_measurements)  # Connect the signal to your method
            dialog.exec()

    def prepare_box_measurements(self, rgb_rect):
        # Step 1: Get drone model info and IR image dimensions
        drone_model = self.work_image.drone_model
        target_dim = self.work_image.dim_undis_ir  # actual undistorted SDK raster, not presentation JPEG

        # Step 2: Get the original RGB image dimensions
        rgb_image = QImage(tt.full_rgb_crop_path(self.work_image))
        input_dim = (rgb_image.width(), rgb_image.height())

        # Step 3: Map the QRectF from RGB to IR coordinates
        rect = rgb_rect.rect()
        x_scale = target_dim[0] / input_dim[0]
        y_scale = target_dim[1] / input_dim[1]

        ir_rect_f = QRectF(
            rect.x() * x_scale,
            rect.y() * y_scale,
            rect.width() * x_scale,
            rect.height() * y_scale
        )

        # Step 4: Create a new QGraphicsRectItem in IR coordinates
        ir_rect_item = QGraphicsRectItem(ir_rect_f)
        ir_rect_item.setPen(rgb_rect.pen())  # preserve color/style

        # Step 5: Call your existing measurement method
        self.add_rect_meas(ir_rect_item)
        self.retrace_items()


    # GENERAL GUI METHODS __________________________________________________________________________
    def closeEvent(self, event):
        if self.project.busy or not self.project.settle() or not self.project.confirm_discard():
            event.ignore()
            return
        for runner in (self._navigation_jobs, self._preview_jobs, self._prefetch_jobs):
            runner.invalidate()
        for runner in getattr(self, '_area_jobs', set()):
            runner.invalidate()
        self.measurement_inspector.clear()
        self._dual_rgb_request_id += 1
        self._dual_rgb_pending = None
        for cache in {getattr(image, 'processing_cache', None) for image in self.images}:
            if cache is not None:
                cache.close()
        self.project.timer.stop()
        self.project.reset()
        super().closeEvent(event)

    def show_radio_dock(self):
        """
        Focus the Temperature dock (radiometric controls are merged there).
        """
        self.show_processing_tab('Temperature')

    def show_edge_dock(self):
        """
        Show the edge mix dock widget if it's hidden or closed.
        """
        self.show_processing_tab('Edge mix')

    def on_tab_change(self, index):
        """Handle tab widget changes.

        Enables or disables certain UI elements based on the selected tab.

        Args:
            index: Index of the newly selected tab
        """
        if index == 1:
            self.hand_pan()
            if self.work_image is not None and self.has_rgb and self._preview_buffer is not None:
                self._load_dual_preview(self._preview_buffer, preserve_navigation=True)
            self.actionRectangle_meas.setDisabled(True)
            self.actionSpot_meas.setDisabled(True)
            self.actionLine_meas.setDisabled(True)
            self.actionPolyline_meas.setDisabled(True)
            self.actionPolygon_meas.setDisabled(True)
        else:
            self.actionRectangle_meas.setDisabled(False)
            self.actionSpot_meas.setDisabled(False)
            self.actionLine_meas.setDisabled(False)
            self.actionPolyline_meas.setEnabled(bool(self.images) and self.comboBox_view.currentIndex() == 0)
            self.actionPolygon_meas.setEnabled(bool(self.images) and self.comboBox_view.currentIndex() == 0)

        self._sync_session_actions()

    def hand_pan(self):
        # switch back to hand tool
        self.actionHand_selector.setChecked(True)
        self.viewer.set_measurement_mode(None)

    def write_json(self, dictionary):
        # Serializing json
        json_object = json.dumps(dictionary, indent=4)
        with open(self.json_file, "w") as f:
            f.write(json_object)

    def get_json(self):
        with open(self.json_file, 'r') as f:
            json_object = json.load(f)

        return json_object

    def update_progress(self, nb=None, text=None):
        # Numeric worker progress must not erase the active tool's instructions.
        if text is not None:
            self.label_status.setText(text)
        if nb is not None:
            self.progressBar.setProperty("value", nb)

            # hide progress bar when 100%
            if nb >= 100:
                self.progressBar.setVisible(False)
            elif self.progressBar.isHidden():
                self.progressBar.setVisible(True)

    def add_all_icons(self):
        configure_main_toolbar(self.toolBar, self)
        add_icon(res.find('img/svg_icons/info.svg'), self.actionInfo)
        add_icon(res.find('img/svg_icons/drone.svg'), self.actionDrone_catalogue)
        add_icon(res.find('img/svg_icons/delete_segmentation.svg'), self.pushButton_delete_segmentations)
        add_icon(res.find('img/svg_icons/delete_polyline.svg'), self.pushButton_delete_polylines)
        add_icon(res.find('img/svg_icons/delete_polygon.svg'), self.pushButton_delete_polygons)

        add_icon(res.find('img/svg_icons/reset_range.svg'), self.pushButton_reset_range)
        add_icon(res.find('img/svg_icons/picker.svg'), self.pushButton_estimate)
        add_icon(res.find('img/svg_icons/hist.svg'), self.pushButton_optimhisto)

        add_icon(res.find('img/svg_icons/color_meas.svg'), self.pushButton_meas_color)
        add_icon(res.find('img/svg_icons/visibility.svg'), self.pushButton_hide_markers)
        add_icon(res.find('img/svg_icons/delete_point.svg'), self.pushButton_delete_points)
        add_icon(res.find('img/svg_icons/delete_line.svg'), self.pushButton_delete_lines)
        add_icon(res.find('img/svg_icons/delete_rectangle.svg'), self.pushButton_delete_area)

    # TEMPERATURE UNIT CONVERSION HELPERS
    @staticmethod
    def c_to_f(t):
        """Convert Celsius to Fahrenheit."""
        return t * 9.0 / 5.0 + 32.0

    @staticmethod
    def f_to_c(t):
        """Convert Fahrenheit to Celsius."""
        return (t - 32.0) * 5.0 / 9.0

    def display_temp(self, t_celsius):
        """Convert a Celsius temperature to the current display unit."""
        if self.temp_unit == 'F':
            return self.c_to_f(t_celsius)
        return t_celsius

    def to_celsius(self, t_display):
        """Convert a temperature from the current display unit back to Celsius."""
        if self.temp_unit == 'F':
            return self.f_to_c(t_display)
        return t_display

    def temp_unit_suffix(self):
        """Return the unit suffix string for the current temperature unit."""
        return '°F' if self.temp_unit == 'F' else '°C'

    def open_drone_catalogue(self):
        """Read-only camera reference, also available before importing a folder."""
        from gui.drone_catalogue_dialog import DroneCatalogueDialog
        image = getattr(self, 'work_image', None)
        model = getattr(getattr(image, 'drone_model', None), 'name', None)
        dialog = DroneCatalogueDialog(parent=self, initial_model=model)
        dialog.exec()

    def open_options(self):
        """Open the options dialog and apply changes."""
        from gui.dialogs import DialogOptions
        dialog = DialogOptions(current_temp_unit=self.temp_unit, parent=self)
        if dialog.exec():
            new_unit = dialog.get_temp_unit()
            if new_unit != self.temp_unit:
                self.temp_unit = new_unit
                # Propagate unit to viewer for legend/magnifier
                self.viewer.temp_unit = new_unit
                if self.viewer.magnifying_glass is not None:
                    self.viewer.magnifying_glass.temp_unit = new_unit
                # Re-convert displayed temperature line edits
                if hasattr(self, 'work_image') and self.work_image is not None:
                    tmin_shown = self.work_image.tmin_shown
                    tmax_shown = self.work_image.tmax_shown
                    self.lineEdit_min_temp.setText(str(round(self.display_temp(tmin_shown), 2)))
                    self.lineEdit_max_temp.setText(str(round(self.display_temp(tmax_shown), 2)))

                    # Update slider range to display units
                    tmin = self.work_image.tmin
                    tmax = self.work_image.tmax
                    self.slider_sensitive = False
                    self.range_slider.setMinimum(int(self.display_temp(tmin) * 100))
                    self.range_slider.setMaximum(int(self.display_temp(tmax) * 100))
                    self.range_slider.setLowerValue(self.display_temp(tmin_shown) * 100)
                    self.range_slider.setUpperValue(self.display_temp(tmax_shown) * 100)
                    self.slider_sensitive = True

                    # Recreate all measurement items in the new unit
                    for point in self.work_image.meas_point_list:
                        point.text_item = None
                        point.ellipse_item = None
                        point.create_items(temp_unit=self.temp_unit)

                    for rect in self.work_image.meas_rect_list:
                        rect.text_items.clear()
                        rect.ellipse_items.clear()
                        rect.create_items(temp_unit=self.temp_unit)

                    for line in self.work_image.meas_line_list:
                        line.spot_items.clear()
                        line.text_items.clear()
                        line.create_items(temp_unit=self.temp_unit)

                    for polyline in getattr(self.work_image, 'meas_polyline_list', []):
                        polyline.create_items(temp_unit=self.temp_unit)
                    for polygon in getattr(self.work_image, 'meas_polygon_list', []):
                        polygon.compute_highlights(temp_unit=self.temp_unit)
                        polygon.create_items(temp_unit=self.temp_unit)
                    for segmentation in getattr(self.work_image, 'meas_segmentation_list', []):
                        segmentation.compute_highlights(temp_unit=self.temp_unit)
                        segmentation.create_items(temp_unit=self.temp_unit)

                    # Refresh annotations and preview
                    self.retrace_items()
                    self.update_img_preview()
                    self.update_image_info_label()

    def _is_dark_system_theme(self) -> bool:
        app = QApplication.instance()
        if app is None:
            return False
        palette = app.palette()
        bg_color = palette.color(QPalette.ColorRole.Window)
        return bg_color.lightness() < 128

    def _apply_style_selection(self, mode: str, qt_style_name: str = "") -> None:
        """Apply one of the supported application style modes."""
        app = QApplication.instance()
        if app is None:
            return

        # Reset stylesheet first so Qt style changes remain visible.
        app.setStyleSheet("")

        if mode == "fusion":
            app.setStyle("Fusion")
            apply_application_font(app)
            self.selected_style_mode = "fusion"
            self.selected_qt_style_name = "Fusion"
            return

        if mode == "custom_qss":
            stylesheet_file = "dark_theme.qss" if self._is_dark_system_theme() else "light_theme.qss"
            app.setStyleSheet(load_stylesheet(stylesheet_file))
            apply_application_font(app)
            self.selected_style_mode = "custom_qss"
            return

        if mode == "qt_named":
            if qt_style_name:
                app.setStyle(qt_style_name)
            apply_application_font(app)
            self.selected_style_mode = "qt_named"
            self.selected_qt_style_name = qt_style_name
            return

        # Default platform Qt style.
        if self.default_qt_style_name:
            app.setStyle(self.default_qt_style_name)
        apply_application_font(app)
        self.selected_style_mode = "qt_default"
        self.selected_qt_style_name = self.default_qt_style_name

    def toggle_stylesheet(self):
        """Open style chooser dialog and apply selected style."""
        app = QApplication.instance()
        if app is None:
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Choose application style")
        dialog.setMinimumWidth(420)

        layout = QVBoxLayout(dialog)

        form = QFormLayout()
        mode_combo = QComboBox(dialog)
        mode_combo.addItem("System default (PyQt6)", "qt_default")
        mode_combo.addItem("Fusion", "fusion")
        mode_combo.addItem("Custom style (QSS auto light/dark)", "custom_qss")
        mode_combo.addItem("Standard Qt style", "qt_named")

        style_combo = QComboBox(dialog)
        available_styles = sorted(QStyleFactory.keys(), key=lambda s: s.lower())
        style_combo.addItems(available_styles)

        def sync_style_combo_state():
            is_named = mode_combo.currentData() == "qt_named"
            style_combo.setEnabled(is_named)

        form.addRow("Style mode:", mode_combo)
        form.addRow("Qt style:", style_combo)
        layout.addLayout(form)

        # Preselect current state
        idx_mode = mode_combo.findData(self.selected_style_mode)
        if idx_mode >= 0:
            mode_combo.setCurrentIndex(idx_mode)
        else:
            mode_combo.setCurrentIndex(0)

        if self.selected_qt_style_name:
            idx_style = style_combo.findText(self.selected_qt_style_name, Qt.MatchFlag.MatchFixedString)
            if idx_style >= 0:
                style_combo.setCurrentIndex(idx_style)

        mode_combo.currentIndexChanged.connect(sync_style_combo_state)
        sync_style_combo_state()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=dialog,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        selected_mode = mode_combo.currentData()
        selected_qt_style = style_combo.currentText()
        self._apply_style_selection(selected_mode, selected_qt_style)

    def show_info(self):
        """Show application information dialog."""
        try:
            info_text = f"""
            Thermogram v{config.APP_VERSION}

            A comprehensive thermal image processing application
            for DJI drone thermal imagery.

            Features:
            - Thermal image visualization
            - Temperature analysis
            - Measurement tools
            - Batch processing
            
            Contact: samuel.dubois@buildwise.be
            """

            QMessageBox.information(self, "About IR-Lab", info_text)

        except Exception as e:
            error(f"Failed to show info dialog: {str(e)}")


def load_stylesheet(filename):
    """Load QSS stylesheet from a file."""
    file_path = res.find(f'styles/{filename}')
    with open(file_path, "r") as file:
        return file.read()


def main(argv=None):
    """
    Creates the main window for the application and begins the QApplication if necessary.
    """
    import time  # Simulate loading delay for demo purposes

    # Create the application if necessary
    app = QApplication(argv)
    apply_application_font(app)

    # Test if dark theme is used
    palette = app.palette()
    bg_color = palette.color(QPalette.ColorRole.Window)

    is_dark_theme = bg_color.lightness() < 128
    print(f'Windows dark theme: {is_dark_theme}')

    # Show the splash screen
    splash = SplashScreen()
    splash.show()
    app.processEvents()  # Ensure the splash screen is shown immediately

    # Simulate heavy initializations (remove or replace with real initializations)
    time.sleep(3)  # Replace this with actual loading tasks

    # Create and show the main window
    window = DroneIrWindow()
    window.setWindowIcon(QIcon(res.find('img/ico_512.png')))
    window.showMaximized()

    # Close the splash screen once the main window is ready
    splash.finish(window)

    # Run the application
    return app.exec()


if __name__ == '__main__':
    freeze_support()
    import sys

    sys.exit(main(sys.argv))
