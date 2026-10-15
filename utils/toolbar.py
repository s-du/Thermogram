"""Compact, accessible toolbar presentation with theme-aware SVG category colors."""
from collections import OrderedDict
from html import escape

from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, QSize, Qt, QTimer, qVersion
from PyQt6.QtGui import QColor, QIcon, QIconEngine, QPainter, QPalette, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QApplication, QLabel, QMenu, QToolButton

import resources as res


# QIcon passed physical sizes to scaledPixmap before Qt 6.8 (including the
# app's Qt 6.7 runtime); newer versions correctly pass logical sizes.
_SCALED_SIZE_IS_PHYSICAL = tuple(int(part) for part in qVersion().split('.')[:2]) < (6, 8)

# Muted accents, with lighter equivalents for dark backgrounds.
CATEGORY_COLORS = {
    'files': ('#416c99', '#91b2d6'),
    'navigation': ('#596777', '#a5b2c2'),
    'measurements': ('#39795c', '#85bc9e'),
    'creation': ('#78639a', '#baa3d5'),
    'reset': ('#aa525b', '#d7949b'),
}

# Action attribute: SVG, category, accessible name, concise instructions.
TOOL_SPECS = {
    'actionLoad_folder': ('folder.svg', 'files', 'Import photos',
                          'Scan a folder, review image groups and choose photos to import.'),
    'actionLoad_orthomosaic': ('map.svg', 'files', 'Import orthomosaic',
                               'Load an RGB and thermal orthomosaic pair.'),
    'actionReset_all': ('reset.svg', 'reset', 'Reset session',
                        'Clear the current working session. Unsaved work is checked first.'),
    'actionHand_selector': ('hand.svg', 'navigation', 'Pan and select',
                            'Drag to pan; click a measurement to select it.'),
    'actionRectangle_meas': ('rectangle.svg', 'measurements', 'Rectangle measurement',
                             'Drag a rectangle on the thermal image to measure an area.'),
    'actionSpot_meas': ('point.svg', 'measurements', 'Spot measurement',
                        'Click the thermal image to measure a temperature.'),
    'actionLine_meas': ('line.svg', 'measurements', 'Line measurement',
                        'Drag a line on the thermal image to show its temperature profile.'),
    'actionPolyline_meas': ('polyline.svg', 'measurements', 'Polyline measurement',
                            'Left-click vertices; right-click to finish. Backspace: undo. Esc: cancel.'),
    'actionPolygon_meas': ('polygon.svg', 'measurements', 'Polygon measurement',
                           'Left-click vertices; right-click to close the area. Backspace: undo. Esc: cancel.'),
    'actionSmart_segmentation': ('magic.svg', 'measurements', 'Smart segmentation',
                                 'Draw a box on IR or RGB wide imagery; SAM2 creates a thermal area measurement.'),
    'actionAnalytics': ('measure.svg', 'measurements', 'Analytics',
                        'Compare project-wide measurement statistics and temperature histograms.'),
    'actionCompose': ('compare.svg', 'creation', 'Custom overlay',
                      'Create a custom RGB and thermal overlay.'),
    'actionCreate_edge_mix': ('edge_mix.svg', 'creation', 'Create edge mix',
                              'Open the live RGB/thermal edge-fusion workshop.'),
    'action3D_temperature': ('3d.svg', 'creation', '3D temperature',
                             'Explore the thermal image as a 3D temperature surface.'),
    'actionFind_maxima': ('maxima.svg', 'creation', 'Find temperature extrema',
                          'Detect local minimum and maximum temperatures.'),
    'actionDetect_object': ('robot.svg', 'measurements', 'Detect object',
                            'Open object detection for the current image.'),
    'actionFlight_map': ('flight_data.svg', 'navigation', 'Flight data',
                         'Show the loaded photos and their capture locations on a map.'),
    'actionSave_current_view': ('camera.svg', 'files', 'Save current view',
                                'Quick PNG/JPEG export of the thermal image with visible measurements and the current legend.'),
    'actionSave_Image': ('save_image.svg', 'files', 'Save image',
                         'Export the current image with the selected annotation and legend options.'),
    'actionProcess_all': ('batch_export.svg', 'files', 'Batch export',
                          'Choose photos and export options for a batch of images.'),
    'actionCreate_Report': ('report.svg', 'files', 'Create report',
                            'Create a report containing images and measurements.'),
}


MENU_SPECS = {
    'actionOptions': ('settings.svg', 'navigation', 'Options',
                       'Configure application and processing preferences.'),
    'actionCreate_anim': ('anim.svg', 'files', 'Create animation',
                          'Export an animation from the loaded images.'),
}


TOOL_SECTIONS = (
    ('Load files', ('actionLoad_folder', 'actionLoad_orthomosaic', 'actionReset_all', 'actionHand_selector')),
    ('Segmentation', ('actionRectangle_meas', 'actionSpot_meas', 'actionLine_meas', 'actionPolyline_meas',
                      'actionPolygon_meas', 'actionSmart_segmentation', 'actionAnalytics', 'actionDetect_object')),
    ('Advanced', ('actionCompose', 'actionCreate_edge_mix', 'action3D_temperature', 'actionFind_maxima')),
    ('Data', ('actionFlight_map',)),
    ('Export results', ('actionSave_current_view', 'actionSave_Image', 'actionProcess_all', 'actionCreate_Report')),
)


def category_color(category, mode=QIcon.Mode.Normal):
    app = QApplication.instance()
    palette = app.palette() if app is not None else QPalette()
    if mode == QIcon.Mode.Disabled:
        color = palette.color(QPalette.ColorRole.WindowText)
        color.setAlpha(90)
        return color
    dark = palette.color(QPalette.ColorRole.Window).lightness() < 128
    return QColor(CATEGORY_COLORS[category][int(dark)])


class CategorySvgEngine(QIconEngine):
    """Tint the SVG's alpha mask at the requested DPI; never modify source assets."""
    def __init__(self, path, category):
        super().__init__()
        self.path, self.category = str(path), category
        self.renderer = QSvgRenderer(self.path)
        self._pixmaps = OrderedDict()

    def clone(self):
        return CategorySvgEngine(self.path, self.category)

    def key(self):
        return 'ThermogramCategorySvg'

    def iconName(self):
        return self.path

    def isNull(self):
        return not self.renderer.isValid()

    def pixmap(self, size, mode, state):
        return self._render(size, mode, 1.0)

    def scaledPixmap(self, size, mode, state, scale):
        return self._render(size, mode, scale, physical_size=_SCALED_SIZE_IS_PHYSICAL)

    def _render(self, size, mode, scale, *, physical_size=False):
        if self.isNull() or size.isEmpty():
            return QPixmap()
        scale = max(1.0, float(scale))
        color = category_color(self.category, mode)
        width = size.width() if physical_size else round(size.width() * scale)
        height = size.height() if physical_size else round(size.height() * scale)
        key = (width, height, scale, color.rgba())
        if key in self._pixmaps:
            self._pixmaps.move_to_end(key)
            return self._pixmaps[key]
        pixmap = QPixmap(max(1, width), max(1, height))
        pixmap.setDevicePixelRatio(scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(0, 0, width / scale, height / scale)
        self.renderer.render(painter, bounds)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(bounds, color)
        painter.end()
        self._pixmaps[key] = pixmap
        while len(self._pixmaps) > 12:
            self._pixmaps.popitem(last=False)
        return pixmap

    def paint(self, painter, rect, mode, state):
        scale = painter.device().devicePixelRatioF()
        pixmap = self._render(rect.size(), mode, scale)
        painter.drawPixmap(rect.topLeft(), pixmap)


_TOOLBAR_STYLESHEET = '''
        QToolBar#toolBar {
            background: @background@; border: none; spacing: 4px; padding: 4px;
        }
        QToolBar#toolBar QLabel#toolbarSectionHeader {
            color: @headercolor@; background: transparent; font-weight: 500;
        }
        QToolBar#toolBar QToolButton {
            background: transparent; border: 1px solid transparent;
            border-radius: 6px; padding: 8px;
        }
        QToolBar#toolBar QToolButton:hover:enabled {
            background: rgba(128, 128, 128, 24); border-color: rgba(128, 128, 128, 45);
        }
        QToolBar#toolBar QToolButton:checked:enabled {
            background: rgba(128, 128, 128, 40); border-color: palette(highlight);
        }
        QToolBar#toolBar QToolButton:focus:enabled { border-color: palette(highlight); }
        QToolBar#toolBar::separator {
            background: rgba(128, 128, 128, 65); width: 1px; height: 1px; margin: 7px;
        }
    '''


class _ToolbarTheme(QObject):
    """Refresh QSS too: Qt 6.7 can retain palette(window) from initial polish."""
    def __init__(self, toolbar):
        super().__init__(toolbar)
        app = QApplication.instance()
        if app is not None:
            app.paletteChanged.connect(self.refresh)
        toolbar.orientationChanged.connect(self.refresh)
        self.refresh()

    def refresh(self, *_):
        app = QApplication.instance()
        palette = app.palette() if app is not None else QPalette()
        background = palette.color(QPalette.ColorRole.Window).name()
        color = palette.color(QPalette.ColorRole.WindowText)
        toolbar = self.parent()
        stylesheet = (_TOOLBAR_STYLESHEET.replace('@background@', background)
                      .replace('@headercolor@', f'rgba({color.red()}, {color.green()}, {color.blue()}, 170)'))
        if toolbar.styleSheet() != stylesheet:
            toolbar.setStyleSheet(stylesheet)
        toolbar.update()


class _ToolbarHeaders(QObject):
    """Headers over native action groups, without replacing Qt's tool buttons.

    Native actions and keyboard navigation stay intact. The labels follow the
    buttons' geometry, and a labeled popup keeps overflow actions accessible.
    """
    def __init__(self, toolbar, window):
        super().__init__(toolbar)
        self.groups = []
        self._pending = False
        self._placing_extension = False
        self.overflow_menu = QMenu(toolbar)
        self.overflow_menu.aboutToShow.connect(self.populate_overflow)
        for title, attributes in TOOL_SECTIONS:
            label = QLabel(title, toolbar)
            label.setObjectName('toolbarSectionHeader')
            label.setAccessibleName(title)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            actions = [getattr(window, name) for name in attributes if hasattr(window, name)]
            self.groups.append((title, label, actions))
        toolbar.installEventFilter(self)
        toolbar.orientationChanged.connect(self.schedule)
        self.schedule()

    def populate_overflow(self):
        """Use the same actions in a labeled popup, without expanding tool rows."""
        self.overflow_menu.clear()
        toolbar = self.parent()
        for title, _, actions in self.groups:
            hidden = [action for action in actions if action.isVisible() and
                      (toolbar.widgetForAction(action) is None or not toolbar.widgetForAction(action).isVisible())]
            if hidden:
                self.overflow_menu.addSection(title)
                for action in hidden:
                    self.overflow_menu.addAction(action)

    def eventFilter(self, watched, event):
        if isinstance(watched, QToolButton):
            toolbar = self.parent()
            if event.type() in (QEvent.Type.Move, QEvent.Type.Resize) and not self._placing_extension:
                if toolbar.orientation() == Qt.Orientation.Horizontal:
                    target = QRect(watched.geometry())
                    target.moveTop(toolbar.fontMetrics().height() + 13)
                    if target != watched.geometry():
                        self._placing_extension = True
                        try:
                            watched.setGeometry(target)
                        finally:
                            self._placing_extension = False
            activate = (event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton or
                        event.type() == QEvent.Type.KeyPress and event.key() in
                        (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space, Qt.Key.Key_Down))
            if activate:
                self.populate_overflow()
                self.overflow_menu.popup(watched.mapToGlobal(QPoint(0, watched.height())))
                return True
            return False
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.LayoutRequest,
                            QEvent.Type.ActionChanged, QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if event.type() == QEvent.Type.FontChange:
                watched._category_theme.refresh()
            self.schedule()
        return False

    def schedule(self, *_):
        if not self._pending:
            self._pending = True
            QTimer.singleShot(0, self.layout_headers)

    def layout_headers(self):
        self._pending = False
        toolbar = self.parent()
        horizontal = toolbar.orientation() == Qt.Orientation.Horizontal
        # QToolBar's native layout ignores asymmetric QSS padding and widget
        # contents margins. Reserve a real header row in its layout rectangle.
        headroom = toolbar.fontMetrics().height() + 9 if horizontal else 0
        tool_buttons = [toolbar.widgetForAction(action) for action in toolbar.actions() if not action.isSeparator()]
        row_height = max((button.sizeHint().height() for button in tool_buttons if button is not None), default=42)
        minimum = row_height + headroom + 8 if horizontal else 0
        if toolbar.minimumHeight() < minimum or not horizontal:
            toolbar.setMinimumHeight(minimum)
        toolbar.layout().setGeometry(toolbar.rect().adjusted(0, headroom, 0, 0))
        # Qt's docked expansion can put buttons into the header row. Keep a
        # predictable single tool row and offer hidden actions in a native menu.
        for button in toolbar.findChildren(QToolButton, options=Qt.FindChildOption.FindDirectChildrenOnly):
            if button.defaultAction() is None:
                button.installEventFilter(self)
                button.setAccessibleName('More tools')
                button.setToolTip('Show tools that do not fit in the toolbar')
        if horizontal:
            # Qt 6.7's toolbar layout uses the rectangle's size but not its
            # top-left origin. Translate the native controls into the body row,
            # including separators and the overflow button. X/overflow layout
            # is still calculated entirely by Qt.
            controls = [toolbar.widgetForAction(action) for action in toolbar.actions()]
            controls += toolbar.findChildren(QToolButton, options=Qt.FindChildOption.FindDirectChildrenOnly)
            for control in set(widget for widget in controls if widget is not None):
                rect = control.geometry()
                # Remember the untranslated geometry to avoid adding headroom
                # again if Qt did not relayout this control.
                if rect == control.property('_section_adjusted_geometry'):
                    native_rect = control.property('_section_native_geometry')
                else:
                    native_rect = QRect(rect)
                    control.setProperty('_section_native_geometry', native_rect)
                target = QRect(native_rect.x(), native_rect.y() + headroom,
                               native_rect.width(), min(native_rect.height(), row_height))
                if rect != target:
                    control.setGeometry(target)
                    control.setProperty('_section_adjusted_geometry', target)
                if control.isVisible():
                    minimum = max(minimum, target.bottom() + 5)
            if toolbar.minimumHeight() != minimum:
                toolbar.setMinimumHeight(minimum)
        for title, label, actions in self.groups:
            buttons = [toolbar.widgetForAction(action) for action in actions]
            buttons = [button for button in buttons if button is not None and button.isVisible()]
            if not horizontal or not buttons:
                label.hide()
                continue
            bounds = QRect(buttons[0].geometry())
            for button in buttons[1:]:
                bounds = bounds.united(button.geometry())
            width = bounds.width()
            if len(buttons) == len(actions):
                # A short group (e.g. Export) can need a few extra pixels for
                # its complete title with larger screen-scaled system fonts.
                width = max(width, label.fontMetrics().horizontalAdvance(title) + 8)
            label.setText(label.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, width))
            label.setGeometry(bounds.center().x() - (width - 1) // 2, 4,
                              width, label.fontMetrics().height() + 2)
            label.show()
            label.raise_()


def set_category_icon(action, svg, category):
    """Share scalable, theme-aware presentation between menu and toolbar icons."""
    path = res.find('img/svg_icons/' + svg)
    action.setIcon(QIcon(CategorySvgEngine(path, category)))
    action.setProperty('toolCategory', category)
    action.setProperty('toolIconSource', path)


def configure_main_toolbar(toolbar, window):
    """Keep action text/shortcuts/menu entries intact; hide only toolbar labels."""
    toolbar.setWindowTitle('Tools')
    toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
    toolbar.setIconSize(QSize(24, 24))
    # Move detection into the measurement/segmentation group, next to Analytics.
    actions = toolbar.actions()
    detection, analytics = window.actionDetect_object, window.actionAnalytics
    after_analytics = actions[actions.index(analytics) + 1]
    if after_analytics is not detection:
        toolbar.removeAction(detection)
        toolbar.insertAction(after_analytics, detection)
    if not hasattr(toolbar, '_category_theme'):
        toolbar._category_theme = _ToolbarTheme(toolbar)
    for attribute, (svg, category, title, description) in {**TOOL_SPECS, **MENU_SPECS}.items():
        action = getattr(window, attribute, None)
        if action is None:
            continue
        set_category_icon(action, svg, category)
        shortcut = action.shortcut().toString()
        suffix = f' ({escape(shortcut)})' if shortcut else ''
        action.setToolTip(f'<qt><b>{escape(title)}{suffix}</b><br>{escape(description)}</qt>')
        action.setStatusTip(description)
        button = toolbar.widgetForAction(action)
        if button is not None:
            button.setAccessibleName(title)
            button.setAccessibleDescription(description)
    if not hasattr(toolbar, '_section_headers'):
        toolbar._section_headers = _ToolbarHeaders(toolbar, window)
