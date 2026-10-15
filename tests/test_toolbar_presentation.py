"""Icon-only toolbar, action accessibility and scalable theme-aware SVG rendering."""
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

# Match the Windows application's native runtime startup order.
from main import DroneIrWindow
from PyQt6.QtCore import QRect, QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QIcon, QImage, QPalette, QPixmap
from PyQt6.QtWidgets import QApplication, QToolButton
from PyQt6.QtTest import QTest

import resources as res
from utils.toolbar import CategorySvgEngine, MENU_SPECS, TOOL_SECTIONS, TOOL_SPECS, category_color, configure_main_toolbar


def solid_pixel(image):
    pixels = [image.pixelColor(x, y) for y in range(image.height()) for x in range(image.width())]
    return max(pixels, key=lambda pixel: pixel.alpha())


class ToolbarPresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        palette = QPalette(self.app.palette())
        self.addCleanup(self.app.setPalette, palette)

    def window(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        return window

    def test_toolbar_is_icon_only_without_removing_action_text_or_menu_labels(self):
        window = self.window()
        self.assertEqual(window.toolBar.toolButtonStyle(), Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.assertEqual(window.toolBar.iconSize(), QSize(24, 24))
        tools = [action for action in window.toolBar.actions() if not action.isSeparator()]
        self.assertEqual(len(tools), len(TOOL_SPECS))
        for action in tools:
            self.assertTrue(action.text())
            self.assertTrue(action.toolTip().startswith('<qt><b>'))
            self.assertTrue(action.statusTip())
            self.assertFalse(action.icon().isNull())
            self.assertTrue(action.property('toolCategory'))
            button = window.toolBar.widgetForAction(action)
            self.assertEqual(button.toolButtonStyle(), Qt.ToolButtonStyle.ToolButtonIconOnly)
            self.assertTrue(button.accessibleName())
            self.assertTrue(button.accessibleDescription())
        self.assertIn(window.actionSave_Image, window.menuFile.actions())
        self.assertEqual(window.actionSave_Image.text(), 'Save Image')

    def test_smart_segmentation_uses_magic_and_matching_delete_badge(self):
        window = self.window()
        action = window.actionSmart_segmentation
        self.assertEqual(Path(action.property('toolIconSource')).name, 'magic.svg')
        actual = action.icon().pixmap(QSize(48, 48)).toImage()
        original = QIcon(res.find('img/svg_icons/magic.svg')).pixmap(QSize(48, 48)).toImage()
        self.assertEqual(actual.size(), original.size())
        for y in range(actual.height()):
            for x in range(actual.width()):
                self.assertEqual(actual.pixelColor(x, y).alpha(), original.pixelColor(x, y).alpha())
        namespace = {'s': 'http://www.w3.org/2000/svg'}
        badge = ET.parse(res.find('img/svg_icons/delete_segmentation.svg')).getroot()
        magic = ET.parse(res.find('img/svg_icons/magic.svg')).getroot()
        delete = ET.parse(res.find('img/svg_icons/delete.svg')).getroot()
        paths = [path.attrib['d'] for path in badge.findall('.//s:path', namespace)]
        self.assertEqual(paths, [magic.find('s:path', namespace).attrib['d'],
                                 delete.find('s:path', namespace).attrib['d']])
        self.assertEqual(badge.attrib['fill'], '#d32f2f')

    def test_category_colors_are_consistent_and_disabled_tools_are_neutral(self):
        window = self.window()
        for attribute, (_, category, _, _) in {**TOOL_SPECS, **MENU_SPECS}.items():
            icon = getattr(window, attribute).icon()
            color = solid_pixel(icon.pixmap(QSize(48, 48), QIcon.Mode.Normal).toImage())
            self.assertEqual(color, category_color(category))
            disabled = solid_pixel(icon.pixmap(QSize(48, 48), QIcon.Mode.Disabled).toImage())
            self.assertEqual(disabled, category_color(category, QIcon.Mode.Disabled))

    def test_existing_icon_changes_color_after_palette_change(self):
        icon = QIcon(CategorySvgEngine(res.find('img/svg_icons/magic.svg'), 'measurements'))
        colors = []
        for background in ('#ffffff', '#202124'):
            palette = QPalette(self.app.palette())
            palette.setColor(QPalette.ColorRole.Window, QColor(background))
            self.app.setPalette(palette)
            color = solid_pixel(icon.pixmap(QSize(32, 32)).toImage())
            self.assertEqual(color, category_color('measurements'))
            colors.append(color)
        self.assertNotEqual(*colors)

    def test_svg_renders_at_fractional_and_high_dpi_and_cache_is_bounded(self):
        engine = CategorySvgEngine(res.find('img/svg_icons/magic.svg'), 'measurements')
        icon = QIcon(engine)
        for scale in (1., 1.25, 2., 3.):
            image = icon.pixmap(QSize(24, 24), scale)
            self.assertEqual(image.size(), QSize(round(24 * scale), round(24 * scale)))
            self.assertEqual(image.devicePixelRatioF(), scale)
            self.assertEqual(solid_pixel(image.toImage()), category_color('measurements'))
        for width in range(20, 50):
            engine.pixmap(QSize(width, width), QIcon.Mode.Normal, QIcon.State.Off)
        self.assertLessEqual(len(engine._pixmaps), 12)
        clone = engine.clone()
        self.assertFalse(clone.isNull())
        self.assertEqual(clone.path, engine.path)
        self.assertEqual(clone.category, engine.category)

    def test_scaled_pixmap_supports_both_qt_size_conventions(self):
        engine = CategorySvgEngine(res.find('img/svg_icons/magic.svg'), 'measurements')
        for physical_size, size in [(True, QSize(48, 48)), (False, QSize(24, 24))]:
            with patch('utils.toolbar._SCALED_SIZE_IS_PHYSICAL', physical_size):
                pixmap = engine.scaledPixmap(size, QIcon.Mode.Normal, QIcon.State.Off, 2.)
                self.assertEqual(pixmap.size(), QSize(48, 48))
                self.assertEqual(pixmap.devicePixelRatioF(), 2.)

    def test_toolbar_background_follows_light_and_dark_palettes(self):
        window = self.window()
        window.resize(1380, 820)
        window.show()
        for background in ('#f5f6f7', '#25282d'):
            palette = QPalette(self.app.palette())
            palette.setColor(QPalette.ColorRole.Window, QColor(background))
            self.app.setPalette(palette)
            self.app.processEvents()
            pixels = window.toolBar.grab().toImage()
            self.assertEqual(pixels.pixelColor(pixels.width() - 8, pixels.height() // 2), QColor(background))

    def test_reconfiguration_preserves_action_order_checked_state_and_connections(self):
        window = self.window()
        actions = window.toolBar.actions()
        window.actionPolyline_meas.setEnabled(True)
        window.actionPolygon_meas.setEnabled(True)
        configure_main_toolbar(window.toolBar, window)
        self.assertEqual(window.toolBar.actions(), actions)
        window.actionPolyline_meas.trigger()
        self.assertTrue(window.actionPolyline_meas.isChecked())
        self.assertTrue(window.viewer.polyline_meas)
        window.actionPolygon_meas.trigger()
        self.assertFalse(window.actionPolyline_meas.isChecked())
        self.assertTrue(window.actionPolygon_meas.isChecked())
        self.assertTrue(window.viewer.polygon_meas)

    def test_themes_preserve_compact_toolbar_and_unrelated_annotation_icons(self):
        window = self.window()
        original = window.pushButton_delete_area.icon().pixmap(QSize(32, 32)).toImage()
        for mode in ('custom_qss', 'fusion', 'qt_default'):
            window._apply_style_selection(mode)
            self.assertEqual(window.toolBar.toolButtonStyle(), Qt.ToolButtonStyle.ToolButtonIconOnly)
            self.assertFalse(window.actionSmart_segmentation.icon().isNull())
        self.assertEqual(original, window.pushButton_delete_area.icon().pixmap(QSize(32, 32)).toImage())

    def test_requested_sections_colors_and_object_detection_position(self):
        window = self.window()
        tools = [action for action in window.toolBar.actions() if not action.isSeparator()]
        expected = [getattr(window, attribute) for _, attributes in TOOL_SECTIONS for attribute in attributes]
        self.assertEqual(tools, expected)
        for action in (window.actionAnalytics, window.actionDetect_object):
            self.assertEqual(action.property('toolCategory'), 'measurements')
        for action in (window.action3D_temperature, window.actionFind_maxima):
            self.assertEqual(action.property('toolCategory'), 'creation')
        self.assertIs(tools[tools.index(window.actionAnalytics) + 1], window.actionDetect_object)
        self.assertIs(window.toolBar.actions()[window.toolBar.actions().index(window.actionDetect_object) + 1],
                      next(action for action in window.toolBar.actions()[window.toolBar.actions().index(window.actionDetect_object) + 1:]
                           if action.isSeparator()))

    def test_headers_follow_action_geometry_after_resizing_and_theme_changes(self):
        window = self.window()
        window.resize(1380, 820)
        window.show()
        self.app.processEvents()
        headers = window.toolBar._section_headers
        self.assertEqual([title for title, _, _ in headers.groups],
                         ['Load files', 'Segmentation', 'Advanced', 'Data', 'Export results'])
        for width in (1380, 1600):
            window.resize(width, 820)
            for _ in range(3):
                self.app.processEvents()
            for title, label, actions in headers.groups:
                self.assertTrue(label.isVisible(), title)
                self.assertEqual(label.text(), title)
                buttons = [window.toolBar.widgetForAction(action) for action in actions]
                bounds = QRect(buttons[0].geometry())
                for button in buttons[1:]:
                    bounds = bounds.united(button.geometry())
                self.assertEqual(label.geometry().center().x(), bounds.center().x())
                self.assertLess(label.geometry().bottom(), bounds.top())
        headers_count = len(headers.groups)
        configure_main_toolbar(window.toolBar, window)
        self.assertEqual(len(window.toolBar._section_headers.groups), headers_count)
        # Keep native overflow usable when a small window cannot fit every tool.
        window.toolBar.setFixedWidth(560)
        for _ in range(5):
            self.app.processEvents()
        visible = [window.toolBar.widgetForAction(action) for action in window.toolBar.actions()
                   if not action.isSeparator() and window.toolBar.widgetForAction(action).isVisible()]
        self.assertLess(len(visible), len(TOOL_SPECS))
        extensions = [button for button in window.toolBar.findChildren(QToolButton)
                      if button.defaultAction() is None and button.isVisible()]
        self.assertTrue(extensions)
        self.assertGreater(extensions[0].geometry().top(), 17)
        # Depending on docking/style, Qt uses a popup menu or extra tool rows.
        # Close a possible modal menu without choosing or triggering a tool.
        def close_popup():
            popup = self.app.activePopupWidget()
            if popup is not None:
                popup.close()
        QTimer.singleShot(150, close_popup)
        QTest.mouseClick(extensions[0], Qt.MouseButton.LeftButton)
        for _ in range(5):
            self.app.processEvents()
        menu = window.toolBar._section_headers.overflow_menu
        self.assertIn(window.actionSave_Image, menu.actions())
        self.assertIs(self.app.activePopupWidget(), menu)
        close_popup()

    def test_dedicated_project_export_and_settings_icons_are_used(self):
        window = self.window()
        expected = {
            'actionSave_project': 'save_project.svg',
            'actionSave_project_as': 'save_project_as.svg',
            'actionProcess_all': 'batch_export.svg',
            'actionOptions': 'settings.svg',
            'actionFlight_map': 'flight_data.svg',
        }
        for attribute, filename in expected.items():
            action = getattr(window, attribute)
            self.assertEqual(Path(action.property('toolIconSource')).name, filename)
            self.assertFalse(action.icon().isNull())
        self.assertIn(window.actionOptions, window.menuSettings.actions())
        self.assertIn(window.actionSave_project, window.menuFile.actions())
        self.assertIn(window.actionSave_project_as, window.menuFile.actions())
        self.assertEqual(window.actionSave_project.shortcut().toString(), 'Ctrl+S')
        self.assertEqual(window.actionSave_project_as.shortcut().toString(), 'Ctrl+Shift+S')

    def test_animation_icon_matches_export_colors_across_themes_and_reconfiguration(self):
        window = self.window()
        self.assertIn(window.actionCreate_anim, window.menuFile.actions())
        for background in ('#ffffff', '#202124'):
            palette = QPalette(self.app.palette())
            palette.setColor(QPalette.ColorRole.Window, QColor(background))
            self.app.setPalette(palette)
            window.add_all_icons()  # Must not overwrite the tinted icon with a plain SVG.
            for attribute in ('actionCreate_anim', 'actionSave_Image', 'actionProcess_all',
                              'actionCreate_Report', 'actionSave_project', 'actionSave_project_as'):
                action = getattr(window, attribute)
                color = solid_pixel(action.icon().pixmap(QSize(48, 48), QIcon.Mode.Normal).toImage())
                self.assertEqual(color, category_color('files'), attribute)
                self.assertEqual(action.property('toolCategory'), 'files')

    def test_flight_data_toolbar_section_replaces_menu_and_keeps_map_connection(self):
        window = self.window()
        self.assertFalse(hasattr(window, 'menuFlight_Data'))
        self.assertNotIn('Flight Data', [action.text() for action in window.menubar.actions()])
        action = window.actionFlight_map
        self.assertEqual(action.text(), 'Flight data')
        self.assertFalse(action.isEnabled())
        self.assertEqual(window.toolBar.widgetForAction(action).accessibleName(), 'Flight data')
        actions = window.toolBar.actions()
        self.assertTrue(actions[actions.index(action) - 1].isSeparator())
        self.assertTrue(actions[actions.index(action) + 1].isSeparator())
        group = next(group for group in window.toolBar._section_headers.groups if group[0] == 'Data')
        self.assertEqual(group[2], [action])
        # Re-theming changes presentation, never connections or map content.
        configure_main_toolbar(window.toolBar, window)
        window.images = [SimpleNamespace(gps_latlon=(50.85, 4.35), path='DJI_0001_T.JPG')]
        try:
            action.setEnabled(True)
            with patch('gui.dialogs.MapDialog') as dialog:
                action.trigger()
            dialog.assert_called_once_with(window, images=window.images,
                                           initial_index=window.active_image)
            dialog.return_value.exec.assert_called_once_with()
        finally:
            window.images = []

    def test_flight_data_enabled_after_import_and_disabled_after_reset(self):
        window = self.window()
        window.viewer.setPhoto(self.visible_picture(window))
        window.load_folder_phase2(skip_update_list=True)
        self.assertTrue(window.actionFlight_map.isEnabled())
        window.full_reset()
        self.assertFalse(window.actionFlight_map.isEnabled())

    def test_flight_data_dialog_uses_updated_title_and_icon(self):
        from gui.dialogs import MapDialog
        # Test the shell without launching a web renderer or fetching map tiles.
        with patch('gui.flight_data_dialog.QWebEngineView', None):
            dialog = MapDialog()
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.windowTitle(), 'Flight data')
        self.assertFalse(dialog.windowIcon().isNull())

    def visible_picture(self, window):
        import numpy as np
        from tools.core import OrthoProcessedIm
        image = OrthoProcessedIm('synthetic-ir.png', '', np.ones((30, 40), np.float32))
        window.images, window.work_image = [image], image
        window.is_ortho_mode = True
        picture = QPixmap(40, 30)
        picture.fill(QColor('#b1bbcc'))
        return picture

    def test_save_and_reset_follow_session_and_viewer_state(self):
        window = self.window()
        self.assertFalse(window.actionSave_Image.isEnabled())
        self.assertFalse(window.actionReset_all.isEnabled())
        picture = self.visible_picture(window)
        window._sync_current_image_capabilities()
        self.assertFalse(window.actionSave_Image.isEnabled())
        self.assertTrue(window.actionReset_all.isEnabled())
        window.viewer.setPhoto(picture)
        self.assertTrue(window.actionSave_Image.isEnabled())
        self.assertTrue(window.actionReset_all.isEnabled())
        window.viewer.setPhoto()
        self.assertFalse(window.actionSave_Image.isEnabled())
        self.assertTrue(window.actionReset_all.isEnabled())
        window.full_reset()
        self.assertFalse(window.actionSave_Image.isEnabled())
        self.assertFalse(window.actionReset_all.isEnabled())

    def test_first_import_busy_snapshot_cannot_keep_save_or_reset_disabled(self):
        window = self.window()
        picture = self.visible_picture(window)
        window._set_processing_busy(True)  # Both actions are initially disabled.
        window.load_folder_phase2(skip_update_list=True)
        window.viewer.setPhoto(picture)
        self.assertFalse(window.actionSave_Image.isEnabled())
        self.assertFalse(window.actionReset_all.isEnabled())
        window._set_processing_busy(False)
        self.assertTrue(window.actionSave_Image.isEnabled())
        self.assertTrue(window.actionReset_all.isEnabled())
        window._set_processing_busy(True)
        window._thermal_preview_failed(window.work_image, RuntimeError('Synthetic preview failure'))
        self.assertTrue(window.actionSave_Image.isEnabled())
        self.assertTrue(window.actionReset_all.isEnabled())

    def test_dual_view_busy_and_project_restore_state_are_resynchronized(self):
        window = self.window()
        picture = self.visible_picture(window)
        window.tab_2.setEnabled(True)
        window.tabWidget.setCurrentIndex(1)
        window.dual_viewer.load_images_from_pixmaps(picture, picture)
        self.assertTrue(window.actionSave_Image.isEnabled())
        window.project.restoring = True
        window.project.refresh()
        self.assertFalse(window.actionSave_Image.isEnabled())
        self.assertFalse(window.actionReset_all.isEnabled())
        window.project.restoring = False
        window.project.refresh()
        self.assertTrue(window.actionSave_Image.isEnabled())
        self.assertTrue(window.actionReset_all.isEnabled())
        window.full_reset()
        self.assertFalse(window.dual_viewer.has_images())
        self.assertFalse(window.actionSave_Image.isEnabled())
        self.assertFalse(window.actionReset_all.isEnabled())

    def test_reset_action_keeps_unsaved_session_guard(self):
        window = self.window()
        window.viewer.setPhoto(self.visible_picture(window))
        with patch.object(window.project, 'confirm_discard', return_value=False) as guard:
            window.actionReset_all.trigger()
            guard.assert_called_once()
        self.assertTrue(window.viewer.has_photo())
        with patch.object(window.project, 'confirm_discard', return_value=True) as guard:
            window.actionReset_all.trigger()
            guard.assert_called_once()
        self.assertFalse(window.viewer.has_photo())
        self.assertFalse(window.actionReset_all.isEnabled())

    def test_visible_picture_without_metadata_can_be_saved_from_toolbar(self):
        window = self.window()
        window.checkBox_legend.setChecked(False)
        picture = QPixmap(40, 30)
        picture.fill(QColor('#b1bbcc'))
        window.viewer.setPhoto(picture)
        self.assertTrue(window.actionSave_Image.isEnabled())
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'view.png'))
            with patch('main.QFileDialog.getSaveFileName', return_value=(path, 'PNG image (*.png)')):
                window.show()
                for _ in range(3):
                    self.app.processEvents()
                QTest.mouseClick(window.toolBar.widgetForAction(window.actionSave_Image), Qt.MouseButton.LeftButton)
            pixels = QImage(path)
            self.assertFalse(pixels.isNull())
            self.assertEqual(pixels.size(), picture.size())
            self.assertEqual(pixels.pixelColor(20, 15), QColor('#b1bbcc'))


if __name__ == '__main__':
    unittest.main()
