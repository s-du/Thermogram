"""Loading guidance stays discoverable without occupying the main dialog."""
from unittest.mock import patch

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLabel

from test_polyline_measurements import QtTests
from gui.import_dialog import ImportSourceDialog, FolderImportDialog
from tools.import_catalog import ScanResult
from main import DroneIrWindow
from gui.project_ui import LocateSourcesDialog
from utils.ui import InfoTipButton


class LoadingTipsTests(QtTests):
    def test_info_tip_uses_svg_and_supports_click_and_keyboard(self):
        button = InfoTipButton('Details <unchanged> & safe', name='Import help')
        self.addCleanup(button.close)
        self.assertFalse(button.icon().isNull())
        self.assertEqual(button.focusPolicy(), Qt.FocusPolicy.StrongFocus)
        self.assertEqual(button.accessibleName(), 'Import help')
        self.assertIn('&lt;unchanged&gt; &amp; safe', button.toolTip())
        with patch('utils.ui.QToolTip.showText') as show:
            button.click()
            show.assert_called_once()
            self.assertEqual(show.call_args.args[1], button.toolTip())
            button.show()
            button.setFocus()
            QTest.keyClick(button, Qt.Key.Key_Space)
            self.assertEqual(show.call_count, 2)

    def test_source_dialog_moves_detailed_guidance_into_tips(self):
        dialog = ImportSourceDialog()
        self.addCleanup(dialog.close)
        tips = dialog.findChildren(InfoTipButton)
        all_help = '\n'.join(tip.accessibleDescription() for tip in tips)
        labels = '\n'.join(label.text() for label in dialog.findChildren(QLabel))
        self.assertIn('ambiguous matches are never guessed', all_help)
        self.assertIn('_Z suffixes', all_help)
        self.assertIn('not moved, renamed or modified', all_help)
        self.assertNotIn('ambiguous matches', labels)
        self.assertNotIn('Keep IR, wide and zoom companions', labels)
        dialog.folder.setText('D:/photos/flight & source')
        self.assertEqual(dialog.project_hint.text(), 'Outputs: new Thermogram folder')
        self.assertIn('D:/photos/flight &amp; source', dialog.outputs_info.toolTip())
        self.assertEqual(dialog.project_hint.toolTip(), dialog.outputs_info.toolTip())
        self.assertTrue(dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled())
        dialog.organized.setChecked(True)
        self.assertEqual(dialog.pages.currentIndex(), 1)

    def test_review_keeps_selection_and_correction_details_in_info_tips(self):
        dialog = FolderImportDialog('photos', scan_result=ScanResult('photos', [], 0))
        self.addCleanup(dialog.close)
        self.assertIn('Ctrl/Shift or drag', dialog.review_info.accessibleDescription())
        self.assertIn('cannot form a thermal project', dialog.review_info.accessibleDescription())
        self.assertEqual(dialog.rgb_correction.text(), 'Correct RGB lens distortion')
        self.assertIn('keeps source dimensions', dialog.rgb_correction.toolTip())
        labels = '\n'.join(label.text() for label in dialog.findChildren(QLabel))
        self.assertNotIn('One card is one thermal capture', labels)
        self.assertNotIn('Ctrl/Shift or drag', labels)
        self.assertNotIn('Pairing uses', labels)
        self.assertIn('consecutive RGB', dialog.pairing_info.accessibleDescription())
        self.assertIn('0 JPEG files', dialog.status.text())

    def test_project_source_locator_has_short_prompt_and_detailed_tip(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        dialog = LocateSourcesDialog({'missing.jpg': 'thermal'}, window.project)
        self.addCleanup(dialog.close)
        labels = '\n'.join(label.text() for label in dialog.findChildren(QLabel))
        self.assertIn('Locate the missing source photos.', labels)
        self.assertNotIn('Your current session stays open', labels)
        self.assertIn('Your current session stays open', dialog.sources_info.accessibleDescription())
        self.assertIn('duplicate filenames', dialog.sources_info.accessibleDescription())
