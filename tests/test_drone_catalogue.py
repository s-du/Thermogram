"""Catalogue and processing share defaults; inspection never changes a session."""
from contextlib import closing
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
from PyQt6.QtWidgets import QLabel

from test_polyline_measurements import QtTests, SAMPLE
from test_import_catalog import capture, photo
from main import DroneIrWindow
from gui.import_dialog import FolderImportDialog
from gui.drone_catalogue_dialog import DroneCatalogueDialog, local_details, calibration_details
from tools.drone_catalogue import DRONES, AlignmentDefaults, drone_entry
from tools.core import CameraUndistorter, DroneModel, ProcessedIm
from tools.import_catalog import ScanResult, build_processed_images, NATIVE_IR
from tools import project_store as store


class DroneCatalogueTests(QtTests):
    def dialog(self, **kwargs):
        dialog = DroneCatalogueDialog(**kwargs)
        self.addCleanup(dialog.close)
        return dialog

    def test_catalogue_alignment_defaults_match_every_processing_model(self):
        for entry in DRONES:
            with self.subTest(model=entry.model):
                model = DroneModel(entry.model)
                self.assertEqual(AlignmentDefaults(model.zoom, model.x_offset, model.y_offset,
                                                   model.lens_deformation), entry.alignment)
                key = entry.label
                self.assertEqual(entry.native_ir, NATIVE_IR[key])
                self.assertEqual(Path(model.ir_xml_path).name, Path(entry.ir_xml).name)
                self.assertEqual(Path(model.rgb_xml_path).name, Path(entry.rgb_xml).name)
                self.assertEqual(local_details(entry)['reference'], model.alignment_reference_size)
        self.assertIs(drone_entry('M2EA'), DRONES[0])
        self.assertIs(drone_entry('M5TS'), drone_entry('M5T'))
        with self.assertRaises(ValueError):
            drone_entry('Unknown')

    def test_m5t_new_image_defaults_and_resolution_scaled_offsets(self):
        stacks = []
        for index, size in enumerate(((4096, 3072), (8192, 6144))):
            stack = capture(f'a/DJI_000{index}_T.JPG', model='M5T')
            stack.rgb = photo(f'a/DJI_000{index}_W.JPG', model='M5T', role='RGB', size=size)
            stacks.append(stack)
        with patch('tools.core.read_dji_image', side_effect=AssertionError('SDK must be lazy')):
            images = build_processed_images(stacks, 'unused-cache')
        for image, factor in zip(images, (1, 2)):
            self.assertEqual(image.zoom, 2.37590)
            self.assertEqual(image.x_offset, -3.31 * factor)
            self.assertEqual(image.y_offset, 18 * factor)
            self.assertEqual(image.lens_deformation, .0075)
            self.assertFalse(image.correct_rgb_distortion)
            self.assertFalse(image.has_data)

    def test_rgb_correction_is_unchecked_for_every_camera_on_import(self):
        for entry in DRONES:
            with self.subTest(model=entry.label):
                stack = capture(model=entry.label)
                dialog = FolderImportDialog('a', scan_result=ScanResult('a', [stack], 2))
                try:
                    self.assertTrue(dialog.rgb_correction.isEnabled())
                    self.assertFalse(dialog.rgb_correction.isChecked())
                finally:
                    dialog.close()

    def test_catalogue_header_only_cached_and_read_only(self):
        with patch('tools.core.read_dji_image', side_effect=AssertionError('SDK')), \
             patch('tools.core.cv_read_all_path', side_effect=AssertionError('Image decode')), \
             patch('gui.drone_catalogue_dialog.local_details', wraps=local_details) as read:
            dialog = self.dialog(initial_model='M5T')
            self.assertEqual(read.call_count, 1)
            dialog.models.setCurrentRow(0)
            dialog.models.setCurrentRow(5)
            self.assertEqual(read.call_count, 2)

    def test_local_details_do_not_decode_rgb_and_missing_calibration_is_graceful(self):
        with patch.object(Image.Image, 'load', side_effect=AssertionError('Image decode')):
            local = local_details(drone_entry('M5TS'))
        self.assertEqual(local['reference'], (4096, 3072))
        self.assertEqual(local['ir']['size'], (1280, 1024))
        self.assertIn('fx ', dict(local['ir']['rows'])['Focal length in pixels'])
        missing = calibration_details('other/nonexistent_calibration.xml')
        self.assertIsNone(missing['size'])
        self.assertIn('Unavailable', dict(missing['rows'])['Status'])
        with patch('gui.drone_catalogue_dialog.Image.open', side_effect=FileNotFoundError):
            fallback = local_details(drone_entry('M5T'))
        self.assertEqual(fallback['reference'], fallback['rgb']['size'])
        self.assertIn('fallback', fallback['reference_note'])

    def test_catalogue_covers_wide_scope_sources_and_unverified_hardware(self):
        dialog = self.dialog(initial_model='M5TS')
        self.assertEqual(dialog.models.count(), 6)
        self.assertEqual(dialog.current_entry.model, 'M5T')
        self.assertIn('wide camera only', dialog.scope.text())
        self.assertIn('not the zoom', dialog.scope.text())
        self.assertEqual(dialog.tabs.count(), 3)
        labels = '\n'.join(label.text() for label in dialog.findChildren(QLabel))
        for value in ('2.37590', '-3.31 px', '+18.00 px', '+0.0075', '4096 × 3072', 'not verified'):
            self.assertIn(value, labels)
        dialog.models.setCurrentRow(2)
        self.app.processEvents()
        labels = '\n'.join(label.text() for label in dialog.findChildren(QLabel))
        self.assertIn('12 MP', labels)
        self.assertIn('https://enterprise.dji.com/matrice-30/specs', labels)

    def test_settings_action_available_without_dataset_and_preserves_selection(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        self.assertIn(window.actionDrone_catalogue, window.menuSettings.actions())
        self.assertTrue(window.actionDrone_catalogue.isEnabled())
        with patch('gui.drone_catalogue_dialog.DroneCatalogueDialog') as dialog:
            window.actionDrone_catalogue.trigger()
            dialog.assert_called_once_with(parent=window, initial_model=None)
            dialog.return_value.exec.assert_called_once()
        model = DroneModel('M5TS')
        window.work_image = ProcessedIm(SAMPLE, '', '', None, model, delayed_compute=True)
        with patch('gui.drone_catalogue_dialog.DroneCatalogueDialog') as dialog, \
             patch.object(window.project, 'mark_dirty') as dirty:
            window.open_drone_catalogue()
            dialog.assert_called_once_with(parent=window, initial_model='M5TS')
            dirty.assert_not_called()
        self.assertEqual(window.work_image.lens_deformation, .0075)

    def test_saved_m5t_alignment_remains_authoritative(self):
        model = DroneModel('M5T')
        image = ProcessedIm(SAMPLE, '', '', CameraUndistorter(model.ir_xml_path), model,
                            delayed_compute=True, zoom=2.36, x_offset=2.8, y_offset=24.6,
                            lens_deformation=0, correct_rgb_distortion=True)
        image.tmin_shown, image.tmax_shown = 0., 5.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'saved-project.tgp')
            snapshot = store.snapshot_images([image], path)
            store.write_project(path, snapshot)
            with closing(store.read_project(path)) as contents:
                matrix = np.ones((120, 160), np.float32)
                with patch('tools.core.extract_raw_data', return_value=(matrix, matrix)), \
                     patch('tools.core.extract_exif', return_value={}):
                    images = store.prepare_images(contents, path)
                self.addCleanup(images[0].processing_cache.close)
                loaded = images[0]
                self.assertEqual((loaded.zoom, loaded.x_offset, loaded.y_offset, loaded.lens_deformation),
                                 (2.36, 2.8, 24.6, 0))
                self.assertTrue(loaded.correct_rgb_distortion)
