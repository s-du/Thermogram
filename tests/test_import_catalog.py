import os
import sys
import tempfile
import time
import types
import unittest
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
logger = types.ModuleType('utils.logger')
for name in ('info', 'error', 'debug', 'warning'):
    setattr(logger, name, lambda *_args, **_kwargs: None)
sys.modules.setdefault('utils.logger', logger)

from PyQt6.QtCore import QPoint, Qt, QTimer, QSignalBlocker
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QMessageBox
from PyQt6 import sip

from gui.import_dialog import FolderImportDialog, FolderScanWorker, ImportBuildWorker, ImportSourceDialog, StackThumbnailWorker
from main import DroneIrWindow
from tools import thermal_tools as tt
from tools.core import ProcessedIm, read_dji_image
from tools.import_catalog import (ImportCapture, ImportSources, NATIVE_IR, PhotoFile, ScanResult, build_processed_images,
    canonical_model, compact_image_metadata, image_summary_rows, ir_resolution_tag, pair_captures,
    filename_identity, jpeg_metadata_header, read_photo_header, rgb_resolution_tag, scan_folder, scan_sources)
from utils.picture_navigation import METADATA_ROLE, PictureNavigationWidget


RUNTIME = Path(__file__).parent / '_runtime'


def photo(path, model='M3T', role='IR', size=None, **kwargs):
    return PhotoFile(str(path), relative_path=Path(path).name, model=model, role=role,
                     size=size or (NATIVE_IR.get(model, (640, 512)) if role == 'IR' else (4000, 3000)),
                     capture_key=Path(path).stem.rsplit('_', 1)[0].casefold(), **kwargs)


def capture(path='flight/DJI_0001_T.JPG', model='M3T', rgb=True, zoom=False, **kwargs):
    ir = photo(path, model, **kwargs)
    wide = photo(str(path).replace('_T.', '_W.'), model, 'RGB') if rgb else None
    tele = (photo(str(path).replace('_T.', '_Z.'), model, 'Zoom', size=(8000, 6000)),) if zoom else ()
    return ImportCapture(ir, wide, tele)


def write_photo(path, model='M3T', size=(640, 512), date='2026:10:01 12:34:56'):
    exif = Image.Exif()
    exif[272], exif[306] = model, date
    Image.new('RGB', size, '#50788c').save(path, exif=exif)


def mock_source_dialog(folder, accepted=True, organized=False):
    dialog = Mock()
    dialog.exec.return_value = QDialog.DialogCode.Accepted if accepted else QDialog.DialogCode.Rejected
    dialog.sources.return_value = ImportSources('organized', ir_folder=folder, rgb_folder='rgb') if organized else ImportSources(folder=folder)
    return patch('main.ImportSourceDialog', return_value=dialog)


class CatalogTests(unittest.TestCase):
    def test_aliases_and_resolution_tags_are_camera_specific(self):
        self.assertEqual(canonical_model('MAVIC2-ENTERPRISE-ADVANCED'), 'M2EA')
        self.assertEqual(canonical_model('M5TS'), 'M5T')
        self.assertEqual(canonical_model('DJI Matrice 30T'), 'M30T')
        for model, size in NATIVE_IR.items():
            self.assertEqual(ir_resolution_tag(model, size), 'IR standard')
            double = tuple(2 * value for value in size)
            if model != 'M2EA':
                self.assertEqual(ir_resolution_tag(model, double), 'IR UHD')
                self.assertTrue(capture(model=model, size=double).importable)
            else:
                self.assertFalse(capture(model=model, size=double).importable)
        self.assertEqual(rgb_resolution_tag((4096, 3072)), 'RGB 4K')
        self.assertEqual(rgb_resolution_tag((8064, 6048)), 'RGB 8K')
        self.assertEqual(rgb_resolution_tag((1600, 1200)), 'RGB 1600×1200')

    def test_missing_companions_never_shift_sorted_pairing(self):
        files = [photo('a/DJI_0001_T.JPG'), photo('a/DJI_0002_T.JPG'),
                 photo('a/DJI_0002_W.JPG', role='RGB'), photo('a/DJI_0002_Z.JPG', role='Zoom')]
        result = pair_captures(files)
        self.assertIsNone(result[0].rgb)
        self.assertEqual(result[1].stack_tag, 'IR + RGB + Zoom')
        self.assertEqual(result[1].rgb.path, files[2].path)

    def test_pairing_is_independent_of_file_order(self):
        files = [photo('a/DJI_0001_T.JPG'), photo('a/DJI_0001_W.JPG', role='RGB'),
                 photo('a/DJI_0001_Z.JPG', role='Zoom')]
        self.assertEqual(pair_captures(files)[0].metadata(), pair_captures(files[::-1])[0].metadata())

    def test_capture_identifiers_do_not_cross_models_or_subfolders(self):
        files = [photo('a/DJI_0001_T.JPG'), photo('b/DJI_0001_W.JPG', role='RGB'),
                 photo('a/DJI_0001_W.JPG', model='M5T', role='RGB')]
        result = pair_captures(files)
        self.assertEqual(len(result), 3)
        self.assertIsNone(next(item for item in result if item.ir).rgb)

    def test_ambiguous_companions_are_shown_but_not_guessed(self):
        files = [photo('a/DJI_0001_T.JPG'), photo('a/DJI_0001_W.JPG', role='RGB'),
                 photo('a/DJI_0001_RGB.JPG', role='RGB')]
        result = pair_captures(files)
        self.assertEqual(len(result), 3)
        thermal = next(item for item in result if item.ir)
        self.assertIsNone(thermal.rgb)
        self.assertIn('Ambiguous', thermal.warnings[0])

    def test_conflicting_aircraft_or_capture_times_are_not_paired(self):
        for kwargs in ({'serial': 'different'}, {'capture_time': '2026-10-01T12:36:00'}):
            files = [photo('a/DJI_0001_T.JPG', serial='aircraft', capture_time='2026-10-01T12:34:56'),
                     photo('a/DJI_0001_W.JPG', role='RGB', **kwargs)]
            result = pair_captures(files)
            self.assertEqual(len(result), 2)
            self.assertIsNone(next(item for item in result if item.ir).rgb)

    def test_small_capture_time_rounding_does_not_split_valid_stack(self):
        files = [photo('a/DJI_0001_T.JPG', capture_time='2026-10-01T12:34:56'),
                 photo('a/DJI_0001_W.JPG', role='RGB', capture_time='2026-10-01T12:34:57')]
        self.assertEqual(pair_captures(files)[0].stack_tag, 'IR + RGB')

    def test_screenshot_capture_0005_timestamp_difference_yields_five_complete_stacks(self):
        files = []
        stamps = {1: '20261006073638', 3: '20261006073736', 4: '20261006073836',
                  5: '20261006073848', 6: '20261006073857'}
        for number, stamp in stamps.items():
            for role, suffix in (('IR', 'T'), ('RGB', 'W'), ('Zoom', 'Z')):
                timestamp = '20261006073847' if number == 5 and role == 'RGB' else stamp
                files.append(photo(f'flight/DJI_{timestamp}_{number:04d}_{suffix}.JPG', model='M5T', role=role,
                                   size=(2560, 2048) if role == 'IR' else (4032, 3024)))
        result = pair_captures(files)
        self.assertEqual(len(result), 5)
        self.assertTrue(all(item.stack_tag == 'IR + RGB + Zoom' for item in result))
        fifth = next(item for item in result if '_0005_T' in item.path)
        self.assertTrue(fifth.rgb.path.endswith('20261006073847_0005_W.JPG'))
        self.assertEqual(fifth.pairing_method, 'Capture number')
        self.assertEqual([item.metadata() for item in result], [item.metadata() for item in pair_captures(files[::-1])])

    def test_filename_identity_old_new_suffixes_case_and_counter_normalization(self):
        for name in ('DJI_20261006073847_0005_W.JPG', 'DJI_20261006073848_0005_T.JPG',
                     'dji_0005_v.jpeg', 'DJI_00005_Z2.jpg'):
            self.assertEqual(filename_identity(name)[0], 'dji_5')
        self.assertEqual(filename_identity('DJI_20261006073848_0005_T.JPG')[2], '2026-10-06T07:38:48')
        self.assertEqual(filename_identity('Roof_A_IR.jpg')[0], 'roof_a')

    def test_mixed_screenshot_m2ea_per_file_numbers_form_two_stacks(self):
        files = [photo('flight/DJI_20230707093832_0022_T.JPG'),
                 photo('flight/DJI_20230707093832_0022_W.JPG', role='RGB'),
                 photo('flight/DJI_20230707093837_0023_T.JPG'),
                 photo('flight/DJI_20230707093837_0023_W.JPG', role='RGB')]
        for wide, thermal, stamp in ((212, 213, '2023-02-15T07:39:33'),
                                     (214, 215, '2023-02-15T07:39:40')):
            files.extend([photo(f'flight/DJI_{wide:04d}_W.JPG', 'M2EA', 'RGB',
                                size=(8000, 6000), capture_time=stamp),
                          photo(f'flight/DJI_{thermal:04d}_T.JPG', 'M2EA', capture_time=stamp)])
        result = pair_captures(files)
        self.assertEqual(len(result), 4)
        self.assertTrue(all(item.stack_tag == 'IR + RGB' for item in result))
        m2ea = [item for item in result if item.model == 'M2EA']
        self.assertEqual([Path(item.rgb_path).stem for item in m2ea], ['DJI_0212_W', 'DJI_0214_W'])
        self.assertTrue(all(item.pairing_method == 'M2EA consecutive counters' for item in m2ea))
        self.assertTrue(all(item.resolution_tags == ('RGB 8K', 'IR standard') for item in m2ea))
        self.assertEqual([item.metadata() for item in result],
                         [item.metadata() for item in pair_captures(files[::-1])])
        self.assertIn(('Pairing', 'M2EA consecutive counters'), image_summary_rows(m2ea[0]))

    def test_m2ea_single_consecutive_pair_allows_capture_time_rounding_and_v_suffix(self):
        for suffix in ('W', 'v'):
            files = [photo('a/DJI_0213_T.JPG', 'M2EA', capture_time='2023-02-15T07:39:34'),
                     photo(f'a/dji_00212_{suffix}.jpeg', 'M2EA', 'RGB', capture_time='2023-02-15T07:39:33')]
            with self.subTest(suffix=suffix):
                self.assertEqual(pair_captures(files)[0].stack_tag, 'IR + RGB')

    def test_m2ea_shared_counter_matches_take_priority_over_consecutive_counters(self):
        stamp = '2023-02-15T07:39:33'
        files = [photo('a/DJI_0212_W.JPG', 'M2EA', 'RGB', capture_time=stamp),
                 photo('a/DJI_0212_T.JPG', 'M2EA', capture_time=stamp),
                 photo('a/DJI_0213_T.JPG', 'M2EA', capture_time=stamp)]
        result = pair_captures(files)
        shared = next(item for item in result if item.path.endswith('0212_T.JPG'))
        self.assertEqual(shared.pairing_method, 'Capture number')
        self.assertTrue(shared.rgb)
        self.assertIsNone(next(item for item in result if item.path.endswith('0213_T.JPG')).rgb)
        # A failed stronger match must not be redirected to another capture.
        files[0].serial, files[1].serial, files[2].serial = 'one', 'two', 'one'
        self.assertTrue(all(item.rgb is None for item in pair_captures(files) if item.ir))

    def test_m2ea_consecutive_pair_never_displaces_rgb_already_matched_to_target(self):
        stamp = '2023-02-15T07:39:33'
        files = [photo('a/DJI_0213_T.JPG', 'M2EA', capture_time=stamp),
                 photo('a/DJI_0213_W.JPG', 'M2EA', 'RGB', capture_time=stamp),
                 photo('a/DJI_0212_W.JPG', 'M2EA', 'RGB', capture_time=stamp)]
        result = pair_captures(files)
        self.assertEqual(len(result), 2)
        self.assertTrue(next(item for item in result if item.ir).rgb_path.endswith('0213_W.JPG'))

    def test_m2ea_consecutive_rule_requires_camera_time_and_aircraft_agreement(self):
        stamp = '2023-02-15T07:39:33'
        for change in ({'model': 'M3T'}, {'model': 'Unknown'}, {'serial': 'other'},
                       {'capture_time': '2023-02-15T07:39:39'}, {'capture_time': '2023-02-16T07:39:33'},
                       {'capture_time': ''}, {'capture_time': 'bad date'}):
            with self.subTest(change=change):
                ir = photo('a/DJI_0213_T.JPG', 'M2EA', serial='aircraft', capture_time=stamp)
                rgb = photo('a/DJI_0212_W.JPG', 'M2EA', 'RGB', serial='aircraft', capture_time=stamp)
                for key, value in change.items():
                    setattr(rgb, key, value)
                result = pair_captures([ir, rgb])
                self.assertEqual(len(result), 2)
                self.assertIsNone(next(item for item in result if item.ir).rgb)
        ir.capture_time, rgb.capture_time, rgb.serial = '', stamp, 'aircraft'
        self.assertIsNone(next(item for item in pair_captures([ir, rgb]) if item.ir).rgb)
        self.assertIn('missing or conflicting', next(item for item in pair_captures([ir, rgb]) if item.ir).warnings[0])

    def test_m2ea_consecutive_pair_preserves_original_folder_and_filename_prefix_boundaries(self):
        stamp = '2023-02-15T07:39:33'
        ir = photo('flight_a/DJI_0213_T.JPG', 'M2EA', capture_time=stamp)
        for path in ('flight_b/DJI_0212_W.JPG', 'flight_a/OTHER_0212_W.JPG'):
            with self.subTest(path=path):
                self.assertEqual(len(pair_captures([ir, photo(path, 'M2EA', 'RGB', capture_time=stamp)])), 2)

    def test_m2ea_consecutive_pair_does_not_shift_across_missing_files(self):
        stamp = '2023-02-15T07:39:33'
        files = [photo('a/DJI_0212_W.JPG', 'M2EA', 'RGB', capture_time=stamp),
                 photo('a/DJI_0215_T.JPG', 'M2EA', capture_time=stamp),
                 photo('a/DJI_0216_W.JPG', 'M2EA', 'RGB', capture_time=stamp),
                 photo('a/DJI_0217_T.JPG', 'M2EA', capture_time=stamp)]
        result = pair_captures(files)
        self.assertEqual(len(result), 3)
        self.assertIsNone(next(item for item in result if item.path.endswith('0215_T.JPG')).rgb)
        self.assertTrue(next(item for item in result if item.path.endswith('0217_T.JPG')).rgb_path.endswith('0216_W.JPG'))

    def test_m2ea_consecutive_rule_requires_original_role_suffixes_and_rgb_before_ir(self):
        stamp = '2023-02-15T07:39:33'
        for wide, thermal in (('DJI_0214_W.JPG', 'DJI_0213_T.JPG'),
                              ('visible_0212.JPG', 'thermal_0213.JPG'),
                              ('DJI_0212_RGB.JPG', 'DJI_0213_IR.JPG')):
            with self.subTest(wide=wide, thermal=thermal):
                files = [photo('IR/' + thermal, 'M2EA', capture_time=stamp),
                         photo('RGB/' + wide, 'M2EA', 'RGB', capture_time=stamp)]
                self.assertEqual(len(pair_captures(files, cross_folders=True, metadata_fallback=True)), 2)
        for model in NATIVE_IR:
            if model != 'M2EA':
                files = [photo('a/DJI_0213_T.JPG', model, capture_time=stamp),
                         photo('a/DJI_0212_W.JPG', model, 'RGB', capture_time=stamp)]
                self.assertEqual(len(pair_captures(files)), 2)

    def test_m2ea_duplicate_consecutive_rgb_companions_remain_ambiguous(self):
        stamp = '2023-02-15T07:39:33'
        files = [photo('a/DJI_0213_T.JPG', 'M2EA', capture_time=stamp),
                 photo('a/DJI_0212_W.JPG', 'M2EA', 'RGB', capture_time=stamp),
                 photo('a/DJI_0212_V.JPG', 'M2EA', 'RGB', capture_time=stamp)]
        result = pair_captures(files)
        self.assertEqual(len(result), 3)
        ir = next(item for item in result if item.ir)
        self.assertIsNone(ir.rgb)
        self.assertIn('Ambiguous RGB', ir.warnings[0])

    def test_m2ea_reused_consecutive_counters_use_time_and_serial_not_nearest_match(self):
        stamp = '2023-02-15T07:39:33'
        files = [photo('IR/a/DJI_0213_T.JPG', 'M2EA', capture_time=stamp, serial='one'),
                 photo('IR/b/DJI_0213_T.JPG', 'M2EA', capture_time=stamp, serial='two'),
                 photo('RGB/DJI_0212_W.JPG', 'M2EA', 'RGB', capture_time=stamp, serial='two')]
        result = pair_captures(files, cross_folders=True, metadata_fallback=True)
        self.assertEqual(next(item for item in result if item.ir and item.rgb).ir.serial, 'two')
        files[0].serial = files[1].serial = files[2].serial = ''
        self.assertTrue(all(item.rgb is None for item in pair_captures(files, cross_folders=True) if item.ir))
        files[1].capture_time = '2023-02-15T07:39:36'
        self.assertEqual(next(item for item in pair_captures(files, cross_folders=True) if item.ir and item.rgb).path,
                         files[0].path)
        files[0].capture_time = '2023-02-15T07:39:34'
        self.assertTrue(all(item.rgb is None for item in pair_captures(files, cross_folders=True) if item.ir))

    def test_other_drone_using_same_number_does_not_block_valid_m2ea_consecutive_pair(self):
        stamp = '2023-02-15T07:39:33'
        files = [photo('a/DJI_0212_T.JPG', 'M3T', capture_time=stamp),
                 photo('a/DJI_0213_T.JPG', 'M2EA', capture_time=stamp),
                 photo('a/DJI_0212_W.JPG', 'M2EA', 'RGB', capture_time=stamp)]
        result = pair_captures(files)
        self.assertEqual(len(result), 2)
        self.assertTrue(next(item for item in result if item.model == 'M2EA').rgb)
        self.assertIsNone(next(item for item in result if item.model == 'M3T').rgb)

    def test_m2ea_consecutive_companion_is_not_reused_or_redirected_by_metadata_fallback(self):
        stamp = '2023-02-15T07:39:33'
        files = [photo('IR/DJI_0213_T.JPG', 'M2EA', capture_time=stamp),
                 photo('IR/renamed_thermal.JPG', 'M2EA', capture_time=stamp),
                 photo('RGB/DJI_0212_W.JPG', 'M2EA', 'RGB', capture_time=stamp)]
        result = pair_captures(files, cross_folders=True, metadata_fallback=True)
        self.assertEqual(len(result), 2)
        self.assertTrue(next(item for item in result if item.path == files[0].path).rgb)
        self.assertIsNone(next(item for item in result if item.path == files[1].path).rgb)
        # Failed consecutive metadata must not redirect the RGB to the renamed IR.
        files[0].serial, files[1].serial, files[2].serial = 'one', 'two', 'two'
        result = pair_captures(files, cross_folders=True, metadata_fallback=True)
        self.assertTrue(all(item.rgb is None for item in result if item.ir))
        # Nor should ambiguity be bypassed by matching renamed files afterwards.
        files[0].serial = files[1].serial = files[2].serial = ''
        files.append(photo('IR/duplicate/DJI_0213_T.JPG', 'M2EA', capture_time=stamp))
        result = pair_captures(files, cross_folders=True, metadata_fallback=True)
        self.assertTrue(all(item.rgb is None for item in result if item.ir))

    def test_m2ea_original_and_organized_header_scans_support_per_file_numbers(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            root = Path(folder)
            ir, rgb = root / 'IR', root / 'RGB'
            ir.mkdir()
            rgb.mkdir()
            for number, role in ((212, 'W'), (213, 'T'), (214, 'W'), (215, 'T')):
                write_photo(root / f'DJI_{number:04d}_{role}.JPG', model='MAVIC2-ENTERPRISE-ADVANCED',
                            size=(640, 512) if role == 'T' else (400, 300))
            with patch('PIL.JpegImagePlugin.JpegImageFile.load', side_effect=AssertionError('Pixel decode')), \
                 patch('tools.core.read_dji_image', side_effect=AssertionError('SDK')):
                result = scan_folder(root)
            self.assertEqual(len(result.captures), 2)
            self.assertTrue(all(item.stack_tag == 'IR + RGB' for item in result.captures))
            for path in root.glob('*.JPG'):
                path.rename((ir if path.stem.endswith('_T') else rgb) / path.name)
            self.assertEqual(len(scan_folder(root, recursive=True).captures), 4)
            sources = ImportSources('organized', ir_folder=str(ir), rgb_folder=str(rgb))
            result = scan_sources(sources)
            self.assertEqual(len(result.captures), 2)
            self.assertTrue(all(item.pairing_method == 'M2EA consecutive counters' for item in result.captures))
            self.assertIsNone(scan_sources(sources, cancelled=lambda: True))

    def test_organized_counter_match_survives_role_specific_renaming_without_metadata(self):
        files = [photo('IR/thermal_0005.JPG'), photo('RGB/visible_0005.JPG', role='RGB')]
        result = pair_captures(files, cross_folders=True, metadata_fallback=True)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].stack_tag, 'IR + RGB')
        self.assertEqual(result[0].pairing_method, 'Capture number')

    def test_reused_counter_in_same_folder_is_disambiguated_by_date_time_and_aircraft(self):
        files = []
        for stamp in ('20261001080000', '20261001090000', '20261002080000'):
            files += [photo(f'a/DJI_{stamp}_0001_T.JPG'), photo(f'a/DJI_{stamp}_0001_W.JPG', role='RGB')]
        result = pair_captures(files)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(item.rgb for item in result))
        # Same counter/time across different aircraft: serial is decisive.
        files = [photo('a/IR/DJI_20261001080000_0001_T.jpg', serial='one'),
                 photo('b/IR/DJI_20261001080000_0001_T.jpg', serial='two'),
                 photo('b/RGB/DJI_20261001080001_0001_W.jpg', role='RGB', serial='two')]
        result = pair_captures(files, cross_folders=True)
        paired = next(item for item in result if item.rgb)
        self.assertEqual(paired.ir.serial, 'two')

    def test_organized_sources_pair_across_folders_but_original_scan_preserves_flight_boundaries(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            root = Path(folder)
            ir, rgb, zoom = root / 'IR', root / 'RGB', root / 'Zoom'
            for path in (ir, rgb, zoom):
                path.mkdir()
            write_photo(ir / 'DJI_20261001123456_0001_T.JPG')
            write_photo(rgb / 'DJI_20261001123457_0001_V.JPG', size=(400, 300))
            write_photo(zoom / 'DJI_20261001123457_0001_Z.JPG', size=(400, 300))
            self.assertEqual(len(scan_folder(root, recursive=True).captures), 3)
            sources = ImportSources('organized', ir_folder=str(ir), rgb_folder=str(rgb), zoom_folder=str(zoom))
            result = scan_sources(sources)
            self.assertEqual(result.file_count, 3)
            self.assertEqual(len(result.captures), 1)
            self.assertEqual(result.captures[0].stack_tag, 'IR + RGB + Zoom')
            self.assertTrue(result.captures[0].rgb.relative_path.startswith('RGB/'))
            self.assertEqual(Path(result.folder), ir)
            self.assertIsNone(scan_sources(sources, cancelled=lambda: True))

    def test_folder_role_hints_support_renamed_files_with_unique_metadata_only(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            root = Path(folder)
            ir, rgb = root / 'IR', root / 'RGB'
            ir.mkdir()
            rgb.mkdir()
            write_photo(ir / 'thermal_roof.JPG')
            write_photo(rgb / 'visible_roof.JPG', size=(400, 300))
            sources = ImportSources('organized', ir_folder=str(ir), rgb_folder=str(rgb))
            result = scan_sources(sources)
            self.assertEqual(len(result.captures), 1)
            self.assertEqual(result.captures[0].pairing_method, 'Capture metadata')
            write_photo(ir / 'thermal_another.JPG')
            result = scan_sources(sources)
            self.assertEqual(len(result.captures), 3)
            self.assertTrue(all(item.rgb is None for item in result.captures if item.ir))
            self.assertTrue(all(item.warnings for item in result.captures if item.ir))

    def test_explicit_suffix_beats_folder_hint_and_zoom_inside_rgb_folder_is_detected(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder, 'DJI_0001_Z.JPG')
            write_photo(path, size=(400, 300))
            self.assertEqual(read_photo_header(path, folder, 'RGB').role, 'Zoom')
            path = Path(folder, 'DJI_0001_W.JPG')
            write_photo(path, size=(640, 512))
            self.assertEqual(read_photo_header(path, folder, 'IR').role, 'RGB')

    def test_metadata_fallback_never_overrides_conflicting_counters_or_camera_models(self):
        files = [photo('IR/DJI_0001_T.jpg', capture_time='2026-10-01T12:34:56'),
                 photo('RGB/DJI_0002_W.jpg', role='RGB', capture_time='2026-10-01T12:34:56')]
        result = pair_captures(files, cross_folders=True, metadata_fallback=True)
        self.assertEqual(len(result), 2)
        files[1] = photo('RGB/renamed.jpg', model='M5T', role='RGB', capture_time='2026-10-01T12:34:56')
        self.assertEqual(len(pair_captures(files, cross_folders=True, metadata_fallback=True)), 2)

    def test_missing_model_rgb_only_recovered_by_unique_filename_in_explicit_sources(self):
        files = [photo('IR/DJI_0001_T.JPG'), photo('RGB/DJI_0001_W.JPG', model='Unknown', role='RGB')]
        self.assertEqual(len(pair_captures(files)), 2)
        result = pair_captures(files, cross_folders=True)
        self.assertEqual(len(result), 1)
        self.assertIn('model missing', result[0].warnings[0])

    def test_duplicate_and_nested_source_paths_are_validated_and_read_only_once(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            root = Path(folder)
            rgb = root / 'RGB'
            rgb.mkdir()
            write_photo(root / 'DJI_0001_T.JPG')
            write_photo(rgb / 'DJI_0001_W.JPG', size=(400, 300))
            with self.assertRaises(ValueError):
                scan_sources(ImportSources('organized', ir_folder=folder, rgb_folder=folder))
            with patch('tools.import_catalog.read_photo_header', wraps=read_photo_header) as reader:
                result = scan_sources(ImportSources('organized', ir_folder=folder, rgb_folder=str(rgb)))
            self.assertEqual(reader.call_count, 2)
            self.assertEqual(result.file_count, 2)
            self.assertEqual(result.captures[0].stack_tag, 'IR + RGB')

    def test_header_scan_does_not_decode_pixels_or_invoke_sdk(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder, 'DJI_20261001123456_0001_T.JPG')
            write_photo(path)
            with patch('PIL.JpegImagePlugin.JpegImageFile.load', side_effect=AssertionError('Full decode')), \
                 patch('tools.core.read_dji_image', side_effect=AssertionError('SDK')):
                item = read_photo_header(path, folder)
            self.assertEqual(item.model, 'M3T')
            self.assertEqual(item.capture_time, '2026-10-01T12:34:56')
            self.assertEqual(item.time_source, 'EXIF')
            self.assertEqual(item.size, (640, 512))
            self.assertFalse(item.issue)

    def test_lean_reader_matches_dimensions_and_metadata_of_all_bundled_drones(self):
        for path in Path('resources/img').glob('*_IR.JPG'):
            with self.subTest(path=path.name):
                size, exif, xmp = jpeg_metadata_header(path)
                with Image.open(path) as reference:
                    self.assertEqual(size, reference.size)
                    self.assertEqual(exif.get(272), reference.getexif().get(272))
                record = read_photo_header(path, path.parent)
                self.assertTrue(record.capture_time)
                self.assertIsNotNone(record.gps)
                self.assertFalse(record.issue)

    def test_scan_seeks_past_large_radiometric_blocks(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder, 'DJI_0001_T.JPG')
            write_photo(path)
            original = path.read_bytes()
            payload = b'\xff\xe3\xff\xfe' + b'\0' * 65532
            path.write_bytes(original[:2] + payload * 32 + original[2:])
            read_sizes = []
            original_open = open
            class Measured:
                def __init__(self, stream):
                    self.stream = stream
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    return self.stream.__exit__(*args)
                def __getattr__(self, name):
                    return getattr(self.stream, name)
                def read(self, amount=-1):
                    result = self.stream.read(amount)
                    read_sizes.append(len(result))
                    return result
            with patch('builtins.open', side_effect=lambda *a, **kw: Measured(original_open(*a, **kw))):
                record = read_photo_header(path, folder)
            self.assertFalse(record.issue)
            self.assertLess(sum(read_sizes), 4096)
            self.assertGreater(path.stat().st_size, 2_000_000)

    def test_malformed_marker_lengths_are_reported_as_non_importable(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder, 'DJI_0001_T.JPG')
            path.write_bytes(b'\xff\xd8\xff\xe1\xff\xff\0')
            self.assertIn('Truncated JPEG segment', read_photo_header(path, folder).issue)

    def test_filename_time_fallback_does_not_invent_capture_time_from_mtime(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            path = Path(folder, 'DJI_20261001123456_0001_T.JPG')
            write_photo(path, date='')
            item = read_photo_header(path, folder)
            self.assertEqual(item.time_source, 'Filename')
            self.assertEqual(item.capture_time, '2026-10-01T12:34:56')
            other = Path(folder, 'DJI_0001_T.JPG')
            write_photo(other, date='')
            self.assertEqual(read_photo_header(other, folder).capture_time, '')

    def test_recursive_scan_ignores_project_outputs_and_handles_bad_files(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            root = Path(folder)
            (root / 'flight').mkdir()
            (root / 'Thermogram_1').mkdir()
            write_photo(root / 'flight/DJI_0001_T.JPG', model='M5TS', size=(1280, 1024))
            write_photo(root / 'Thermogram_1/DJI_0002_T.JPG')
            (root / 'broken.jpg').touch()
            result = scan_folder(folder, recursive=True)
            self.assertEqual(result.file_count, 2)
            self.assertEqual(sum(item.importable for item in result.captures), 1)
            self.assertTrue(any(item.primary.issue for item in result.captures))
            self.assertEqual(scan_folder(folder, recursive=False).file_count, 1)
            self.assertIsNone(scan_folder(folder, cancelled=lambda: True))

    def test_subfolder_rgb_copy_is_excluded_by_default_and_never_reuses_matched_path(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            root = Path(folder)
            (root / 'copies').mkdir()
            write_photo(root / 'DJI_20261001123456_0001_T.JPG')
            write_photo(root / 'DJI_20261001123456_0001_W.JPG', size=(400, 300))
            write_photo(root / 'copies/DJI_20261001123456_0001_W.JPG', size=(400, 300))
            result = scan_folder(folder)
            self.assertEqual(result.file_count, 2)
            self.assertEqual(len(result.captures), 1)
            self.assertEqual(result.captures[0].stack_tag, 'IR + RGB')
            nested = scan_sources(ImportSources(folder=folder, include_subfolders=True))
            self.assertEqual(nested.file_count, 3)
            self.assertEqual(len(nested.captures), 2)
            paths = [file.path for capture in nested.captures for file in capture.files]
            self.assertEqual(len(paths), len(set(paths)))
            unmatched = next(capture for capture in nested.captures if not capture.ir)
            self.assertEqual(Path(unmatched.path).parent.name, 'copies')
            self.assertEqual(scan_sources(ImportSources(folder=folder, include_subfolders=True),
                                          recursive=False).file_count, 2)

    def test_organized_subfolders_are_opt_in_for_each_selected_root(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            root = Path(folder)
            for role in ('IR', 'RGB'):
                (root / role / 'flight2').mkdir(parents=True)
                suffix, size = ('T', (640, 512)) if role == 'IR' else ('W', (400, 300))
                write_photo(root / role / f'DJI_0001_{suffix}.JPG', size=size)
                write_photo(root / role / 'flight2' / f'DJI_0002_{suffix}.JPG', size=size)
            sources = ImportSources('organized', ir_folder=str(root / 'IR'), rgb_folder=str(root / 'RGB'))
            self.assertEqual(scan_sources(sources).file_count, 2)
            recursive = ImportSources('organized', ir_folder=sources.ir_folder, rgb_folder=sources.rgb_folder,
                                      include_subfolders=True)
            result = scan_sources(recursive)
            self.assertEqual(result.file_count, 4)
            self.assertEqual(len(result.captures), 2)
            self.assertTrue(all(item.stack_tag == 'IR + RGB' for item in result.captures))

    def test_unsupported_model_and_dimensions_cannot_be_imported(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            for model, size in [('Unknown', (640, 512)), ('M3T', (800, 600))]:
                path = Path(folder, 'DJI_0001_T.JPG')
                write_photo(path, model=model, size=size)
                item = read_photo_header(path, folder)
                self.assertTrue(item.issue)
                self.assertFalse(ImportCapture(item).importable)

    def test_metadata_summary_never_reads_raw_or_lazy_exif(self):
        class Lazy:
            path = 'photo.JPG'
            source_metadata = capture().metadata()
            @property
            def raw_data(self):
                raise AssertionError('SDK')
            @property
            def exif(self):
                raise AssertionError('EXIF')
        self.assertIn('M3T', compact_image_metadata(Lazy()))
        self.assertIn(('IR sensor / raw', '640×512'), image_summary_rows(Lazy()))

    def test_build_shares_models_but_keeps_per_image_calibrations_and_alignment(self):
        selected = [capture('a/DJI_0001_T.JPG'), capture('b/DJI_0001_T.JPG'),
                    capture('c/DJI_0001_T.JPG', model='M5T', rgb=False)]
        with patch('tools.core.read_dji_image', side_effect=AssertionError('SDK')), \
             patch('tools.core.cv_read_all_path', wraps=tt.cv_read_all_path) as read_pixels:
            images = build_processed_images(selected, 'cache')
        self.assertEqual(len(images), 3)
        self.assertIs(images[0].drone_model, images[1].drone_model)
        self.assertIs(images[0].undistorder_ir, images[1].undistorder_ir)
        self.assertIsNot(images[0].undistorder_ir, images[2].undistorder_ir)
        self.assertEqual(read_pixels.call_count, 2)  # one small IR reference per model
        self.assertNotEqual(images[0].rgb_path, images[1].rgb_path)
        self.assertFalse(any(image.has_data for image in images))
        self.assertEqual(images[2].drone_model.name, 'M5T')
        images[0].x_offset = 999
        self.assertNotEqual(images[0].x_offset, images[1].x_offset)
        self.assertIsNone(build_processed_images(selected, 'cache', cancelled=lambda: True))

    def test_default_alignment_offsets_scale_between_4k_and_8k(self):
        low, high = capture(), capture('a/DJI_0002_T.JPG')
        high.rgb.size = (8000, 6000)
        images = build_processed_images([low, high], 'cache', correct_rgb=True)
        self.assertAlmostEqual(images[1].x_offset, images[0].x_offset * 2)
        self.assertAlmostEqual(images[1].y_offset, images[0].y_offset * 2)
        self.assertTrue(all(image.correct_rgb_distortion for image in images))

    def test_lazy_rgb_preview_uses_reduced_decode_and_cache_not_full_crops(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            source = Path(folder, 'source.JPG')
            write_photo(source, size=(800, 600))
            image = types.SimpleNamespace(rgb_path_original=str(source), rgb_path=str(Path(folder, 'crop.JPG')),
                zoom=2, x_offset=20, y_offset=10, dim_undis_ir=(80, 60), correct_rgb_distortion=False,
                drone_model=types.SimpleNamespace())
            with patch.object(tt, '_cv_read_all_path_reduced', return_value=np.zeros((300, 400, 3), np.uint8)) as read, \
                 patch.object(tt, 'full_rgb_crop_path', side_effect=AssertionError('Full crop')):
                first = tt.ensure_rgb_preview(image)
                self.assertEqual(tt.ensure_rgb_preview(image), first)
                self.assertEqual(read.call_count, 1)
                self.assertEqual(read.call_args.kwargs['reduction'], 2)
                image.x_offset += 1
                self.assertNotEqual(tt.ensure_rgb_preview(image), first)
                self.assertEqual(read.call_count, 2)
            self.assertFalse(Path(folder, 'full_resolution').exists())


class ImportUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # Import tests discard their synthetic sessions during fixture cleanup;
        # save/discard/cancel behaviour is covered in test_projects.py.
        project_guard = patch('gui.project_ui.ProjectController.confirm_discard', return_value=True)
        project_guard.start()
        self.addCleanup(project_guard.stop)
        self.captures = [capture('a/DJI_0001_T.JPG', capture_time='2026-10-01T12:34:56'),
                         capture('a/DJI_0002_T.JPG', model='M5T', rgb=False,
                                 capture_time='2026-10-02T12:34:56'),
                         ImportCapture(rgb=photo('a/DJI_0003_W.JPG', role='RGB'))]
        self.dialog = FolderImportDialog('a', scan_result=ScanResult('a', self.captures, 4))
        self.addCleanup(self.dialog.close)

    def test_selection_survives_search_grouping_and_accept(self):
        self.dialog.model.setData(self.dialog.model.index(1), Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
        self.dialog.search.setText('M5T')
        self.assertEqual(self.dialog.model.rowCount(), 1)
        self.dialog.group_by.setCurrentIndex(1)
        self.dialog.search.clear()
        self.assertEqual(self.dialog.model.rowCount(), 3)
        self.assertEqual(self.dialog.selected_captures(), [self.captures[0]])
        self.dialog.accept()
        self.assertEqual(self.dialog.selected_captures(), [self.captures[0]])

    def test_source_and_review_subfolder_options_are_explicit_and_carried_to_scanner(self):
        source = ImportSourceDialog()
        self.addCleanup(source.close)
        source.folder.setText('photos')
        self.assertFalse(source.recursive.isChecked())
        self.assertFalse(source.sources().include_subfolders)
        source.recursive.setChecked(True)
        chosen = source.sources()
        self.assertTrue(chosen.include_subfolders)
        source.organized.setChecked(True)
        self.assertTrue(source.sources().include_subfolders)
        restored = ImportSourceDialog(initial_sources=chosen)
        self.addCleanup(restored.close)
        self.assertTrue(restored.recursive.isChecked())
        review = FolderImportDialog('photos', sources=chosen, scan_result=ScanResult('photos', self.captures, 4))
        self.addCleanup(review.close)
        self.assertTrue(review.recursive.isChecked())
        self.assertFalse(self.dialog.recursive.isChecked())
        with patch('gui.import_dialog.QThreadPool.globalInstance') as pool:
            review.recursive.setChecked(False)
        worker = pool.return_value.start.call_args.args[0]
        self.assertFalse(worker.recursive)
        self.assertEqual(worker.generation, 1)
        review._scan_ready(0, ScanResult('stale'))
        self.assertIsNone(review.catalog)

    def test_group_by_folder_distinguishes_duplicate_names_and_keeps_inclusion_choices(self):
        root = capture('photos/DJI_0001_T.JPG')
        flight = capture('photos/flight/DJI_0001_T.JPG')
        flight.ir.relative_path = 'flight/DJI_0001_T.JPG'
        flight.rgb.relative_path = 'flight/DJI_0001_W.JPG'
        copy_card = ImportCapture(rgb=photo('photos/copies/DJI_0001_W.JPG', role='RGB'))
        copy_card.rgb.relative_path = 'copies/DJI_0001_W.JPG'
        # A real directory named All captures must not collide with the all-groups item.
        reserved = capture('photos/All captures/DJI_0002_T.JPG')
        reserved.ir.relative_path = 'All captures/DJI_0002_T.JPG'
        review = FolderImportDialog('photos', scan_result=ScanResult('photos', [root, flight, copy_card, reserved], 7))
        self.addCleanup(review.close)
        review.group_by.setCurrentIndex(review.group_by.findText('Folder'))
        keys = {review.groups.item(i).data(Qt.ItemDataRole.UserRole): i for i in range(review.groups.count())}
        self.assertEqual(set(keys), {'All captures', '.', './flight', './copies', './All captures'})
        review.groups.setCurrentRow(keys['./flight'])
        self.assertEqual(review.model.images, [flight])
        review.groups.currentItem().setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(review.selected_captures(), [root, reserved])
        review.groups.setCurrentRow(keys['./copies'])
        self.assertEqual(review.model.images, [copy_card])
        self.assertFalse(review.groups.currentItem().checkState() == Qt.CheckState.Checked)
        review.groups.setCurrentRow(keys['.'])
        review._show_capture(0)
        self.assertIn('Folder', review.details.text())
        review.group_by.setCurrentIndex(0)
        self.assertEqual(review.selected_captures(), [root, reserved])
        review.search.setText('copies/')
        self.assertEqual(review.model.images, [copy_card])

    def test_organized_folder_groups_use_thermal_folder_for_stack_and_role_for_unmatched(self):
        stack = capture('ir/flight/thermal_T.JPG')
        stack.ir.relative_path = 'IR/flight/thermal_T.JPG'
        stack.rgb.relative_path = 'RGB/flight/visible_W.JPG'
        unmatched = ImportCapture(rgb=photo('rgb/flight/unmatched_W.JPG', role='RGB'))
        unmatched.rgb.relative_path = 'RGB/flight/unmatched_W.JPG'
        review = FolderImportDialog('ir', sources=ImportSources('organized', ir_folder='ir', rgb_folder='rgb'),
                                    scan_result=ScanResult('ir', [stack, unmatched], 3))
        self.addCleanup(review.close)
        review.group_by.setCurrentIndex(2)
        self.assertEqual(review._group_value(stack), './IR/flight')
        self.assertEqual(review._group_value(unmatched), './RGB/flight')

    def test_group_checkbox_and_include_shown_do_not_modify_hidden_captures(self):
        self.dialog.search.setText('M5T')
        self.dialog.clear_shown.click()
        self.assertEqual(self.dialog.selected_captures(), [self.captures[0]])
        self.dialog.select_shown.click()
        self.assertEqual(len(self.dialog.selected_captures()), 2)
        all_group = self.dialog.groups.item(0)
        all_group.setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(self.dialog.selected_captures(), [])
        self.assertFalse(self.dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled())

    def test_unsupported_or_rgb_only_cards_cannot_be_checked(self):
        self.assertFalse(self.dialog.model.setData(self.dialog.model.index(2), Qt.CheckState.Checked,
                                                   Qt.ItemDataRole.CheckStateRole))
        self.assertEqual(len(self.dialog.selected_captures()), 2)

    def test_grid_checkbox_click_and_space_toggle_inclusion(self):
        self.dialog.show()
        self.app.processEvents()
        index = self.dialog.model.index(0)
        position = self.dialog.grid.visualRect(index).topLeft() + QPoint(22, 22)
        QTest.mouseClick(self.dialog.grid.viewport(), Qt.MouseButton.LeftButton, pos=position)
        self.assertEqual(len(self.dialog.selected_captures()), 1)
        QTest.keyClick(self.dialog.grid, Qt.Key.Key_Space)
        self.assertEqual(len(self.dialog.selected_captures()), 2)

    def test_rgb_correction_is_opt_in_for_m5t_and_mixed_wide_stacks(self):
        self.captures[1].rgb = photo('a/DJI_0002_W.JPG', model='M5T', role='RGB')
        self.dialog._scan_ready(0, ScanResult('a', self.captures, 5))
        self.assertTrue(self.dialog.rgb_correction.isEnabled())
        self.assertFalse(self.dialog.rgb_correction.isChecked())
        self.dialog.rgb_correction.setChecked(True)
        self.dialog._scan_ready(0, ScanResult('a', self.captures, 5))
        self.assertTrue(self.dialog.rgb_correction.isChecked())

    def test_stale_scan_results_and_cancelled_worker_cannot_replace_catalog(self):
        original = self.dialog.catalog
        self.dialog._scan_ready(99, ScanResult('other'))
        self.assertIs(self.dialog.catalog, original)
        worker = FolderScanWorker('a', True, 0)
        worker.cancelled.set()
        received = []
        worker.signals.ready.connect(lambda *_: received.append(True))
        with patch('gui.import_dialog.scan_folder', return_value=original):
            worker.run()
        self.assertFalse(received)

    def test_stack_thumbnail_reads_each_companion_at_thumbnail_size(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            paths = []
            for number, color in enumerate(('red', 'green', 'blue')):
                path = Path(folder, f'{number}.JPG')
                Image.new('RGB', (800, 600), color).save(path)
                paths.append(str(path))
            images = []
            worker = StackThumbnailWorker(0, 0, paths, lambda: False)
            worker.signals.ready.connect(lambda _, __, image: images.append(image))
            worker.run()
            self.assertEqual((images[0].width(), images[0].height()), (256, 192))
            self.assertGreater(images[0].pixelColor(80, 96).red(), 200)
            self.assertGreater(images[0].pixelColor(220, 48).green(), 100)
            self.assertGreater(images[0].pixelColor(220, 144).blue(), 200)

    def test_navigation_has_metadata_line_and_collapsible_current_summary(self):
        panel = PictureNavigationWidget()
        self.addCleanup(panel.close)
        images = build_processed_images(self.captures[:2], 'cache')
        panel.set_images(images)
        panel.set_active(1)
        self.assertIn('M5T', panel.model.index(1).data(METADATA_ROLE))
        self.assertIn('1280×1024', panel.image_summary.text())
        self.assertIn('2026-10-02', panel.image_summary.text())
        panel.summary_toggle.setChecked(False)
        self.assertTrue(panel.summary_scroll.isHidden())
        panel.summary_toggle.setChecked(True)
        self.assertFalse(panel.summary_scroll.isHidden())

    def test_cancelled_folder_or_review_preserves_existing_project(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        existing = [object()]
        window.images = existing
        with mock_source_dialog('', accepted=False), patch.object(window, 'full_reset') as reset:
            window.load_folder_phase1()
            reset.assert_not_called()
        with mock_source_dialog('a'), \
             patch('main.FolderImportDialog') as dialog, patch.object(window, 'full_reset') as reset:
            dialog.return_value.exec.return_value = False
            dialog.return_value.change_sources_requested = False
            window.load_folder_phase1()
            reset.assert_not_called()
        self.assertIs(window.images, existing)

    def test_source_dialog_starts_with_layout_choice_and_supports_ir_only_or_separate_rgb_zoom(self):
        dialog = ImportSourceDialog()
        self.addCleanup(dialog.close)
        self.assertTrue(dialog.original.isChecked())
        self.assertEqual(dialog.pages.currentIndex(), 0)
        self.assertFalse(dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled())
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            root = Path(folder)
            for name in ('IR', 'RGB', 'Zoom'):
                (root / name).mkdir()
            dialog.folder.setText(folder)
            self.assertTrue(dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled())
            self.assertEqual(dialog.sources().project_folder, folder)
            dialog.organized.setChecked(True)
            self.assertEqual(dialog.pages.currentIndex(), 1)
            dialog.ir_folder.setText(str(root / 'IR'))
            self.assertFalse(dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled())
            dialog.include_rgb.setChecked(False)
            self.assertTrue(dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled())
            self.assertEqual(dialog.sources().roots, (('IR', str(root / 'IR')),))
            dialog.include_rgb.setChecked(True)
            dialog.rgb_folder.setText(str(root / 'RGB'))
            dialog.include_zoom.setChecked(True)
            self.assertFalse(dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled())
            dialog.zoom_folder.setText(str(root / 'Zoom'))
            dialog.accept()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            self.assertEqual([role for role, _ in dialog.sources().roots], ['IR', 'RGB', 'Zoom'])

    def test_source_validation_inline_missing_duplicates_and_folder_picker_cancel(self):
        dialog = ImportSourceDialog()
        self.addCleanup(dialog.close)
        dialog.folder.setText('missing/import/source')
        dialog.accept()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
        self.assertIn('does not exist', dialog.error_label.text())
        with patch('gui.import_dialog.QFileDialog.getExistingDirectory', return_value=''):
            dialog._browse(dialog.folder, 'Choose')
        self.assertEqual(dialog.folder.text(), 'missing/import/source')
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            dialog.organized.setChecked(True)
            dialog.ir_folder.setText(folder)
            dialog.rgb_folder.setText(folder)
            dialog.accept()
            self.assertIn('different folders', dialog.error_label.text())

    def test_review_change_sources_closes_scanning_and_preserves_old_project(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        existing = [object()]
        window.images = existing
        source = Mock()
        source.exec.side_effect = [QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected]
        sources = ImportSources(folder='a')
        source.sources.return_value = sources
        review = self.dialog
        with patch('main.ImportSourceDialog', return_value=source) as setup, \
                patch('main.FolderImportDialog', return_value=review), \
                patch.object(review, 'exec', side_effect=lambda: (review._change_sources() or QDialog.DialogCode.Rejected)), \
                patch.object(window, 'full_reset') as reset:
            window.load_folder_phase1()
            self.assertEqual(setup.call_count, 2)
            self.assertEqual(setup.call_args.kwargs['initial_sources'], sources)
            reset.assert_not_called()
        self.assertIs(window.images, existing)

    def test_subfolder_choice_changed_in_review_is_preserved_when_returning_to_source_setup(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        source = Mock()
        source.exec.side_effect = [QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected]
        source.sources.return_value = ImportSources(folder='a')
        review = self.dialog
        with QSignalBlocker(review.recursive):
            review.recursive.setChecked(True)
        with patch('main.ImportSourceDialog', return_value=source) as setup, \
             patch('main.FolderImportDialog', return_value=review), \
             patch.object(review, 'exec', side_effect=lambda: (review._change_sources() or QDialog.DialogCode.Rejected)):
            window.load_folder_phase1()
        self.assertEqual(setup.call_args.kwargs['initial_sources'],
                         ImportSources(folder='a', include_subfolders=True))

    def test_organized_scan_worker_uses_selected_roots_and_has_no_pixel_or_sdk_processing(self):
        sources = ImportSources('organized', ir_folder='ir', rgb_folder='rgb')
        worker = FolderScanWorker('ir', True, 0, sources)
        received = []
        worker.signals.ready.connect(lambda _, result: received.append(result))
        result = ScanResult('ir', self.captures, 4)
        with patch('gui.import_dialog.scan_sources', return_value=result) as scan, \
                patch('gui.import_dialog.scan_folder', side_effect=AssertionError('Wrong layout')):
            worker.run()
        self.assertIs(received[0], result)
        self.assertIs(scan.call_args.args[0], sources)
        self.assertIn('Change source folders', self.dialog.change_sources.text())

    def test_current_rgb_capabilities_follow_capture_and_recover_on_next_image(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        images = build_processed_images(self.captures[:2], 'cache')
        window.images = images
        window.work_image = images[0]
        window._sync_current_image_capabilities()
        self.assertTrue(window.has_rgb)
        self.assertTrue(window.actionCreate_edge_mix.isEnabled())
        with QSignalBlocker(window.comboBox_view):
            window.comboBox_view.setCurrentIndex(1)
        with QSignalBlocker(window.checkBox_edges):
            window.checkBox_edges.setChecked(True)
        window.work_image = images[1]
        window._sync_current_image_capabilities()
        self.assertFalse(window.has_rgb)
        self.assertFalse(window.edges)
        self.assertEqual(window.comboBox_view.currentIndex(), 0)
        self.assertFalse(window.actionCompose.isEnabled())
        self.assertEqual(window.drone_model.name, 'M5T')
        window.work_image = images[0]
        window._sync_current_image_capabilities()
        self.assertTrue(window.edges)
        self.assertTrue(window.comboBox_view.model().item(1).isEnabled())

    def test_import_commit_creates_one_object_per_selected_capture_with_empty_rgb_slots(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            review = FolderImportDialog(folder, scan_result=ScanResult(folder, self.captures, 4))
            self.addCleanup(lambda: review.close() if not sip.isdeleted(review) else None)
            with mock_source_dialog(folder), \
                 patch('main.FolderImportDialog', return_value=review), \
                 patch.object(review, 'exec', return_value=QDialog.DialogCode.Accepted), \
                 patch.object(ProcessedIm, 'ensure_data_loaded') as load, \
                 patch.object(window, 'load_folder_phase2') as phase2:
                window.load_folder_phase1()
            self.assertEqual(len(window.images), 2)
            self.assertEqual([image.drone_model.name for image in window.images], ['M3T', 'M5T'])
            self.assertEqual(window.list_rgb_paths[1], '')
            self.assertEqual(load.call_count, 1)
            phase2.assert_called_once()
            with open(window.json_file, encoding='utf-8') as file:
                metadata = json.load(file)
            self.assertEqual(metadata['schema_version'], 2)
            self.assertEqual(len(metadata['captures']), 2)
            self.assertEqual(metadata['import_sources']['layout'], 'original')
            self.assertFalse(list(Path(folder).rglob('rgb_full*')))

    def test_failed_first_sdk_validation_preserves_previous_project(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        existing = [object()]
        window.images = existing
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            review = FolderImportDialog(folder, scan_result=ScanResult(folder, self.captures, 4))
            self.addCleanup(lambda: review.close() if not sip.isdeleted(review) else None)
            with mock_source_dialog(folder), \
                 patch('main.FolderImportDialog', return_value=review), \
                 patch.object(review, 'exec', return_value=QDialog.DialogCode.Accepted), \
                 patch('main.QMessageBox.question', return_value=QMessageBox.StandardButton.Yes), \
                 patch('main.QMessageBox.warning') as warning, \
                 patch.object(ProcessedIm, 'ensure_data_loaded', side_effect=ValueError('No radiometric data')), \
                 patch.object(window, 'full_reset') as reset:
                window.load_folder_phase1()
            warning.assert_called_once()
            reset.assert_not_called()
            self.assertIs(window.images, existing)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_alignment_propagation_is_same_model_only_and_scales_offsets(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        high = capture('a/DJI_0004_T.JPG')
        high.rgb.size = (8000, 6000)
        images = build_processed_images([self.captures[0], high, capture(model='M5T')], 'cache')
        window.images = images
        window.work_image = images[0]
        window._sync_current_image_capabilities()
        other_model_offset = images[2].x_offset
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            window.app_folder = folder
            with patch('main.dia.AlignmentDialog') as alignment, patch('main.dia.DialogSelectImages') as selector, \
                 patch.object(window, 'miniat_finish'), patch('main.tt.RunnerMiniature') as miniature:
                alignment.return_value.exec.return_value = True
                alignment.return_value.theta = (2.5, 30, 20)
                selector.return_value.exec.return_value = True
                selector.return_value.get_selected_indices.return_value = [0, 1]
                window.image_matching()
            self.assertEqual(len(selector.call_args.args[0]), 2)
            self.assertEqual(images[0].x_offset, 20)
            self.assertEqual(images[1].x_offset, 40)
            self.assertEqual(images[1].y_offset, 60)
            self.assertEqual(images[2].x_offset, other_model_offset)
            miniature.assert_not_called()

    def test_rejected_capture_navigation_keeps_previous_viewer_ownership(self):
        window = DroneIrWindow()
        self.addCleanup(window.close)
        window.images = build_processed_images(self.captures[:2], 'cache')
        window.ir_imgs = ['first.JPG', 'rejected.JPG']
        window.n_imgs = 2
        window.work_image = window.images[0]
        window._populate_picture_navigation()
        window.comboBox_img.setEnabled(True)
        with patch.object(ProcessedIm, 'ensure_data_loaded', side_effect=ValueError('SDK rejected capture')), \
             patch('main.QMessageBox.warning') as warning:
            window.comboBox_img.setCurrentIndex(1)
            window._navigation_jobs.pool.waitForDone(2000)
            self.app.processEvents()
        warning.assert_called_once()
        self.assertEqual(window.active_image, 0)
        self.assertIs(window.work_image, window.images[0])
        self.assertEqual(window.comboBox_img.currentIndex(), 0)
        self.assertEqual(window.picture_navigation.model.active_row, 0)
        self.assertFalse(window.skip_update)
        self.assertTrue(window.has_rgb)


class MixedExportTests(unittest.TestCase):
    def image(self, path, rgb=''):
        return types.SimpleNamespace(path=path, rgb_path_original=rgb, rgb_path=rgb, tmin_shown=10, tmax_shown=20,
            colormap='inferno', n_colors=256, user_lim_col_high='c', user_lim_col_low='c', post_process='none',
            thermal_param={}, raw_data=np.zeros((4, 5)))

    def test_names_avoid_duplicate_flight_names_and_missing_rgb_names(self):
        names = tt.unique_export_names(['a/DJI_0001_T.JPG', 'b/DJI_0001_T.JPG', 'other.jpeg', ''], 'PNG')
        self.assertEqual(len(set(name.casefold() for name in names)), 4)
        self.assertEqual(names[2], 'other.PNG')
        self.assertTrue(all(name.endswith('.PNG') for name in names))

    def test_mixed_batch_skips_rgb_derivatives_for_ir_only_without_losing_ir(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            source = Path(folder, 'wide.JPG')
            Image.new('RGB', (20, 16)).save(source)
            images = [self.image('a/DJI_0001_T.JPG', str(source)), self.image('b/DJI_0001_T.JPG')]
            runner = tt.RunnerDJI(0, 100, folder, images, images[0], True, [], naming_type='match_rgb',
                list_of_rgb_export=['RGB', 'RGB_CROP', 'SIDE_BY_SIDE'], list_of_ir_export=['IR', 'PICPIC'])
            errors, finished = [], []
            runner.signals.failed.connect(errors.append)
            runner.signals.finished.connect(lambda: finished.append(True))
            with patch.object(tt, 'process_raw_data') as raw, patch.object(tt, 'insert_th_in_rgb') as pip, \
                 patch.object(tt, 'rgb_crop_for_export', return_value=np.zeros((4, 5, 3), np.uint8)) as crop, \
                 patch.object(tt, 'export_side_by_side') as side:
                runner.run()
            self.assertFalse(errors)
            self.assertTrue(finished)
            self.assertEqual(raw.call_count, 2)
            by_image = {id(call.args[0]): call for call in raw.call_args_list}
            self.assertTrue(by_image[id(images[0])].kwargs['edges'])
            self.assertFalse(by_image[id(images[1])].kwargs['edges'])
            self.assertEqual(crop.call_count, 1)
            self.assertEqual(side.call_count, 1)
            self.assertEqual(pip.call_count, 1)
            self.assertTrue(Path(folder, 'RGB/wide.PNG').exists())

    def test_batch_worker_reports_errors_instead_of_silent_failure(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            image = self.image('photo.JPG')
            runner = tt.RunnerDJI(0, 100, folder, [image], image, False, [])
            errors, finished = [], []
            runner.signals.failed.connect(errors.append)
            runner.signals.finished.connect(lambda: finished.append(True))
            with patch.object(tt, 'process_raw_data', side_effect=ValueError('Broken SDK data')):
                runner.run()
            self.assertEqual(errors, ['Broken SDK data'])
            self.assertFalse(finished)

    def test_unvisited_export_buffers_are_not_kept_in_project_images(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            image = self.image('photo.JPG')
            image.has_data = False
            image.raw_data = None
            runner = tt.RunnerDJI(0, 100, folder, [image], image, False, [])
            exported = []
            def load_copy(working, *_args, **_kwargs):
                working.has_data = True
                working.raw_data = np.zeros((512, 640), np.float32)
                exported.append(working)
            with patch.object(tt, 'process_raw_data', side_effect=load_copy):
                runner.run()
            self.assertIsNot(exported[0], image)
            self.assertFalse(image.has_data)
            self.assertIsNone(image.raw_data)

    def test_sdk_failures_report_original_diagnostic_not_missing_raw_file(self):
        result = types.SimpleNamespace(returncode=-4, stdout='create R-JPEG dirp handle failed', stderr='')
        with patch('tools.core.subprocess.run', return_value=result):
            with self.assertRaisesRegex(RuntimeError, 'DJI SDK rejected.*R-JPEG dirp handle failed'):
                read_dji_image('source.JPG', 'output.raw')

    def test_sdk_paths_are_literal_and_do_not_start_a_command_shell(self):
        with tempfile.TemporaryDirectory(dir=RUNTIME) as folder:
            source = Path(folder, 'thermal & café photo.JPG')
            write_photo(source)
            result = types.SimpleNamespace(returncode=0, stdout='', stderr='')
            with patch('tools.core.subprocess.run', return_value=result) as run:
                self.assertTrue(read_dji_image(str(source), str(source.with_suffix('.raw'))))
            self.assertFalse(run.call_args.kwargs['shell'])
            self.assertEqual(run.call_args.args[0][2], str(source))

    def test_animation_keeps_mixed_native_resolutions_on_a_fixed_canvas(self):
        first = np.full((51, 65, 3), 40, np.uint8)
        second = np.full((102, 130, 3), 200, np.uint8)
        with patch.object(tt, 'cv_read_all_path', side_effect=[first, first, second]), \
             patch.object(tt.cv2, 'VideoWriter') as writer:
            tt.create_video(['a.png', 'b.png'], 'video.mp4', 3)
        self.assertEqual(writer.return_value.write.call_count, 2)
        frames = [call.args[0] for call in writer.return_value.write.call_args_list]
        self.assertEqual(frames[0].shape, (52, 66, 3))
        self.assertEqual(frames[1].shape, frames[0].shape)
        self.assertEqual(int(frames[1][26, 33, 0]), 200)
        writer.return_value.release.assert_called_once()

    def test_bad_animation_frame_releases_writer_and_reports_error(self):
        with patch.object(tt, 'cv_read_all_path', side_effect=[np.zeros((4, 6, 3), np.uint8), None]), \
             patch.object(tt.cv2, 'VideoWriter') as writer:
            with self.assertRaisesRegex(ValueError, 'Could not read animation frame'):
                tt.create_video(['a.png'], 'video.mp4', 3)
        writer.return_value.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()
