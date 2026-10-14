"""Projects survive cache cleanup, preserve numeric data and restore actual UI state."""
import io
import json
import tempfile
import time
import zipfile
from pathlib import Path
from threading import Event
from unittest.mock import patch

import cv2
import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, QSettings, QSignalBlocker, QTimer
from PyQt6.QtGui import QColor, QPixmap
from PyQt6.QtWidgets import QGraphicsLineItem, QGraphicsRectItem, QMessageBox

from test_polyline_measurements import QtTests, make_measurement, SAMPLE
from test_polygon_measurements import polygon
from main import DroneIrWindow
from gui.project_ui import LocateSourcesDialog
from tools import project_store as store
from tools.core import (CameraUndistorter, DroneModel, LineMeas, OrthoProcessedIm, PointMeas,
                        ProcessedIm, RectMeas)
from tools.analytics import snapshot_measurements


def ortho(folder, name='ir.png', rgb=True):
    path = str(Path(folder, name))
    pixels = np.full((20, 30, 3), 125, np.uint8)
    cv2.imwrite(path, pixels)
    rgb_path = str(Path(folder, 'rgb.png')) if rgb else ''
    if rgb:
        cv2.imwrite(rgb_path, pixels)
    matrix = np.arange(600, dtype=np.float32).reshape(20, 30) / 10
    matrix[0, 0] = np.nan
    return OrthoProcessedIm(path, rgb_path, matrix, valid_mask=np.isfinite(matrix))


def add_annotations(image):
    raw = image.raw_data_undis
    point = PointMeas(QPointF(4, 5))
    point.temp, point.name, point.visible = float(raw[5, 4]), 'spot_measure_1', False
    point.create_items()
    line = LineMeas(QGraphicsLineItem(QLineF(2, 2, 12, 2)))
    line.compute_data(raw)
    line.compute_highlights()
    line.create_items()
    line.name = 'line_measure_1'
    bent = make_measurement([(2, 3), (10, 3), (10, 12)], raw)
    bent.name = 'polyline_measure_1'
    rect = RectMeas(QGraphicsRectItem(QRectF(3, 3, 8, 6)))
    rect.compute_temp_data(rect.get_coord_from_item(rect.main_item), raw)
    rect.compute_highlights()
    rect.create_items()
    rect.name = 'rect_measure_1'
    area = polygon([(4, 4), (14, 4), (14, 14)], raw)
    area.name = 'polygon_measure_1'
    image.meas_point_list = [point]
    image.meas_line_list = [line]
    image.meas_polyline_list = [bent]
    image.meas_rect_list = [rect]
    image.meas_polygon_list = [area]
    for field in ('nb_meas_point', 'nb_meas_line', 'nb_meas_polyline', 'nb_meas_rect', 'nb_meas_polygon'):
        setattr(image, field, 1)


class ProjectStoreTests(QtTests):
    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.path = self.folder / 'session.tgp'
        warning = patch('gui.project_ui.QMessageBox.warning', return_value=QMessageBox.StandardButton.Cancel)
        self.warnings = warning.start()
        self.addCleanup(warning.stop)
        self.image = ortho(self.folder)
        add_annotations(self.image)

    def archive(self, session=None):
        store.write_project(self.path, store.snapshot_images([self.image], self.path, session))
        contents = store.read_project(self.path)
        self.addCleanup(contents.close)
        return contents

    def test_manifest_is_versioned_json_and_arrays_never_pickle(self):
        self.archive()
        with zipfile.ZipFile(self.path) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            self.assertEqual((manifest['format'], manifest['version']), (store.FORMAT, 1))
            self.assertIn('saved_at', manifest)
            for name in archive.namelist():
                if name.endswith('.npy'):
                    self.assertNotEqual(np.load(io.BytesIO(archive.read(name)), allow_pickle=False).dtype.kind, 'O')

    def test_all_five_annotations_round_trip_exact_samples_geometry_and_visibility(self):
        contents = self.archive()
        images = store.prepare_images(contents, self.path)
        self.addCleanup(images[0].processing_cache.close)
        restored = images[0]
        store.restore_annotations(restored, contents.manifest['images'][0], contents.arrays)
        store.ensure_annotation_items(restored, 'F')
        for kind, field in store.ANNOTATIONS.items():
            if not getattr(self.image, field):
                self.assertEqual(getattr(restored, field), [])
                continue
            original, loaded = getattr(self.image, field)[0], getattr(restored, field)[0]
            self.assertEqual(loaded.name, original.name)
            self.assertEqual(loaded.visible, original.visible)
            if kind != 'Spot':
                np.testing.assert_allclose(loaded.data_roi, original.data_roi, equal_nan=True)
            if kind in ('Polygon', 'Polyline'):
                self.assertEqual(loaded.vertices, original.vertices)
        np.testing.assert_array_equal(restored.meas_polygon_list[0].region_mask, self.image.meas_polygon_list[0].region_mask)
        np.testing.assert_allclose(restored.meas_polyline_list[0].sample_distances, self.image.meas_polyline_list[0].sample_distances)
        self.assertFalse(restored._project_items_pending)
        self.assertIn('°F', restored.meas_point_list[0].text_item.toPlainText())
        self.assertEqual(len(snapshot_measurements(images)), 5)

    def test_ortho_mask_and_temperatures_survive_deleted_original_work_files(self):
        contents = self.archive()
        Path(self.image.path).unlink()
        Path(self.image.rgb_path).unlink()
        images = store.prepare_images(contents, self.path)
        self.addCleanup(images[0].processing_cache.close)
        np.testing.assert_allclose(images[0].raw_data_undis, self.image.raw_data_undis, equal_nan=True)
        np.testing.assert_array_equal(images[0].ortho_valid_mask, self.image.ortho_valid_mask)
        self.assertTrue(Path(images[0].rgb_path).is_file())

    def test_custom_overlays_and_legends_are_embedded_not_cache_references(self):
        custom = self.folder / 'custom.png'
        cv2.imwrite(str(custom), np.zeros((6, 8, 3), np.uint8))
        self.image.custom_images = [str(custom)]
        self.image.custom_image_legend_params = [{'legend_type': 'histo', 'tmin': 2, 'tmax': 40}]
        contents = self.archive()
        custom.unlink()
        images = store.prepare_images(contents, self.path)
        self.addCleanup(images[0].processing_cache.close)
        self.assertTrue(Path(images[0].custom_images[0]).is_file())
        self.assertEqual(images[0].custom_image_legend_params, self.image.custom_image_legend_params)

    def test_cancellation_and_io_failure_preserve_existing_project(self):
        snapshot = store.snapshot_images([self.image], self.path)
        store.write_project(self.path, snapshot)
        before = self.path.read_bytes()
        with self.assertRaises(InterruptedError):
            store.write_project(self.path, snapshot, cancelled=lambda: True)
        with patch('tools.project_store.os.replace', side_effect=OSError('disk error')):
            with self.assertRaises(OSError):
                store.write_project(self.path, snapshot)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.folder.glob('.thermogram-*.tmp')), [])

    def test_mid_save_cancel_discards_staging_file(self):
        event = Event()
        with self.assertRaises(InterruptedError):
            store.write_project(self.path, store.snapshot_images([self.image], self.path), event.is_set,
                                lambda *_: event.set())
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.folder.glob('.thermogram-*.tmp')), [])

    def test_read_cancellation_has_no_result(self):
        self.archive()
        with self.assertRaises(InterruptedError):
            store.read_project(self.path, cancelled=lambda: True)

    def tamper(self, edit, extra=None):
        self.archive()
        with zipfile.ZipFile(self.path) as archive:
            data = {name: archive.read(name) for name in archive.namelist()}
        manifest = json.loads(data['manifest.json'])
        edit(manifest)
        data['manifest.json'] = json.dumps(manifest).encode()
        if extra:
            data.update(extra)
        with zipfile.ZipFile(self.path, 'w') as archive:
            for name, content in data.items():
                archive.writestr(name, content)

    def test_future_versions_are_rejected(self):
        self.tamper(lambda manifest: manifest.update(version=999))
        with self.assertRaisesRegex(ValueError, 'version'):
            store.read_project(self.path)

    def test_path_traversal_is_rejected_without_extracting(self):
        self.tamper(lambda _: None, {'assets/../../escape.txt': b'bad'})
        with self.assertRaisesRegex(ValueError, 'path'):
            store.read_project(self.path)
        self.assertFalse((self.folder / 'escape.txt').exists())

    def test_missing_arrays_and_invalid_sample_indices_are_rejected(self):
        self.tamper(lambda m: m['images'][0]['annotations'][1]['arrays'].update(data_roi='assets/missing.npy'))
        with self.assertRaisesRegex(ValueError, 'missing'):
            store.read_project(self.path)
        data = io.BytesIO()
        np.save(data, np.array([9999999], dtype=int), allow_pickle=False)
        self.tamper(lambda m: m['images'][0]['annotations'][1]['arrays'].update(local_maxima='assets/invalid.npy'),
                    {'assets/invalid.npy': data.getvalue()})
        with self.assertRaisesRegex(ValueError, 'index'):
            store.read_project(self.path)

    def test_unsafe_object_arrays_are_rejected(self):
        data = io.BytesIO()
        np.save(data, np.array([{'unsafe': 1}], dtype=object), allow_pickle=True)
        self.tamper(lambda _: None, {'assets/unsafe.npy': data.getvalue()})
        with self.assertRaisesRegex(ValueError, 'numeric'):
            store.read_project(self.path)

    def test_duplicate_members_are_rejected(self):
        self.archive()
        with zipfile.ZipFile(self.path, 'a') as archive:
            with self.assertWarns(UserWarning):
                archive.writestr('manifest.json', '{}')
        with self.assertRaisesRegex(ValueError, 'archive'):
            store.read_project(self.path)

    def test_relative_source_references_work_when_whole_folder_moves(self):
        source = self.folder / 'photos' / 'thermal.jpg'
        source.parent.mkdir()
        source.write_bytes(b'photo')
        reference = store.path_reference(source, self.path)
        moved = self.folder / 'moved'
        moved.mkdir()
        source.parent.rename(moved / 'photos')
        self.assertEqual(store.resolve_reference(reference, moved / 'session.tgp'), str((moved / 'photos' / 'thermal.jpg').resolve()))

    def test_explicit_relink_overrides_old_reference(self):
        old = str(self.folder / 'gone.jpg')
        ref = {'absolute': old, 'relative': 'gone.jpg'}
        self.assertEqual(store.resolve_reference(ref, self.path), '')
        self.assertEqual(store.resolve_reference(ref, self.path, {old: SAMPLE}), str(Path(SAMPLE).resolve()))

    def test_mixed_drone_settings_and_calibrations_round_trip_lazily(self):
        images = []
        for name in ('M3T', 'M5T'):
            model = DroneModel(name)
            image = ProcessedIm(SAMPLE, '', '', CameraUndistorter(model.ir_xml_path), model, delayed_compute=True)
            image.zoom = 2.4 if name == 'M3T' else 2.8
            image.correct_rgb_distortion = True
            images.append(image)
        images[0].tmin_shown, images[0].tmax_shown = 1.25, 44.75
        with patch('tools.core.extract_raw_data', side_effect=AssertionError('Save must not use SDK')):
            store.write_project(self.path, store.snapshot_images(images, self.path))
        contents = store.read_project(self.path)
        self.addCleanup(contents.close)
        raw = np.arange(120, dtype=np.float32).reshape(10, 12)
        with patch('tools.core.extract_raw_data', return_value=(raw, raw)) as sdk:
            restored = store.prepare_images(contents, self.path)
        self.addCleanup(restored[0].processing_cache.close)
        self.assertEqual(sdk.call_count, 1)
        self.assertFalse(restored[1].has_data)
        self.assertEqual([im.drone_model.name for im in restored], ['M3T', 'M5T'])
        self.assertEqual([im.zoom for im in restored], [2.4, 2.8])
        self.assertEqual((restored[0].tmin_shown, restored[0].tmax_shown), (1.25, 44.75))
        self.assertTrue(Path(restored[1].drone_model.ir_xml_path).is_file())


class ProjectUiTests(QtTests):
    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.window = DroneIrWindow()
        self.addCleanup(self.close_window)
        self.window.show()
        self.app.processEvents()
        self.window.project.settings = QSettings(str(self.folder / 'settings.ini'), QSettings.Format.IniFormat)
        self.path = self.folder / 'session.tgp'
        warning = patch('gui.project_ui.QMessageBox.warning', return_value=QMessageBox.StandardButton.Cancel)
        self.warnings = warning.start()
        self.addCleanup(warning.stop)

    def close_window(self):
        self.window.project.tracked = False
        self.window.close()
        self.app.processEvents()

    def wait_ready(self):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.app.processEvents()
            if (not self.window.project.restoring and self.window._preview_jobs.active is None
                    and getattr(self.window, '_dual_rgb_worker', None) is None):
                return
            time.sleep(.005)
        self.fail('Project preview did not settle')

    def populate(self, custom=False):
        image = ortho(self.folder)
        add_annotations(image)
        image.remarks = 'Saved notes: café / façade'
        image.include_in_report = False
        image.colormap = 'inferno'
        image.tmin_shown, image.tmax_shown = 5.125, 42.875
        image.measurement_category_visibility = {'Line measurements': False}
        if custom:
            image.custom_images = [image.rgb_path]
            image.custom_image_legend_params = [None]
            image.nb_custom_imgs = 1
        snapshot = store.snapshot_images([image], self.path, {'temp_unit': 'F', 'active_image': 0})
        store.write_project(self.path, snapshot)
        self.assertTrue(self.window.project.load(str(self.path)), str(self.warnings.call_args_list))
        self.wait_ready()
        return image

    def test_menu_shortcuts_and_save_enablement(self):
        self.assertEqual(self.window.actionSave_project.shortcut().toString(), 'Ctrl+S')
        self.assertEqual(self.window.actionLoad_project.shortcut().toString(), 'Ctrl+O')
        self.assertFalse(self.window.actionSave_project.isEnabled())
        self.populate()
        self.assertTrue(self.window.actionSave_project.isEnabled())

    def test_save_load_restores_settings_annotations_notes_selection_and_zoom(self):
        self.populate()
        w = self.window
        w.show()
        self.app.processEvents()
        w.viewer.fitInView()
        w.viewer.scale(2., 2.)
        w.viewer._zoom = 3
        w.viewer.centerOn(QPointF(14, 8))
        w.select_annotation(w.work_image.meas_polygon_list[0])
        w.pushButton_hide_markers.setChecked(True)
        w.picture_navigation.summary_toggle.setChecked(False)
        w.picture_navigation.size_slider.setValue(150)
        w.work_image.remarks = 'A revised note'
        self.assertTrue(w.project.save(str(self.path)))
        saved = w.project.capture_session()
        w.full_reset()
        self.assertTrue(w.project.load(str(self.path)), str(self.warnings.call_args_list))
        self.wait_ready()
        self.assertEqual(w.temp_unit, 'F')
        self.assertEqual(w.work_image.remarks, 'A revised note')
        self.assertFalse(w.work_image.include_in_report)
        self.assertTrue(w.viewer.temperature_markers_hidden)
        self.assertFalse(w.work_image.meas_point_list[0].visible)
        self.assertIs(w.viewer.selected_annotation, w.work_image.meas_polygon_list[0])
        self.assertAlmostEqual(w.work_image.tmin_shown, 5.125)
        self.assertEqual(w.picture_navigation.size_slider.value(), 150)
        self.assertFalse(w.picture_navigation.summary_toggle.isChecked())
        self.assertAlmostEqual(w.project.capture_session()['single_view']['zoom'], saved['single_view']['zoom'], places=3)
        self.assertFalse(w.project.dirty())

    def test_custom_view_and_dual_rgb_processing_mode_restore(self):
        self.populate(custom=True)
        w = self.window
        with QSignalBlocker(w.comboBox_dual_rgb_resolution):
            w.comboBox_dual_rgb_resolution.setCurrentIndex(3)
        w.comboBox_view.setCurrentIndex(2)
        self.wait_ready()
        self.assertTrue(w.project.save(str(self.path)))
        w.full_reset()
        self.assertTrue(w.project.load(str(self.path)), str(self.warnings.call_args_list))
        self.wait_ready()
        self.assertEqual(w.comboBox_view.currentIndex(), 2)
        self.assertEqual(w.comboBox_dual_rgb_resolution.currentIndex(), 3)
        self.assertTrue(Path(w.work_image.custom_images[0]).is_file())

    def test_processing_tab_and_multiple_measurement_selection_restore(self):
        self.populate()
        w = self.window
        selected = [w.work_image.meas_point_list[0], w.work_image.meas_polygon_list[0]]
        w.show_processing_tab('Diagnostics')
        w.select_annotations(selected, selected[1])
        self.assertTrue(w.project.save(str(self.path)))
        w.full_reset()
        self.assertTrue(w.project.load(str(self.path)), str(self.warnings.call_args_list))
        self.wait_ready()
        self.assertEqual(w.processing_tabs.currentIndex(), 3)
        self.assertEqual(len(w._selected_measurements()), 2)
        self.assertIs(w.viewer.selected_annotation, w.work_image.meas_polygon_list[0])
        self.assertTrue(w.processing_tabs.widget(3).isAncestorOf(w.plainTextEdit_remarks))
        self.assertEqual(w.plainTextEdit_remarks.toPlainText(), w.work_image.remarks)

    def test_legacy_single_measurement_selection_still_restores(self):
        self.populate()
        w = self.window
        session = w.project.capture_session()
        for field in ('selected_annotations', 'processing_tab', 'measurement_splitter'):
            session.pop(field, None)
        session['selected_annotation'] = ['Polygon', 0]
        store.write_project(self.path, store.snapshot_images(w.images, self.path, session))
        self.assertTrue(w.project.load(str(self.path)), str(self.warnings.call_args_list))
        self.wait_ready()
        self.assertIs(w.viewer.selected_annotation, w.work_image.meas_polygon_list[0])

    def test_dual_view_restores_zoom_and_matching_focus_in_both_pictures(self):
        self.populate()
        w = self.window
        w.tabWidget.setCurrentIndex(1)
        self.wait_ready()
        dual = w.dual_viewer
        dual._zoom_at(dual.view1, dual.view1.viewport().rect().center(), 3)
        dual._sync_focus(QPointF(.6, .4))
        self.assertTrue(w.project.save(str(self.path)))
        saved = w.project.capture_session()['dual_view']
        w.full_reset()
        self.assertTrue(w.project.load(str(self.path)), str(self.warnings.call_args_list))
        self.wait_ready()
        self.assertEqual(w.tabWidget.currentIndex(), 1)
        self.assertAlmostEqual(dual.zoom_scale, 3.)
        for view in (dual.view1, dual.view2):
            center = dual._normalized_scene_point(view, view.mapToScene(view.viewport().rect().center()))
            self.assertAlmostEqual(center.x(), saved['focus'][0], delta=.01)
            self.assertAlmostEqual(center.y(), saved['focus'][1], delta=.01)

    def test_mixed_drone_project_restores_nonfirst_picture_without_loading_others(self):
        models = [DroneModel('M3T'), DroneModel('M5T')]
        images = [ProcessedIm(SAMPLE, '', '', CameraUndistorter(model.ir_xml_path), model, delayed_compute=True)
                  for model in models]
        images[1].tmin_shown, images[1].tmax_shown = 5, 40
        image = ortho(self.folder)
        add_annotations(image)
        images[0].meas_point_list = image.meas_point_list
        images[1].meas_polygon_list = image.meas_polygon_list
        store.write_project(self.path, store.snapshot_images(images, self.path, {'active_image': 1}))
        raw = np.arange(600, dtype=np.float32).reshape(20, 30) / 10
        with patch('tools.core.extract_raw_data', return_value=(raw, raw)) as sdk:
            self.assertTrue(self.window.project.load(str(self.path)), str(self.warnings.call_args_list))
            self.wait_ready()
        self.assertEqual(sdk.call_count, 1)
        self.assertEqual(self.window.active_image, 1)
        self.assertEqual(self.window.drone_model.name, 'M5T')
        self.assertEqual(self.window.picture_navigation.model.active_row, 1)
        self.assertFalse(self.window.images[0].has_data)
        self.assertEqual(len(snapshot_measurements(self.window.images)), 2)
        self.assertTrue(self.window.actionProcess_all.isEnabled())
        self.assertTrue(self.window.project.save(str(self.path)))

    def test_preview_failure_releases_project_restore_lock(self):
        self.populate()
        self.window.project.restoring = True
        self.window.project.pending_dual = {'zoom': 2, 'focus': [.5, .5]}
        self.window.project.preview_failed()
        self.assertFalse(self.window.project.restoring)
        self.assertTrue(self.window.actionSave_project.isEnabled())

    def test_reopened_project_can_export_visible_annotations_and_selected_legend(self):
        self.populate()
        self.window.comboBox_legend_type.setCurrentIndex(1)
        self.app.processEvents()
        self.assertTrue(self.window.project.save(str(self.path)))
        self.window.full_reset()
        self.assertTrue(self.window.project.load(str(self.path)), str(self.warnings.call_args_list))
        self.wait_ready()
        result = self.window.save_image(folder=str(self.folder), filename='restored.png',
                                         include_measurements=True, include_legend=True)
        exported = QPixmap(result)
        photo = self.window.viewer._photo.pixmap()
        self.assertFalse(exported.isNull())
        self.assertGreater(exported.width(), photo.width())
        self.assertEqual(self.window.comboBox_legend_type.currentIndex(), 1)
        self.assertEqual(len(self.window.viewer._annotations), 5)

    def test_save_as_uses_new_path_and_closing_cancel_keeps_session_open(self):
        self.populate()
        new_path = str(self.folder / 'another.tgp')
        with patch('gui.project_ui.QFileDialog.getSaveFileName', return_value=(new_path, '')):
            self.assertTrue(self.window.project.save_as())
        self.assertEqual(self.window.project.path, new_path)
        self.assertTrue(self.path.exists())
        self.window.work_image.remarks = 'Not yet saved'
        with patch('gui.project_ui.QMessageBox.warning', return_value=QMessageBox.StandardButton.Cancel):
            self.window.close()
        self.assertTrue(self.window.isVisible())
        self.assertTrue(self.window.images)

    def test_no_dataset_scan_or_sdk_is_done_by_dirty_title_monitor(self):
        self.populate()
        with patch.object(self.window.project, 'token', side_effect=AssertionError('dataset scan')), \
             patch('tools.core.extract_raw_data', side_effect=AssertionError('SDK')):
            self.window.project.poll()

    def test_new_session_is_unsaved_and_reset_cancel_preserves_it(self):
        self.populate()
        self.window.project.new_session()
        self.assertTrue(self.window.project.dirty())
        self.assertEqual(self.window.project.path, '')
        with patch('gui.project_ui.QMessageBox.warning', return_value=QMessageBox.StandardButton.Cancel):
            self.window.project.reset_requested()
        self.assertTrue(self.window.images)

    def test_background_cancellation_waits_for_worker_before_returning(self):
        from PyQt6.QtWidgets import QProgressDialog
        acknowledged = []
        def operation(cancelled, progress):
            deadline = time.monotonic() + 2
            while not cancelled() and time.monotonic() < deadline:
                time.sleep(.005)
            acknowledged.append(True)
            raise InterruptedError('cancelled')
        def cancel():
            for dialog in self.window.findChildren(QProgressDialog):
                dialog.canceled.emit()
        QTimer.singleShot(30, cancel)
        self.assertIsNone(self.window.project.run_job('Testing cancellation', operation))
        self.assertEqual(acknowledged, [True])
        self.assertFalse(self.window.project.busy)

    def test_dirty_detection_and_save_discard_cancel_guard(self):
        self.populate()
        self.assertFalse(self.window.project.dirty())
        self.window.work_image.remarks = 'Changed'
        self.assertTrue(self.window.project.dirty())
        with patch('gui.project_ui.QMessageBox.warning', return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(self.window.project.confirm_discard())
            self.window.project.reset_requested()
            self.assertTrue(self.window.images)
        with patch('gui.project_ui.QMessageBox.warning', return_value=QMessageBox.StandardButton.Discard):
            self.assertTrue(self.window.project.confirm_discard())
        with patch('gui.project_ui.QMessageBox.warning', return_value=QMessageBox.StandardButton.Save), \
             patch.object(self.window.project, 'save', return_value=False):
            self.assertFalse(self.window.project.confirm_discard())

    def test_failed_or_cancelled_load_keeps_current_session(self):
        self.populate()
        old = self.window.work_image
        bad = self.folder / 'broken.tgp'
        bad.write_bytes(b'invalid file')
        with patch('gui.project_ui.QMessageBox.warning') as message:
            self.assertFalse(self.window.project.load(str(bad)))
        message.assert_called_once()
        self.assertIs(self.window.work_image, old)
        with patch('gui.project_ui.QFileDialog.getOpenFileName', return_value=('', '')):
            self.assertFalse(self.window.project.load())
        self.assertIs(self.window.work_image, old)

    def test_recent_projects_persist_deduplicate_and_limit(self):
        for number in range(15):
            self.window.project.remember(str(self.folder / f'{number}.tgp'))
        self.window.project.remember(str(self.folder / '14.tgp'))
        self.assertEqual(len(self.window.project.recent_paths()), 10)
        self.assertEqual(Path(self.window.project.recent_paths()[0]).name, '14.tgp')
        settings = QSettings(str(self.folder / 'settings.ini'), QSettings.Format.IniFormat)
        self.assertEqual(len(settings.value('projects/recent', [], type=list)), 10)
        with patch('gui.project_ui.QMessageBox.question', return_value=QMessageBox.StandardButton.Yes):
            self.assertFalse(self.window.project.open_recent(str(self.folder / '14.tgp')))
        self.assertEqual(len(self.window.project.recent_paths()), 9)
        self.window.project.clear_recents()
        self.assertEqual(self.window.project.recent_paths(), [])

    def test_background_save_keeps_event_loop_responsive(self):
        self.populate()
        ticks = []
        timer = QTimer()
        timer.timeout.connect(lambda: ticks.append(True))
        timer.start(10)
        original = store.write_project
        def slow(*args, **kwargs):
            time.sleep(.15)
            return original(*args, **kwargs)
        try:
            with patch.object(store, 'write_project', side_effect=slow):
                self.assertTrue(self.window.project.save(str(self.path)))
        finally:
            timer.stop()
        self.assertGreater(len(ticks), 5)

    def test_missing_sources_dialog_only_enables_open_when_all_files_located(self):
        dialog = LocateSourcesDialog({'missing1.jpg': 'thermal', 'missing2.jpg': 'rgb'}, self.window.project)
        open_button = dialog.buttons.button(dialog.buttons.StandardButton.Open)
        self.assertFalse(open_button.isEnabled())
        dialog.assign(0, SAMPLE)
        self.assertFalse(open_button.isEnabled())
        dialog.assign(1, SAMPLE)
        self.assertTrue(open_button.isEnabled())
        self.assertEqual(len(dialog.overrides), 2)
        dialog.close()
