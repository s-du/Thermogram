"""Project lifecycle and UI. Persistence never depends on the processing cache."""
import hashlib
import json
import os
from pathlib import Path
from threading import Event

from PyQt6.QtCore import (QByteArray, QItemSelectionModel, QObject, QPointF, QRunnable,
                          QSettings, QSignalBlocker, QThreadPool, QTimer, Qt, pyqtSignal)
from PyQt6.QtGui import QAction, QColor, QIcon, QKeySequence
from PyQt6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                             QLabel, QMenu, QMessageBox, QProgressDialog, QPushButton,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

import resources as res
from tools import project_store as store
from utils.config import config
from utils.ui import InfoTipButton
from utils.toolbar import set_category_icon

CHECKBOXES = ('checkBox_edges', 'checkBox_legend', 'checkBox_keep_temp', 'checkBox_keep_palette',
              'checkBox_keep_radiometric', 'pushButton_hide_markers')
COMBOBOXES = ('comboBox_legend_type', 'comboBox_edge_overlay_selection', 'comboBox_dual_rgb_resolution')
GLOBAL_FIELDS = ('edge_color', 'edge_blur', 'edge_bil', 'edge_blur_size', 'edge_method', 'edge_opacity',
                 'correct_rgb_distortion', 'save_colormap_info', 'thermal_param',
                 'ortho_georeferenced', 'ortho_aligned_same_resolution')


class _Signals(QObject):
    finished = pyqtSignal(object, object)
    progress = pyqtSignal(int, int)


class _ProjectJob(QRunnable):
    def __init__(self, function, cancelled):
        super().__init__()
        self.function, self.cancelled, self.signals = function, cancelled, _Signals()

    def run(self):
        try:
            result, error = self.function(self.cancelled.is_set, self.signals.progress.emit), None
        except Exception as exc:
            result, error = None, exc
        self.signals.finished.emit(result, error)


class LocateSourcesDialog(QDialog):
    """Never guess between duplicate basenames; ambiguous files need an explicit choice."""
    def __init__(self, missing, controller):
        super().__init__(controller.window)
        self.controller, self.paths, self.overrides = controller, list(missing), {}
        self.setWindowTitle('Locate project photos')
        self.resize(860, 400)
        layout = QVBoxLayout(self)
        heading = QHBoxLayout()
        heading.addWidget(QLabel('Locate the missing source photos.'))
        heading.addStretch()
        self.sources_info = InfoTipButton(
            'Locate the folder containing your original photos, or browse for each file. '
            'Folder search includes subfolders; duplicate filenames require an explicit choice.\n'
            'Your current session stays open until every source has been found.',
            self, name='Locating source photos information')
        heading.addWidget(self.sources_info)
        layout.addLayout(heading)
        folder = QPushButton(QIcon(res.find('img/svg_icons/browse.svg')), 'Locate folder…')
        folder.clicked.connect(self.locate_folder)
        layout.addWidget(folder)
        self.table = QTableWidget(len(self.paths), 3)
        self.table.setHorizontalHeaderLabels(['Original source', 'Located file', ''])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for row, original in enumerate(self.paths):
            self.table.setItem(row, 0, QTableWidgetItem(f'{missing[original].upper()} · {original}'))
            self.table.setItem(row, 1, QTableWidgetItem('Not found'))
            button = QPushButton(QIcon(res.find('img/svg_icons/browse.svg')), 'Browse…')
            button.clicked.connect(lambda _, r=row: self.locate_file(r))
            self.table.setCellWidget(row, 2, button)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setColumnWidth(0, 365)
        self.table.setColumnWidth(1, 310)
        self.table.setColumnWidth(2, 110)
        layout.addWidget(self.table)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.buttons.button(QDialogButtonBox.StandardButton.Open).setEnabled(False)

    def assign(self, row, path):
        if Path(path).is_file():
            self.overrides[self.paths[row]] = str(Path(path).resolve())
            self.table.item(row, 1).setText(str(path))
            self.buttons.button(QDialogButtonBox.StandardButton.Open).setEnabled(len(self.overrides) == len(self.paths))

    def locate_file(self, row):
        path, _ = QFileDialog.getOpenFileName(self, 'Locate ' + Path(self.paths[row]).name, '', 'Images (*);;All files (*)')
        if path:
            self.assign(row, path)

    def locate_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Locate source photos (including subfolders)')
        if not folder:
            return
        def scan(cancelled, progress):
            matches = {}
            needed = {Path(path).name.casefold() for path in self.paths}
            for path in Path(folder).rglob('*'):
                if cancelled():
                    raise InterruptedError('Source search cancelled')
                if path.name.casefold() in needed and path.is_file():
                    matches.setdefault(path.name.casefold(), []).append(str(path))
            return matches
        matches = self.controller.run_job('Searching for source photos…', scan)
        if matches is not None:
            for row, original in enumerate(self.paths):
                candidates = matches.get(Path(original).name.casefold(), [])
                if len(candidates) == 1:
                    self.assign(row, candidates[0])


class ProjectController(QObject):
    def __init__(self, window, settings=None):
        super().__init__(window)
        self.window = window
        self.settings = settings if settings is not None else QSettings('Thermogram', 'Thermogram')
        self.path = ''
        self.contents = None
        self.tracked = False
        self.baseline = None
        self.baseline_session = None
        self.modified_hint = False
        self.restoring = False
        self.busy = False
        self.pending_single = self.pending_dual = None
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.original_title = window.windowTitle().replace('[*]', '')
        self.setup_menu()
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        # Dirty-title monitoring is signal-driven, not a whole-dataset scan on
        # every timer tick. Confirmation still compares an exact state token.
        for widget in window.findChildren(QObject):
            for signal in ('textChanged', 'toggled', 'currentIndexChanged'):
                if hasattr(widget, signal):
                    getattr(widget, signal).connect(self.mark_dirty)
                    break
        window.model.itemChanged.connect(self.mark_dirty)
        window.model.rowsInserted.connect(self.mark_dirty)
        window.model.rowsRemoved.connect(self.mark_dirty)

    def mark_dirty(self, *_):
        if self.tracked and not self.restoring and not self.busy:
            self.modified_hint = True

    def poll(self):
        if self.tracked and not self.restoring and self.baseline_session is not None:
            self.modified_hint |= self.capture_session() != self.baseline_session
        self.refresh()

    def setup_menu(self):
        window = self.window
        anchor = window.menuFile.actions()[0]
        actions = []
        for name, text, shortcut, callback, icon in (
                ('actionLoad_project', 'Load Project…', QKeySequence.StandardKey.Open, self.load, 'browse.svg'),
                ('actionSave_project', 'Save Project', QKeySequence.StandardKey.Save, self.save, 'save_project.svg'),
                ('actionSave_project_as', 'Save Project As…', QKeySequence.StandardKey.SaveAs, self.save_as, 'save_project_as.svg')):
            action = QAction(text, window)
            set_category_icon(action, icon, 'files')
            action.setObjectName(name)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(lambda checked=False, fn=callback: fn())
            setattr(window, name, action)
            window.menuFile.insertAction(anchor, action)
            actions.append(action)
        self.recent_menu = QMenu('Recent Projects', window.menuFile)
        window.menuFile.insertMenu(anchor, self.recent_menu)
        window.menuFile.insertSeparator(anchor)
        window.menuFile.aboutToShow.connect(self.refresh)
        self.recent_menu.aboutToShow.connect(self.rebuild_recents)
        self.rebuild_recents()
        self.refresh()

    def recent_paths(self):
        paths = self.settings.value('projects/recent', [], type=list)
        result = []
        for path in paths:
            if isinstance(path, str) and path and os.path.normcase(path) not in {os.path.normcase(p) for p in result}:
                result.append(path)
        return result[:10]

    def remember(self, path):
        path = str(Path(path).resolve())
        paths = [path] + [p for p in self.recent_paths() if os.path.normcase(p) != os.path.normcase(path)]
        self.settings.setValue('projects/recent', paths[:10])
        self.settings.sync()
        self.rebuild_recents()

    def rebuild_recents(self):
        self.recent_menu.clear()
        paths = self.recent_paths()
        for index, path in enumerate(paths, 1):
            action = self.recent_menu.addAction(f'&{index}  ' + f'{Path(path).name} — {Path(path).parent}'.replace('&', '&&'))
            action.setToolTip(path)
            action.triggered.connect(lambda checked=False, p=path: self.open_recent(p))
        if not paths:
            self.recent_menu.addAction('No recent projects').setEnabled(False)
        else:
            self.recent_menu.addSeparator()
            self.recent_menu.addAction('Clear Recent Projects', self.clear_recents)

    def clear_recents(self):
        self.settings.setValue('projects/recent', [])
        self.settings.sync()
        self.rebuild_recents()

    def open_recent(self, path):
        if not Path(path).is_file():
            reply = QMessageBox.question(self.window, 'Project not found',
                f'The project file is no longer at:\n{path}\n\nRemove it from Recent Projects?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.Yes:
                self.settings.setValue('projects/recent', [p for p in self.recent_paths() if p != path])
                self.rebuild_recents()
            return False
        return self.load(path)

    def capture_session(self):
        w = self.window
        selected = w.viewer.selected_annotation
        selected_key = None
        selected_keys = []
        selected_ids = {id(annotation) for annotation in w._selected_measurements()}
        for kind, field in store.ANNOTATIONS.items():
            for index, annotation in enumerate(getattr(w.work_image, field, [])):
                if annotation is selected:
                    selected_key = [kind, index]
                if id(annotation) in selected_ids:
                    selected_keys.append([kind, index])
        session = {
            'active_image': w.active_image, 'current_view': w.comboBox_view.currentIndex(),
            'viewer_tab': w.tabWidget.currentIndex(), 'temp_unit': w.temp_unit,
            'checkboxes': {name: getattr(w, name).isChecked() for name in CHECKBOXES},
            'comboboxes': {name: getattr(w, name).currentText() for name in COMBOBOXES},
            'global': {name: store.json_value(getattr(w, name)) for name in GLOBAL_FIELDS},
            'measurement_color': w.viewer.pen_meas.color().name(QColor.NameFormat.HexArgb),
            'selected_annotation': selected_key,
            'selected_annotations': selected_keys,
            'processing_tab': w.processing_tabs.currentIndex(),
            'measurement_splitter': w.measurement_splitter.sizes(),
            'selected_pictures': w.picture_navigation.selected_rows(),
            'thumbnail_size': w.picture_navigation.size_slider.value(),
            'summary_open': w.picture_navigation.summary_toggle.isChecked(),
            'geometry': bytes(w.saveGeometry().toBase64()).decode('ascii'),
            'docks': bytes(w.saveState().toBase64()).decode('ascii'),
            'style_mode': w.selected_style_mode, 'qt_style': w.selected_qt_style_name,
            'single_view': {}, 'dual_view': {},
        }
        viewer = w.viewer
        rect = viewer._photo.boundingRect()
        if (viewer.has_photo() and rect.width() and rect.height()
                and viewer.viewport().width() > 1 and viewer.viewport().height() > 1):
            center = viewer.mapToScene(viewer.viewport().rect().center())
            fit = min(viewer.viewport().width() / rect.width(), viewer.viewport().height() / rect.height())
            session['single_view'] = {'focus': [round(center.x() / rect.width(), 6), round(center.y() / rect.height(), 6)],
                                      'zoom': round(viewer.transform().m11() / fit, 6)}
        dual = w.dual_viewer
        if not dual.scene1.sceneRect().isNull():
            center = dual._normalized_scene_point(dual.view1, dual.view1.mapToScene(dual.view1.viewport().rect().center()))
            session['dual_view'] = {'focus': [round(center.x(), 6), round(center.y(), 6)], 'zoom': dual.zoom_scale}
        return session

    def token(self):
        """Lightweight change detection: no array hashing, file decoding or SDK."""
        w = self.window
        session = self.capture_session()
        state = [session, []]
        for image in w.images:
            measurements = []
            for kind, field in store.ANNOTATIONS.items():
                for annotation in getattr(image, field, []):
                    if kind == 'Spot':
                        points = [annotation.qpoint]
                    elif kind in ('Polyline', 'Polygon', 'Segmentation'):
                        points = annotation.vertices
                    elif kind == 'Line':
                        points = [annotation.main_item.line().p1(), annotation.main_item.line().p2()]
                    else:
                        points = [annotation.main_item.rect().topLeft(), annotation.main_item.rect().bottomRight()]
                    measurements.append([kind, [[p.x(), p.y()] for p in points],
                        {key: store.json_value(getattr(annotation, key)) for key in store.ANNOTATION_FIELDS if hasattr(annotation, key)}])
            state[1].append([image.path,
                {key: store.json_value(getattr(image, key)) for key in store.IMAGE_FIELDS if hasattr(image, key)},
                measurements, getattr(image, 'custom_images', []), getattr(image, 'custom_image_legend_params', [])])
        return hashlib.sha256(json.dumps(state, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def dirty(self):
        modified = bool(self.tracked and self.window.images and not self.restoring and
                        (self.baseline is None or self.token() != self.baseline))
        self.modified_hint = modified
        return modified

    def refresh(self):
        enabled = bool(self.window.images) and not self.busy and not self.restoring
        self.window.actionSave_project.setEnabled(enabled)
        self.window.actionSave_project_as.setEnabled(enabled)
        self.window.actionLoad_project.setEnabled(not self.busy)
        self.window._sync_session_actions()
        name = Path(self.path).name if self.path else ('Untitled project' if self.tracked else '')
        self.window.setWindowTitle(f'{name + " — " if name else ""}{self.original_title}[*]')
        self.window.setWindowModified(self.modified_hint)

    def new_session(self):
        self.tracked, self.baseline, self.path = True, None, ''
        self.baseline_session, self.modified_hint = None, True
        self.refresh()

    def reset(self):
        self.tracked, self.baseline, self.path = False, None, ''
        self.baseline_session, self.modified_hint = None, False
        self.restoring = False
        self.pending_single = self.pending_dual = None
        if self.contents is not None:
            self.contents.close()
            self.contents = None
        self.refresh()

    def confirm_discard(self):
        if not self.dirty():
            return True
        reply = QMessageBox.warning(self.window, 'Unsaved project',
            'Save your working session before closing this project?',
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save)
        if reply == QMessageBox.StandardButton.Save:
            return self.save()
        return reply == QMessageBox.StandardButton.Discard

    def reset_requested(self):
        if self.confirm_discard():
            self.window.full_reset()

    def settle(self):
        def pending():
            w = self.window
            return (getattr(w, '_navigation_target', None) is not None or w._preview_jobs.active is not None
                    or any(job.active is not None for job in getattr(w, '_area_jobs', set())))
        if not pending():
            return True
        dialog = QProgressDialog('Finishing current image processing…', 'Cancel', 0, 0, self.window)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        timer = QTimer(dialog)
        timer.timeout.connect(lambda: dialog.accept() if not pending() else None)
        timer.start(25)
        outcome = dialog.exec()
        timer.stop()
        dialog.deleteLater()
        return outcome == QDialog.DialogCode.Accepted

    def run_job(self, label, function):
        """Modal UI remains responsive; wait for cancellation acknowledgement before cleanup."""
        cancelled = Event()
        result, failures = [], []
        dialog = QProgressDialog(label, 'Cancel', 0, 0, self.window)
        dialog.setWindowTitle('Thermogram project')
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        job = _ProjectJob(function, cancelled)
        def finished(value, exc):
            if exc is not None:
                failures.append(exc)
            else:
                result.append(value)
            dialog.accept()
        def progress(current, total):
            dialog.setRange(0, max(total, 1))
            dialog.setValue(current)
        def cancel():
            cancelled.set()
            dialog.setLabelText('Cancelling safely…')
            dialog.setCancelButton(None)
            QTimer.singleShot(0, dialog.show)
        # QProgressDialog cancels/hides itself, so drive a nested event loop and
        # keep waiting for the worker, rather than releasing its input assets.
        from PyQt6.QtCore import QEventLoop
        loop = QEventLoop()
        job.signals.finished.connect(finished)
        job.signals.finished.connect(lambda *_: loop.quit())
        job.signals.progress.connect(progress)
        dialog.canceled.connect(cancel)
        self.busy = True
        self.refresh()
        self.pool.start(job)
        dialog.show()
        loop.exec()
        self.busy = False
        dialog.deleteLater()
        self.refresh()
        if failures:
            if not isinstance(failures[0], InterruptedError):
                QMessageBox.warning(self.window, 'Project operation failed', str(failures[0]))
            return None
        return result[0] if result else None

    def save_as(self):
        return self.save(save_as=True)

    def save(self, destination=None, save_as=False):
        w = self.window
        if not w.images or self.busy or self.restoring or not self.settle():
            return False
        # Commit any active editor before snapshotting, without touching raw data.
        focus = QApplication.focusWidget()
        if focus is not None:
            focus.clearFocus()
        from PyQt6.QtCore import QEventLoop
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        if not self.settle():
            return False
        if destination is None:
            destination = '' if save_as else self.path
            if not destination:
                suggested = self.path or str(Path(w.main_folder or '.').resolve() / 'Untitled.tgp')
                destination, _ = QFileDialog.getSaveFileName(w, 'Save Thermogram Project', suggested,
                                                            'Thermogram projects (*.tgp)')
        if not destination:
            return False
        if Path(destination).suffix.lower() != store.EXTENSION:
            destination += store.EXTENSION
        try:
            snapshot = store.snapshot_images(w.images, destination, self.capture_session())
        except Exception as exc:
            QMessageBox.warning(w, 'Cannot save project', str(exc))
            return False
        saved = self.run_job('Saving project…', lambda cancelled, progress:
                             store.write_project(destination, snapshot, cancelled, progress))
        if saved is None:
            return False
        self.path, self.tracked = saved, True
        self.baseline = self.token()
        self.baseline_session, self.modified_hint = self.capture_session(), False
        self.remember(saved)
        self.refresh()
        w.statusbar.showMessage('Project saved', 4000)
        return True

    def load(self, path=None):
        if self.busy or self.restoring or not self.settle():
            return False
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self.window, 'Load Thermogram Project',
                str(Path(self.path).parent) if self.path else '', 'Thermogram projects (*.tgp)')
        if not path or not self.confirm_discard():
            return False
        contents = self.run_job('Reading and validating project…', lambda cancelled, progress:
                                store.read_project(path, cancelled, progress))
        if contents is None:
            return False
        images = None
        try:
            self.validate_session(contents.manifest['session'])
            missing = store.missing_sources(contents.manifest, path)
            overrides = {}
            if missing:
                dialog = LocateSourcesDialog(missing, self)
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    return False
                overrides = dialog.overrides
            images = self.run_job('Preparing the saved session…', lambda cancelled, progress:
                                  store.prepare_images(contents, path, overrides, cancelled))
            if images is None:
                return False
            for image, entry in zip(images, contents.manifest['images']):
                store.restore_annotations(image, entry, contents.arrays)
            store.ensure_annotation_items(images[contents.manifest['session'].get('active_image', 0)],
                                          contents.manifest['session'].get('temp_unit', 'C'))
            # Work/output folders persist independently of temporary cache files.
            output = Path(path).resolve().parent / (config.APP_FOLDER + Path(path).stem + '_outputs')
            for name in ('preview', config.ORIGIN_TH_FOLDER, config.RGB_CROPPED_FOLDER, config.CUSTOM_IMAGES_FOLDER):
                (output / name).mkdir(parents=True, exist_ok=True)
            self.install(contents, images, str(Path(path).resolve()), output)
            contents = None  # Ownership transferred to the current session.
            return True
        except Exception as exc:
            QMessageBox.warning(self.window, 'Cannot load project', str(exc))
            return False
        finally:
            if contents is not None:
                if images:
                    for cache in {image.processing_cache for image in images}:
                        cache.close()
                contents.close()

    def validate_session(self, session):
        w = self.window
        for name, value in session.get('comboboxes', {}).items():
            if name in COMBOBOXES and getattr(w, name).findText(value) < 0:
                raise ValueError('Unsupported saved display option: ' + str(value))
        for name, value in session.get('checkboxes', {}).items():
            if name in CHECKBOXES and type(value) is not bool:
                raise ValueError('Invalid saved display checkbox')
        if session.get('viewer_tab', 0) not in (0, 1):
            raise ValueError('Invalid saved viewer tab')
        for key in ('current_view', 'thumbnail_size'):
            if key in session and (type(session[key]) is not int or not 0 <= session[key] <= 100000):
                raise ValueError('Invalid saved display setting')
        for key in ('geometry', 'docks', 'style_mode', 'qt_style'):
            if key in session and not isinstance(session[key], str):
                raise ValueError('Invalid saved window layout')
        selected = session.get('selected_annotation')
        if selected is not None and (not isinstance(selected, list) or len(selected) != 2
                                    or selected[0] not in store.ANNOTATIONS or type(selected[1]) is not int):
            raise ValueError('Invalid saved measurement selection')
        selections = session.get('selected_annotations', [])
        if not isinstance(selections, list) or any(not isinstance(key, list) or len(key) != 2
                or key[0] not in store.ANNOTATIONS or type(key[1]) is not int for key in selections):
            raise ValueError('Invalid saved measurement selections')
        if type(session.get('processing_tab', 0)) is not int or not 0 <= session.get('processing_tab', 0) < w.processing_tabs.count():
            raise ValueError('Invalid saved processing tab')
        sizes = session.get('measurement_splitter', [])
        if not isinstance(sizes, list) or (sizes and (len(sizes) != 2 or
                any(type(size) is not int or not 0 <= size <= 100000 for size in sizes))):
            raise ValueError('Invalid saved measurement panel sizes')
        if not isinstance(session.get('selected_pictures', []), list):
            raise ValueError('Invalid picture selection')
        values = session.get('global', {})
        if 'thermal_param' in values and not isinstance(values['thermal_param'], dict):
            raise ValueError('Invalid global radiometric parameters')
        for key in ('edge_method', 'edge_blur_size', 'edge_opacity'):
            value = values.get(key, 1)
            if not isinstance(value, (int, float)) or not 0 <= value <= 100:
                raise ValueError('Invalid saved edge parameters')
        color = QColor(values.get('edge_color', 'white'))
        if not color.isValid() or not QColor(session.get('measurement_color', '#ffff0000')).isValid():
            raise ValueError('Invalid saved annotation or edge color')

    def install(self, contents, images, path, output):
        w, session = self.window, contents.manifest['session']
        w.full_reset()
        self.contents, self.path, self.tracked, self.restoring = contents, path, True, True
        w.images, w.n_imgs = images, len(images)
        w.active_image = session.get('active_image', 0)
        w.work_image = images[w.active_image]
        w.is_ortho_mode = bool(w.work_image.is_ortho) if hasattr(w.work_image, 'is_ortho') else False
        w.main_folder, w.app_folder = str(Path(path).parent), str(output)
        w.json_file = str(output / 'data.json')
        w.original_th_img_folder = str(output / config.ORIGIN_TH_FOLDER)
        w.rgb_crop_img_folder = str(output / config.RGB_CROPPED_FOLDER)
        w.custom_images_folder = str(output / config.CUSTOM_IMAGES_FOLDER)
        w.preview_folder = str(output / 'preview')
        w.list_ir_paths = [image.path for image in images]
        w.list_rgb_paths = [image.rgb_path_original for image in images]
        w.list_z_paths = [p for image in images for p in image.zoom_paths]
        w.ir_imgs = [entry.get('original_name', Path(image.path).name) for image, entry in zip(images, contents.manifest['images'])]
        w.rgb_imgs = [Path(image.rgb_path_original).name for image in images]
        w.ir_folder, w.rgb_folder = w.main_folder, w.rgb_crop_img_folder
        w.temp_unit = session.get('temp_unit', 'C')
        w.viewer.temp_unit = w.temp_unit
        w._apply_style_selection(session.get('style_mode', w.selected_style_mode),
                                 session.get('qt_style', w.selected_qt_style_name))
        # Seed controls from the active image, without carry-over flags or signal
        # callbacks rewriting saved image settings during widget construction.
        # Only long-lived input controls: blocking every QObject would retain
        # blockers for deleted graphics/canvas children and crash inside Qt.
        names = (*CHECKBOXES, *COMBOBOXES, 'comboBox_palette', 'comboBox_colors_low',
                 'comboBox_colors_high', 'comboBox_post', 'comboBox_view', 'comboBox_img',
                 'lineEdit_colors', 'lineEdit_min_temp', 'lineEdit_max_temp', 'lineEdit_distance',
                 'lineEdit_emissivity', 'lineEdit_refl_temp', 'checkBox_report', 'plainTextEdit_remarks',
                 'tabWidget', 'range_slider')
        widgets = [getattr(w, name) for name in names]
        widgets += [w.picture_navigation.size_slider, w.picture_navigation.summary_toggle]
        blockers = [QSignalBlocker(widget) for widget in widgets]
        try:
            for name in ('checkBox_keep_temp', 'checkBox_keep_palette', 'checkBox_keep_radiometric'):
                getattr(w, name).setChecked(False)
            w._populate_picture_navigation()
            w.hist_canvas = w.work_image.create_temperature_histogram_canvas()
            w.layout_histo.addWidget(w.hist_canvas)
            w.switch_image_data()
            w.load_folder_phase2(skip_update_list=True)
            for name in GLOBAL_FIELDS:
                if name in session.get('global', {}):
                    setattr(w, name, session['global'][name])
            for name in CHECKBOXES:
                getattr(w, name).setChecked(session.get('checkboxes', {}).get(name, getattr(w, name).isChecked()))
            for name in COMBOBOXES:
                if name in session.get('comboboxes', {}):
                    getattr(w, name).setCurrentText(session['comboboxes'][name])
            w.picture_navigation.size_slider.setValue(session.get('thumbnail_size', w.picture_navigation.size_slider.value()))
            w.picture_navigation.summary_toggle.setChecked(session.get('summary_open', True))
            color = QColor(session.get('measurement_color', '#ffff0000'))
            w.viewer.meas_color = color
            w.viewer.pen_meas.setColor(color)
            w.viewer.temperature_markers_hidden = w.pushButton_hide_markers.isChecked()
            w.tabWidget.setCurrentIndex(session.get('viewer_tab', 0))
            w.comboBox_view.setCurrentIndex(0)
            # Keep exact stored ranges rather than rounding through text fields.
            w.lineEdit_min_temp.setText(str(w.display_temp(w.work_image.tmin_shown)))
            w.lineEdit_max_temp.setText(str(w.display_temp(w.work_image.tmax_shown)))
            if session.get('geometry'):
                w.restoreGeometry(QByteArray.fromBase64(session['geometry'].encode('ascii')))
            if session.get('docks'):
                w.restoreState(QByteArray.fromBase64(session['docks'].encode('ascii')))
            # Older projects had three separate tabified docks. Their empty
            # compatibility shells must not reappear after restoring Qt state.
            for dock in (w.dockWidget_3, w.dockWidget_edge):
                w.removeDockWidget(dock)
                dock.hide()
            w.processing_tabs.setCurrentIndex(session.get('processing_tab', 0))
            if session.get('measurement_splitter'):
                w.measurement_splitter.setSizes(session['measurement_splitter'])
        finally:
            del blockers
        w.picture_navigation._toggle_image_summary(session.get('summary_open', True))
        w.picture_navigation.view.set_thumbnail_size(w.picture_navigation.size_slider.value())
        self.pending_single, self.pending_dual = session.get('single_view', {}), session.get('dual_view', {}) if w.has_rgb else None
        self.desired_view = max(0, min(session.get('current_view', 0), w.comboBox_view.count() - 1))
        self.selected_key = session.get('selected_annotation')
        self.selected_keys = session.get('selected_annotations', [self.selected_key] if self.selected_key else [])
        selection = w.picture_navigation.view.selectionModel()
        selection.clearSelection()
        for row in session.get('selected_pictures', []):
            if type(row) is int and 0 <= row < len(images):
                selection.select(w.picture_navigation.model.index(row), QItemSelectionModel.SelectionFlag.Select)
        w.skip_update = False
        w.hand_pan()
        w.on_tab_change(w.tabWidget.currentIndex())
        w.update_img_preview(refresh_dual=True)
        self.remember(path)
        self.refresh()

    def view_ready(self):
        if not self.restoring:
            return
        if self.desired_view != self.window.comboBox_view.currentIndex():
            desired, self.desired_view = self.desired_view, self.window.comboBox_view.currentIndex()
            with QSignalBlocker(self.window.comboBox_view):
                self.window.comboBox_view.setCurrentIndex(desired)
            self.desired_view = desired
            self.window.update_img_preview()
            return
        # PhotoViewer schedules its own fit after setPhoto. Restore afterwards.
        QTimer.singleShot(0, self.restore_single)

    def restore_single(self):
        state = self.pending_single
        if state:
            view = self.window.viewer
            view.fitInView()
            view.scale(state['zoom'], state['zoom'])
            view._zoom = 1 if state['zoom'] > 1.001 else 0
            # Scrollbars change viewport dimensions after scaling. Place the
            # saved camera only once that layout change has been processed.
            QTimer.singleShot(0, lambda s=state: self.place_single(s))
            return
        self.place_single(state)

    def place_single(self, state):
        if not self.restoring:
            return
        if state:
            view = self.window.viewer
            rect = view._photo.boundingRect()
            fit = min(view.viewport().width() / rect.width(), view.viewport().height() / rect.height())
            view.resetTransform()
            view.scale(fit * state['zoom'], fit * state['zoom'])
            view.centerOn(QPointF(state['focus'][0] * rect.width(), state['focus'][1] * rect.height()))
            view.request_annotation_layout()
        self.pending_single = None
        selected, primary = [], None
        for kind, index in self.selected_keys:
            annotations = getattr(self.window.work_image, store.ANNOTATIONS.get(kind, ''), [])
            if 0 <= index < len(annotations):
                selected.append(annotations[index])
                if [kind, index] == self.selected_key:
                    primary = annotations[index]
        self.window.select_annotations(selected, primary)
        self.finish_restore()

    def dual_ready(self):
        if self.restoring:
            QTimer.singleShot(0, self.restore_dual)

    def preview_failed(self):
        # A missing/corrupt RGB source or rendering failure must not leave
        # saving disabled indefinitely after the project itself has opened.
        if self.restoring:
            self.restoring = False
            self.pending_single = self.pending_dual = None
            self.baseline, self.modified_hint = None, True
            self.refresh()

    def restore_dual(self):
        state, self.pending_dual = self.pending_dual, None
        if state:
            dual = self.window.dual_viewer
            dual.zoom_scale = 1.
            dual._fit_views()
            dual._zoom_at(dual.view1, dual.view1.viewport().rect().center(), state['zoom'])
            dual._sync_focus(QPointF(*state['focus']))
        self.finish_restore()

    def finish_restore(self):
        if self.restoring and self.pending_single is None and self.pending_dual is None:
            self.restoring = False
            self.baseline = self.token()
            self.baseline_session, self.modified_hint = self.capture_session(), False
            self.refresh()
            self.window.statusbar.showMessage('Project restored', 4000)
