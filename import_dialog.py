"""Cancellable folder review with lazy thumbnail stacks and explicit selection."""
from collections import Counter, defaultdict
import html
from pathlib import Path
from threading import Event

from PyQt6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QImageReader, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QProgressBar, QPushButton,
    QRadioButton, QSplitter, QStackedWidget, QStyle, QStyleOptionViewItem, QVBoxLayout, QWidget,
)

from tools.import_catalog import (ImportSources, build_processed_images, dimensions_text,
                                  image_summary_rows, scan_folder, scan_sources)
from utils.picture_navigation import PictureListModel, ThumbnailDelegate, ThumbnailGridView, ThumbnailWorker
from utils.ui import ImageGraphicsView, InfoTipButton
import resources as res


CAPTURE_ROLE = 320


class _SourcePages(QStackedWidget):
    """Size to the active layout instead of reserving hidden folder fields."""
    def sizeHint(self):
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else super().minimumSizeHint()


class ImportSourceDialog(QDialog):
    """Choose layout before scanning, without touching the current project."""
    def __init__(self, parent=None, *, initial_sources=None):
        super().__init__(parent)
        self.setWindowTitle('Import pictures · Choose your folder layout')
        self.resize(730, 440)
        layout = QVBoxLayout(self)
        title = QLabel('How are your pictures stored?')
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        heading = QHBoxLayout()
        heading.addWidget(title)
        heading.addStretch()
        self.import_info = InfoTipButton(
            'Scan first, then review thumbnails and choose the captures to import.\n'
            'Original pictures are not moved, renamed or modified.', self, name='About importing pictures')
        heading.addWidget(self.import_info)
        layout.addLayout(heading)
        self.original = QRadioButton('Original DJI layout · filenames unchanged')
        self.organized = QRadioButton('Organized data · separate IR / RGB / Zoom folders')
        self.modes = QButtonGroup(self)
        self.modes.addButton(self.original, 0)
        self.modes.addButton(self.organized, 1)
        for radio, text, name in (
            (self.original, 'Choose the folder copied from the drone or SD card. '
             'Keep IR, wide and zoom companions together within each flight folder. '
             'Subfolders may contain different flights.', 'Original DJI layout information'),
            (self.organized, 'Choose separate source folders if you have organized pictures, for example into IR and RGB. '
             'Renamed pictures can be matched using capture metadata; ambiguous matches are never guessed.\n'
             'Zoom pictures in the RGB folder are detected automatically from _Z suffixes. '
             'Only choose a separate zoom folder if you moved them elsewhere.', 'Organized data information'),
        ):
            row = QHBoxLayout()
            row.addWidget(radio)
            row.addWidget(InfoTipButton(text, self, name=name))
            row.addStretch()
            radio.setToolTip(text)
            layout.addLayout(row)
        self.pages = _SourcePages()
        layout.addWidget(self.pages)
        original_page, organized_page = QWidget(), QWidget()
        original_layout, organized_layout = QVBoxLayout(original_page), QVBoxLayout(organized_page)
        self.pages.addWidget(original_page)
        self.pages.addWidget(organized_page)
        self.folder = self._folder_field(original_layout, 'Folder containing DJI pictures')
        original_layout.addStretch()
        self.ir_folder = self._folder_field(organized_layout, 'Thermal (IR) folder · required')
        self.include_rgb = QCheckBox('Include wide RGB pictures')
        self.include_rgb.setChecked(True)
        organized_layout.addWidget(self.include_rgb)
        self.rgb_folder = self._folder_field(organized_layout, 'RGB folder')
        self.include_rgb.setToolTip('Optional: leave unchecked to import thermal pictures only. '
                                   'Zoom pictures in this folder are detected automatically from _Z suffixes.')
        self.include_zoom = QCheckBox('Zoom pictures are in another folder (optional)')
        organized_layout.addWidget(self.include_zoom)
        self.zoom_folder = self._folder_field(organized_layout, 'Zoom folder')
        self.recursive = QCheckBox('Include subfolders')
        self.recursive.setChecked(bool(initial_sources and initial_sources.include_subfolders))
        subfolder_help = ('Off by default: scan only the selected folder(s). Enable to scan their subfolders too. '
                          'Copies in other folders are separate files and can appear as unmatched cards. '
                          'Generated Thermogram project folders are always excluded. '
                          'You can change this option again in review.')
        self.recursive.setToolTip(subfolder_help)
        scan_row = QHBoxLayout()
        scan_row.addWidget(self.recursive)
        scan_row.addWidget(InfoTipButton(subfolder_help, self, name='Subfolder scanning information'))
        scan_row.addStretch()
        layout.addLayout(scan_row)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)
        self.project_hint = QLabel()
        self.project_hint.setWordWrap(False)
        self.project_hint.setTextFormat(Qt.TextFormat.PlainText)
        outputs_row = QHBoxLayout()
        outputs_row.addWidget(self.project_hint)
        self.outputs_info = InfoTipButton('Choose source folders to see where project outputs will be stored.',
                                         self, name='Project output location information')
        outputs_row.addWidget(self.outputs_info)
        outputs_row.addStretch()
        layout.addLayout(outputs_row)
        layout.addStretch()
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Scan and review →')
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.modes.idToggled.connect(lambda *_: self._update_fields())
        self.include_rgb.toggled.connect(self._update_fields)
        self.include_zoom.toggled.connect(self._update_fields)
        for edit in (self.folder, self.ir_folder, self.rgb_folder, self.zoom_folder):
            edit.textChanged.connect(self._update_fields)
        sources = initial_sources or ImportSources()
        for edit, path in ((self.folder, sources.folder), (self.ir_folder, sources.ir_folder),
                           (self.rgb_folder, sources.rgb_folder), (self.zoom_folder, sources.zoom_folder)):
            edit.setText(path)
        if initial_sources and sources.layout == 'organized':
            self.include_rgb.setChecked(bool(sources.rgb_folder))
            self.include_zoom.setChecked(bool(sources.zoom_folder))
            self.organized.setChecked(True)
        else:
            self.original.setChecked(True)
        self._update_fields()

    def _folder_field(self, layout, label):
        box = QWidget()
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        box_layout.addWidget(QLabel(label))
        row = QHBoxLayout()
        edit = QLineEdit()
        edit.setPlaceholderText('Choose a folder…')
        edit.setClearButtonEnabled(True)
        browse = QPushButton('Browse…')
        browse.setIcon(QIcon(res.find('img/svg_icons/browse.svg')))
        browse.clicked.connect(lambda: self._browse(edit, label))
        row.addWidget(edit, 1)
        row.addWidget(browse)
        box_layout.addLayout(row)
        layout.addWidget(box)
        edit.folder_widget = box
        return edit

    def _browse(self, edit, label):
        initial = edit.text().strip() or self.folder.text().strip() or self.ir_folder.text().strip()
        path = QFileDialog.getExistingDirectory(self, label, initial)
        if path:
            edit.setText(path)

    def sources(self):
        if self.original.isChecked():
            return ImportSources(folder=self.folder.text().strip(), include_subfolders=self.recursive.isChecked())
        return ImportSources('organized', ir_folder=self.ir_folder.text().strip(),
            rgb_folder=self.rgb_folder.text().strip() if self.include_rgb.isChecked() else '',
            zoom_folder=self.zoom_folder.text().strip() if self.include_zoom.isChecked() else '',
            include_subfolders=self.recursive.isChecked())

    def _update_fields(self, *_):
        organized = self.organized.isChecked()
        self.pages.setCurrentIndex(1 if organized else 0)
        if organized != getattr(self, '_organized_layout', None):
            self._organized_layout = organized
            self.pages.updateGeometry()
            self.resize(self.width(), 440 if organized else 290)
        self.rgb_folder.folder_widget.setEnabled(self.include_rgb.isChecked())
        self.zoom_folder.folder_widget.setEnabled(self.include_zoom.isChecked())
        self.error_label.clear()
        sources = self.sources()
        complete = bool(sources.project_folder)
        if organized:
            complete = complete and (not self.include_rgb.isChecked() or bool(sources.rgb_folder))
            complete = complete and (not self.include_zoom.isChecked() or bool(sources.zoom_folder))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(complete)
        self.project_hint.setText('Outputs: new Thermogram folder' if sources.project_folder
                                 else 'Choose source folders to continue.')
        output_help = ('A new Thermogram folder will be created inside:\n' + sources.project_folder +
                       '\nOriginal pictures are not modified.') if sources.project_folder else (
                       'Choose source folders to see where project outputs will be stored.')
        self.outputs_info.set_info_text(output_help)
        self.project_hint.setToolTip(self.outputs_info.toolTip())

    def accept(self):
        sources = self.sources()
        if self.organized.isChecked() and self.include_rgb.isChecked() and not sources.rgb_folder:
            self.error_label.setText('Choose the RGB folder or uncheck Include wide RGB pictures.')
            return
        if self.organized.isChecked() and self.include_zoom.isChecked() and not sources.zoom_folder:
            self.error_label.setText('Choose the zoom folder or uncheck the separate zoom-folder option.')
            return
        try:
            sources.validate()
        except (ValueError, OSError) as exc:
            self.error_label.setText(str(exc))
            return
        super().accept()


class ScanSignals(QObject):
    ready = pyqtSignal(int, object)
    progress = pyqtSignal(int, int, int)
    failed = pyqtSignal(int, str)
    message = pyqtSignal(str)


class FolderScanWorker(QRunnable):
    def __init__(self, folder, recursive, generation, sources=None):
        super().__init__()
        self.signals = ScanSignals()
        self.folder, self.recursive, self.generation = folder, recursive, generation
        self.sources = sources
        self.cancelled = Event()

    def run(self):
        try:
            scanner = scan_sources if self.sources is not None else scan_folder
            result = scanner(self.sources if self.sources is not None else self.folder, self.recursive, self.cancelled.is_set,
                                 lambda done, total: self.signals.progress.emit(self.generation, done, total))
            if result is not None and not self.cancelled.is_set():
                self.signals.ready.emit(self.generation, result)
        except Exception as exc:
            if not self.cancelled.is_set():
                self.signals.failed.emit(self.generation, str(exc))


class ImportBuildWorker(QRunnable):
    """Prepare calibrations and validate only the first capture, without RGB crops."""
    def __init__(self, captures, crop_folder, correct_rgb):
        super().__init__()
        self.signals = ScanSignals()
        self.captures, self.crop_folder, self.correct_rgb = captures, crop_folder, correct_rgb
        self.cancelled = Event()

    def run(self):
        try:
            images = build_processed_images(self.captures, self.crop_folder, self.correct_rgb,
                                            self.cancelled.is_set)
            if images is not None and not self.cancelled.is_set():
                if images:
                    self.signals.message.emit('Validating the first thermal capture with the DJI SDK…')
                    images[0].ensure_data_loaded()
                if not self.cancelled.is_set():
                    self.signals.ready.emit(0, images)
        except Exception as exc:
            if not self.cancelled.is_set():
                self.signals.failed.emit(0, str(exc))


class StackThumbnailWorker(ThumbnailWorker):
    def run(self):
        canvas = QImage(256, 192, QImage.Format.Format_RGB32)
        canvas.fill(QColor('#202833'))
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        try:
            count = len(self.paths)
            for number, path in enumerate(self.paths):
                if self.cancelled():
                    break
                reader = QImageReader(path)
                reader.setAutoTransform(True)
                size = reader.size()
                if size.isValid():
                    reader.setScaledSize(size.scaled(256, 192, Qt.AspectRatioMode.KeepAspectRatio))
                image = reader.read()
                if image.isNull():
                    continue
                # The thermal preview stays dominant; companion previews form
                # a contact strip. All reads remain small, visible-only JPEG reads.
                rect = QRectF(0, 0, 256, 192) if count == 1 else (
                    QRectF(0, 0, 168, 192) if number == 0 else
                    QRectF(172, (number - 1) * 192 / (count - 1), 84, 192 / (count - 1)))
                scaled = image.size().scaled(rect.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
                target = QRectF(0, 0, scaled.width(), scaled.height())
                target.moveCenter(rect.center())
                painter.drawImage(target, image)
        except Exception:
            canvas = QImage()
        finally:
            painter.end()
            self.signals.ready.emit(self.generation, self.row, canvas)


class ImportListModel(PictureListModel):
    checkedChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.checked_paths = set()

    def create_thumbnail_worker(self, generation, row):
        return StackThumbnailWorker(generation, row, [file.path for file in self.images[row].files],
                                     lambda gen=generation: gen != self._generation)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.images):
            return None
        capture = self.images[index.row()]
        if role == CAPTURE_ROLE:
            return capture
        if role == Qt.ItemDataRole.CheckStateRole:
            return Qt.CheckState.Checked if capture.path in self.checked_paths else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.ToolTipRole:
            reason = ('Importable thermal capture' if capture.importable else
                      capture.primary.issue or 'A supported thermal image is required; this file is not imported')
            return '\n'.join((reason, capture.stack_tag, *capture.resolution_tags,
                              *(f'{file.role}: {file.relative_path} ({dimensions_text(file.size)})' for file in capture.files),
                              *capture.warnings))
        return super().data(index, role)

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.CheckStateRole or not index.isValid():
            return False
        capture = self.images[index.row()]
        if not capture.importable:
            return False
        if value in (Qt.CheckState.Checked, Qt.CheckState.Checked.value):
            self.checked_paths.add(capture.path)
        else:
            self.checked_paths.discard(capture.path)
        self.dataChanged.emit(index, index, [int(Qt.ItemDataRole.CheckStateRole)])
        self.checkedChanged.emit()
        return True


class ImportDelegate(ThumbnailDelegate):
    def paint(self, painter, option, index):
        # Import inclusion and keyboard/drag selection are separate concepts.
        copy = QStyleOptionViewItem(option)
        copy.state &= ~QStyle.StateFlag.State_Selected
        super().paint(painter, copy, index)
        capture = index.data(CAPTURE_ROLE)
        painter.save()
        painter.setFont(option.font)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(option.rect).adjusted(4, 4, -4, -4)
        metrics = option.fontMetrics
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(QPen(option.palette.highlight().color(), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, 7, 7)
        box = QRectF(rect.left() + 9, rect.top() + 9, 20, 20)
        checked = index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked
        painter.setPen(QPen(QColor('white'), 1))
        painter.setBrush(QColor('#188ac2') if checked else QColor(30, 30, 30, 160))
        painter.drawRoundedRect(box, 4, 4)
        painter.setPen(QPen(QColor('white'), 2))
        if checked:
            painter.drawLine(box.topLeft() + QPointF(4, 10), box.topLeft() + QPointF(9, 15))
            painter.drawLine(box.topLeft() + QPointF(9, 15), box.topLeft() + QPointF(16, 5))
        elif not capture.importable:
            painter.drawLine(box.topLeft() + QPointF(5, 5), box.topLeft() + QPointF(15, 15))
        tags = [capture.stack_tag.replace('RGB', 'RGB wide'), *capture.resolution_tags]
        y = rect.top() + 35
        for number, text in enumerate(tags):
            width = min(rect.width() - 18, metrics.horizontalAdvance(text) + 12)
            badge = QRectF(rect.left() + 9, y, width, metrics.height() + 5)
            color = '#176e91' if number == 0 else '#6e479d' if 'UHD' in text or '8K' in text else '#277c63'
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color) if capture.importable else QColor('#666666'))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setPen(QColor('white'))
            painter.drawText(badge.adjusted(6, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter,
                             metrics.elidedText(text, Qt.TextElideMode.ElideRight, int(width - 10)))
            y += metrics.height() + 8
        painter.restore()


class ImportGrid(ThumbnailGridView):
    def mousePressEvent(self, event):
        index = self.indexAt(event.pos())
        if event.button() == Qt.MouseButton.LeftButton and index.isValid():
            rect = self.visualRect(index)
            box = QRectF(rect.left() + 13, rect.top() + 13, 20, 20)
            if box.adjusted(-4, -4, 4, 4).contains(QPointF(event.pos())):
                state = index.data(Qt.ItemDataRole.CheckStateRole)
                self.model().setData(index, Qt.CheckState.Unchecked if state == Qt.CheckState.Checked
                                     else Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)
                self.setCurrentIndex(index)
                event.accept()
                return
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            indices = self.selectedIndexes()
            checked = not all(index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked for index in indices)
            for index in indices:
                self.model().setData(index, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked,
                                     Qt.ItemDataRole.CheckStateRole)
            event.accept()
            return
        super().keyPressEvent(event)


class FolderImportDialog(QDialog):
    def __init__(self, folder, parent=None, *, sources=None, scan_result=None):
        super().__init__(parent)
        self.setWindowTitle('Review folder · Import thermal captures')
        self.resize(1200, 780)
        self.folder = folder
        self.sources = sources
        self.change_sources_requested = False
        self.catalog = None
        self._generation = 0
        self._worker = None
        self._closed = False
        self._updating_groups = False
        self.model = ImportListModel(self)
        layout = QVBoxLayout(self)
        title = QLabel('Review your capture stacks')
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        heading = QHBoxLayout()
        heading.addWidget(title)
        heading.addStretch()
        self.review_info = InfoTipButton(
            'One card is one thermal capture with its matched companion files.\n'
            'Check cards to import. Ctrl/Shift or drag selects multiple cards; Space toggles the selection.\n'
            'RGB/zoom-only and unsupported files are shown but cannot form a thermal project.\n'
            'Scanning reads photo headers and thumbnails only; thermal processing begins after import.',
            self, name='Capture selection information')
        heading.addWidget(self.review_info)
        layout.addLayout(heading)
        self.folder_label = QLabel('\n'.join(f'{role or "DJI"}: {path}' for role, path in sources.roots)
                                  if sources else str(folder))
        self.folder_label.setWordWrap(True)
        self.folder_label.setTextFormat(Qt.TextFormat.PlainText)
        self.folder_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.folder_label)
        controls = QHBoxLayout()
        self.change_sources = QPushButton('Change source folders…')
        self.change_sources.clicked.connect(self._change_sources)
        controls.addWidget(self.change_sources)
        controls.addWidget(QLabel('Group by'))
        self.group_by = QComboBox()
        self.group_by.addItems(['Drone model', 'Capture date', 'Folder'])
        self.group_by.setToolTip('Folder grouping uses the thermal file’s folder for matched stacks. '
                                 'Unmatched cards use their own folder; organized sources include IR/RGB/Zoom labels.')
        controls.addWidget(self.group_by)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Filter by filename, folder, camera model, date, or resolution…')
        controls.addWidget(self.search, 1)
        self.recursive = QCheckBox('Include subfolders')
        self.recursive.setChecked(bool(sources and sources.include_subfolders))
        self.recursive.setToolTip('Include subfolders of the selected source folder(s). '
                                 'Changing this option rescans the files; existing inclusion choices are reset.')
        controls.addWidget(self.recursive)
        layout.addLayout(controls)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        layout.addWidget(self.progress)
        self.status = QLabel('Scanning photo headers…')
        self.status.setWordWrap(False)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status)
        self.pairing_help = ('Pairing uses the shared capture number, not the per-camera filename timestamp. '
                             'M2EA can use consecutive RGB → IR counters. '
                             'Matches are checked against camera metadata, never guessed from file order.')
        self.pairing_info = InfoTipButton(self.pairing_help, self, name='File matching information')
        self.status.setToolTip(self.pairing_info.toolTip())
        status_row.addWidget(self.pairing_info)
        status_row.addStretch()
        layout.addLayout(status_row)
        split = QSplitter()
        self.groups = QListWidget()
        self.groups.setMinimumWidth(165)
        split.addWidget(self.groups)
        self.grid = ImportGrid(self)
        self.grid.empty_text = 'No captures to show.\nTry another group or filter, or include subfolders.'
        self.grid.set_thumbnail_size(190)
        self.grid.setItemDelegate(ImportDelegate(self.grid))
        self.grid.setModel(self.model)
        self.grid.setAccessibleName('Capture stacks to import')
        split.addWidget(self.grid)
        detail_widget = QWidget()
        detail_layout = QVBoxLayout(detail_widget)
        detail_layout.setContentsMargins(8, 0, 0, 0)
        self.details = QLabel('Select a capture to inspect its files and metadata.')
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details.setAlignment(Qt.AlignmentFlag.AlignTop)
        detail_layout.addWidget(self.details)
        self.files = QListWidget()
        self.files.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.files.setToolTip('Double-click a companion to inspect its image')
        detail_layout.addWidget(self.files, 1)
        split.addWidget(detail_widget)
        split.setStretchFactor(1, 1)
        split.setSizes([185, 720, 275])
        layout.addWidget(split, 1)
        selection = QHBoxLayout()
        self.select_shown = QPushButton('Include shown')
        self.clear_shown = QPushButton('Exclude shown')
        selection.addWidget(self.select_shown)
        selection.addWidget(self.clear_shown)
        selection.addStretch()
        self.count = QLabel('0 selected')
        selection.addWidget(self.count)
        layout.addLayout(selection)
        self.rgb_correction = QCheckBox('Correct RGB lens distortion')
        self.rgb_correction.setChecked(False)
        correction_help = ('Uses each camera’s own calibration and keeps source dimensions. '
                           'Off by default for every camera. Original files are not modified.')
        self.rgb_correction.setToolTip(correction_help)
        correction_row = QHBoxLayout()
        correction_row.addWidget(self.rgb_correction)
        correction_row.addWidget(InfoTipButton(correction_help, self, name='RGB correction information'))
        correction_row.addStretch()
        layout.addLayout(correction_row)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Import selected captures')
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.group_by.currentIndexChanged.connect(self._populate_groups)
        self.groups.currentRowChanged.connect(self._filter)
        self.groups.itemChanged.connect(self._group_checked)
        self.search.textChanged.connect(self._filter)
        self.recursive.toggled.connect(self.start_scan)
        self.model.checkedChanged.connect(self._update_selection)
        self.select_shown.clicked.connect(lambda: self._check_captures(self.model.images, True))
        self.clear_shown.clicked.connect(lambda: self._check_captures(self.model.images, False))
        self.grid.selectionModel().currentChanged.connect(lambda current, _: self._show_capture(current.row()))
        self.grid.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._context_menu)
        self.files.itemDoubleClicked.connect(self._preview_file)
        if scan_result is not None:
            self._scan_ready(0, scan_result)
        else:
            QTimer.singleShot(0, self.start_scan)

    def start_scan(self, *_):
        if self._closed:
            return
        if self._worker:
            self._worker.cancelled.set()
        self._generation += 1
        self.catalog = None
        self.model.checked_paths.clear()
        self.model.set_images([])
        self.groups.clear()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.progress.show()
        self.progress.setRange(0, 0)
        self.status.setText('Scanning photo headers…')
        self._update_selection()
        worker = FolderScanWorker(self.folder, self.recursive.isChecked(), self._generation, self.sources)
        self._worker = worker
        worker.signals.ready.connect(self._scan_ready)
        worker.signals.progress.connect(self._scan_progress)
        worker.signals.failed.connect(self._scan_failed)
        QThreadPool.globalInstance().start(worker)

    def _scan_progress(self, generation, done, total):
        if generation == self._generation and not self._closed:
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(done)
            self.status.setText(f'Reading photo headers: {done:,} / {total:,}')

    def _scan_ready(self, generation, result):
        if generation != self._generation or self._closed:
            return
        self.catalog = result
        self.progress.hide()
        self.model.checked_paths = {capture.path for capture in result.captures if capture.importable}
        supported = len(self.model.checked_paths)
        models = {capture.model for capture in result.captures if capture.importable}
        self.status.setText(f'{result.file_count:,} JPEG files · {supported:,} thermal captures · '
                            f'{len(models)} camera models · {len(result.captures) - supported:,} non-importable cards')
        self.pairing_info.set_info_text(self.pairing_help +
            (f'\n{result.ignored_count:,} non-JPEG files skipped.' if result.ignored_count else ''))
        self.status.setToolTip(self.pairing_info.toolTip())
        self.rgb_correction.setEnabled(any(capture.rgb and capture.importable for capture in result.captures))
        # Correction is opt-in for every model. Do not overwrite an explicit
        # user choice when the folder is rescanned or the grouping changes.
        self._populate_groups()
        self._update_selection()

    def _scan_failed(self, generation, message):
        if generation == self._generation and not self._closed:
            self.progress.hide()
            self.status.setText('Folder scan failed: ' + message)

    def _change_sources(self):
        self.change_sources_requested = True
        self.reject()

    def _group_value(self, capture):
        if self.group_by.currentIndex() == 0:
            return capture.model
        if self.group_by.currentIndex() == 1:
            return capture.date
        # Relative paths keep flight folders with repeated filenames separate.
        # Organized scans prefix IR/RGB/Zoom to identify each selected root.
        folder = Path(capture.primary.relative_path or Path(capture.path).name).parent.as_posix()
        return '.' if folder == '.' else f'./{folder}'

    def _populate_groups(self, *_):
        if self.catalog is None:
            return
        self._updating_groups = True
        self.groups.clear()
        counts = Counter(self._group_value(capture) for capture in self.catalog.captures)
        self._group_paths = defaultdict(set)
        self._all_paths = set()
        for capture in self.catalog.captures:
            if capture.importable:
                self._group_paths[self._group_value(capture)].add(capture.path)
                self._all_paths.add(capture.path)
        for value, count in [('All captures', len(self.catalog.captures)), *sorted(counts.items())]:
            label = value
            if self.group_by.currentIndex() == 2 and value != 'All captures':
                label = 'Selected folder' if value == '.' else value.removeprefix('./')
            item = QListWidgetItem(f'{label}  ({count})')
            item.setData(Qt.ItemDataRole.UserRole, value)
            item.setToolTip(label)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.groups.addItem(item)
        self._updating_groups = False
        self.groups.setCurrentRow(0)
        self._update_selection()

    def _filter(self, *_):
        if self.catalog is None or self._updating_groups:
            return
        group = self.groups.currentItem()
        value = group.data(Qt.ItemDataRole.UserRole) if group else 'All captures'
        search = self.search.text().strip().casefold()
        captures = [capture for capture in self.catalog.captures if
                    (value == 'All captures' or self._group_value(capture) == value) and
                    (not search or search in ' '.join((capture.model, capture.date, capture.stack_tag,
                     *capture.resolution_tags, *(file.relative_path for file in capture.files))).casefold())]
        self.model.set_images(captures, [Path(capture.path).name for capture in captures])
        self.grid.schedule_thumbnails()
        self._update_selection()

    def _check_captures(self, captures, checked):
        paths = {capture.path for capture in captures if capture.importable}
        if checked:
            self.model.checked_paths.update(paths)
        else:
            self.model.checked_paths.difference_update(paths)
        if self.model.rowCount():
            self.model.dataChanged.emit(self.model.index(0), self.model.index(self.model.rowCount() - 1),
                                        [int(Qt.ItemDataRole.CheckStateRole)])
        self._update_selection()

    def _group_checked(self, item):
        if self._updating_groups or self.catalog is None:
            return
        value = item.data(Qt.ItemDataRole.UserRole)
        captures = [capture for capture in self.catalog.captures
                    if value == 'All captures' or self._group_value(capture) == value]
        self._check_captures(captures, item.checkState() != Qt.CheckState.Unchecked)

    def _update_selection(self):
        count = len(self.model.checked_paths)
        self.count.setText(f'{count:,} capture{"s" if count != 1 else ""} included · {self.model.rowCount():,} shown')
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(self.catalog is not None and count > 0)
        if self.catalog is None:
            return
        self._updating_groups = True
        for row in range(self.groups.count()):
            item = self.groups.item(row)
            value = item.data(Qt.ItemDataRole.UserRole)
            paths = self._all_paths if value == 'All captures' else self._group_paths[value]
            checked = len(paths & self.model.checked_paths)
            item.setCheckState(Qt.CheckState.Unchecked if not checked else Qt.CheckState.Checked if checked == len(paths)
                               else Qt.CheckState.PartiallyChecked)
        self._updating_groups = False

    def _show_capture(self, row):
        self.files.clear()
        if not 0 <= row < self.model.rowCount():
            self.details.setText('Select a capture to inspect its files and metadata.')
            return
        capture = self.model.images[row]
        rows = [('Folder', str(Path(capture.path).parent)), *image_summary_rows(capture)]
        self.details.setText('<b>Capture summary</b><br><br>' + '<br>'.join(
            f'<b>{html.escape(key)}:</b> {html.escape(str(value))}' for key, value in rows if key != 'File') +
            '<br><br>' + '<br>'.join(html.escape(message) for message in (*capture.warnings, capture.primary.issue) if message))
        for file in capture.files:
            item = QListWidgetItem(f'{file.role} · {dimensions_text(file.size)}\n{file.relative_path}')
            item.setData(Qt.ItemDataRole.UserRole, file.path)
            item.setToolTip(file.path)
            self.files.addItem(item)

    def _preview_file(self, item):
        path = item.data(Qt.ItemDataRole.UserRole)
        dialog = QDialog(self)
        dialog.setWindowTitle(Path(path).name)
        dialog.resize(1000, 720)
        layout = QVBoxLayout(dialog)
        view = ImageGraphicsView(dialog)
        from PyQt6.QtWidgets import QGraphicsScene
        scene = QGraphicsScene(view)
        view.setScene(scene)
        reader = QImageReader(path)
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(2048, 1536, Qt.AspectRatioMode.KeepAspectRatio))
        pixmap = QPixmap.fromImage(reader.read())
        scene.addPixmap(pixmap)
        scene.setSceneRect(QRectF(pixmap.rect()))
        layout.addWidget(view)
        QTimer.singleShot(0, view.fit_scene)
        dialog.exec()

    def _context_menu(self, position):
        indices = self.grid.selectedIndexes()
        captures = [self.model.images[index.row()] for index in indices]
        menu = QMenu(self)
        menu.addAction('Include selection', lambda: self._check_captures(captures, True))
        menu.addAction('Exclude selection', lambda: self._check_captures(captures, False))
        menu.exec(self.grid.viewport().mapToGlobal(position))

    def selected_captures(self):
        return [capture for capture in self.catalog.captures if capture.importable
                and capture.path in self.model.checked_paths] if self.catalog else []

    def done(self, result):
        self._closed = True
        if self._worker:
            self._worker.cancelled.set()
        # Stop thumbnail queues; running scaled reads finish without updating old rows.
        self.model.set_images([])
        super().done(result)
