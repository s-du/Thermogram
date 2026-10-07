"""Lazy thumbnail navigation, independent of radiometric image processing."""
from collections import OrderedDict, deque

from PyQt6.QtCore import (
    QAbstractListModel, QItemSelectionModel, QModelIndex, QObject, QPoint, QPointF, QRectF,
    QRunnable, QSize, Qt, QThreadPool, QTimer, pyqtSignal,
)
from PyQt6.QtGui import QColor, QIcon, QImage, QImageReader, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QHBoxLayout, QLabel, QListView, QMenu, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QStyle, QStyledItemDelegate, QToolButton, QVBoxLayout, QWidget,
)

from utils.ui import graphics_view_stylesheet
from tools.import_catalog import compact_image_metadata, image_summary_rows


THUMBNAIL_ROLE = int(Qt.ItemDataRole.UserRole) + 1
ANNOTATIONS_ROLE = THUMBNAIL_ROLE + 1
ACTIVE_ROLE = THUMBNAIL_ROLE + 2
THUMBNAIL_STATE_ROLE = THUMBNAIL_ROLE + 3
METADATA_ROLE = THUMBNAIL_ROLE + 4
ANNOTATION_FIELDS = ('meas_point_list', 'meas_line_list', 'meas_rect_list', 'meas_polyline_list', 'meas_polygon_list', 'meas_segmentation_list')


def annotation_count(image):
    return sum(len(getattr(image, field, ()) or ()) for field in ANNOTATION_FIELDS)


class ThumbnailSignals(QObject):
    ready = pyqtSignal(int, int, QImage)


class ThumbnailWorker(QRunnable):
    """Decode only a display thumbnail; never invoke DJI SDK or RGB crop creation."""
    def __init__(self, generation, row, paths, cancelled):
        super().__init__()
        self.signals = ThumbnailSignals()
        self.generation, self.row, self.paths = generation, row, paths
        self.cancelled = cancelled

    def run(self):
        image = QImage()
        try:
            for path in self.paths:
                if self.cancelled():
                    break
                reader = QImageReader(path)
                reader.setAutoTransform(True)
                size = reader.size()
                if size.isValid():
                    reader.setScaledSize(size.scaled(256, 192, Qt.AspectRatioMode.KeepAspectRatio))
                image = reader.read()
                if not image.isNull():
                    image = image.scaled(256, 192, Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation)
                    break
        except Exception:
            # Broken/missing pictures remain selectable and exportable.
            image = QImage()
        finally:
            self.signals.ready.emit(self.generation, self.row, image)


class PictureListModel(QAbstractListModel):
    """Shared by the grid and filename combo; thumbnail memory is bounded."""
    CACHE_LIMIT = 128
    WORKER_LIMIT = 2

    def __init__(self, parent=None):
        super().__init__(parent)
        self.images = []
        self.names = []
        self.active_row = -1
        self._generation = 0
        self._cache = OrderedDict()
        self._queue = deque()
        self._workers = {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(self.WORKER_LIMIT)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.images)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.images):
            return None
        row = index.row()
        if role == Qt.ItemDataRole.DisplayRole:
            return self.names[row]
        if role in (Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.AccessibleTextRole):
            image = self.images[row]
            counts = [len(getattr(image, field, ()) or ()) for field in ANNOTATION_FIELDS]
            detail = f'{counts[0]} spots · {counts[1]} lines · {counts[2]} areas · {counts[3]} polylines · {counts[4]} polygons · {counts[5]} segmentations'
            return f'{self.names[row]}\n{compact_image_metadata(image)}\n{getattr(image, "path", "")}\n' + f'{annotation_count(image)} annotations ({detail})' + (
                '\nCurrently open in the viewer' if row == self.active_row else '')
        if role == ANNOTATIONS_ROLE:
            return annotation_count(self.images[row])
        if role == ACTIVE_ROLE:
            return row == self.active_row
        if role == METADATA_ROLE:
            return compact_image_metadata(self.images[row])
        if role == THUMBNAIL_STATE_ROLE:
            return ('unavailable' if self._cache[row].isNull() else 'ready') if row in self._cache else 'loading'
        if role in (Qt.ItemDataRole.DecorationRole, THUMBNAIL_ROLE):
            pixmap = self._cache.get(row)
            if pixmap is not None:
                self._cache.move_to_end(row)
                return QIcon(pixmap) if role == Qt.ItemDataRole.DecorationRole else pixmap
        return None

    def set_images(self, images, names=None):
        self.beginResetModel()
        self._generation += 1
        self._queue.clear()
        self._cache.clear()
        self.images = list(images)
        self.names = list(names) if names is not None else [
            str(getattr(image, 'path', '')).replace('\\', '/').rsplit('/', 1)[-1]
            for image in self.images]
        if len(self.names) != len(self.images):
            self.names = [str(getattr(image, 'path', row)).replace('\\', '/').rsplit('/', 1)[-1]
                          for row, image in enumerate(self.images)]
        self.active_row = -1
        self.endResetModel()

    def set_active(self, row):
        previous = self.active_row
        self.active_row = row if 0 <= row < len(self.images) else -1
        for changed in {previous, self.active_row}:
            if 0 <= changed < len(self.images):
                index = self.index(changed)
                self.dataChanged.emit(index, index, [ACTIVE_ROLE, int(Qt.ItemDataRole.ToolTipRole)])

    def refresh_annotations(self, row):
        if 0 <= row < len(self.images):
            index = self.index(row)
            self.dataChanged.emit(index, index, [ANNOTATIONS_ROLE, int(Qt.ItemDataRole.ToolTipRole),
                                                int(Qt.ItemDataRole.AccessibleTextRole)])

    def request_thumbnails(self, rows):
        # Scrolling replaces the pending queue, rather than accumulating the
        # whole dataset. Only two scaled reads may run concurrently.
        requested = dict.fromkeys(row for row in rows if 0 <= row < len(self.images))
        self._queue = deque(row for row in requested if row not in self._cache
                            and (self._generation, row) not in self._workers)
        self._start_pending()

    def _start_pending(self):
        while self._queue and len(self._workers) < self.WORKER_LIMIT:
            row = self._queue.popleft()
            generation = self._generation
            worker = self.create_thumbnail_worker(generation, row)
            self._workers[(generation, row)] = worker
            worker.signals.ready.connect(self._thumbnail_ready)
            self._pool.start(worker)

    def create_thumbnail_worker(self, generation, row):
        image = self.images[row]
        # Float orthomosaic TIFFs may not have a Qt preview decoder.
        paths = [str(getattr(image, field, '') or '') for field in
                 (('rgb_path', 'path') if getattr(image, 'is_ortho', False) else ('path', 'rgb_path'))]
        return ThumbnailWorker(generation, row, [path for path in paths if path],
                               lambda gen=generation: gen != self._generation)

    def _thumbnail_ready(self, generation, row, image):
        self._workers.pop((generation, row), None)
        if generation == self._generation and 0 <= row < len(self.images):
            self._cache[row] = QPixmap.fromImage(image)
            while len(self._cache) > self.CACHE_LIMIT:
                evicted, _ = self._cache.popitem(last=False)
                index = self.index(evicted)
                self.dataChanged.emit(index, index, [int(Qt.ItemDataRole.DecorationRole), THUMBNAIL_ROLE])
            index = self.index(row)
            self.dataChanged.emit(index, index, [int(Qt.ItemDataRole.DecorationRole), THUMBNAIL_ROLE,
                                                THUMBNAIL_STATE_ROLE])
        self._start_pending()


class ThumbnailDelegate(QStyledItemDelegate):
    """Palette-aware cards with distinct selection, viewing and annotation markers."""
    def sizeHint(self, option, index):
        # The card keeps its full grid cell even before the async icon arrives.
        # Otherwise Qt initially allocates only a filename-height item rectangle.
        return self.parent().gridSize()

    def paint(self, painter, option, index):
        painter.save()
        painter.setFont(option.font)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(option.rect).adjusted(4, 4, -4, -4)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        active = bool(index.data(ACTIVE_ROLE))
        # The view's transparent-background scrollbar stylesheet can leave an
        # old/transparent item palette after a theme switch. Use the surrounding
        # dock palette for opaque cards and readable text in both themes.
        palette = self.parent().parentWidget().palette()
        accent = palette.highlight().color()
        fill = palette.base().color()
        if selected:
            tint = QColor(accent)
            tint.setAlpha(35)
        else:
            tint = palette.alternateBase().color()
        painter.setPen(QPen(accent if selected or active else palette.mid().color(), 2 if active else 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, 7, 7)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(tint)
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 6, 6)
        metrics = option.fontMetrics
        image_rect = rect.adjusted(6, 6, -6, -(metrics.height() * 3 + 15))
        painter.setBrush(palette.window())
        painter.drawRoundedRect(image_rect, 4, 4)
        pixmap = index.data(THUMBNAIL_ROLE)
        if pixmap is not None and not pixmap.isNull():
            size = pixmap.size().scaled(image_rect.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(0, 0, size.width(), size.height())
            target.moveCenter(image_rect.center())
            painter.drawPixmap(target, pixmap, QRectF(pixmap.rect()))
        else:
            painter.setPen(palette.placeholderText().color())
            text = 'No preview' if index.data(THUMBNAIL_STATE_ROLE) == 'unavailable' else 'Loading…'
            painter.drawText(image_rect, Qt.AlignmentFlag.AlignCenter, text)
        text_rect = QRectF(rect.left() + 7, image_rect.bottom() + 5, rect.width() - 14, metrics.height())
        painter.setPen(palette.text().color())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         metrics.elidedText(str(index.data()), Qt.TextElideMode.ElideMiddle, int(text_rect.width())))
        footer = text_rect.translated(0, metrics.height() + 2)
        painter.setPen(palette.placeholderText().color())
        painter.drawText(footer, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         metrics.elidedText(str(index.data(METADATA_ROLE) or ''),
                                            Qt.TextElideMode.ElideRight, int(footer.width())))
        footer = footer.translated(0, metrics.height() + 2)
        painter.setPen(accent if active else palette.placeholderText().color())
        painter.drawText(footer, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         f'{index.row() + 1}  ·  Viewing' if active else str(index.row() + 1))
        if selected:
            box = QRectF(image_rect.left() + 4, image_rect.top() + 4, 18, 18)
            painter.setPen(QPen(QColor('white'), 1))
            painter.setBrush(accent)
            painter.drawRoundedRect(box, 4, 4)
            painter.setPen(QPen(QColor('white'), 2))
            painter.drawLine(box.topLeft() + QPointF(4, 9), box.topLeft() + QPointF(8, 13))
            painter.drawLine(box.topLeft() + QPointF(8, 13), box.topLeft() + QPointF(14, 5))
        count = index.data(ANNOTATIONS_ROLE)
        if count:
            text = str(count)
            width = metrics.horizontalAdvance(text) + 27
            badge = QRectF(image_rect.right() - width - 3, image_rect.top() + 3, width, metrics.height() + 7)
            painter.setPen(QPen(QColor(255, 255, 255, 220), 1))
            painter.setBrush(QColor('#ffd166'))
            painter.drawRoundedRect(badge, 5, 5)
            painter.setPen(QPen(QColor('#322914'), 2))
            pencil = badge.topLeft() + QPointF(8, int(badge.height() / 2 + 3))
            painter.drawLine(pencil, pencil + QPointF(7, -7))
            painter.drawPoint(pencil + QPointF(-1, 1))
            painter.drawText(badge.adjusted(19, 0, -4, 0), Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


class ThumbnailGridView(QListView):
    openPicture = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(True)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(256)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setSelectionRectVisible(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setItemDelegate(ThumbnailDelegate(self))
        self.setStyleSheet(graphics_view_stylesheet().replace('QGraphicsView', 'QListView'))
        self.setAccessibleName('Picture thumbnails')
        self._requests = QTimer(self)
        self._requests.setSingleShot(True)
        self._requests.timeout.connect(self.request_visible_thumbnails)
        self.verticalScrollBar().valueChanged.connect(self.schedule_thumbnails)
        self.clicked.connect(self._clicked)
        self.doubleClicked.connect(lambda index: self.openPicture.emit(index.row()))
        self.set_thumbnail_size(116)

    def setModel(self, model):
        super().setModel(model)
        model.modelReset.connect(self.schedule_thumbnails)

    def set_thumbnail_size(self, width):
        self.setIconSize(QSize(width, round(width * .75)))
        self.setGridSize(QSize(width + 20, round(width * .75) + self.fontMetrics().height() * 3 + 37))
        self.schedule_thumbnails()

    def schedule_thumbnails(self, *_):
        self._requests.start(0)

    def request_visible_thumbnails(self):
        if not self.isVisible() or self.model() is None or not self.model().rowCount():
            return
        # Sample at half-cell intervals so clipped first/last rows are included.
        grid = self.gridSize()
        rows = set()
        for y in range(1, self.viewport().height(), max(1, grid.height() // 2)):
            for x in range(1, self.viewport().width(), max(1, grid.width() // 2)):
                index = self.indexAt(QPoint(x, y))
                if index.isValid():
                    rows.add(index.row())
        if rows:
            columns = max(1, self.viewport().width() // grid.width())
            start, end = max(0, min(rows) - columns), min(self.model().rowCount(), max(rows) + columns + 1)
            self.model().request_thumbnails([*sorted(rows), *range(start, end)])

    def showEvent(self, event):
        super().showEvent(event)
        self.schedule_thumbnails()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.schedule_thumbnails()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.prepare_context_selection(self.indexAt(event.pos()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def prepare_context_selection(self, index):
        if index.isValid():
            selected = self.selectionModel().isSelected(index)
            command = (QItemSelectionModel.SelectionFlag.NoUpdate if selected else
                       QItemSelectionModel.SelectionFlag.ClearAndSelect)
            self.selectionModel().setCurrentIndex(index, command)

    def _clicked(self, index):
        modifiers = QApplication.keyboardModifiers()
        if not modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            if len(self.selectedIndexes()) == 1:
                self.openPicture.emit(index.row())

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        index = self.currentIndex()
        if not index.isValid():
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.openPicture.emit(index.row())
        elif (event.modifiers() == Qt.KeyboardModifier.NoModifier and len(self.selectedIndexes()) == 1
              and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                                  Qt.Key.Key_Home, Qt.Key.Key_End, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown)):
            self.openPicture.emit(index.row())

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.model() is not None and not self.model().rowCount():
            painter = QPainter(self.viewport())
            painter.setPen(self.palette().placeholderText().color())
            painter.drawText(self.viewport().rect().adjusted(20, 20, -20, -20),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             getattr(self, 'empty_text', 'Import an image folder\nto browse your pictures here.'))
            painter.end()


class PictureNavigationWidget(QWidget):
    openPicture = pyqtSignal(int)
    exportSelection = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.model = PictureListModel(self)
        self.export_enabled = True
        self.content_layout = QVBoxLayout(self)
        self.content_layout.setContentsMargins(8, 8, 8, 8)
        self.content_layout.setSpacing(8)
        self.summary = QLabel('0 pictures')
        self.content_layout.addWidget(self.summary)
        self.view = ThumbnailGridView(self)
        self.view.setModel(self.model)
        self.content_layout.addWidget(self.view, 1)
        self.view.openPicture.connect(self.openPicture)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._show_context_menu)
        self.view.selectionModel().selectionChanged.connect(self._update_summary)
        self.model.modelReset.connect(self._update_summary)
        footer = QHBoxLayout()
        footer.addWidget(QLabel('Size'))
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setRange(88, 180)
        self.size_slider.setValue(116)
        self.size_slider.setMaximumWidth(100)
        self.size_slider.setToolTip('Thumbnail size (widget text stays the same size)')
        self.size_slider.setAccessibleName('Thumbnail size')
        self.size_slider.valueChanged.connect(self.view.set_thumbnail_size)
        footer.addWidget(self.size_slider)
        footer.addStretch()
        self.export_button = QPushButton('Export selection…')
        self.export_button.clicked.connect(self._export_selection)
        footer.addWidget(self.export_button)
        self.content_layout.addLayout(footer)
        hint = QLabel('Click to open · Ctrl/Shift or drag to select\nGold badge = annotations')
        hint.setWordWrap(True)
        hint.setForegroundRole(self.palette().ColorRole.PlaceholderText)
        self.content_layout.addWidget(hint)
        self.summary_toggle = QToolButton()
        self.summary_toggle.setText('Summary')
        self.summary_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.summary_toggle.setCheckable(True)
        self.summary_toggle.setChecked(True)
        self.summary_toggle.setArrowType(Qt.ArrowType.DownArrow)
        self.content_layout.addWidget(self.summary_toggle)
        self.image_summary = QLabel('Select a picture to inspect its capture metadata.')
        self.image_summary.setWordWrap(True)
        self.image_summary.setMinimumWidth(0)
        self.image_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.image_summary.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.image_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary_scroll = QScrollArea()
        self.summary_scroll.setWidgetResizable(True)
        self.summary_scroll.setWidget(self.image_summary)
        self.summary_scroll.setMaximumHeight(240)
        self.summary_scroll.setMinimumHeight(180)
        self.summary_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.summary_scroll.setStyleSheet(graphics_view_stylesheet().replace('QGraphicsView', 'QScrollArea'))
        self.content_layout.addWidget(self.summary_scroll)
        self.summary_toggle.toggled.connect(self._toggle_image_summary)
        self.view.selectionModel().currentChanged.connect(lambda current, _: self._show_image_summary(current.row()))
        self._update_summary()

    def sizeHint(self):
        return QSize(320, 620)

    def set_images(self, images, names=None, export_enabled=True):
        self.export_enabled = bool(export_enabled)
        self.model.set_images(images, names)
        self._show_image_summary(-1)
        self._update_summary()

    def set_active(self, row):
        self.model.set_active(row)
        self._show_image_summary(row)
        if not 0 <= row < self.model.rowCount():
            return
        index = self.model.index(row)
        selection = self.view.selectionModel()
        # Keep a batch selection intact when the arrows/selector are used.
        command = (QItemSelectionModel.SelectionFlag.NoUpdate if len(self.selected_rows()) > 1 else
                   QItemSelectionModel.SelectionFlag.ClearAndSelect)
        selection.setCurrentIndex(index, command)
        self.view.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)
        self.view.schedule_thumbnails()

    def _toggle_image_summary(self, visible):
        self.summary_scroll.setVisible(visible)
        self.summary_toggle.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow)

    def _show_image_summary(self, row):
        import html
        if not 0 <= row < self.model.rowCount():
            self.image_summary.setText('Select a picture to inspect its capture metadata.')
            return
        self.image_summary.setText('<br>'.join(
            f'<b>{html.escape(key)}:</b> {html.escape(str(value))}'
            for key, value in image_summary_rows(self.model.images[row])))

    def selected_rows(self):
        return sorted(index.row() for index in self.view.selectionModel().selectedRows())

    def _update_summary(self, *_):
        count = len(self.selected_rows())
        self.summary.setText(f'{self.model.rowCount()} pictures · {count} selected')
        if hasattr(self, 'export_button'):
            self.export_button.setEnabled(self.export_enabled and count > 0)
            self.export_button.setToolTip('Batch export the selected pictures' if self.export_enabled else
                                          'Use Save image for an orthomosaic')

    def _export_selection(self):
        rows = self.selected_rows()
        if self.export_enabled and rows:
            self.exportSelection.emit(rows)

    def create_context_menu(self, position):
        index = self.view.indexAt(position)
        self.view.prepare_context_selection(index)
        menu = QMenu(self.view)
        count = len(self.selected_rows())
        action = menu.addAction(f'Batch export {count} selected picture{"s" if count != 1 else ""}…')
        action.setObjectName('exportSelection')
        action.setEnabled(self.export_enabled and count > 0)
        action.triggered.connect(self._export_selection)
        if index.isValid():
            action = menu.addAction('Open picture')
            action.triggered.connect(lambda: self.openPicture.emit(index.row()))
        menu.addSeparator()
        action = menu.addAction('Select all')
        action.setEnabled(self.model.rowCount() > 0)
        action.triggered.connect(self.view.selectAll)
        action = menu.addAction('Clear selection')
        action.setEnabled(count > 0)
        action.triggered.connect(self.view.clearSelection)
        return menu

    def _show_context_menu(self, position):
        menu = self.create_context_menu(position)
        menu.exec(self.view.viewport().mapToGlobal(position))
        menu.deleteLater()
