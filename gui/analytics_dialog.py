"""Project-wide spreadsheet-style analytics and temperature distributions."""
from pathlib import Path
import colorsys
from threading import Event

import numpy as np
from PyQt6.QtCore import (
    QAbstractTableModel, QIODevice, QModelIndex, QObject, QPoint, QRect, QRunnable,
    QSaveFile, QSortFilterProxyModel, Qt, QThreadPool, pyqtSignal,
)
from PyQt6.QtGui import QAction, QColor, QIcon, QKeySequence, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDialog, QDialogButtonBox,
    QFileDialog, QHeaderView, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMenu, QMessageBox, QProgressBar, QPushButton, QSpinBox,
    QStyle, QTableView, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
    QStyleOptionHeader,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

import resources as res
from tools.analytics import (
    calculate_statistics, display_temperature, histogram_distribution,
    snapshot_measurements, write_histogram_csv, write_samples_csv, write_statistics_csv,
    safe_csv_text,
)


VALUE_ROLE = int(Qt.ItemDataRole.UserRole) + 1
RECORD_ROLE = VALUE_ROLE + 1
COLUMNS = ('Picture', 'Annotation', 'Type', 'Pixels', 'Sample shape', 'Average',
           'Minimum', 'Maximum', 'Std. deviation')
NUMERIC_COLUMNS = {3, 5, 6, 7, 8}
ICONS = {'Spot': 'point.svg', 'Line': 'line.svg', 'Polyline': 'polyline.svg', 'Rectangle': 'rectangle.svg', 'Polygon': 'polygon.svg', 'Segmentation': 'smart_segmentation.svg'}
SERIES_COLORS = ('#0072b2', '#d55e00', '#009e73', '#cc79a7', '#e69f00', '#56b4e9',
                 '#8c564b', '#6f4c9b', '#7f7f7f', '#bcbd22')


def series_color(index):
    if index < len(SERIES_COLORS):
        return SERIES_COLORS[index]
    red, green, blue = colorsys.hsv_to_rgb((index * .61803398875) % 1, .65, .72)
    return QColor.fromRgbF(red, green, blue).name()


class JobSignals(QObject):
    ready = pyqtSignal(int, object)
    progress = pyqtSignal(int, int)
    failed = pyqtSignal(int, str)


class AnalyticsJob(QRunnable):
    def __init__(self, generation, function):
        super().__init__()
        self.generation, self.function = generation, function
        self.cancelled = Event()
        self.signals = JobSignals()

    def run(self):
        try:
            value = self.function(self.cancelled.is_set, self.signals.progress.emit)
            if not self.cancelled.is_set():
                self.signals.ready.emit(self.generation, value)
        except InterruptedError:
            pass
        except Exception as exc:
            if not self.cancelled.is_set():
                self.signals.failed.emit(self.generation, str(exc))


def atomic_csv(path, writer, cancelled):
    """UTF-8 BOM for Excel; errors/cancellation never replace an existing CSV."""
    output = QSaveFile(str(path))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())

    class TextStream:
        def write(self, text):
            if cancelled():
                raise InterruptedError('CSV export cancelled')
            encoded = text.encode('utf-8')
            if output.write(encoded) != len(encoded):
                raise OSError(output.errorString())
            return len(text)

    try:
        if output.write(b'\xef\xbb\xbf') != 3:
            raise OSError(output.errorString())
        writer(TextStream())
        if cancelled():
            raise InterruptedError('CSV export cancelled')
        if not output.commit():
            raise OSError(output.errorString())
    except Exception:
        output.cancelWriting()
        # cancelWriting only marks the transaction cancelled. commit closes
        # and removes its temporary file, including on Windows where an
        # exception traceback may keep this QSaveFile alive for some time.
        if output.isOpen():
            output.commit()
        raise
    return str(path)


class AnalyticsTableModel(QAbstractTableModel):
    def __init__(self, records=(), unit='C', parent=None):
        super().__init__(parent)
        self.records, self.unit = list(records), unit
        self.icons = {kind: QIcon(res.find(f'img/svg_icons/{filename}')) for kind, filename in ICONS.items()}

    def set_records(self, records):
        self.beginResetModel()
        self.records = list(records)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.records)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(COLUMNS)

    def value(self, row, column):
        record = self.records[row]
        if column < 5:
            return (record.picture, record.name, record.kind, record.pixels, record.shape_text)[column]
        value = (record.mean, record.minimum, record.maximum, record.std)[column - 5]
        return display_temperature(value, self.unit, difference=column == 8)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.records):
            return None
        record, column = self.records[index.row()], index.column()
        if role == RECORD_ROLE:
            return record
        value = self.value(index.row(), column)
        if role == VALUE_ROLE:
            return value
        if role == Qt.ItemDataRole.DisplayRole:
            if value is None:
                return '—'
            if column >= 5:
                return f'{value:.2f}'
            if column == 3:
                return f'{value:,}'
            return str(value)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int((Qt.AlignmentFlag.AlignRight if column in NUMERIC_COLUMNS else Qt.AlignmentFlag.AlignLeft)
                       | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.DecorationRole and column == 2:
            return self.icons.get(record.kind)
        if role == Qt.ItemDataRole.ToolTipRole:
            return (f'{record.path}\n{record.name} · {record.kind}\n{record.shape_text} · '
                    f'{record.valid_count:,} valid / {record.pixels:,} samples\n'
                    'Statistics use all finite native IR samples (population standard deviation).'
                    + (f'\n{record.issue}' if record.issue else '')
                    + ('\nSpots cannot be compared in a histogram.' if record.kind == 'Spot' else ''))
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            if orientation == Qt.Orientation.Vertical:
                return str(section + 1)
            return COLUMNS[section] + (f' [°{self.unit}]' if section >= 5 else '')
        if role == Qt.ItemDataRole.ToolTipRole and orientation == Qt.Orientation.Horizontal:
            if section == 3:
                return 'Number of temperature samples, not RGB/display/upscaled pixels.'
            return 'Click the column title to sort. Click the filter arrow to filter this column.'
        return None


class AnalyticsFilterProxy(QSortFilterProxyModel):
    changed = pyqtSignal()
    sortChanged = pyqtSignal(int, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.column_filters = {}
        self.search_text = ''
        self.setSortRole(VALUE_ROLE)
        self.setSortCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        super().sort(column, order)
        self.sortChanged.emit(column, order)

    def set_search(self, text):
        self.search_text = text.strip().casefold()
        self._changed()

    def set_column_filter(self, column, values=None, lower=None, upper=None):
        if values is None and lower is None and upper is None:
            self.column_filters.pop(column, None)
        else:
            self.column_filters[column] = (None if values is None else set(values), lower, upper)
        self._changed()

    def clear_filters(self):
        self.column_filters.clear()
        self.search_text = ''
        self._changed()

    def _changed(self):
        self.invalidateFilter()
        self.changed.emit()

    def accepts_row(self, row, ignore_column=None):
        model = self.sourceModel()
        if self.search_text:
            haystack = ' '.join(str(model.value(row, column) or '') for column in range(len(COLUMNS)))
            if self.search_text not in haystack.casefold():
                return False
        for column, (values, lower, upper) in self.column_filters.items():
            if column == ignore_column:
                continue
            value = model.value(row, column)
            if values is not None and value not in values:
                return False
            if lower is not None and (value is None or value < lower):
                return False
            if upper is not None and (value is None or value > upper):
                return False
        return True

    def filterAcceptsRow(self, row, parent):
        return self.accepts_row(row)

    def lessThan(self, left, right):
        a, b = left.data(VALUE_ROLE), right.data(VALUE_ROLE)
        if a is None or b is None:
            return a is None and b is not None
        if left.column() in NUMERIC_COLUMNS:
            return a < b
        return str(a).casefold() < str(b).casefold()


class FilterHeader(QHeaderView):
    filterRequested = pyqtSignal(int, QPoint)

    def __init__(self, proxy, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.proxy = proxy
        self.setSectionsClickable(True)
        self.setSectionsMovable(True)
        self.setSortIndicatorShown(True)
        self.setMinimumSectionSize(85)
        proxy.sortChanged.connect(self._sort_changed)

    def _sort_changed(self, column, order):
        if (column, order) != (self.sortIndicatorSection(), self.sortIndicatorOrder()):
            self.setSortIndicator(column, order)

    def sizeHint(self):
        size = super().sizeHint()
        size.setHeight(max(size.height(), self.fontMetrics().height() + 22))
        return size

    def paintSection(self, painter, rect, section):
        painter.save()
        # Paint the full native header background, but reserve real space for
        # the filter button instead of covering the heading/unit/sort arrow.
        option = QStyleOptionHeader()
        self.initStyleOptionForIndex(option, section)
        option.rect = rect
        self.style().drawControl(QStyle.ControlElement.CE_HeaderSection, option, painter, self)
        sorted_column = section == self.sortIndicatorSection()
        option.rect = rect.adjusted(0, 0, -26 - (12 if sorted_column else 0), 0)
        self.style().drawControl(QStyle.ControlElement.CE_HeaderLabel, option, painter, self)
        button = QRect(rect.right() - 24, rect.top() + 3, 22, rect.height() - 6)
        painter.fillRect(button, self.palette().button())
        active = section in self.proxy.column_filters
        color = self.palette().highlight().color() if active else self.palette().buttonText().color()
        painter.setPen(QPen(color, 1.5))
        center = button.center()
        painter.drawLine(center.x() - 4, center.y() - 2, center.x(), center.y() + 2)
        painter.drawLine(center.x(), center.y() + 2, center.x() + 4, center.y() - 2)
        if sorted_column:
            x, y = button.left() - 8, center.y()
            direction = -1 if self.sortIndicatorOrder() == Qt.SortOrder.AscendingOrder else 1
            painter.drawLine(x - 3, y - direction * 2, x, y + direction * 2)
            painter.drawLine(x, y + direction * 2, x + 3, y - direction * 2)
        if active:
            painter.setBrush(color)
            painter.drawEllipse(QPoint(center.x(), button.top() + 3), 2, 2)
        painter.restore()

    def mousePressEvent(self, event):
        section = self.logicalIndexAt(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and section >= 0:
            right = self.sectionViewportPosition(section) + self.sectionSize(section)
            if event.position().x() >= right - 25:
                self.filterRequested.emit(section, self.viewport().mapToGlobal(
                    QPoint(right - 25, self.height())))
                event.accept()
                return
        super().mousePressEvent(event)


class ColumnFilterMenu(QMenu):
    """Excel-like distinct value selection, combined with optional numeric bounds."""
    def __init__(self, proxy, column, parent=None):
        super().__init__(parent)
        self.proxy, self.column = proxy, column
        model = proxy.sourceModel()
        asc = self.addAction('Sort smallest to largest' if column in NUMERIC_COLUMNS else 'Sort A to Z')
        desc = self.addAction('Sort largest to smallest' if column in NUMERIC_COLUMNS else 'Sort Z to A')
        asc.triggered.connect(lambda: proxy.sort(column, Qt.SortOrder.AscendingOrder))
        desc.triggered.connect(lambda: proxy.sort(column, Qt.SortOrder.DescendingOrder))
        clear = self.addAction('Clear this column filter')
        clear.triggered.connect(lambda: proxy.set_column_filter(column))
        self.addSeparator()
        panel = QWidget(self)
        panel.setMinimumWidth(290)
        layout = QVBoxLayout(panel)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Find values…')
        layout.addWidget(self.search)
        select_row = QHBoxLayout()
        for text, checked in (('Select shown', True), ('Clear shown', False)):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, state=checked: self.check_shown(state))
            select_row.addWidget(button)
        layout.addLayout(select_row)
        self.values = QListWidget()
        self.values.setMaximumHeight(230)
        layout.addWidget(self.values)
        self.all_values = {model.value(row, column) for row in range(model.rowCount())}
        # Include values hidden by another column so a restrictive filter can
        # always be broadened again. Existing checks survive searching here.
        selected, lower, upper = proxy.column_filters.get(column, (None, None, None))
        for value in sorted(self.all_values, key=lambda value: (value is not None,
                                value if column in NUMERIC_COLUMNS and value is not None else str(value).casefold())):
            text = '(No valid data)' if value is None else f'{value:.6g}' if column >= 5 else str(value)
            item = QListWidgetItem(text, self.values)
            item.setData(VALUE_ROLE, value)
            item.setToolTip('No valid data' if value is None else str(value))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if selected is None or value in selected else Qt.CheckState.Unchecked)
        self.lower, self.upper = QLineEdit(), QLineEdit()
        if column in NUMERIC_COLUMNS:
            bounds = QHBoxLayout()
            self.lower.setPlaceholderText('Minimum (inclusive)')
            self.upper.setPlaceholderText('Maximum (inclusive)')
            self.lower.setText('' if lower is None else str(lower))
            self.upper.setText('' if upper is None else str(upper))
            bounds.addWidget(self.lower)
            bounds.addWidget(self.upper)
            layout.addWidget(QLabel('Numeric range (optional)'))
            layout.addLayout(bounds)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        layout.addWidget(self.error_label)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self.apply_filter)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)
        action = QWidgetAction(self)
        action.setDefaultWidget(panel)
        self.addAction(action)
        self.search.textChanged.connect(self.search_values)

    def search_values(self, text):
        for row in range(self.values.count()):
            item = self.values.item(row)
            item.setHidden(text.casefold() not in item.text().casefold())

    def check_shown(self, checked):
        for row in range(self.values.count()):
            item = self.values.item(row)
            if not item.isHidden():
                item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def apply_filter(self):
        try:
            bounds = [float(edit.text().strip().replace(',', '.')) if edit.text().strip() else None
                      for edit in (self.lower, self.upper)]
            if any(value is not None and not np.isfinite(value) for value in bounds):
                raise ValueError('Enter finite numbers for the numeric range.')
            if all(value is not None for value in bounds) and bounds[0] > bounds[1]:
                raise ValueError('Minimum must not exceed maximum.')
        except ValueError as exc:
            self.error_label.setText(str(exc))
            return
        selected = {self.values.item(row).data(VALUE_ROLE) for row in range(self.values.count())
                    if self.values.item(row).checkState() == Qt.CheckState.Checked}
        self.proxy.set_column_filter(self.column, None if selected == self.all_values else selected, *bounds)
        self.close()


class CsvDialog(QDialog):
    """Shared cancellable background CSV writer; QSaveFile commits atomically."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._jobs = []
        self._closed = False
        self._export_job = None

    def export_csv(self, default_name, writer):
        if self._export_job is not None:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Export CSV', default_name, 'CSV files (*.csv)')
        if not path:
            return
        if not path.lower().endswith('.csv'):
            path += '.csv'
            if Path(path).exists() and QMessageBox.question(self, 'Replace CSV?',
                    f'{Path(path).name} already exists. Replace it?') != QMessageBox.StandardButton.Yes:
                return
        self.message.setText('Exporting CSV… Closing this dialog cancels the export.')
        job = AnalyticsJob(0, lambda cancelled, _: atomic_csv(path, writer, cancelled))
        self._export_job = job
        self._jobs.append(job)
        job.signals.ready.connect(self._export_ready)
        job.signals.failed.connect(self._export_failed)
        QThreadPool.globalInstance().start(job)

    def _export_ready(self, generation, path):
        self._export_job = None
        if not self._closed:
            self.message.setText(f'Saved {path}')

    def _export_failed(self, generation, error):
        self._export_job = None
        if not self._closed:
            self.message.setText('CSV export failed; the destination was not replaced.')
            QMessageBox.warning(self, 'CSV export failed', error)

    def done(self, result):
        self._closed = True
        for job in self._jobs:
            job.cancelled.set()
            for signal in (job.signals.ready, job.signals.failed, job.signals.progress):
                try:
                    signal.disconnect()
                except TypeError:
                    pass
        self._jobs.clear()
        self._export_job = None
        super().done(result)


class HistogramDialog(CsvDialog):
    def __init__(self, records, unit='C', parent=None):
        super().__init__(parent)
        self.records = [record for record in records if record.comparable]
        if not self.records:
            raise ValueError('No annotations with temperature distributions selected.')
        self.unit, self.distribution = unit, None
        self._generation, self._histogram_job = 0, None
        self.setWindowTitle('Analytics · Temperature distributions')
        self.resize(1060, 740)
        layout = QVBoxLayout(self)
        title = QLabel(f'Temperature distribution · {len(self.records)} measurement(s)')
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('Bins'))
        self.bins = QSpinBox()
        self.bins.setRange(5, 200)
        self.bins.setValue(40)
        self.bins.setKeyboardTracking(False)
        controls.addWidget(self.bins)
        controls.addWidget(QLabel('Bar height'))
        self.normalization = QComboBox()
        self.normalization.addItems(['Percentage of samples', 'Sample count'])
        self.normalization.setToolTip('Percentage makes differently sized measurements comparable.')
        controls.addWidget(self.normalization)
        controls.addStretch()
        self.export_button = QPushButton('Export distribution CSV…')
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_distribution)
        controls.addWidget(self.export_button)
        layout.addLayout(controls)
        self.figure = Figure(figsize=(8, 5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        # Dedicated legend axes outside the plot; even a large comparison
        # never covers histogram bars. A scrollable series key sits below.
        self.axes = self.figure.add_subplot()
        layout.addWidget(self.canvas, 1)
        toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(toolbar)
        self.series_key = QListWidget()
        self.series_key.setMaximumHeight(110)
        self.series_key.setToolTip('Series colors match the bars. Full picture/annotation names are listed here.')
        for index, record in enumerate(self.records):
            item = QListWidgetItem(f'{index + 1}. {record.label}', self.series_key)
            item.setForeground(QColor(series_color(index)))
            item.setToolTip(f'{record.path}\n{record.name} · {record.valid_count:,} valid samples')
        layout.addWidget(self.series_key)
        self.message = QLabel('Computing exact histogram counts…')
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        samples = buttons.addButton('Export temperature samples CSV…', QDialogButtonBox.ButtonRole.ActionRole)
        samples.clicked.connect(lambda: self.export_csv('annotation_samples.csv',
                                  lambda stream: write_samples_csv(stream, self.records, self.unit)))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.bins.valueChanged.connect(self.compute_histogram)
        self.normalization.currentIndexChanged.connect(self.draw_histogram)
        self.compute_histogram()

    def compute_histogram(self, *_):
        self._generation += 1
        if self._histogram_job is not None:
            self._histogram_job.cancelled.set()
        self.export_button.setEnabled(False)
        self.distribution = None
        bins = self.bins.value()
        job = AnalyticsJob(self._generation, lambda cancelled, _: histogram_distribution(
            self.records, bins, self.unit, cancelled))
        self._histogram_job = job
        self._jobs.append(job)
        job.signals.ready.connect(self._histogram_ready)
        job.signals.failed.connect(self._histogram_failed)
        QThreadPool.globalInstance().start(job)

    def _histogram_ready(self, generation, distribution):
        if self._closed or generation != self._generation or distribution is None:
            return
        self.distribution = distribution
        self.export_button.setEnabled(True)
        self.message.setText('All series use the same temperature bins. Invalid samples are excluded; spots are not compared.')
        self.draw_histogram()

    def _histogram_failed(self, generation, error):
        if not self._closed and generation == self._generation:
            self.message.setText(f'Could not compute histogram: {error}')

    def draw_histogram(self, *_):
        if self.distribution is None or self._closed:
            return
        ax, distribution = self.axes, self.distribution
        ax.clear()
        palette = self.palette()
        text_color = palette.windowText().color().name()
        background = palette.base().color().name()
        self.figure.set_facecolor(palette.window().color().name())
        ax.set_facecolor(background)
        percentage = self.normalization.currentIndex() == 0
        number = len(distribution.records)
        width = np.diff(distribution.edges)
        centers = (distribution.edges[:-1] + distribution.edges[1:]) / 2
        # Grouped bars for modest comparisons; transparent overlay keeps
        # narrow bins legible when comparing many measurements.
        grouped = number <= 6
        for index, counts in enumerate(distribution.counts):
            heights = distribution.percentages(index) if percentage else counts
            positions = centers + (index - (number - 1) / 2) * width * .86 / number if grouped else centers
            ax.bar(positions, heights, width=width * (.86 / number if grouped else .9),
                   color=series_color(index), alpha=.9 if grouped else .4,
                   label=f'{index + 1}. {distribution.records[index].name}', linewidth=0)
        ax.set_xlabel(f'Temperature [°{self.unit}]', color=text_color)
        ax.set_ylabel('Samples [%]' if percentage else 'Sample count', color=text_color)
        ax.tick_params(colors=text_color)
        ax.grid(axis='y', linestyle='--', alpha=.25)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('bottom', 'left'):
            ax.spines[side].set_color(text_color)
        ax.set_xlim(distribution.edges[0], distribution.edges[-1])
        # Reserve a fixed margin for a compact numbered legend. The full
        # scrollable key below the canvas avoids truncation/oversized legends.
        if number <= 24:
            ax.legend(labels=[str(index + 1) for index in range(number)],
                      loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=min(12, number),
                      frameon=False, labelcolor=text_color)
        else:
            ax.text(.5, 1.02, 'Series colors and names in the scrollable key below',
                    transform=ax.transAxes, ha='center', color=text_color)
        self.figure.tight_layout(rect=(0, 0, 1, .92))
        self.canvas.draw_idle()

    def export_distribution(self):
        distribution = self.distribution
        if distribution is not None:
            self.export_csv('temperature_distributions.csv', lambda stream: write_histogram_csv(stream, distribution))


class AnalyticsDialog(CsvDialog):
    locateAnnotation = pyqtSignal(int, object)

    def __init__(self, images, picture_names=None, temp_unit='C', parent=None):
        super().__init__(parent)
        self.images, self.picture_names, self.unit = images, picture_names, temp_unit
        self.setWindowTitle('Analytics · Project measurements')
        self.resize(1260, 780)
        layout = QVBoxLayout(self)
        title = QLabel('Project measurement analytics')
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        hint = QLabel('Click a heading to sort · Use column arrows to filter · Ctrl/Shift-click to compare · Right-click for actions')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        controls = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText('Search pictures, annotations, or types…')
        self.search.setClearButtonEnabled(True)
        controls.addWidget(self.search, 1)
        self.clear_button = QPushButton('Clear filters')
        controls.addWidget(self.clear_button)
        self.histogram_button = QPushButton('Compare histograms')
        self.histogram_button.setIcon(QIcon(res.find('img/svg_icons/hist.svg')))
        controls.addWidget(self.histogram_button)
        self.export_button = QToolButton()
        self.export_button.setText('Export CSV')
        self.export_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        export_menu = QMenu(self)
        self.export_visible_action = export_menu.addAction('Filtered table…')
        self.export_selected_action = export_menu.addAction('Selected rows…')
        self.export_samples_action = export_menu.addAction('Selected temperature samples…')
        self.export_button.setMenu(export_menu)
        controls.addWidget(self.export_button)
        layout.addLayout(controls)
        self.model = AnalyticsTableModel(unit=self.unit, parent=self)
        self.proxy = AnalyticsFilterProxy(self)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.header = FilterHeader(self.proxy, self.table)
        self.table.setHorizontalHeader(self.header)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(max(34, self.fontMetrics().height() + 14))
        self.table.verticalHeader().setMinimumSectionSize(28)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.setShowGrid(True)
        self.table.setStyleSheet('QTableView::item { padding: 0px 6px; }')
        self.header.setStretchLastSection(True)
        for column, width in enumerate((165, 180, 110, 90, 145, 120, 120, 120, 155)):
            self.table.setColumnWidth(column, width)
        layout.addWidget(self.table, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        self.message = QLabel('Reading existing measurement samples…')
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.search.textChanged.connect(self.proxy.set_search)
        self.clear_button.clicked.connect(self.clear_filters)
        self.header.filterRequested.connect(self.open_filter)
        self.proxy.changed.connect(self.update_summary)
        self.table.selectionModel().selectionChanged.connect(self.update_summary)
        self.table.customContextMenuRequested.connect(self.context_menu)
        self.table.doubleClicked.connect(lambda _: self.locate_selected())
        self.histogram_button.clicked.connect(self.show_histogram)
        self.export_visible_action.triggered.connect(lambda: self.export_table(False))
        self.export_selected_action.triggered.connect(lambda: self.export_table(True))
        self.export_samples_action.triggered.connect(self.export_samples)
        copy_action = QAction('Copy selected rows', self.table)
        copy_action.setShortcut(QKeySequence.StandardKey.Copy)
        copy_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        copy_action.triggered.connect(self.copy_rows)
        self.table.addAction(copy_action)
        self.update_summary()
        records = snapshot_measurements(images, picture_names)
        job = AnalyticsJob(0, lambda cancelled, progress: calculate_statistics(records, cancelled,
            lambda done, total: progress(done, total) if done % 10 == 0 or done == total else None))
        self._jobs.append(job)
        job.signals.ready.connect(self._statistics_ready)
        job.signals.failed.connect(self._statistics_failed)
        job.signals.progress.connect(self._statistics_progress)
        QThreadPool.globalInstance().start(job)

    def _statistics_ready(self, generation, records):
        if self._closed or records is None:
            return
        self.model.set_records(records)
        self.progress.hide()
        self.message.setText('No annotations yet. Create spot, line, polyline, rectangle or polygon measurements on your pictures.'
            if not records else 'Native IR samples · Population standard deviation · NaN/NoData excluded · Hidden measurements included')
        self.update_summary()

    def _statistics_failed(self, generation, error):
        if not self._closed:
            self.progress.hide()
            self.message.setText(f'Could not read measurement statistics: {error}')

    def _statistics_progress(self, done, total):
        if not self._closed:
            self.progress.setValue(int(done * 100 / max(1, total)))

    def selected_records(self):
        return [index.data(RECORD_ROLE) for index in sorted(self.table.selectionModel().selectedRows(),
                                                           key=lambda index: index.row())]

    def visible_records(self):
        return [self.proxy.index(row, 0).data(RECORD_ROLE) for row in range(self.proxy.rowCount())]

    def update_summary(self, *_):
        records = self.selected_records()
        comparable = sum(record.comparable for record in records)
        self.histogram_button.setEnabled(comparable > 0)
        self.export_button.setEnabled(self.proxy.rowCount() > 0)
        self.export_visible_action.setEnabled(self.proxy.rowCount() > 0)
        self.export_selected_action.setEnabled(bool(records))
        self.export_samples_action.setEnabled(bool(records))
        self.clear_button.setEnabled(bool(self.proxy.column_filters or self.proxy.search_text))
        self.header.viewport().update()
        self.summary.setText(f'{self.proxy.rowCount():,} / {self.model.rowCount():,} measurements · '
            f'{len({record.image_index for record in self.model.records}):,} annotated pictures · '
            f'{len(records):,} selected · {comparable:,} histogram series')

    def clear_filters(self):
        self.search.clear()
        self.proxy.clear_filters()

    def open_filter(self, column, position):
        menu = ColumnFilterMenu(self.proxy, column, self)
        menu.exec(position)
        menu.deleteLater()

    def build_context_menu(self):
        menu = QMenu(self)
        records = self.selected_records()
        histogram = menu.addAction('Show histogram…')
        histogram.setIcon(QIcon(res.find('img/svg_icons/hist.svg')))
        histogram.setEnabled(any(record.comparable for record in records))
        histogram.triggered.connect(self.show_histogram)
        if any(record.kind == 'Spot' for record in records):
            note = menu.addAction('Spots are excluded from histogram comparisons')
            note.setEnabled(False)
        menu.addSeparator()
        samples = menu.addAction('Export temperature samples CSV…')
        samples.setEnabled(bool(records))
        samples.triggered.connect(self.export_samples)
        statistics = menu.addAction('Export selected statistics CSV…')
        statistics.setEnabled(bool(records))
        statistics.triggered.connect(lambda: self.export_table(True))
        copy = menu.addAction('Copy selected rows')
        copy.setEnabled(bool(records))
        copy.triggered.connect(self.copy_rows)
        menu.addSeparator()
        locate = menu.addAction('Show annotation in picture')
        locate.setEnabled(len(records) == 1)
        locate.triggered.connect(self.locate_selected)
        return menu

    def context_menu(self, position):
        index = self.table.indexAt(position)
        if not index.isValid():
            return
        if not self.table.selectionModel().isRowSelected(index.row(), QModelIndex()):
            self.table.selectRow(index.row())
        menu = self.build_context_menu()
        menu.exec(self.table.viewport().mapToGlobal(position))
        menu.deleteLater()

    def show_histogram(self):
        records = self.selected_records()
        comparable = [record for record in records if record.comparable]
        if comparable:
            dialog = HistogramDialog(comparable, self.unit, self)
            dialog.exec()
            dialog.deleteLater()

    def locate_selected(self):
        records = self.selected_records()
        if len(records) == 1:
            record = records[0]
            self.accept()
            self.locateAnnotation.emit(record.image_index, record.annotation)

    def export_table(self, selected=False):
        records = self.selected_records() if selected else self.visible_records()
        if records:
            self.export_csv('measurement_analytics.csv', lambda stream: write_statistics_csv(stream, records, self.unit))

    def export_samples(self):
        records = self.selected_records()
        if records:
            self.export_csv('annotation_samples.csv', lambda stream: write_samples_csv(stream, records, self.unit))

    def copy_rows(self):
        indexes = sorted(self.table.selectionModel().selectedRows(), key=lambda index: index.row())
        if not indexes:
            return
        rows = [[self.model.headerData(column, Qt.Orientation.Horizontal) for column in range(len(COLUMNS))]]
        rows += [[safe_csv_text(self.proxy.index(index.row(), column).data()) if column < 3
                  else self.proxy.index(index.row(), column).data() for column in range(len(COLUMNS))] for index in indexes]
        QApplication.clipboard().setText('\n'.join('\t'.join(str(value).replace('\t', ' ').replace('\n', ' ')
                                      for value in row) for row in rows))
