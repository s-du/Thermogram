"""Compact, selection-driven measurement statistics for the processing dock."""
from threading import Event

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, QTimer, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView, QHeaderView, QLabel, QListWidget, QListWidgetItem,
    QSizePolicy, QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget,
)

from gui.analytics_dialog import series_color
from tools.analytics import (
    calculate_statistics, combined_statistics, display_temperature,
    histogram_distribution, snapshot_measurements,
)
from utils.background import LatestJobRunner


class CompactDistributionPlot(QWidget):
    """Native Qt histogram: DPI-aware text, fast painting, no toolbar overhead."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.distribution = None
        self.message = 'Select a measurement to see its temperature distribution.'
        self._plot_rect = QRectF()
        self.setMinimumSize(210, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setAccessibleName('Selected measurement temperature distributions')

    def set_distribution(self, distribution, message=''):
        self.distribution, self.message = distribution, message
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette, metrics = self.palette(), self.fontMetrics()
        painter.fillRect(self.rect(), palette.base())
        painter.setPen(palette.text().color())
        distribution = self.distribution
        if distribution is None:
            painter.drawText(self.rect().adjusted(15, 12, -15, -12),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            self._plot_rect = QRectF()
            return

        maximum = max(float(distribution.percentages(i).max()) for i in range(len(distribution.records)))
        maximum = max(1., maximum * 1.1)
        left = metrics.horizontalAdvance(f'{maximum:.0f}%') + 14
        height = metrics.height()
        plot = QRectF(left, height + 8, max(1, self.width() - left - 12),
                      max(1, self.height() - height * 3 - 24))
        self._plot_rect = plot
        painter.drawText(QPointF(8, height), 'Samples [%]')
        grid = QColor(palette.text().color())
        grid.setAlpha(35)
        painter.setPen(QPen(grid, 1))
        for fraction in (0., .5, 1.):
            y = plot.bottom() - fraction * plot.height()
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(palette.text().color())
            painter.drawText(QRectF(0, y - height / 2, left - 7, height),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f'{fraction * maximum:.0f}')
            painter.setPen(QPen(grid, 1))

        count = len(distribution.records)
        bins = len(distribution.edges) - 1
        bin_width = plot.width() / bins
        painter.save()
        painter.setClipRect(plot)
        for index in range(count):
            heights = distribution.percentages(index)
            color = QColor(series_color(index))
            if count <= 3:
                color.setAlpha(210)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                for bin_index, value in enumerate(heights):
                    width = bin_width * .9 / count
                    x = plot.left() + bin_index * bin_width + bin_width * .05 + index * width
                    bar_height = float(value) / maximum * plot.height()
                    painter.drawRect(QRectF(x, plot.bottom() - bar_height, width, bar_height))
            else:
                # Step outlines and translucent fills remain readable even
                # when grouped bars would shrink to sub-pixel widths.
                path = QPainterPath(QPointF(plot.left(), plot.bottom()))
                for bin_index, value in enumerate(heights):
                    y = plot.bottom() - float(value) / maximum * plot.height()
                    path.lineTo(plot.left() + bin_index * bin_width, y)
                    path.lineTo(plot.left() + (bin_index + 1) * bin_width, y)
                path.lineTo(plot.right(), plot.bottom())
                fill = QColor(color)
                fill.setAlpha(32)
                painter.fillPath(path, fill)
                painter.setPen(QPen(color, 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
        painter.restore()
        painter.setPen(palette.text().color())
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        for fraction in (0., .5, 1.):
            value = distribution.edges[0] + fraction * (distribution.edges[-1] - distribution.edges[0])
            text = f'{value:.1f}'
            width = metrics.horizontalAdvance(text) + 4
            center = plot.left() + fraction * plot.width()
            x = min(self.width() - width - 2, max(2, center - width / 2))
            painter.drawText(QRectF(x, plot.bottom() + 5, width, height),
                             Qt.AlignmentFlag.AlignCenter, text)
        painter.drawText(QRectF(plot.left(), plot.bottom() + height + 8, plot.width(), height),
                         Qt.AlignmentFlag.AlignCenter, f'Temperature [°{distribution.unit}]')

    def mouseMoveEvent(self, event):
        distribution, plot = self.distribution, self._plot_rect
        if distribution is not None and plot.contains(event.position()):
            index = min(len(distribution.edges) - 2,
                        int((event.position().x() - plot.left()) / plot.width() * (len(distribution.edges) - 1)))
            lines = [f'{distribution.edges[index]:.2f}–{distribution.edges[index + 1]:.2f} °{distribution.unit}']
            for series, record in enumerate(distribution.records[:12]):
                lines.append(f'{record.name}: {distribution.percentages(series)[index]:.1f}% '
                             f'({int(distribution.counts[series][index]):,} samples)')
            if len(distribution.records) > 12:
                lines.append(f'+ {len(distribution.records) - 12} other measurements')
            QToolTip.showText(event.globalPosition().toPoint(), '\n'.join(lines), self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)


class MeasurementInspector(QWidget):
    FIELDS = ('Measurement', 'Type', 'Sample shape', 'Pixels', 'Valid samples',
              'Average', 'Minimum', 'Maximum', 'Std. deviation')

    def __init__(self, parent=None):
        super().__init__(parent)
        self.records, self.distribution = [], None
        self._key = None
        self._selection = None
        self._cancelled = Event()
        self.jobs = LatestJobRunner(self)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self._compute)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.title = QLabel('Selected measurement')
        font = self.title.font()
        font.setBold(True)
        self.title.setFont(font)
        layout.addWidget(self.title)
        self.table = QTableWidget(len(self.FIELDS), 2)
        self.table.setObjectName('measurementSummaryTable')
        self.table.setHorizontalHeaderLabels(('Property', 'Value'))
        self.table.horizontalHeader().hide()
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        row_height = self.fontMetrics().height() + 8
        self.table.verticalHeader().setMinimumSectionSize(row_height)
        self.table.verticalHeader().setDefaultSectionSize(row_height)
        self.table.setFixedHeight(row_height * len(self.FIELDS) + self.table.frameWidth() * 2)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for row, field in enumerate(self.FIELDS):
            self.table.setItem(row, 0, QTableWidgetItem(field))
            self.table.setItem(row, 1, QTableWidgetItem('—'))
        self.table.setToolTip('Native thermal measurement samples; invalid pixels are excluded.\n'
                              'For multiple selection, statistics pool all selected samples.\n'
                              'Overlapping pixels count once for each selected measurement.')
        layout.addWidget(self.table)
        layout.addWidget(QLabel('Temperature distribution'))
        self.plot = CompactDistributionPlot()
        layout.addWidget(self.plot, 1)
        self.series_key = QListWidget()
        self.series_key.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.series_key.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.series_key.setMaximumHeight(self.fontMetrics().height() * 3 + 10)
        self.series_key.setToolTip('Series colors match the plot. Each distribution is normalized independently.')
        self.series_key.hide()
        layout.addWidget(self.series_key)
        self.status = QLabel('Select an annotation in the viewer or measurement list.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def clear(self):
        self.timer.stop()
        self._cancelled.set()
        self.jobs.invalidate()
        self._key = self._selection = None
        self.records, self.distribution = [], None
        self.title.setText('Selected measurement')
        for row in range(len(self.FIELDS)):
            self._value(row, '—')
        self.plot.set_distribution(None, 'Select a measurement to see its temperature distribution.')
        self.series_key.clear()
        self.series_key.hide()
        self.status.setText('Select an annotation · Ctrl/Shift-click to compare measurements.')

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange) and hasattr(self, 'table'):
            row_height = self.fontMetrics().height() + 8
            self.table.verticalHeader().setMinimumSectionSize(row_height)
            self.table.verticalHeader().setDefaultSectionSize(row_height)
            self.table.setFixedHeight(row_height * len(self.FIELDS) + self.table.frameWidth() * 2)
            self.series_key.setMaximumHeight(self.fontMetrics().height() * 3 + 10)
            font = self.font()
            font.setBold(True)
            self.title.setFont(font)

    def _value(self, row, text):
        item = self.table.item(row, 1)
        item.setText(text)
        item.setToolTip(text)

    def set_selection(self, image, annotations, unit='C'):
        annotations = tuple(annotations)
        if image is None or not annotations:
            if self._key is not None:
                self.clear()
            return
        key = (id(image), unit, tuple((id(annotation), id(getattr(annotation, 'data_roi', None)),
                                      id(getattr(annotation, 'region_mask', None)),
                                      getattr(annotation, 'temp', None)) for annotation in annotations))
        if key == self._key:
            return
        self.clear()
        self._key = key
        self._cancelled = Event()
        self._selection = image, annotations, unit
        self.title.setText('Multiple selection' if len(annotations) > 1 else 'Selected measurement')
        self._value(0, 'Multiple selection' if len(annotations) > 1 else annotations[0].name)
        self.status.setText(f'Computing {len(annotations)} measurement(s)…')
        self.plot.set_distribution(None, 'Computing temperature distribution…')
        self.timer.start()

    def _compute(self):
        if self._selection is None:
            return
        image, annotations, unit = self._selection
        # Stored measurement data is already refreshed by the main window.
        # No SDK calls, image decoding, or polygon rasterization on selection.
        records = snapshot_measurements([image], annotations=annotations, resample=False)
        cancelled = self._cancelled.is_set

        def compute():
            computed = calculate_statistics(records, cancelled=cancelled)
            if computed is None or cancelled():
                return None
            distribution = (histogram_distribution(computed, bins=28, unit=unit, cancelled=cancelled)
                            if any(record.comparable for record in computed) else None)
            return computed, distribution, unit

        self.jobs.submit(compute, self._ready, self._failed)

    def _ready(self, result):
        if result is None:
            return
        self.records, self.distribution, unit = result
        records = self.records
        total = combined_statistics(records)
        self._value(1, ', '.join(dict.fromkeys(record.kind for record in records)))
        self._value(2, records[0].shape_text if len(records) == 1 else f'{len(records):,} measurements (pooled)')
        self._value(3, f'{total["pixels"]:,}')
        self._value(4, f'{total["valid_count"]:,}')
        for row, field in enumerate(('mean', 'minimum', 'maximum', 'std'), 5):
            value = display_temperature(total[field], unit, difference=field == 'std')
            self._value(row, '—' if value is None else f'{value:.2f} °{unit}')
        if self.distribution is None:
            message = ('Spot measurements are single readings, not temperature distributions.'
                       if records and all(record.kind == 'Spot' for record in records) else
                       'No valid temperatures in this selection.')
            self.plot.set_distribution(None, message)
        else:
            self.plot.set_distribution(self.distribution)
            for index, record in enumerate(self.distribution.records):
                item = QListWidgetItem(f'●  {record.name}', self.series_key)
                item.setForeground(QColor(series_color(index)))
                item.setToolTip(f'{record.name} · {record.kind} · {record.valid_count:,} valid samples')
            self.series_key.show()
        ignored = sum(record.kind == 'Spot' for record in records)
        text = (f'{len(records)} measurements · pooled statistics' if len(records) > 1 else
                f'{records[0].kind} · native IR samples' if records else 'No measurements selected')
        if ignored and self.distribution is not None:
            text += f' · {ignored} spot(s) excluded from plot'
        if any(record.issue for record in records):
            text += ' · some measurement data is unavailable'
        self.status.setText(text)
        self.status.setToolTip('\n'.join(record.issue for record in records if record.issue))

    def _failed(self, error):
        self.plot.set_distribution(None, 'Could not compute this distribution.')
        self.status.setText(f'Measurement summary unavailable: {error}')
