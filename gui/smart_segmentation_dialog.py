"""Box-prompt workshop with cancellable, background-only SAM2 inference."""
from copy import copy
import logging
from threading import Event

import numpy as np
from PyQt6.QtCore import QPointF, QThreadPool
from PyQt6.QtGui import QColor, QPainterPath, QPen, QBrush
from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                            QFormLayout, QGraphicsPathItem, QHBoxLayout, QLabel,
                            QPushButton, QVBoxLayout)

from gui.widgets import PhotoViewer, DualViewer
from tools import thermal_tools as tt
from tools.alignment import alignment_theta, map_ir_points_to_rgb
from tools.smart_segmentation import segment_image
from utils.background import LatestJobRunner


class SmartSegmentationDialog(QDialog):
    def __init__(self, image, thermal_pixels, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Smart segmentation · SAM2 box prompt')
        self.resize(1150, 780)
        self.image = copy(image)
        self.thermal_pixels = thermal_pixels
        self.thermal_shape = tuple(image.raw_data_undis.shape)
        self.theta = None if getattr(image, 'is_ortho', False) else alignment_theta(image)
        self.result = self.source_pixels = self.box = self._outline = None
        self._closed = Event()
        self._runner = LatestJobRunner(parent, pool=QThreadPool.globalInstance())
        self.finished.connect(self._finish)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.source = QComboBox()
        self.source.addItem('Infrared (thermal image)', 'IR')
        if getattr(image, 'rgb_path_original', '') or getattr(image, 'rgb_path', ''):
            self.source.addItem('RGB wide · full-resolution source', 'RGB')
        self.scope = QComboBox()
        self.scope.addItem('Box + 150 px context (recommended)', False)
        self.scope.addItem('Full image', True)
        self.scope.setToolTip('The margin is measured in the input image pixels, independent of viewer zoom.')
        self.device = QComboBox()
        self.device.addItem('Automatic · GPU if available', 'auto')
        self.device.addItem('CPU', 'cpu')
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(.25, 5)
        self.tolerance.setSingleStep(.25)
        self.tolerance.setValue(.75)
        self.tolerance.setSuffix(' IR px')
        self.tolerance.setToolTip('Polygon outline simplification only. Measurements always use the exact mask, including holes.')
        form.addRow('Segment on', self.source)
        form.addRow('Image context', self.scope)
        form.addRow('Compute device', self.device)
        form.addRow('Outline tolerance', self.tolerance)
        layout.addLayout(form)
        self.viewer = PhotoViewer(self)
        layout.addWidget(self.viewer, 1)
        buttons = QHBoxLayout()
        self.draw = QPushButton('Draw a box')
        self.run = QPushButton('Segment again')
        self.run.setEnabled(False)
        buttons.addWidget(self.draw)
        buttons.addWidget(self.run)
        buttons.addStretch()
        layout.addLayout(buttons)
        self.status = QLabel('Preparing source image…')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.buttonBox = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.use = self.buttonBox.button(QDialogButtonBox.StandardButton.Ok)
        self.use.setText('Create measurement')
        self.use.setEnabled(False)
        layout.addWidget(self.buttonBox)
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        self.source.currentIndexChanged.connect(self._load_source)
        self.scope.currentIndexChanged.connect(self._invalidate_result)
        self.device.currentIndexChanged.connect(self._invalidate_result)
        self.tolerance.valueChanged.connect(self._invalidate_result)
        self.draw.clicked.connect(self._draw_box)
        self.run.clicked.connect(self.segment)
        self.viewer.endDrawing_rect_meas.connect(self._box_drawn)
        self.viewer.toolCancelled.connect(lambda: self.status.setText('Box cancelled. Draw another box to segment.'))
        self._load_source()

    def _finish(self, *_):
        self._closed.set()
        self._runner.invalidate()
        if self._runner.active is None:
            self._runner.deleteLater()
        else:
            self._runner.idle.connect(self._runner.deleteLater)

    def _clear_outline(self):
        if self._outline is not None and self._outline.scene() is self.viewer.scene():
            self.viewer.scene().removeItem(self._outline)
        self._outline = None

    def _invalidate_result(self, *_):
        self._runner.invalidate()
        self.result = None
        self.use.setEnabled(False)
        self._clear_outline()
        self.run.setEnabled(self.box is not None and self.source_pixels is not None)
        self.draw.setEnabled(self.source_pixels is not None)
        if self.box is not None:
            self.status.setText('Settings changed. Segment again or draw a new box before creating a measurement.')

    def _load_source(self, *_):
        self._invalidate_result()
        self.source_pixels = self.box = None
        for control in (self.scope, self.device, self.tolerance):
            control.setEnabled(False)
        self.draw.setEnabled(False)
        self.run.setEnabled(False)
        self.viewer.set_measurement_mode(None)
        self.status.setText('Loading full-resolution source…')
        source, image, pixels = self.source.currentData(), self.image, self.thermal_pixels
        def load():
            if source == 'IR':
                return pixels if pixels is not None else tt.thermal_preview_array(image, edges=False)
            if getattr(image, 'is_ortho', False):
                return tt.cv_read_all_path(image.rgb_path)
            return tt.read_rgb_for_processing(image)
        self._runner.submit(load, self._source_ready, self._failed)

    def _source_ready(self, pixels):
        if pixels is None or not pixels.size:
            raise ValueError('The selected source image cannot be read')
        self.source_pixels = pixels
        for control in (self.scope, self.device, self.tolerance):
            control.setEnabled(True)
        pixmap = DualViewer._load_display_pixmap(pixels, max_dim=2200)
        self.viewer.setPhoto(pixmap)
        self.viewer.fitInView()
        self._display_size = (pixmap.width(), pixmap.height())
        self._draw_box()

    def _draw_box(self):
        if self.source_pixels is None:
            return
        self._invalidate_result()
        self.viewer.set_measurement_mode('rect')
        self.draw.setEnabled(True)
        self.status.setText('Drag a box around the object. Release to segment · Esc: cancel box. '
                            'RGB masks use the current wide-camera alignment; only the largest connected object is retained.')

    def _box_drawn(self, item):
        rect = item.rect().normalized()
        sh, sw = self.source_pixels.shape[:2]
        dw, dh = self._display_size
        self.box = (rect.left() * sw / dw, rect.top() * sh / dh,
                    rect.right() * sw / dw, rect.bottom() * sh / dh)
        self.viewer.scene().removeItem(item)
        self.segment()

    def segment(self, *_):
        if self.box is None or self.source_pixels is None:
            return
        self._invalidate_result()
        self.viewer.set_measurement_mode(None)
        self.draw.setEnabled(False)
        self.run.setEnabled(False)
        self.status.setText('SAM2 is segmenting… First use loads the local model; CPU inference can take longer. '
                            'You can cancel or switch source; late results will be discarded.')
        pixels, box, shape, source, theta = (self.source_pixels, self.box, self.thermal_shape,
                                           self.source.currentData(), self.theta)
        full, tolerance, device, closed = (self.scope.currentData(), self.tolerance.value(),
                                          self.device.currentData(), self._closed)
        if source == 'RGB' and theta is None:
            # Aligned orthomosaics share normalized coordinates, unlike drone wide images.
            source = 'IR'
        self._runner.submit(lambda: segment_image(pixels, box, shape, source, theta, full,
                                                  tolerance, device, closed.is_set), self._segmented, self._failed)

    def _segmented(self, result):
        if self.source.currentData() == 'RGB' and self.theta is None:
            result.metadata['source'] = 'RGB'
        self.result = result
        points = result.vertices
        sh, sw = self.source_pixels.shape[:2]
        ih, iw = self.thermal_shape
        if self.source.currentData() == 'RGB' and self.theta is not None:
            points = map_ir_points_to_rgb(points - .5, self.theta, self.source_pixels.shape, self.thermal_shape) + .5
        else:
            points = points * [sw / iw, sh / ih]
        points = points * [self._display_size[0] / sw, self._display_size[1] / sh]
        path = QPainterPath(QPointF(*points[0]))
        for point in points[1:]:
            path.lineTo(QPointF(*point))
        path.closeSubpath()
        self._outline = QGraphicsPathItem(path)
        pen = QPen(QColor('#24ddbe'), 2)
        pen.setCosmetic(True)
        self._outline.setPen(pen)
        self._outline.setBrush(QBrush(QColor(36, 221, 190, 55)))
        self.viewer.scene().addItem(self._outline)
        self.use.setEnabled(True)
        self.draw.setEnabled(True)
        self.run.setEnabled(True)
        self.status.setText(f'{int(result.mask.sum()):,} thermal pixels · {len(result.vertices)} outline vertices · '
                            f"SAM2 score {result.metadata['score']:.2f} · {result.metadata['device']}. "
                            'Create the measurement or draw another box. Mask holes are excluded from temperature statistics.')

    def _failed(self, exc):
        logging.getLogger(__name__).error('Smart segmentation failed', exc_info=(type(exc), exc, exc.__traceback__))
        self.result = None
        self.use.setEnabled(False)
        self.draw.setEnabled(self.source_pixels is not None)
        self.run.setEnabled(self.box is not None and self.source_pixels is not None)
        self.status.setText(str(exc))

    def accept(self):
        if self.result is not None:
            super().accept()
