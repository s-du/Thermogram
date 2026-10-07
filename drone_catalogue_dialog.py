"""Read-only, offline reference for supported thermal/wide camera pairs."""
import math
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QScrollArea, QSplitter, QTabWidget,
    QVBoxLayout, QWidget,
)

import resources as res
from tools.drone_catalogue import DRONES, drone_entry
from utils.ui import InfoTipButton


def dimensions(size):
    return f'{size[0]} × {size[1]}' if size else 'Not available'


def calibration_details(relative_path):
    """Read small XML files only: no sample decoding, SDK or remap allocation."""
    from tools.core import CameraUndistorter
    path = res.find(relative_path)
    try:
        if not Path(path).is_file():
            raise FileNotFoundError('Calibration file is missing')
        camera = CameraUndistorter(path)
        matrix = camera.K
        rows = [
            ('File', Path(path).name),
            ('Calibration raster', dimensions(camera.calibration_size)),
            ('Focal length in pixels', f'fx {matrix[0, 0]:.3f} · fy {matrix[1, 1]:.3f}'),
            ('Principal point in pixels', f'cx {matrix[0, 2]:.3f} · cy {matrix[1, 2]:.3f}'),
            ('OpenCV distortion vector', ', '.join(f'{value:+.6g}' for value in camera.d.ravel())),
        ]
        if camera.calibration_size and matrix[0, 0] > 0 and matrix[1, 1] > 0:
            width, height = camera.calibration_size
            horizontal = math.degrees(2 * math.atan(width / (2 * matrix[0, 0])))
            vertical = math.degrees(2 * math.atan(height / (2 * matrix[1, 1])))
            rows.append(('Approx. pinhole FOV', f'{horizontal:.1f}° horizontal · {vertical:.1f}° vertical'))
        return {'rows': rows, 'size': camera.calibration_size}
    except Exception as exc:
        return {'rows': [('File', Path(path).name), ('Status', f'Unavailable: {exc}')], 'size': None}


def local_details(entry):
    ir = calibration_details(entry.ir_xml)
    rgb = calibration_details(entry.rgb_xml)
    try:
        # Header-only, matching DroneModel.alignment_reference_size exactly.
        with Image.open(res.find(entry.rgb_sample)) as sample:
            reference = tuple(sample.size)
        reference_note = 'Bundled wide reference image'
    except (OSError, ValueError):
        reference = rgb['size']
        reference_note = 'Wide XML fallback (reference image unavailable)'
    return {'ir': ir, 'rgb': rgb, 'reference': reference, 'reference_note': reference_note}


class DroneCatalogueDialog(QDialog):
    def __init__(self, parent=None, initial_model=None):
        super().__init__(parent)
        self.setWindowTitle('Drone catalogue')
        self._local_cache = {}
        self.resize(1000, 710)
        if self.screen():
            available = self.screen().availableGeometry()
            self.resize(min(self.width(), int(available.width() * .9)),
                        min(self.height(), int(available.height() * .9)))
        layout = QVBoxLayout(self)
        self.scope = self._label('IR alignment with the RGB wide camera only — not the zoom / telephoto camera.')
        font = self.scope.font()
        font.setBold(True)
        self.scope.setFont(font)
        layout.addWidget(self.scope)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.models = QListWidget()
        self.models.setAccessibleName('Supported drone cameras')
        self.models.setMinimumWidth(145)
        for entry in DRONES:
            item = QListWidgetItem(entry.label)
            item.setData(Qt.ItemDataRole.UserRole, entry.model)
            item.setToolTip(entry.description)
            self.models.addItem(item)
        splitter.addWidget(self.models)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(8, 0, 0, 0)
        self.title = self._label('')
        self.title.setFont(font)
        content_layout.addWidget(self.title)
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName('Drone specifications and alignment')
        self.sensor_layout = self._page('Sensors & optics')
        self.alignment_layout = self._page('Wide-camera alignment')
        self.calibration_layout = self._page('Calibration files')
        content_layout.addWidget(self.tabs)
        splitter.addWidget(content)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([165, 810])
        layout.addWidget(splitter, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.models.currentRowChanged.connect(self._show_model)
        try:
            selected = drone_entry(initial_model).model
        except ValueError:
            selected = DRONES[0].model
        self.models.setCurrentRow(next(i for i, entry in enumerate(DRONES) if entry.model == selected))

    @staticmethod
    def _label(text):
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    def _page(self, name):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget = QWidget()
        page = QVBoxLayout(widget)
        page.setContentsMargins(12, 12, 12, 12)
        page.setSpacing(12)
        scroll.setWidget(widget)
        self.tabs.addTab(scroll, name)
        return page

    def _card(self, page, title, rows):
        card = QGroupBox(title)
        form = QFormLayout(card)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(10)
        for title, value in rows:
            form.addRow(self._label(title), self._label(value))
        page.addWidget(card)
        return card

    @staticmethod
    def _clear(page):
        while page.count():
            item = page.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _show_model(self, row):
        if row < 0:
            return
        entry = DRONES[row]
        self.current_entry = entry
        self.title.setText(entry.description)
        for page in (self.sensor_layout, self.alignment_layout, self.calibration_layout):
            self._clear(page)
        if entry.model not in self._local_cache:
            self._local_cache[entry.model] = local_details(entry)
        local = self._local_cache[entry.model]
        self._card(self.sensor_layout, 'Infrared camera', [
            ('Native / SDK measurement grid', dimensions(entry.native_ir)),
            ('Sensor', entry.thermal_sensor), ('Lens', entry.thermal_lens),
            ('JPEG presentation', entry.presentation),
        ])
        self._card(self.sensor_layout, 'RGB wide camera', [
            ('Sensor', entry.wide_sensor), ('Photo resolution', entry.wide_resolution),
            ('Lens', entry.wide_lens),
        ])
        self.sensor_layout.addWidget(self._label(
            'UHD enlarges the displayed JPEG, not the SDK temperature grid. '
            'Focal lengths marked “equivalent” are 35 mm equivalents.'))
        if entry.note:
            self.sensor_layout.addWidget(self._label(entry.note))
        if entry.source:
            source = QLabel(f'<a href="{entry.source}">DJI manufacturer specifications</a> · checked 7 Oct 2026')
            source.setWordWrap(True)
            source.setOpenExternalLinks(True)
            self.sensor_layout.addWidget(source)
        self.sensor_layout.addStretch()

        defaults = entry.alignment
        self._card(self.alignment_layout, 'Proposed IR ↔ RGB wide alignment · app defaults', [
            ('Zoom', f'{defaults.zoom:.5f}'),
            ('X offset', f'{defaults.x_offset:+.2f} px'),
            ('Y offset', f'{defaults.y_offset:+.2f} px'),
            ('Lens deformation', f'{defaults.lens_deformation:+.4f}'),
            ('Offset reference raster', dimensions(local['reference'])),
            ('Reference source', local['reference_note']),
            ('RGB lens correction', 'Off by default · optional on import and export'),
        ])
        self.alignment_layout.addWidget(self._label(
            'These are starting values for new images, not a guarantee of perfect alignment. '
            'Saved projects keep their own parameters.'))
        self.alignment_layout.addWidget(self._label(
            'Offsets are measured in pixels of the wide reference raster and are automatically '
            'scaled for other RGB resolutions. Zoom and lens deformation are resolution-independent.'))
        help_text = (
            'The existing IR OpenCV lens calibration is applied first. Lens deformation is an '
            'additional normalized radial alignment coefficient: negative = barrel, positive = '
            'pincushion, zero = no additional deformation. It does not replace the XML coefficients '
            'or change temperature measurements.\n\n'
            'The defaults target the uncorrected wide RGB image. If you choose RGB lens correction, '
            'check alignment again using the manual or point-to-point alignment tool. '
            'Parallax and scene depth can require per-image adjustments.')
        tip_row = QWidget()
        tip_layout = QHBoxLayout(tip_row)
        tip_layout.setContentsMargins(0, 0, 0, 0)
        tip_layout.addWidget(InfoTipButton(help_text, self, name='Wide alignment information'))
        tip_layout.addWidget(self._label('About lens deformation and alignment assumptions'), 1)
        self.alignment_layout.addWidget(tip_row)
        self.alignment_layout.addStretch()

        self._card(self.calibration_layout, 'Local IR calibration', local['ir']['rows'])
        self._card(self.calibration_layout, 'Local RGB wide calibration · optional correction', local['rgb']['rows'])
        self.calibration_layout.addWidget(self._label(
            'These values come from the installed XML files, not manufacturer specifications. '
            'The OpenCV vector uses k1, k2, p1, p2, k3 order for the bundled five-coefficient files. '
            'Pinhole FOV is an approximation before distortion; it is not a measured lens FOV.'))
        self.calibration_layout.addStretch()
