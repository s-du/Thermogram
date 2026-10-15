"""Interactive, background-rendered RGB/thermal edge fusion workshop."""
import copy
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
from PIL import Image
from PyQt6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGraphicsScene, QGroupBox, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QScrollArea, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

from gui import widgets as wid
from tools import thermal_tools as tt
from tools.edge_fusion import (
    ALGORITHMS, BLEND_MODES, EDGE_COLORS, POSTPROCESSORS, PREPROCESSORS, PRESET_NAMES,
    EdgeFusionEngine, EdgeFusionSettings, RenderCancelled, bundled_preset_recipe, preset_settings, recipe_settings,
)
from utils.comparison_view import BeforeAfterImageView, LegendImagePane


def preview_image(bgr, maximum=2400):
    """Only the display copy is reduced; edge detection and export stay native."""
    height, width = bgr.shape[:2]
    factor = min(1.0, maximum / max(height, width)) if maximum else 1.0
    if factor < 1:
        bgr = cv2.resize(bgr, (round(width * factor), round(height * factor)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()


def workshop_output(bgr, settings, include_legend, legend_type, temperatures, temp_unit):
    if not include_legend:
        return bgr
    return tt.append_export_legend(bgr, settings.legend_params(), legend_type, temperatures, temp_unit)


class RenderSignals(QObject):
    ready = pyqtSignal(object)
    failed = pyqtSignal(int, str)
    finished = pyqtSignal()


class FusionRenderWorker(QRunnable):
    def __init__(self, engine, generation, settings, include_legend, legend_type, temp_unit, cancelled, preview_limit=None):
        super().__init__()
        self.signals = RenderSignals()
        self.engine, self.generation, self.settings = engine, generation, settings
        self.include_legend, self.legend_type, self.temp_unit = include_legend, legend_type, temp_unit
        self.cancelled = cancelled
        self.preview_limit = preview_limit

    def run(self):
        try:
            fused, base = self.engine.render(self.settings, self.cancelled)
            if self.cancelled():
                return
            # Preview pixels are strictly image pixels. Legends live outside
            # the zoomable scene; only the export builds a combined canvas.
            fused_preview = preview_image(fused, self.preview_limit)
            original = preview_image(base, self.preview_limit)
            legend = QImage()
            if self.include_legend and self.legend_type != 'compact':
                legend = preview_image(tt.build_export_legend_image(
                    self.settings.legend_params(), self.legend_type, self.engine.temperatures,
                    self.temp_unit, target_height=360), maximum=None)
            if not self.cancelled():
                self.signals.ready.emit((self.generation, self.settings, fused, fused_preview, original, legend))
        except RenderCancelled:
            pass
        except Exception as exc:
            self.signals.failed.emit(self.generation, str(exc))
        finally:
            self.signals.finished.emit()


def save_workshop_image(path, bgr, settings, include_legend=False, legend_type='compact',
                        temperatures=None, temp_unit='C', recipe=False):
    """Save a visual image atomically; never masquerade as a radiometric TIFF."""
    output = workshop_output(bgr, settings, include_legend, legend_type, temperatures, temp_unit)
    target = Path(path)
    extension = target.suffix.lower()
    formats = {'.png': 'PNG', '.jpg': 'JPEG', '.jpeg': 'JPEG', '.tif': 'TIFF', '.tiff': 'TIFF'}
    if extension not in formats:
        raise ValueError('Choose PNG, JPEG or visual TIFF as the output format')
    temporary = target.with_name(f'.{target.stem}.{uuid4().hex}.tmp')
    try:
        image = Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
        options = {'compress_level': 1} if extension == '.png' else (
            {'quality': 98, 'subsampling': 0} if extension in ('.jpg', '.jpeg') else {'compression': 'tiff_lzw'})
        image.save(temporary, format=formats[extension], **options)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    if recipe:
        payload = {'version': 1, 'settings': asdict(settings), 'include_legend': include_legend,
                   'legend_type': legend_type, 'temp_unit': temp_unit,
                   'note': 'Visual fusion recipe; thermal upscaling does not add temperature detail.'}
        recipe_path = target.with_suffix('.edge-mix.json')
        temporary = recipe_path.with_name(f'.{recipe_path.stem}.{uuid4().hex}.tmp')
        try:
            temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
            os.replace(temporary, recipe_path)
        except Exception as exc:
            raise OSError(f'Image saved to {target}, but its recipe could not be saved: {exc}') from exc
        finally:
            temporary.unlink(missing_ok=True)


class SaveSignals(QObject):
    saved = pyqtSignal(str)
    failed = pyqtSignal(str)


class FusionSaveWorker(QRunnable):
    def __init__(self, path, bgr, settings, include_legend, legend_type, temperatures, temp_unit, recipe):
        super().__init__()
        self.signals = SaveSignals()
        self.args = (path, bgr, settings, include_legend, legend_type, temperatures, temp_unit, recipe)

    def run(self):
        try:
            save_workshop_image(*self.args)
            self.signals.saved.emit(self.args[0])
        except Exception as exc:
            self.signals.failed.emit(str(exc))


class EdgeFusionDialog(QDialog):
    def __init__(self, image, edge_params, parent=None, *, include_legend=False,
                 legend_type='compact', temp_unit='C', engine=None):
        super().__init__(parent)
        self.setWindowTitle('Create edge mix — Edge Fusion workshop')
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        screen = self.screen().availableGeometry()
        self.resize(min(1360, int(screen.width() * .94)), min(900, int(screen.height() * .9)))
        self.image, self.temp_unit = image, temp_unit
        self.initial = EdgeFusionSettings.from_current(image, edge_params)
        if self.initial.tmax <= self.initial.tmin:
            self.initial = replace(self.initial, tmax=self.initial.tmin + .01)
        # Snapshot alignment; the worker never changes the loaded dataset.
        snapshot = copy.copy(image)
        self.engine = engine or EdgeFusionEngine(image.raw_data_undis,
            lambda: tt.full_rgb_crop(snapshot))
        self._generation = 0
        self._closed = self._updating = self._saving = False
        self._worker = self._save_worker = self._pending = self._result = None
        self.saved_path = ''
        self._previews = None
        self._legend_key = None
        self._displayed_image_rect = self._preview_image_rect = QRectF()
        self._widgets = {}
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(160)
        self.timer.timeout.connect(self._start_render)
        self._build_ui(include_legend, legend_type)
        self._set_settings(self.initial)
        self._schedule_render()

    def _combo(self, form, key, label, choices, tip=''):
        widget = QComboBox()
        widget.addItems(choices)
        widget.currentIndexChanged.connect(self._schedule_render)
        return self._add_control(form, key, label, widget, tip)

    def _spin(self, form, key, label, low, high, step=1, decimals=None, tip=''):
        widget = QSpinBox() if decimals is None else QDoubleSpinBox()
        if decimals is not None:
            widget.setDecimals(decimals)
        widget.setRange(low, high)
        widget.setSingleStep(step)
        widget.setMinimumWidth(88)
        widget.valueChanged.connect(self._schedule_render)
        return self._add_control(form, key, label, widget, tip)

    def _check(self, form, key, label, tip=''):
        widget = QCheckBox(label)
        widget.toggled.connect(self._schedule_render)
        return self._add_control(form, key, '', widget, tip)

    def _add_control(self, form, key, label, widget, tip):
        widget.setToolTip(tip)
        self._widgets[key] = widget
        form.addRow(label, widget) if label else form.addRow(widget)
        return widget

    def _build_ui(self, include_legend, legend_type):
        root = QVBoxLayout(self)
        body = QHBoxLayout()
        root.addLayout(body, 1)
        preview = QVBoxLayout()
        body.addLayout(preview, 1)
        self.viewer = BeforeAfterImageView(self)
        self.scene = QGraphicsScene(self.viewer)
        self.viewer.setScene(self.scene)
        self.item = self.scene.addPixmap(QPixmap())
        self.legend_pane = LegendImagePane(self.viewer, self)
        preview.addWidget(self.legend_pane, 1)
        preview_tools = QHBoxLayout()
        self.original_check = QCheckBox('Thermal only')
        self.original_check.setToolTip('Show thermal without edges for comparison. The saved image is always the complete fusion.')
        self.original_check.toggled.connect(self._show_preview)
        self.compare_check = QCheckBox('Before / after')
        self.compare_check.setChecked(True)
        self.compare_check.setToolTip('Drag the divider in the image to compare thermal and fusion. This does not affect export.')
        self.compare_check.toggled.connect(self._comparison_changed)
        self.native_preview = QCheckBox('Native-pixel preview')
        self.native_preview.setChecked(True)
        self.native_preview.setToolTip('Inspect every output pixel when zooming. Uncheck for a lighter preview (export is unchanged).')
        self.native_preview.toggled.connect(self._schedule_render)
        fit = QPushButton('Fit image')
        fit.clicked.connect(self.viewer.fit_scene)
        preview_tools.addWidget(self.original_check)
        preview_tools.addWidget(self.compare_check)
        preview_tools.addStretch()
        preview_tools.addWidget(fit)
        preview.addLayout(preview_tools)
        self.status = QLabel('Loading full-resolution aligned RGB crop…')
        self.status.setWordWrap(True)
        preview.addWidget(self.status)

        controls = QVBoxLayout()
        body.addLayout(controls)
        preset_row = QHBoxLayout()
        self.presets = QComboBox()
        self.presets.addItems(['Current Edge Mix', *PRESET_NAMES])
        self.presets.setToolTip('A starting point; every setting remains editable.')
        self.presets.activated.connect(self._apply_preset)
        preset_row.addWidget(self.presets, 1)
        self.load_recipe_button = QPushButton('Load recipe…')
        self.load_recipe_button.clicked.connect(self._load_recipe)
        preset_row.addWidget(self.load_recipe_button)
        controls.addLayout(preset_row)
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(370)
        self.tabs.setMaximumWidth(430)
        controls.addWidget(self.tabs, 1)

        def tab(title):
            content = QWidget()
            layout = QVBoxLayout(content)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(content)
            self.tabs.addTab(scroll, title)
            return layout

        def group(layout, title):
            box = QGroupBox(title)
            form = QFormLayout(box)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            layout.addWidget(box)
            return form

        thermal = tab('Thermal')
        form = group(thermal, 'Output resolution')
        self._check(form, 'full_resolution', 'Match full RGB crop resolution',
                    'Detect edges on the native RGB crop, without downscaling. Thermal upscaling is visual only.')
        self._combo(form, 'interpolation', 'IR interpolation', ['Nearest', 'Linear', 'Cubic', 'Lanczos'])
        form.addRow(self.native_preview)
        note = QLabel('Native thermal by default. Upscaling adds visual smoothness, not temperature detail.\n'
                      'Pixels for filters and line widths refer to the selected output resolution.')
        note.setWordWrap(True)
        form.addRow(note)
        form = group(thermal, 'Thermal colour')
        palette = self._combo(form, 'colormap', 'Palette', [])
        wid.populate_colormap_combobox(palette, tt.COLORMAP_NAMES, tt.COLORMAPS)
        palette.setMinimumContentsLength(8)
        palette.setIconSize(palette.iconSize().scaled(105, 18, Qt.AspectRatioMode.KeepAspectRatio))
        self._spin(form, 'n_colors', 'Colour levels', 2, 1024)
        unit = '°F' if self.temp_unit == 'F' else '°C'
        self._spin(form, 'tmin', f'Minimum ({unit})', -1000., 3000., .1, 2)
        self._spin(form, 'tmax', f'Maximum ({unit})', -1000., 3000., .1, 2)
        thermal.addStretch()

        edges = tab('Edges')
        form = group(edges, 'Before detection')
        self._combo(form, 'preprocess', 'Denoise', PREPROCESSORS)
        self._spin(form, 'kernel', 'Filter size (odd)', 1, 15, 2,
                   tip='Gaussian/median kernel or bilateral diameter. Even values are rounded up.')
        self._check(form, 'clahe', 'Adaptive local contrast (CLAHE)', 'Reveal edges in shadow and low-contrast regions.')
        form = group(edges, 'Detection')
        self._combo(form, 'algorithm', 'Algorithm', ALGORITHMS)
        self._check(form, 'auto_threshold', 'Automatic Canny thresholds')
        self._spin(form, 'sensitivity', 'Auto sensitivity', 0, 100,
                   tip='Higher values reveal more detail. Clean Canny always uses automatic thresholds.')
        self._spin(form, 'threshold_low', 'Canny low', 0, 2000)
        self._spin(form, 'threshold_high', 'Canny high', 1, 2000)
        self._check(form, 'normalize', 'Normalize gradient strength', 'Useful for weak Sobel or Roberts edges; Scharr is always normalized.')
        form = group(edges, 'After detection')
        self._spin(form, 'edge_floor', 'Suppress weak edges', 0, 255)
        self._spin(form, 'min_component', 'Minimum component (px)', 0, 2000,
                   tip='Discard disconnected speckles smaller than this number of pixels. Zero disables cleanup.')
        self._combo(form, 'postprocess', 'Morphology', POSTPROCESSORS)
        self._spin(form, 'line_width', 'Line width (px)', 1, 9)
        self._check(form, 'edge_blur', 'Soften edges')
        self._spin(form, 'blur_kernel', 'Softening size (odd)', 1, 31, 2)
        edges.addStretch()

        fusion = tab('Fusion')
        form = group(fusion, 'Blend')
        self._combo(form, 'color', 'Edge colour', EDGE_COLORS)
        self._spin(form, 'opacity', 'Opacity (%)', 0, 100, tip='Opacity of the entire edge layer, including outlines and glow.')
        self._combo(form, 'blend_mode', 'Fusion mode', BLEND_MODES)
        self._check(form, 'outline', 'Contrasting outline halo', 'Improve readability against complex thermal colours.')
        self._spin(form, 'glow', 'Glow strength (%)', 0, 100)
        self._spin(form, 'glow_radius', 'Glow radius (px)', .5, 30., .5, 1)
        form = group(fusion, 'Save options')
        self.include_legend = QCheckBox('Include temperature legend')
        self.include_legend.setChecked(include_legend)
        self.include_legend.toggled.connect(self._schedule_render)
        form.addRow(self.include_legend)
        self.legend_type = QComboBox()
        for label, key in [('Horizontal', 'compact'), ('Vertical colour bar', 'colorbar'), ('Histogram', 'histo')]:
            self.legend_type.addItem(label, key)
        self.legend_type.setCurrentIndex(max(0, self.legend_type.findData(legend_type)))
        self.legend_type.currentIndexChanged.connect(self._schedule_render)
        form.addRow('Legend style', self.legend_type)
        self.recipe = QCheckBox('Save reusable recipe (.json)')
        self.recipe.setToolTip('Save the exact settings beside the image; load them on another image later.')
        form.addRow(self.recipe)
        note = QLabel('PNG recommended for crisp edges. TIFF here is a colour visualization, not a radiometric temperature file.')
        note.setWordWrap(True)
        form.addRow(note)
        fusion.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.save_button.setText('Save image…')
        self.save_button.setEnabled(False)
        buttons.accepted.connect(self._choose_save)
        buttons.rejected.connect(self.reject)
        self.buttons = buttons
        root.addWidget(buttons)

    def settings(self):
        values = {}
        for key, widget in self._widgets.items():
            if isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QComboBox):
                value = widget.currentIndex() if key == 'algorithm' else (
                    widget.currentData() if key == 'colormap' else widget.currentText())
            else:
                value = widget.value()
            if key in ('opacity', 'glow'):
                value /= 100
            elif key in ('tmin', 'tmax') and self.temp_unit == 'F':
                value = (value - 32) * 5 / 9
            values[key] = value
        return replace(self.initial, **values)

    def _set_settings(self, settings):
        self._updating = True
        try:
            for key, widget in self._widgets.items():
                value = getattr(settings, key)
                if key in ('opacity', 'glow'):
                    value = round(value * 100)
                elif key in ('tmin', 'tmax') and self.temp_unit == 'F':
                    value = value * 9 / 5 + 32
                if isinstance(widget, QCheckBox):
                    widget.setChecked(value)
                elif isinstance(widget, QComboBox):
                    index = int(value) if key == 'algorithm' else (
                        widget.findData(value) if key == 'colormap' else widget.findText(value))
                    if index >= 0:
                        widget.setCurrentIndex(index)
                else:
                    widget.setValue(value)
        finally:
            self._updating = False

    def _apply_preset(self, index):
        self.presets.setCurrentIndex(index)
        try:
            name = self.presets.itemText(index)
            payload = bundled_preset_recipe(name) if index else None
            if payload is not None:
                self._apply_recipe(payload)
            else:
                settings = self.initial if index == 0 else preset_settings(name, self.settings())
                self._set_settings(settings)
                self._schedule_render()
        except Exception as exc:
            QMessageBox.warning(self, 'Preset unavailable', str(exc))

    def _apply_recipe(self, payload):
        self._set_settings(recipe_settings(payload, self.settings()))
        self.include_legend.setChecked(bool(payload.get('include_legend', False)))
        self.legend_type.setCurrentIndex(max(0, self.legend_type.findData(payload.get('legend_type', 'compact'))))
        self._schedule_render()

    def _load_recipe(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Load edge fusion recipe', '', 'Edge fusion recipe (*.json)')
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding='utf-8'))
            self._apply_recipe(payload)
        except Exception as exc:
            QMessageBox.warning(self, 'Recipe unavailable', str(exc))

    def _schedule_render(self, *_):
        if self._updating or self._closed or self._saving:
            return
        self._generation += 1
        self.save_button.setEnabled(False)
        settings = self.settings()
        if settings.algorithm == 6 and not settings.auto_threshold:
            self._updating = True
            self._widgets['auto_threshold'].setChecked(True)
            self._updating = False
            settings = replace(settings, auto_threshold=True)
        canny = settings.algorithm in (0, 1, 6)
        auto = settings.auto_threshold or settings.algorithm == 6
        self._widgets['interpolation'].setEnabled(settings.full_resolution)
        self._widgets['kernel'].setEnabled(settings.preprocess in PREPROCESSORS[1:4])
        self._widgets['auto_threshold'].setEnabled(settings.algorithm in (0, 1))
        self._widgets['sensitivity'].setEnabled(canny and auto)
        for key in ('threshold_low', 'threshold_high'):
            self._widgets[key].setEnabled(canny and not auto)
        self._widgets['normalize'].setEnabled(settings.algorithm in (3, 4))
        self._widgets['blur_kernel'].setEnabled(settings.edge_blur)
        self._widgets['glow_radius'].setEnabled(settings.glow > 0)
        self.legend_type.setEnabled(self.include_legend.isChecked())
        if settings.tmax <= settings.tmin:
            self._pending = None
            self.timer.stop()
            self.status.setText('Maximum temperature must be greater than minimum temperature.')
            return
        self._pending = (self._generation, settings, self.include_legend.isChecked(), self.legend_type.currentData())
        self.status.setText('Updating preview… Native RGB processing can take longer for large crops.')
        self.timer.start()

    def _start_render(self):
        if self._closed or self._worker is not None or self._pending is None:
            return
        generation, settings, include_legend, legend_type = self._pending
        self._pending = None
        worker = FusionRenderWorker(self.engine, generation, settings, include_legend, legend_type,
                                   self.temp_unit, lambda: self._closed or generation != self._generation,
                                   None if self.native_preview.isChecked() else 2400)
        self._worker = worker
        worker.signals.ready.connect(self._render_ready)
        worker.signals.failed.connect(self._render_failed)
        worker.signals.finished.connect(self._render_finished)
        QThreadPool.globalInstance().start(worker)

    def _render_ready(self, result):
        if self._closed or result[0] != self._generation:
            return
        self._result = result[:3]
        self._previews = result[3:5]
        self._preview_image_rect = QRectF(0, 0, result[3].width(), result[3].height())
        self.viewer.set_before_pixmap(QPixmap.fromImage(result[4]))
        self._update_legend(result[1], result[5])
        self._show_preview()
        height, width = result[2].shape[:2]
        thermal_h, thermal_w = self.engine.temperatures.shape
        self.status.setText(f'Output: {width:,} × {height:,} px (before legend). '
                            f'Thermal data: {thermal_w} × {thermal_h} px. '
                            'Wheel: zoom • Drag divider: compare • Drag elsewhere: pan. Export saves the complete fusion.')
        self.save_button.setEnabled(True)

    def _show_preview(self, *_):
        if self._previews is None:
            return
        image = self._previews[1 if self.original_check.isChecked() else 0]
        old_image = self._displayed_image_rect
        new_image = self._preview_image_rect
        center = self.viewer.mapToScene(self.viewer.viewport().rect().center())
        zoomed = self.viewer._user_zoomed
        self.item.setPixmap(QPixmap.fromImage(image))
        self._comparison_changed()
        new = QRectF(0, 0, image.width(), image.height())
        self.scene.setSceneRect(new)
        if zoomed and old_image.isValid():
            self.viewer.scale(old_image.width() / new_image.width(), old_image.width() / new_image.width())
            # Preserve the thermal focus, excluding legend margins from the
            # coordinate system when changing resolution or legend placement.
            self.viewer.centerOn(QPointF(
                new_image.x() + (center.x() - old_image.x()) / old_image.width() * new_image.width(),
                new_image.y() + (center.y() - old_image.y()) / old_image.height() * new_image.height()))
        else:
            self.viewer.mark_content_changed()
        self._displayed_image_rect = QRectF(new_image)

    def _comparison_changed(self, *_):
        thermal_only = self.original_check.isChecked()
        self.compare_check.setEnabled(not thermal_only)
        self.viewer.set_comparison_enabled(self.compare_check.isChecked() and not thermal_only)

    def _update_legend(self, settings, vertical_image):
        style = self.legend_type.currentData()
        key = (tuple(sorted(settings.legend_params().items())), style, self.temp_unit, self.include_legend.isChecked())
        if key == self._legend_key:
            return
        self._legend_key = key
        if not self.include_legend.isChecked():
            self.legend_pane.clear_legend()
            return
        if style == 'compact':
            image = SimpleNamespace(tmin_shown=settings.tmin, tmax_shown=settings.tmax,
                                    colormap=settings.colormap, n_colors=settings.n_colors,
                                    user_lim_col_low=settings.col_low, user_lim_col_high=settings.col_high)
            pixmap = wid.build_compact_temperature_legend_pixmap(
                image, temp_unit=self.temp_unit, device_pixel_ratio=self.devicePixelRatioF())
        else:
            pixmap = QPixmap.fromImage(vertical_image)
        self.legend_pane.set_legend_pixmap(pixmap, horizontal=style == 'compact')

    def _render_failed(self, generation, message):
        if not self._closed and generation == self._generation:
            self.status.setText(f'Preview unavailable: {message}')
            self.save_button.setEnabled(False)

    def _render_finished(self):
        self._worker = None
        if not self.timer.isActive():
            self._start_render()

    def _choose_save(self):
        if self._result is None or self._result[0] != self._generation or self._saving:
            return
        default = str(Path(self.image.path).with_name(Path(self.image.path).stem + '_edge_mix.png'))
        path, selected_filter = QFileDialog.getSaveFileName(self, 'Save edge mix image', default,
                            'PNG image (*.png);;JPEG image (*.jpg *.jpeg);;Visual TIFF image (*.tif *.tiff)')
        if not path:
            return
        if not Path(path).suffix:
            path += '.jpg' if selected_filter.startswith('JPEG') else ('.tiff' if selected_filter.startswith('Visual') else '.png')
        self._saving = True
        self.tabs.setEnabled(False)
        self.presets.setEnabled(False)
        self.load_recipe_button.setEnabled(False)
        self.native_preview.setEnabled(False)
        self.buttons.setEnabled(False)
        self.status.setText('Saving full-resolution image…')
        _, settings, fused = self._result
        worker = FusionSaveWorker(path, fused, settings, self.include_legend.isChecked(),
                                  self.legend_type.currentData(), self.engine.temperatures, self.temp_unit, self.recipe.isChecked())
        self._save_worker = worker
        worker.signals.saved.connect(self._saved)
        worker.signals.failed.connect(self._save_failed)
        QThreadPool.globalInstance().start(worker)

    def _saved(self, path):
        self.saved_path = path
        self._saving = False
        self.accept()

    def _save_failed(self, message):
        self._saving = False
        self._save_worker = None
        self.tabs.setEnabled(True)
        self.presets.setEnabled(True)
        self.load_recipe_button.setEnabled(True)
        self.native_preview.setEnabled(True)
        self.buttons.setEnabled(True)
        self.status.setText(message)
        QMessageBox.warning(self, 'Image save failed', message)

    def done(self, result):
        if self._saving:
            return
        self._closed = True
        self.timer.stop()
        self._pending = None
        # A parented dialog may outlive exec(). Do not retain native RGB crops,
        # masks, output arrays or full-resolution pixmaps after closing it.
        self._result = self._previews = self._save_worker = None
        self.engine = None
        self.item.setPixmap(QPixmap())
        self.viewer.set_before_pixmap(QPixmap())
        self.legend_pane.clear_legend()
        super().done(result)

    def closeEvent(self, event):
        if self._saving:
            event.ignore()
        else:
            super().closeEvent(event)
