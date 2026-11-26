"""Shared flight-photo browser with a map and on-demand historical weather."""
from dataclasses import dataclass
from datetime import datetime
from html import escape
from math import isfinite
from pathlib import Path
import json

import matplotlib.dates as mdates
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QObject, QRunnable, QThreadPool, QTimeZone, Qt, pyqtSignal
from PyQt6.QtGui import QIcon, QPalette
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox,
    QFrame, QHBoxLayout, QHeaderView, QLabel, QProgressBar, QPushButton,
    QSplitter, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

import resources as res
from tools.flight_weather import HOURLY_FIELDS, weather_request, weather_service

try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView
except Exception:
    QWebEngineView = None

try:
    import folium
except Exception:
    folium = None


METRICS = (
    ('temperature_2m', 'Air temperature', '°C', '#df684f'),
    ('relative_humidity_2m', 'Relative humidity', '%', '#438e80'),
    ('cloud_cover', 'Cloud cover', '%', '#6879a5'),
    ('wind_speed_10m', 'Wind speed · 10 m', 'km/h', '#ac8046'),
    ('precipitation', 'Precipitation', 'mm', '#447ec5'),
)


@dataclass
class FlightPhoto:
    index: int
    name: str
    latitude: float | None = None
    longitude: float | None = None
    capture_time: str = ''
    time_source: str = ''
    model: str = ''
    image: object = None

    @property
    def has_location(self):
        return self.latitude is not None and self.longitude is not None


def flight_photo(index, image):
    metadata = getattr(image, 'source_metadata', None) or {}
    name = Path(str(getattr(image, 'path', '') or f'Image {index + 1}')).name
    coords = metadata.get('gps')
    if coords is None:
        coords = getattr(image, 'gps_latlon', None)
    latitude = longitude = None
    if coords is not None:
        try:
            latitude, longitude = map(float, coords)
            if not all(map(isfinite, (latitude, longitude))) or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                latitude = longitude = None
        except (TypeError, ValueError):
            pass
    return FlightPhoto(index, name, latitude, longitude,
                       str(metadata.get('capture_time') or ''),
                       str(metadata.get('time_source') or ''),
                       str(metadata.get('model') or ''), image)


class _WeatherSignals(QObject):
    ready = pyqtSignal(int, int, object, object)
    failed = pyqtSignal(int, str)


class _WeatherTask(QRunnable):
    def __init__(self, generation, photo_index, request, service):
        super().__init__()
        self.generation, self.photo_index = generation, photo_index
        self.request, self.service = request, service
        self.signals = _WeatherSignals()

    def run(self):
        try:
            data = self.service.fetch(self.request)
        except Exception as exc:
            self.signals.failed.emit(self.generation, str(exc))
        else:
            self.signals.ready.emit(self.generation, self.photo_index, self.request, data)


class FlightDataDialog(QDialog):
    """Location reacts to selection; Weather requests only on button press."""
    def __init__(self, parent=None, points=None, *, images=None, initial_index=None,
                 service=None):
        super().__init__(parent)
        self.setWindowTitle('Flight data')
        self.setWindowIcon(QIcon(res.find('img/svg_icons/flight_data.svg')))
        self.resize(1320, 780)
        self.setMinimumSize(980, 610)
        self.service = service or weather_service
        self.photos = ([flight_photo(index, image) for index, image in enumerate(images)]
                       if images is not None else self._legacy_photos(points or []))
        self.points = [dict(idx=photo.index, lat=photo.latitude, lon=photo.longitude,
                            name=photo.name) for photo in self.photos if photo.has_location]
        self._map_name = ''
        self._map_selection_name = ''
        self._map_ready = False
        self._generation = 0
        self._weather_task = None
        self._weather_index = None
        self._weather_request = None
        self._weather_data = None
        self._build_ui()
        if self.photos:
            row = next((row for row, photo in enumerate(self.photos)
                        if photo.index == initial_index), 0)
            self.picture_list.setCurrentItem(self.picture_list.topLevelItem(row))
        self._selection_changed()

    @staticmethod
    def _legacy_photos(points):
        photos = []
        for row, point in enumerate(points):
            photo = FlightPhoto(int(point.get('idx', row)), str(point.get('name') or f'Image {row + 1}'))
            try:
                photo.latitude, photo.longitude = float(point['lat']), float(point['lon'])
            except (KeyError, TypeError, ValueError):
                pass
            photos.append(photo)
        return photos

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 12)
        outer.setSpacing(10)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        outer.addWidget(splitter, 1)

        sidebar = QWidget(splitter)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(4, 2, 4, 2)
        side.setSpacing(8)
        heading = QLabel('Pictures')
        heading.setStyleSheet('font-weight: 600; font-size: 15px;')
        side.addWidget(heading)
        self.picture_list = QTreeWidget(sidebar)
        self.picture_list.setHeaderLabels(['Picture', 'Captured', 'GPS'])
        self.picture_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.picture_list.setRootIsDecorated(False)
        self.picture_list.setAlternatingRowColors(True)
        self.picture_list.setUniformRowHeights(True)
        self.picture_list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.picture_list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.picture_list.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        picture_icon = QIcon(res.find('img/svg_icons/camera.svg'))
        for photo in self.photos:
            item = QTreeWidgetItem([photo.name,
                                    photo.capture_time.replace('T', ' ')[:16] or '—',
                                    '●' if photo.has_location else '—'])
            item.setIcon(0, picture_icon)
            item.setData(0, Qt.ItemDataRole.UserRole, photo.index)
            item.setToolTip(0, f'{photo.model or "Photo"}\n{photo.capture_time or "Capture time unavailable"}')
            item.setToolTip(2, (f'{photo.latitude:.6f}, {photo.longitude:.6f}'
                                if photo.has_location else 'No GPS coordinates'))
            self.picture_list.addTopLevelItem(item)
        self.picture_list.itemSelectionChanged.connect(self._selection_changed)
        side.addWidget(self.picture_list, 1)
        self.selection_hint = QLabel()
        self.selection_hint.setWordWrap(True)
        side.addWidget(self.selection_hint)
        splitter.addWidget(sidebar)

        self.tabs = QTabWidget(splitter)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([350, 970])
        self._build_location_tab()
        self._build_weather_tab()
        self.tabs.currentChanged.connect(self._tab_changed)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=self)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def _build_location_tab(self):
        tab = QWidget(self.tabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 12, 8, 6)
        self.map_status = QLabel()
        self.map_status.setWordWrap(True)
        layout.addWidget(self.map_status)
        if QWebEngineView is None or folium is None:
            missing = 'PyQt6-WebEngine' if QWebEngineView is None else 'folium'
            label = QLabel(f'Map preview needs {missing}. The image list and weather tools remain available.')
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label, 1)
            self.web = None
        elif not self.points:
            label = QLabel('No photos contain GPS coordinates. Select a picture to inspect its metadata.')
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label, 1)
            self.web = None
        else:
            self.web = QWebEngineView(tab)
            layout.addWidget(self.web, 1)
            self.web.loadFinished.connect(self._map_loaded)
            self.web.setHtml(self._build_html(self.points))
        self.tabs.addTab(tab, QIcon(res.find('img/svg_icons/map.svg')), 'Location')

    def _build_html(self, points):
        latitudes = [point['lat'] for point in points]
        longitudes = [point['lon'] for point in points]
        center = [sum(latitudes) / len(latitudes), sum(longitudes) / len(longitudes)]
        mapping = folium.Map(location=center, zoom_start=15, control_scale=True,
                             tiles='CartoDB positron')
        self._map_name = mapping.get_name()
        for point in points:
            name = escape(point['name'])
            folium.CircleMarker(
                [point['lat'], point['lon']], radius=5, color='#257c89',
                fill=True, fill_color='#257c89', fill_opacity=.85,
                weight=1, popup=folium.Popup(name, max_width=260),
                tooltip=name).add_to(mapping)
        if len(points) > 1:
            mapping.fit_bounds([[min(latitudes), min(longitudes)],
                                [max(latitudes), max(longitudes)]])
        # Let Folium render the layer after its parent map has been initialized.
        selection = folium.FeatureGroup(name='Selected pictures', control=False).add_to(mapping)
        self._map_selection_name = selection.get_name()
        return mapping.get_root().render()

    def _build_weather_tab(self):
        tab = QWidget(self.tabs)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 6)
        layout.setSpacing(10)
        intro = QLabel('Historical weather in the 24 hours before the selected photo')
        intro.setStyleSheet('font-weight: 600; font-size: 15px;')
        layout.addWidget(intro)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('Camera timezone'))
        self.timezone_combo = QComboBox(tab)
        self.timezone_combo.setEditable(True)
        self.timezone_combo.addItems(['Europe/Brussels', 'UTC', 'Europe/Paris', 'Europe/London',
                                     'America/New_York', 'America/Los_Angeles', 'Asia/Tokyo'])
        self.timezone_combo.setCurrentText('Europe/Brussels')
        self.timezone_combo.setToolTip('EXIF camera times usually have no timezone. Choose the timezone used by the drone camera.')
        self.timezone_combo.currentTextChanged.connect(self._selection_changed)
        controls.addWidget(self.timezone_combo, 1)
        self.collect_button = QPushButton('Collect weather data', tab)
        self.collect_button.setIcon(QIcon(res.find('img/svg_icons/weather.svg')))
        self.collect_button.clicked.connect(self.collect_weather)
        controls.addWidget(self.collect_button)
        layout.addLayout(controls)
        self.weather_status = QLabel('Select one picture, then collect weather data.')
        self.weather_status.setWordWrap(True)
        layout.addWidget(self.weather_status)
        self.busy_bar = QProgressBar(tab)
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedHeight(5)
        self.busy_bar.hide()
        layout.addWidget(self.busy_bar)

        cards = QHBoxLayout()
        self.weather_cards = {}
        for key, title, unit in [('temperature_2m', 'AIR TEMP', '°C'),
                                 ('relative_humidity_2m', 'HUMIDITY', '%'),
                                 ('wind_speed_10m', 'WIND', 'km/h'),
                                 ('precipitation', 'RAIN · 24 H', 'mm')]:
            card = QFrame(tab)
            card.setStyleSheet('QFrame { background: rgba(90, 120, 150, 24); border-radius: 8px; }')
            card_layout = QVBoxLayout(card)
            caption = QLabel(title)
            caption.setStyleSheet('font-size: 10px; font-weight: 600; border: none;')
            value = QLabel('—')
            value.setStyleSheet('font-size: 17px; font-weight: 600; border: none;')
            card_layout.addWidget(caption)
            card_layout.addWidget(value)
            cards.addWidget(card, 1)
            self.weather_cards[key] = (value, unit)
        layout.addLayout(cards)
        choice = QHBoxLayout()
        choice.addWidget(QLabel('Plot'))
        self.metric_combo = QComboBox(tab)
        self.metric_combo.addItem('All measurements', '')
        for key, title, _unit, _color in METRICS:
            self.metric_combo.addItem(title, key)
        self.metric_combo.currentIndexChanged.connect(self._plot_weather)
        choice.addWidget(self.metric_combo)
        choice.addStretch(1)
        layout.addLayout(choice)
        self.figure = Figure(figsize=(10, 7), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(360)
        layout.addWidget(self.canvas, 1)
        attribution = QLabel(
            'Source: <a href="https://open-meteo.com/en/docs/historical-weather-api">'
            'Open-Meteo Historical Weather API</a> · Hourly estimates, not on-board measurements.')
        attribution.setOpenExternalLinks(True)
        attribution.setStyleSheet('color: palette(mid); font-size: 10px;')
        layout.addWidget(attribution)
        self._clear_weather_plot()
        self.tabs.addTab(tab, QIcon(res.find('img/svg_icons/weather.svg')), 'Weather')

    def _selected_photos(self):
        indexes = {item.data(0, Qt.ItemDataRole.UserRole) for item in self.picture_list.selectedItems()}
        return [photo for photo in self.photos if photo.index in indexes]

    def _selected_photo(self):
        photos = self._selected_photos()
        return photos[0] if len(photos) == 1 else None

    def _capture_time(self, photo):
        if photo.capture_time or photo.image is None:
            return photo.capture_time
        try:
            from tools.import_catalog import _capture_time
            photo.capture_time, photo.time_source = _capture_time(
                photo.image.exif, {}, Path(photo.name).stem)
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        return photo.capture_time

    def _selection_changed(self, *_):
        selected = self._selected_photos()
        self.selection_hint.setText(
            f'{len(selected)} of {len(self.photos)} selected · Ctrl/Shift-click to select several'
            if selected else f'{len(self.photos)} pictures · Select one or more')
        located = [photo for photo in selected if photo.has_location]
        self.map_status.setText(
            f'Focusing on {len(located)} selected location' + ('s.' if len(located) != 1 else '.')
            if located else 'Select a picture with GPS to focus the map.')
        if self.tabs.currentIndex() == 0:
            self._focus_map()
        photo = self._selected_photo()
        if photo is not None:
            self._capture_time(photo)
        enabled = bool(photo and photo.has_location and photo.capture_time and self._weather_task is None)
        self.collect_button.setEnabled(enabled)
        if self._weather_data is not None and (photo is None or photo.index != self._weather_index or
                self.timezone_combo.currentText() != getattr(self, '_weather_timezone', '')):
            self._clear_weather_plot()
            self._weather_data = None
        if self._weather_data is None and self._weather_task is None:
            if photo is None:
                message = 'Select one picture to collect its weather history.'
            elif not photo.has_location:
                message = 'This picture has no GPS coordinates.'
            elif not photo.capture_time:
                message = 'This picture has no capture time.'
            else:
                origin = ' (time inferred from filename)' if photo.time_source == 'Filename' else ''
                message = f'Ready for {photo.name}{origin}. Weather is collected only when you press the button.'
            self.weather_status.setText(message)

    def _tab_changed(self, index):
        if index == 0:
            self._focus_map()

    def _map_loaded(self, ok):
        self._map_ready = False
        if not ok:
            self.map_status.setText('Map tiles could not be loaded. Check the network connection.')
            return
        # A successful HTML load does not guarantee that its map scripts ran.
        self.web.page().runJavaScript(
            f'typeof {self._map_name} !== "undefined" && '
            f'typeof {self._map_selection_name} !== "undefined"', self._map_initialized)

    def _map_initialized(self, ready):
        self._map_ready = bool(ready)
        if self._map_ready:
            self._focus_map()
        else:
            self.map_status.setText('The map could not initialize. Check the network connection and reopen Flight data.')

    def _focus_map(self):
        if self.web is None or not self._map_ready:
            return
        locations = [[photo.latitude, photo.longitude] for photo in self._selected_photos()
                     if photo.has_location]
        encoded = json.dumps(locations)
        js = (f'{self._map_selection_name}.clearLayers();'
              f'{encoded}.forEach(function(p) {{ L.circleMarker(p, {{radius: 11, color: "#dc633f", '
              'weight: 3, fillOpacity: 0}).addTo('
              f'{self._map_selection_name}); }});')
        if len(locations) == 1:
            js += f'{self._map_name}.setView({json.dumps(locations[0])}, 17);'
        elif locations:
            js += f'{self._map_name}.fitBounds({encoded}, {{padding: [32, 32], maxZoom: 17}});'
        self.web.page().runJavaScript(js)

    def collect_weather(self):
        photo = self._selected_photo()
        if photo is None or self._weather_task is not None:
            return
        try:
            request = weather_request(photo.latitude, photo.longitude,
                                      self._capture_time(photo), self.timezone_combo.currentText().strip())
        except ValueError as exc:
            self.weather_status.setText(str(exc))
            return
        self._generation += 1
        task = _WeatherTask(self._generation, photo.index, request, self.service)
        task.signals.ready.connect(self._weather_ready)
        task.signals.failed.connect(self._weather_failed)
        self._weather_task = task
        self.collect_button.setEnabled(False)
        self.timezone_combo.setEnabled(False)
        self.busy_bar.show()
        self.weather_status.setText('Collecting historical weather…')
        QThreadPool.globalInstance().start(task)

    def _weather_ready(self, generation, photo_index, request, data):
        if generation != self._generation:
            return
        self._weather_task = None
        self.busy_bar.hide()
        self.timezone_combo.setEnabled(True)
        self._weather_data = data
        self._weather_request = request
        self._weather_index = photo_index
        self._weather_timezone = self.timezone_combo.currentText()
        self._selection_changed()
        if self._weather_data is None:
            return
        photo = self._selected_photo()
        self.weather_status.setText(
            f'{photo.name} · {len(data.times)} hourly samples · '
            f'24 hours before capture · UTC · {data.source}')
        self._update_cards()
        self._plot_weather()

    def _weather_failed(self, generation, message):
        if generation != self._generation:
            return
        self._weather_task = None
        self.busy_bar.hide()
        self.timezone_combo.setEnabled(True)
        self.weather_status.setText(message)
        self._selection_changed()
        self.weather_status.setText(message)

    def _clear_weather_plot(self):
        self.figure.clear()
        palette = self.palette()
        self.figure.set_facecolor(palette.color(QPalette.ColorRole.Window).name())
        for label, _unit in self.weather_cards.values():
            label.setText('—')
        self.canvas.draw_idle()

    def _update_cards(self):
        data = self._weather_data
        if data is None:
            return
        for field, (label, unit) in self.weather_cards.items():
            samples = np.asarray(data.values[field], dtype=float)
            finite = samples[np.isfinite(samples)]
            if finite.size == 0:
                label.setText('—')
            elif field == 'precipitation':
                label.setText(f'{finite.sum():.1f} {unit}')
            else:
                label.setText(f'{finite[-1]:.1f} {unit}')

    def _plot_weather(self, *_):
        if self._weather_data is None or self._weather_request is None:
            return
        figure = self.figure
        figure.clear()
        palette = self.palette()
        background = palette.color(QPalette.ColorRole.Window).name()
        ink = palette.color(QPalette.ColorRole.WindowText).name()
        figure.set_facecolor(background)
        selected = self.metric_combo.currentData()
        metrics = [metric for metric in METRICS if not selected or metric[0] == selected]
        cols = 2 if len(metrics) > 1 else 1
        rows = (len(metrics) + cols - 1) // cols
        axes = figure.subplots(rows, cols, squeeze=False).flatten()
        times = list(self._weather_data.times)
        for index, (field, title, unit, color) in enumerate(metrics):
            ax = axes[index]
            ax.set_facecolor(background)
            values = np.asarray(self._weather_data.values[field], dtype=float)
            if field == 'precipitation':
                ax.bar(times, values, width=.027, color=color, alpha=.78)
            else:
                ax.plot(times, values, color=color, linewidth=2.2, solid_capstyle='round')
                ax.fill_between(times, values, color=color, alpha=.10)
                valid = np.flatnonzero(np.isfinite(values))
                if valid.size:
                    ax.scatter([times[valid[-1]]], [values[valid[-1]]], s=28, color=color, zorder=4)
            ax.axvline(self._weather_request.flight_utc, color='#d26449',
                       linestyle=(0, (3, 3)), linewidth=1.15, alpha=.9)
            ax.set_xlim(self._weather_request.start_utc, self._weather_request.flight_utc)
            ax.set_title(title, loc='left', color=ink, fontsize=11, fontweight='semibold', pad=9)
            ax.set_ylabel(unit, color=ink, fontsize=9)
            ax.grid(axis='y', color='#9aabba', alpha=.22, linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#9aabba')
            ax.tick_params(colors=ink, labelsize=8, length=0, pad=5)
            locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=self._weather_request.flight_utc.tzinfo))
        for ax in axes[len(metrics):]:
            ax.set_visible(False)
        figure.suptitle('Weather before flight · all times UTC', x=.01, ha='left',
                        color=ink, fontsize=13, fontweight='semibold')
        self.canvas.draw_idle()

    def done(self, result):
        self._generation += 1
        super().done(result)
