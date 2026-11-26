"""Flight data: explicit weather fetch, time interpretation, map selection."""
import io
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt6.QtWidgets import QApplication

from gui.flight_data_dialog import FlightDataDialog
from tools.flight_weather import (HOURLY_FIELDS, HistoricalWeatherService,
                                  flight_time_utc, parse_archive_response,
                                  weather_request)


def sample_payload(request):
    first = request.start_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    times = [int((first + timedelta(hours=hour)).timestamp()) for hour in range(28)]
    hourly = {'time': times}
    for field in HOURLY_FIELDS:
        hourly[field] = [float(i) for i in range(len(times))]
    return {'hourly': hourly}


class FlightWeatherTests(unittest.TestCase):
    def test_camera_time_is_utc_and_dst_ambiguity_is_rejected(self):
        self.assertEqual(flight_time_utc('2026-10-15T14:00:00', 'Europe/Brussels'),
                         datetime(2026, 10, 15, 12, tzinfo=timezone.utc))
        self.assertEqual(flight_time_utc('2026-07-15T14:00:00', 'Europe/Brussels'),
                         datetime(2026, 7, 15, 12, tzinfo=timezone.utc))
        self.assertEqual(flight_time_utc('2026-10-15T14:00:00+03:00', 'invalid-zone'),
                         datetime(2026, 10, 15, 11, tzinfo=timezone.utc))
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            flight_time_utc('2026-10-25T02:30:00', 'Europe/Brussels')

    def test_archive_response_only_includes_24_hours_before_photo(self):
        request = weather_request(50.85, 4.35, '2026-10-15T14:30:00')
        result = parse_archive_response(sample_payload(request), request)
        self.assertEqual(len(result.times), 24)
        self.assertTrue(all(request.start_utc <= t <= request.flight_utc for t in result.times))
        self.assertEqual(len(result.values['temperature_2m']), 24)
        self.assertIn('timeformat=unixtime', request.url())
        self.assertIn('timezone=UTC', request.url())

    def test_explicit_fetch_reuses_bounded_cache(self):
        request = weather_request(50.85, 4.35, '2026-10-15T14:00:00')
        payload = json.dumps(sample_payload(request)).encode()
        service = HistoricalWeatherService()
        with patch('tools.flight_weather.urlopen', return_value=io.BytesIO(payload)) as open_url:
            first = service.fetch(request)
            second = service.fetch(request)
        self.assertEqual(first, second)
        self.assertEqual(open_url.call_count, 1)


class FlightDataDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_shared_list_and_no_automatic_weather_request(self):
        image = SimpleNamespace(path='DJI_0001_T.JPG', source_metadata={
            'gps': (50.85, 4.35), 'capture_time': '2026-10-15T14:00:00', 'model': 'M5T'})
        no_gps = SimpleNamespace(path='DJI_0002_T.JPG', source_metadata={
            'capture_time': '2026-10-15T14:01:00', 'model': 'M5T'})
        service = SimpleNamespace(fetch=lambda request: self.fail('Unexpected API call'))
        with patch('gui.flight_data_dialog.QWebEngineView', None):
            dialog = FlightDataDialog(images=[image, no_gps], service=service)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.tabs.count(), 2)
        self.assertEqual(dialog.picture_list.topLevelItemCount(), 2)
        self.assertEqual(dialog._selected_photo().name, 'DJI_0001_T.JPG')
        self.assertTrue(dialog.collect_button.isEnabled())
        dialog.tabs.setCurrentIndex(1)
        dialog.picture_list.setCurrentItem(dialog.picture_list.topLevelItem(1))
        self.assertFalse(dialog.collect_button.isEnabled())
        self.assertIn('no GPS', dialog.weather_status.text())

    def test_button_starts_worker_not_selection(self):
        image = SimpleNamespace(path='DJI_0001_T.JPG', source_metadata={
            'gps': (50.85, 4.35), 'capture_time': '2026-10-15T14:00:00'})
        jobs = []
        pool = SimpleNamespace(start=jobs.append)
        service = SimpleNamespace(fetch=lambda request: parse_archive_response(
            sample_payload(request), request))
        with patch('gui.flight_data_dialog.QWebEngineView', None), \
                patch('gui.flight_data_dialog.QThreadPool.globalInstance', return_value=pool):
            dialog = FlightDataDialog(images=[image], service=service)
            self.addCleanup(dialog.close)
            self.assertEqual(jobs, [])
            dialog.collect_button.click()
            self.assertEqual(len(jobs), 1)
            jobs[0].run()
            self.app.processEvents()
        self.assertIsNotNone(dialog._weather_data)
        self.assertIn('hourly samples', dialog.weather_status.text())

    @unittest.skipUnless(shutil.which('node'), 'Node.js is needed to execute the map regression scripts')
    def test_map_focus_tracks_single_and_multiple_selected_pictures(self):
        images = [SimpleNamespace(path=f'DJI_{index:04d}_T.JPG', source_metadata={
            'gps': (50.85 + index * .01, 4.35 + index * .01),
            'capture_time': '2026-10-15T14:00:00'}) for index in range(2)]
        with patch('gui.flight_data_dialog.QWebEngineView', None):
            dialog = FlightDataDialog(images=images)
        self.addCleanup(dialog.close)
        # Execute the actual generated scripts with a small Leaflet test double.
        # addTo deliberately requires an initialized parent, as Leaflet does.
        leaflet_stub = '''
            function layer() {
                return {
                    layers: [],
                    addLayer: function(child) { this.layers.push(child); },
                    clearLayers: function() { this.layers = []; },
                    addTo: function(parent) { parent.addLayer(this); return this; },
                    bindPopup: function() { return this; },
                    bindTooltip: function() { return this; },
                    setContent: function() { return this; },
                    setView: function(point, zoom) { this.lastView = [point, zoom]; },
                    fitBounds: function(points, options) { this.lastBounds = points; }
                };
            }
            var L = {
                CRS: { EPSG3857: {} },
                map: layer, tileLayer: layer, circleMarker: layer,
                popup: layer, featureGroup: layer, layerGroup: layer,
                control: { scale: layer }
            };
            var $ = function(html) { return [html]; };
        '''
        html = dialog._build_html(dialog.points)
        # Node executes Folium's unmodified inline JavaScript, including its
        # modern syntax, without requiring a map CDN or a visible browser.
        program = [leaflet_stub, *re.findall(r'<script[^>]*>(.*?)</script>', html, re.S)]
        snapshot = ('console.log(JSON.stringify({'
                    f'view: {dialog._map_name}.lastView, '
                    f'bounds: {dialog._map_name}.lastBounds, '
                    f'count: {dialog._map_selection_name}.layers.length'
                    '}));')
        scripts = []
        dialog.web = SimpleNamespace(page=lambda: SimpleNamespace(runJavaScript=scripts.append))
        dialog._map_ready = True
        dialog._focus_map()
        program.extend([scripts[-1], snapshot])
        dialog.picture_list.topLevelItem(1).setSelected(True)
        program.extend([scripts[-1], snapshot])
        dialog.picture_list.clearSelection()
        program.extend([scripts[-1], snapshot])
        result = subprocess.run([shutil.which('node'), '-'], input='\n'.join(program),
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        single, multiple, cleared = map(json.loads, result.stdout.splitlines())
        self.assertEqual(single['view'], [[50.85, 4.35], 17])
        self.assertEqual(single['count'], 1)
        self.assertEqual(multiple['bounds'],
                         [[photo.latitude, photo.longitude] for photo in dialog.photos])
        self.assertEqual(multiple['count'], 2)
        self.assertEqual(cleared['count'], 0)

    def test_failed_map_initialization_does_not_run_selection_scripts(self):
        with patch('gui.flight_data_dialog.QWebEngineView', None):
            dialog = FlightDataDialog()
        self.addCleanup(dialog.close)
        scripts = []

        def run_script(script, callback):
            scripts.append(script)
            callback(False)

        dialog.web = SimpleNamespace(page=lambda: SimpleNamespace(runJavaScript=run_script))
        dialog._map_name = 'uninitializedMap'
        dialog._map_selection_name = 'uninitializedLayer'
        dialog._map_loaded(True)
        self.assertFalse(dialog._map_ready)
        self.assertIn('could not initialize', dialog.map_status.text())
        dialog._focus_map()
        self.assertEqual(len(scripts), 1)


if __name__ == '__main__':
    unittest.main()
