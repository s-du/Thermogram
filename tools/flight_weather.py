"""Historical weather for flight photos, adapted from MeteoMemo's workflow.

All network access is explicit and performed by a background worker. Open-Meteo
returns UTC hourly samples; timestamps are filtered to the 24 hours preceding
the selected photo rather than merely showing two calendar days of data.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from math import isfinite
from threading import Lock
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PyQt6.QtCore import QDate, QDateTime, QTime, QTimeZone


HOURLY_FIELDS = (
    'temperature_2m', 'relative_humidity_2m', 'precipitation',
    'cloud_cover', 'wind_speed_10m',
)
ARCHIVE_URL = 'https://archive-api.open-meteo.com/v1/archive'
UTC = timezone.utc


@dataclass(frozen=True)
class WeatherRequest:
    latitude: float
    longitude: float
    flight_utc: datetime

    @property
    def start_utc(self):
        return self.flight_utc - timedelta(hours=24)

    @property
    def cache_key(self):
        return (round(self.latitude, 4), round(self.longitude, 4),
                self.start_utc.date(), self.flight_utc.date())

    def url(self):
        params = dict(latitude=self.latitude, longitude=self.longitude,
                      start_date=self.start_utc.date().isoformat(),
                      end_date=self.flight_utc.date().isoformat(),
                      hourly=','.join(HOURLY_FIELDS), timezone='UTC',
                      timeformat='unixtime')
        return ARCHIVE_URL + '?' + urlencode(params)


@dataclass(frozen=True)
class WeatherData:
    times: tuple[datetime, ...]
    values: dict[str, tuple[float, ...]]
    source: str = 'Open-Meteo historical weather'


def flight_time_utc(value, camera_timezone):
    """Interpret timezone-less EXIF clock time using the user's camera zone."""
    if not value:
        raise ValueError('This photo has no capture time.')
    try:
        moment = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except ValueError:
        try:
            moment = datetime.strptime(str(value)[:19], '%Y:%m:%d %H:%M:%S')
        except ValueError as exc:
            raise ValueError('The photo capture time is not valid.') from exc
    if moment.tzinfo is not None:
        return moment.astimezone(UTC)
    zone = QTimeZone(str(camera_timezone).encode('utf-8'))
    if not zone.isValid():
        raise ValueError(f'Unknown camera timezone: {camera_timezone}')
    stamp = QDateTime(QDate(moment.year, moment.month, moment.day),
                      QTime(moment.hour, moment.minute, moment.second,
                            moment.microsecond // 1000), zone,
                      QDateTime.TransitionResolution.Reject)
    if not stamp.isValid():
        raise ValueError('The photo time is ambiguous or missing at a daylight saving transition. '
                         'Check the camera clock and choose a timezone or image with an unambiguous time.')
    return datetime.fromtimestamp(stamp.toSecsSinceEpoch(), UTC).replace(microsecond=moment.microsecond)


def weather_request(latitude, longitude, capture_time, camera_timezone='Europe/Brussels'):
    try:
        latitude, longitude = float(latitude), float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError('This photo has no valid GPS position.') from exc
    if not all(map(isfinite, (latitude, longitude))) or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError('This photo has no valid GPS position.')
    return WeatherRequest(latitude, longitude, flight_time_utc(capture_time, camera_timezone))


def parse_archive_response(payload, request):
    if not isinstance(payload, dict):
        raise ValueError('Unexpected weather response.')
    if payload.get('error'):
        raise ValueError(str(payload.get('reason') or 'Weather service rejected the request.'))
    hourly = payload.get('hourly')
    if not isinstance(hourly, dict) or not isinstance(hourly.get('time'), list):
        raise ValueError('Weather response has no hourly time series.')
    stamp_list = hourly['time']
    for field in HOURLY_FIELDS:
        if not isinstance(hourly.get(field), list) or len(hourly[field]) != len(stamp_list):
            raise ValueError(f'Weather response is missing {field}.')
    indexes = []
    times = []
    for index, stamp in enumerate(stamp_list):
        try:
            moment = datetime.fromtimestamp(int(stamp), UTC)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Weather response contains an invalid timestamp.') from exc
        if request.start_utc <= moment <= request.flight_utc:
            indexes.append(index)
            times.append(moment)
    if not times:
        raise ValueError('No historical weather samples were returned before this flight.')
    values = {}
    for field in HOURLY_FIELDS:
        series = []
        for index in indexes:
            sample = hourly[field][index]
            try:
                number = float(sample) if sample is not None else float('nan')
            except (TypeError, ValueError):
                number = float('nan')
            series.append(number)
        values[field] = tuple(series)
    return WeatherData(tuple(times), values)


class HistoricalWeatherService:
    """Bounded in-memory cache for explicitly requested historical windows."""
    def __init__(self, max_entries=32):
        self._cache = {}
        self._lock = Lock()
        self.max_entries = max_entries

    def fetch(self, request):
        with self._lock:
            payload = self._cache.get(request.cache_key)
        if payload is None:
            http_request = Request(request.url(), headers={'User-Agent': 'Thermogram/flight-data'})
            try:
                with urlopen(http_request, timeout=20) as response:
                    payload = json.load(response)
            except Exception as exc:
                raise RuntimeError(f'Could not collect historical weather: {exc}') from exc
            data = parse_archive_response(payload, request)
            with self._lock:
                if len(self._cache) >= self.max_entries:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[request.cache_key] = payload
            return data
        return parse_archive_response(payload, request)


weather_service = HistoricalWeatherService()
