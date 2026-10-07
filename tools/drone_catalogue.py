"""Offline camera catalogue and the application's shared wide-alignment defaults.

Manufacturer specifications are deliberately separate from empirical alignment
and bundled OpenCV calibration. Unknown hardware details must not be guessed.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class AlignmentDefaults:
    zoom: float
    x_offset: float
    y_offset: float
    lens_deformation: float = 0.0


@dataclass(frozen=True)
class DroneEntry:
    model: str
    label: str
    description: str
    resource_key: str
    sample_key: str
    native_ir: tuple[int, int]
    thermal_sensor: str
    thermal_lens: str
    presentation: str
    wide_sensor: str
    wide_resolution: str
    wide_lens: str
    alignment: AlignmentDefaults
    source: str = ''
    note: str = ''

    @property
    def ir_xml(self):
        return f'other/cam_calib_{self.resource_key}_opencv.xml'

    @property
    def rgb_xml(self):
        return f'other/rgb_cam_calib_{self.resource_key}_opencv.xml'

    @property
    def rgb_sample(self):
        return f'img/{self.sample_key}_RGB.JPG'


DRONES = (
    DroneEntry(
        'MAVIC2-ENTERPRISE-ADVANCED', 'M2EA', 'Mavic 2 Enterprise Advanced', 'm2t', 'M2EA',
        (640, 512), 'Uncooled VOx · 12 μm pixel pitch · 8–14 μm band',
        'Approx. 9 mm (38 mm equivalent)', '640 × 512 · no UHD mode',
        '1/2-inch CMOS · 48 MP', 'Up to 8000 × 6000',
        '24 mm equivalent · f/2.8 · FOV 84°',
        AlignmentDefaults(1.506, 50, 35),
        'https://www.dji.com/support/product/mavic-2-enterprise-advanced'),
    DroneEntry(
        'M3T', 'M3T', 'Mavic 3 Thermal', 'm3t', 'M3T', (640, 512),
        'Uncooled VOx · 12 μm pixel pitch',
        '40 mm equivalent · f/1.0 · diagonal FOV 61°',
        '640 × 512; app also accepts 1280 × 1024 UHD JPEGs',
        '1/2-inch CMOS · 48 MP', '12 / 48 MP modes · up to 8000 × 6000',
        '24 mm equivalent · f/2.8 · FOV 84°',
        AlignmentDefaults(1.516, -19, 23),
        'https://enterprise.dji.com/mavic-3-enterprise/specs',
        'The catalogue describes M3T, not M3TA. UHD availability depends on camera firmware; '
        'the published M3T specification lists 640 × 512.'),
    DroneEntry(
        'M30T', 'M30T', 'Matrice 30 Thermal', 'm30t', 'M30T', (640, 512),
        'Uncooled VOx · 12 μm pixel pitch',
        '9.1 mm (40 mm equivalent) · f/1.0 · diagonal FOV 61°',
        '640 × 512 standard / 1280 × 1024 super-resolution',
        '1/2-inch CMOS · 12 MP', '4000 × 3000',
        '4.5 mm (24 mm equivalent) · f/2.8 · diagonal FOV 84°',
        AlignmentDefaults(1.53, 48, -6.9),
        'https://enterprise.dji.com/matrice-30/specs',
        'The wide camera is 12 MP. The separate zoom camera is 48 MP; '
        'its specifications and alignment are not used here.'),
    DroneEntry(
        'M4T', 'M4T', 'Matrice 4 Thermal', 'm4t', 'M4T', (640, 512),
        'Uncooled VOx · 12 μm pixel pitch · 8–14 μm band',
        '53 mm equivalent · f/1.0 · diagonal FOV 45° ± 0.3°',
        '640 × 512 standard / 1280 × 1024 super-resolution',
        '1/1.3-inch CMOS · 48 MP', '12 / 48 MP modes · up to 8064 × 6048',
        '24 mm equivalent · f/1.7 · FOV 82°',
        AlignmentDefaults(2.206, 6, 9.7),
        'https://enterprise.dji.com/matrice-4-series/specs'),
    DroneEntry(
        'H30T', 'H30T', 'Zenmuse H30T · camera payload', 'h30t', 'H30T', (1280, 1024),
        'Uncooled VOx · 12 μm pixel pitch · 8–14 μm band',
        '24 mm (52 mm equivalent) · f/0.95 · diagonal FOV 45.2°',
        '1280 × 1024; app also accepts 2560 × 2048 UHD JPEGs',
        '1/1.3-inch CMOS · 48 MP', 'Up to 8064 × 6048',
        '6.72 mm (24 mm equivalent) · f/1.7 · diagonal FOV 82.1°',
        AlignmentDefaults(2.23, 7.1, -50.3),
        'https://enterprise.dji.com/zenmuse-h30-series/specs',
        'DJI lists 1280 × 1024 photos and UHR support. The 2560 × 2048 entry is '
        'an app-supported presentation size, not a verified sensor resolution.'),
    DroneEntry(
        'M5T', 'M5T', 'M5T / M5TS · EXIF camera identifiers', 'm5t', 'M5T', (1280, 1024),
        'Not verified · see local calibration for intrinsics',
        'Physical focal length, aperture and manufacturer FOV not verified',
        '1280 × 1024 standard / 2560 × 2048 UHD (user-provided)',
        'Sensor format and effective megapixels not verified',
        'Bundled wide reference: 4096 × 3072; app accepts higher-resolution sources',
        'Physical focal length, aperture and manufacturer FOV not verified',
        AlignmentDefaults(2.37590, -3.31, 18.00, .0075),
        note='Resolution and alignment are supplied by the user; no official M5T hardware '
             'specification has been verified. M5TS uses the same app defaults and calibration.'),
)


def drone_entry(model):
    """Resolve application/EXIF aliases without depending on Qt or image decoding."""
    aliases = {'M2EA': 'MAVIC2-ENTERPRISE-ADVANCED', 'M5TS': 'M5T'}
    key = aliases.get(model, model)
    for entry in DRONES:
        if entry.model == key:
            return entry
    raise ValueError(f'Unsupported DJI thermal camera model: {model!r}')
