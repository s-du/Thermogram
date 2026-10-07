from pathlib import Path
from pydantic import BaseModel
from typing import List, Dict, Optional
import os

# Get a writable directory
log_dir = os.path.join(os.getenv("LOCALAPPDATA", os.path.expanduser("~")), "Thermogram")
os.makedirs(log_dir, exist_ok=True)  # Ensure the directory exists

class ThermalConfig(BaseModel):
    """Thermal processing configuration settings"""
    # Drone model paths
    M2EA_RGB_XML: Path = Path('resources/other/rgb_cam_calib_m2t_opencv.xml')
    M2EA_IR_XML: Path = Path('resources/other/cam_calib_m2t_opencv.xml')

    M3T_RGB_XML: Path = Path('resources/other/rgb_cam_calib_m3t_opencv.xml')
    M3T_IR_XML: Path = Path('resources/other/cam_calib_m3t_opencv.xml')

    M30T_RGB_XML: Path = Path('resources/other/rgb_cam_calib_m30t_opencv.xml')
    M30T_IR_XML: Path = Path('resources/other/cam_calib_m30t_opencv.xml')

    M4T_RGB_XML: Path = Path('resources/other/rgb_cam_calib_m4t_opencv.xml')
    M4T_IR_XML: Path = Path('resources/other/cam_calib_m4t_opencv.xml')

    H30T_RGB_XML: Path = Path('resources/other/rgb_cam_calib_h30t_opencv.xml')
    H30T_IR_XML: Path = Path('resources/other/cam_calib_h30t_opencv.xml')

    M5T_RGB_XML: Path = Path('resources/other/rgb_cam_calib_m5t_opencv.xml')
    M5T_IR_XML: Path = Path('resources/other/cam_calib_m5t_opencv.xml')

    # Default thermal parameters
    DEFAULT_EMISSIVITY: float = 0.95
    DEFAULT_DISTANCE: float = 5.0
    DEFAULT_HUMIDITY: float = 50.0
    DEFAULT_REFLECTION: float = 25.0

    # Image processing settings
    DEFAULT_COLORMAP: str = 'inferno'
    N_COLORS: int = 256
    EDGE_COLOR: str = 'white'
    EDGE_OPACITY: float = 0.7
    EDGE_BLUR_SIZE: int = 3
    EDGE_METHOD: int = 3


class AppConfig(BaseModel):
    """Application configuration settings"""
    APP_VERSION: str = '0.3.1'
    APP_FOLDER: str = 'Thermogram_'
    ORIGIN_THERMAL_IMAGES_NAME: str = 'Original Thermal Images'
    RGB_ORIGINAL_NAME: str = 'Original RGB Images'
    RGB_CROPPED_NAME: str = 'Cropped RGB Images'
    ORIGIN_TH_FOLDER: str = 'img_th_original'
    RGB_CROPPED_FOLDER: str = 'img_rgb'
    PROC_TH_FOLDER: str = 'img_th_processed'
    CUSTOM_IMAGES_FOLDER: str = 'img_custom'

    RECT_MEAS_NAME: str = 'Rectangle measurements'
    POINT_MEAS_NAME: str = 'Spot measurements'
    LINE_MEAS_NAME: str = 'Line measurements'
    POLYLINE_MEAS_NAME: str = 'Polyline measurements'
    POLYGON_MEAS_NAME: str = 'Polygon measurements'
    SEGMENTATION_MEAS_NAME: str = 'Smart segmentation measurements'

    VIEWS: List[str] = ['Thermal undistorted', 'RGB crop', 'Picture-in-Picture']
    LEGEND: List[str] = ['Compact horizontal', 'Matplotlib style', 'Histogram']

    # File paths
    BASE_DIR: Path = Path(__file__).parent.parent
    RESOURCES_DIR: Path = BASE_DIR / 'resources'
    UI_DIR: Path = BASE_DIR / 'ui'

    # Logging configuration
    LOG_LEVEL: str = 'INFO'
    LOG_FILE: Path = os.path.join(log_dir, "thermogram.log")


# Create global config instances
config = AppConfig()
thermal_config = ThermalConfig()
