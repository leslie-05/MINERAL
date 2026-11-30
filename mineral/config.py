"""Paths and shared scientific constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
BANKS = ASSETS / "banks"
BUILD = ASSETS / ".build"
STUDY = ROOT / "study"
INSTRUMENTS = ("TC", "MI")
ALTITUDES_KM = (40, 80, 120, 160, 200)
IMAGE_SIZES = (2048, 1024, 512)
DESCRIPTOR_BITS = (96, 128)
CAMERA_RESOLUTION = 2048
FOCAL_LENGTH_MM = 70.0
PIXEL_PITCH_UM = 5.5
RADIUS_M = 1_737_400.0
WORKING_PIXELS_PER_DEGREE = {"TC": 4096, "MI": 2048}
DATABASES = tuple(f"{sensor}_{bits}" for sensor in INSTRUMENTS for bits in DESCRIPTOR_BITS)
