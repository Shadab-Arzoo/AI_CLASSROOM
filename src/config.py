"""
ExamGuard - AI-Based Exam Environment Monitoring System
Configuration & Master Settings
"""

import os
import sys
from pathlib import Path


def _get_resource_dir() -> Path:
    """Returns read-only application resource root (handles PyInstaller frozen builds)."""
    env_dir = os.environ.get("EXAMGUARD_RESOURCE_DIR")
    if env_dir:
        return Path(env_dir)
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def _get_app_data_dir(resource_dir: Path) -> Path:
    """Returns writable directory for DB, evidence snapshots, uploads, and runs."""
    env_dir = os.environ.get("EXAMGUARD_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    if getattr(sys, "frozen", False):
        return Path.home() / ".examguard"
    return resource_dir


# Base Paths
BASE_DIR = _get_resource_dir()
APP_DATA_DIR = _get_app_data_dir(BASE_DIR)

DATA_DIR = APP_DATA_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"
VIDEOS_DIR = APP_DATA_DIR / "videos"
EVIDENCE_DIR = DATA_DIR / "alerts_evidence"
RUNS_DIR = APP_DATA_DIR / "runs"
DB_PATH = APP_DATA_DIR / "examguard.db"

# Ensure writable runtime directories exist
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
if not getattr(sys, "frozen", False):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Default Model Paths
DEFAULT_CUSTOM_MODEL = MODELS_DIR / "trained" / "best.pt"
DEFAULT_PRETRAINED_MODEL = MODELS_DIR / "yolo11s.pt"  # Upgraded to high-accuracy YOLO11s model
DEFAULT_NANO_MODEL = MODELS_DIR / "yolo11n.pt"

# Master Object Classes & Severity Configuration
# AI acts as an assistant - it classifies detections and assigns alert severities.
CLASS_CONFIG = {
    # Prohibited & Suspicious Items (Trigger alerts for invigilator review)
    "cell phone": {
        "severity": "HIGH",
        "label": "Mobile Phone",
        "description": "Unauthorized electronic communication device",
        "color": (0, 0, 255),  # Red (BGR)
    },
    "mobile_phone": {
        "severity": "HIGH",
        "label": "Mobile Phone",
        "description": "Unauthorized electronic communication device",
        "color": (0, 0, 255),
    },
    "laptop": {
        "severity": "HIGH",
        "label": "Laptop / Tablet",
        "description": "Unauthorized computing device",
        "color": (0, 0, 255),
    },
    "tablet": {
        "severity": "HIGH",
        "label": "Tablet / Screen",
        "description": "Unauthorized portable screen / computing device",
        "color": (0, 0, 255),
    },
    "keyboard": {
        "severity": "HIGH",
        "label": "Computer / Keyboard",
        "description": "Unauthorized computing peripheral",
        "color": (0, 0, 255),
    },
    "mouse": {
        "severity": "HIGH",
        "label": "Computer Mouse",
        "description": "Unauthorized computing accessory",
        "color": (0, 0, 255),
    },
    "headphones": {
        "severity": "HIGH",
        "label": "Headphones / Earphones",
        "description": "Unauthorized audio device",
        "color": (0, 0, 255),
    },
    "clock": {
        "severity": "HIGH",
        "label": "Smartwatch / Digital Timer",
        "description": "Unauthorized wearable or digital timer",
        "color": (0, 0, 255),
    },
    "backpack": {
        "severity": "HIGH",
        "label": "Backpack / Bag",
        "description": "Prohibited bag near candidate desk",
        "color": (0, 0, 255),
    },
    "handbag": {
        "severity": "HIGH",
        "label": "Handbag / Pouch",
        "description": "Prohibited bag or pouch near candidate desk",
        "color": (0, 0, 255),
    },
    "book": {
        "severity": "MEDIUM",
        "label": "Book / Notes",
        "description": "Potentially unauthorized reading or exam material",
        "color": (0, 140, 255),  # Orange (BGR)
    },
    "paper": {
        "severity": "MEDIUM",
        "label": "Loose Paper / Sheet",
        "description": "Possible cheat sheet or unauthorized paper",
        "color": (0, 215, 255),  # Amber (BGR)
    },
    "scissors": {
        "severity": "MEDIUM",
        "label": "Scissors / Tool",
        "description": "Unauthorized cutting tool",
        "color": (0, 140, 255),
    },
    
    # Permitted Examination Items (Logged as normal/permitted activity)
    "pencil": {
        "severity": "INFO",
        "label": "Pencil",
        "description": "Permitted writing stationery",
        "color": (0, 255, 0),  # Green (BGR)
    },
    "pen": {
        "severity": "INFO",
        "label": "Pen",
        "description": "Permitted writing stationery",
        "color": (0, 255, 0),
    },
    "eraser": {
        "severity": "INFO",
        "label": "Eraser",
        "description": "Permitted stationery item",
        "color": (255, 255, 0),  # Cyan
    },
    "sharpener": {
        "severity": "INFO",
        "label": "Sharpener",
        "description": "Permitted stationery item",
        "color": (255, 255, 0),
    },
    "ruler": {
        "severity": "INFO",
        "label": "Ruler",
        "description": "Permitted stationery item",
        "color": (255, 200, 0),
    },
    "calculator": {
        "severity": "MEDIUM",
        "label": "Calculator",
        "description": "Calculator (Verify if allowed in this exam)",
        "color": (0, 165, 255),
    },
    "candidate_absence": {
        "severity": "HIGH",
        "label": "Candidate Absent / Left Desk",
        "description": "Candidate not detected at exam desk for extended duration",
        "color": (0, 0, 255),
    },
}

# Detection & Tracking Thresholds
DEFAULT_CONF_THRESHOLD = 0.25  # Raised from 0.20 to reduce false positives
DEFAULT_IOU_THRESHOLD = 0.38   # Tighter overlap threshold for cleaner NMS
ALERT_COOLDOWN_SECONDS = 3.0   # Avoid duplicate alerts for the same track within 3 seconds
MIN_DETECTION_FRAMES = 3       # Require 3 frames (was 2) before confirming a detection

# Candidate Absence Monitoring
DEFAULT_ABSENCE_MONITOR_ENABLED = False  # Disabled by default until admin turns on toggle
DEFAULT_ABSENCE_GRACE_SECONDS = 5.0      # Flag absence after 5 seconds of empty desk

# Camera Settings
DEFAULT_CAMERA_ID = "ExamHall-Cam-01"
DEFAULT_VIDEO_SOURCE = 0      # 0 for default webcam, or path to video file
STREAM_FPS = 25
STREAM_WIDTH = 1280
STREAM_HEIGHT = 720

