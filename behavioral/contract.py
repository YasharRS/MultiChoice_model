"""Category, time and confidence semantics evidenced by the MATLAB task."""
from __future__ import annotations

import math
from pathlib import PurePosixPath
import re


TASK_CLASSES = {"3class": ("cow", "dog", "horse"),
                "4class": ("cow", "car", "cup", "pear")}
VISION_CLASSES = {"3class": ("cow", "dog", "horse"),
                  "4class": ("car", "cow", "cup", "pear")}
PINNED_ANALYSIS_COMMIT = "9bfb715b6097f868af4e0c8c72827f928396110c"
REPOSITORY_URL = "https://github.com/YasharRS/MultiChoice_project"

TIMING_CONTRACT = {
    "time_unit": "seconds",
    "conversion": "none: reactionTimes and decisionTimes are GetSecs differences",
    "timer_start": "confidenceStartTime=GetSecs after post-mask presentation and cursor reset, before the response loop/first arc flip",
    "decision_endpoint": "first sampled mouse distance > decisionRadius",
    "reaction_endpoint": "currentTime sample associated with a button press inside a valid confidence arc",
    "confidence": "100*(angle-startAngle)/(endAngle-startAngle), clamped to [0,100]",
    "human_image_onset_RT_available": False,
    "reaction_minus_decision_is_nondecision_time": False,
    "historical_capture_commit": "unknown unless explicitly stored in an individual result; the inspected source commit is not its capture provenance",
}


def text(value):
    value = str(value).strip()
    # Historical MATLAB-exported XLSX cells contain literal enclosing quotes.
    while len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return value


def parse_stimulus_name(image_name):
    """Parse explicit decimal corruption suffix, without inventing a noise map."""
    original = text(image_name)
    filename = PurePosixPath(original.replace("\\", "/")).name
    match = re.fullmatch(r"(?P<source>[A-Za-z]+\d+-\d+-\d+)-(?P<noise>0\.\d+|1\.0+)\.(?:jpg|jpeg|png|bmp)", filename, re.I)
    if not match:
        return dict(image_name=filename, source_id=None, class_name=None, noise_level=None,
                    parse_status="unrecognized_explicit_source_or_noise_suffix")
    source = match["source"]
    category = re.match(r"[A-Za-z]+", source).group().lower()
    noise = float(match["noise"])
    return dict(image_name=filename, source_id=category+"/"+source,
                class_name=category, noise_level=noise,
                parse_status="explicit_filename_decimal_suffix")


def number(value):
    """Convert a scalar only; NaN is retained as missing, never imputed."""
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def category(value, task):
    numeric = number(value)
    if numeric is None or numeric != int(numeric) or not 1 <= numeric <= len(TASK_CLASSES[task]):
        return None, None, None
    index = int(numeric)
    name = TASK_CLASSES[task][index-1]
    return index, name, VISION_CLASSES[task].index(name)
