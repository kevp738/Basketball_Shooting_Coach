"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Analysis functions for the Basketball Shooting Motion Coach.
    This file does the real work of the project:
        - opens a video and finds body landmarks with MediaPipe
        - calculates the elbow angle, arm straightness, and torso lean
        - smooths the measurements and finds the shot phases
          (preparation, set point, release, follow-through)
        - compares the measurements with reference ranges from a CSV file
        - builds a written report with feedback

Assignment Information:
    Assignment:     10.2. Code
    Team ID:        SC1 - 01
    Author:         Kevin Purnomo, kpurnomo@purdue.edu
    Date:           12/3/2026

Contributors:
    

    My contributor(s) helped me:
    [ ] understand the assignment expectations without
        telling me how they will approach it.
    [ ] understand different ways to think about a solution
        without helping me plan my solution.
    [ ] think through the meaning of a specific error or
        bug present in my code without looking at my code.
    Note that if you helped somebody else with their code, you
    have to list that person as a contributor here as well.

Academic Integrity Statement:
    I have not used source code obtained from any unauthorized
    source, either modified or unmodified; nor have I provided
    another student access to my code.  The project I am
    submitting is my own original work.
"""

import os
import math
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from image_tools import read_csv

MODEL_PATH = "pose_landmarker_full.task"
MIN_VISIBILITY = 0.4        # landmarks less visible than this are not trusted
MIN_DETECTED_FRAMES = 10    # need at least this many good frames to analyze a shot
LIFT_FRACTION = 0.7         # wrist this far up toward its peak = ball is brought up for the shot
RELEASE_FRACTION = 0.9      # elbow this far toward its straightest angle = release

# Landmark numbers in the MediaPipe pose model (it has 33 in total)
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

# Every row (one per video frame) has exactly these columns
ROW_KEYS = ["frame", "time_s", "detected", "visibility",
            "elbow_angle", "extension_ratio", "wrist_rise", "lean_angle",
            "shoulder_x", "shoulder_y", "elbow_x", "elbow_y", "wrist_x", "wrist_y",
            "elbow_smooth", "extension_smooth", "wrist_rise_smooth", "lean_smooth",
            "phase"]

MEASUREMENT_LABELS = {
    "elbow_angle_set": "Elbow angle at set point",
    "elbow_angle_release": "Elbow angle at release",
    "extension_ratio_release": "Arm straightness at release (1.0 = fully straight)",
    "lean_angle_max": "Maximum torso lean from vertical",
}

MEASUREMENT_UNITS = {
    "elbow_angle_set": "degrees",
    "elbow_angle_release": "degrees",
    "extension_ratio_release": "",
    "lean_angle_max": "degrees",
}

# One coaching tip per measurement, shown when the value is outside its reference range
FEEDBACK_TIPS = {
    "elbow_angle_set": "Check the elbow position when the ball is set in front of the shoulder.",
    "elbow_angle_release": "Focus on extending the elbow smoothly through the release.",
    "extension_ratio_release": "Try to finish the shot with a fuller arm extension.",
    "lean_angle_max": "Try to keep the upper body more upright and balanced.",
}


# ==========================================
# ANGLE MATH
# ==========================================

def calculate_angle(point_a, point_b, point_c):
    """
    Return the angle (in degrees) at point_b formed by the lines
    b->a and b->c. Points are (x, y) pairs in PIXELS.
    Returns None if two points are in the same place.
    """
    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    c = np.array(point_c, dtype=float)

    vector_ba = a - b
    vector_bc = c - b
    length_ba = np.linalg.norm(vector_ba)
    length_bc = np.linalg.norm(vector_bc)

    if length_ba == 0 or length_bc == 0:
        return None

    # Dot product formula: cos(angle) = (BA . BC) / (|BA| * |BC|)
    cosine = np.dot(vector_ba, vector_bc) / (length_ba * length_bc)
    cosine = np.clip(cosine, -1.0, 1.0)     # protects arccos from rounding error
    return float(np.degrees(np.arccos(cosine)))


def calculate_distance(point_a, point_b):
    """Straight-line distance between two (x, y) points."""
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def calculate_extension_ratio(shoulder, elbow, wrist):
    """
    Arm straightness: shoulder-to-wrist distance divided by
    (upper arm length + forearm length). 1.0 means a fully straight arm.
    Returns None if the arm length is zero.
    """
    arm_length = calculate_distance(shoulder, elbow) + calculate_distance(elbow, wrist)
    if arm_length == 0:
        return None
    return calculate_distance(shoulder, wrist) / arm_length


def calculate_lean_angle(hip, shoulder):
    """
    Angle (degrees) between the hip-to-shoulder line and straight up.
    0 means perfectly upright. In images y gets bigger going DOWN,
    so "up" means a smaller y value.
    """
    dx = shoulder[0] - hip[0]
    dy = shoulder[1] - hip[1]
    return math.degrees(math.atan2(abs(dx), -dy))


# ==========================================
# VIDEO AND POSE DETECTION
# ==========================================

def open_video(path):
    """Return an opened VideoCapture, or None if the file cannot be used."""
    if not os.path.isfile(path):
        return None
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        capture.release()
        return None
    return capture


def create_pose_detector():
    """Load the pretrained pose model and set it up for video."""
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1)    # only one player in the video
    return vision.PoseLandmarker.create_from_options(options)


def detect_pose(detector, frame, timestamp_ms):
    """
    Run pose detection on one frame.
    Returns the list of 33 landmarks, or None if nobody was found.
    """
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV is BGR, MediaPipe wants RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect_for_video(mp_image, timestamp_ms)

    if len(result.pose_landmarks) == 0:
        return None
    return result.pose_landmarks[0]


def get_pixel_point(landmarks, index, width, height):
    """Convert one landmark from 0-1 coordinates to pixel coordinates."""
    return (landmarks[index].x * width, landmarks[index].y * height)


def get_visibility(landmarks, index):
    """Visibility score (0 to 1) of a landmark; 0 if the model gave none."""
    visibility = landmarks[index].visibility
    if visibility is None:
        return 0.0
    return visibility


def measure_frame(landmarks, width, height, hand):
    """
    Calculate all measurements for the shooting arm in one frame.
    hand is "right" or "left". Returns a dictionary, or None if
    the measurements cannot be calculated.
    """
    if hand == "right":
        shoulder_index, elbow_index = RIGHT_SHOULDER, RIGHT_ELBOW
        wrist_index, hip_index = RIGHT_WRIST, RIGHT_HIP
    else:
        shoulder_index, elbow_index = LEFT_SHOULDER, LEFT_ELBOW
        wrist_index, hip_index = LEFT_WRIST, LEFT_HIP

    shoulder = get_pixel_point(landmarks, shoulder_index, width, height)
    elbow = get_pixel_point(landmarks, elbow_index, width, height)
    wrist = get_pixel_point(landmarks, wrist_index, width, height)
    hip = get_pixel_point(landmarks, hip_index, width, height)

    visibility = min(get_visibility(landmarks, shoulder_index),
                     get_visibility(landmarks, elbow_index),
                     get_visibility(landmarks, wrist_index))

    torso_length = calculate_distance(shoulder, hip)
    elbow_angle = calculate_angle(shoulder, elbow, wrist)
    extension_ratio = calculate_extension_ratio(shoulder, elbow, wrist)
    if torso_length == 0 or elbow_angle is None or extension_ratio is None:
        return None

    # How high the wrist is above the shoulder, in torso lengths
    # (dividing by torso length makes it independent of video size)
    wrist_rise = (shoulder[1] - wrist[1]) / torso_length

    measurements = {
        "visibility": round(visibility, 3),
        "elbow_angle": round(elbow_angle, 2),
        "extension_ratio": round(extension_ratio, 3),
        "wrist_rise": round(wrist_rise, 3),
        "lean_angle": round(calculate_lean_angle(hip, shoulder), 2),
        "shoulder_x": round(shoulder[0], 1), "shoulder_y": round(shoulder[1], 1),
        "elbow_x": round(elbow[0], 1), "elbow_y": round(elbow[1], 1),
        "wrist_x": round(wrist[0], 1), "wrist_y": round(wrist[1], 1),
    }
    return measurements


def make_empty_row(frame_number, fps):
    """Make a row for one frame with every column present but empty."""
    row = {}
    for key in ROW_KEYS:
        row[key] = None
    row["frame"] = frame_number
    row["time_s"] = round(frame_number / fps, 3)
    row["detected"] = 0
    return row


def analyze_video(capture, hand):
    """
    Go through the video frame by frame and measure the shooting arm.
    Returns a list (rows) with one dictionary per frame. Frames where the
    arm could not be tracked well have detected = 0.
    """
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = create_pose_detector()
    rows = []
    frame_number = 0

    while True:
        success, frame = capture.read()
        if not success:
            break

        timestamp_ms = int(frame_number * 1000 / fps)
        landmarks = detect_pose(detector, frame, timestamp_ms)
        row = make_empty_row(frame_number, fps)

        if landmarks is not None:
            measurements = measure_frame(landmarks, width, height, hand)
            if measurements is not None and measurements["visibility"] >= MIN_VISIBILITY:
                row.update(measurements)
                row["detected"] = 1

        rows.append(row)
        frame_number += 1

    detector.close()
    return rows


# ==========================================
# SMOOTHING AND SHOT PHASES
# ==========================================

def smooth_values(values, window=3):
    """
    Moving average: replace each value with the average of itself and
    its neighbors. None values are skipped. Reduces jitter in the tracking.
    """
    half = window // 2
    smoothed = []
    for i in range(len(values)):
        if values[i] is None:
            smoothed.append(None)
            continue
        total = 0.0
        count = 0
        for j in range(i - half, i + half + 1):
            if 0 <= j < len(values) and values[j] is not None:
                total += values[j]
                count += 1
        smoothed.append(round(total / count, 3))
    return smoothed


def add_smoothed_columns(rows):
    """Fill in the *_smooth columns of every row."""
    pairs = [("elbow_angle", "elbow_smooth"),
             ("extension_ratio", "extension_smooth"),
             ("wrist_rise", "wrist_rise_smooth"),
             ("lean_angle", "lean_smooth")]

    for raw_key, smooth_key in pairs:
        raw_values = [row[raw_key] for row in rows]
        smooth_list = smooth_values(raw_values, 3)
        for i in range(len(rows)):
            rows[i][smooth_key] = smooth_list[i]


def find_phases(rows):
    """
    Find the key frames of the shot using the smoothed measurements:
      preparation    = first frame where the arm was tracked
      set            = most bent elbow after the ball is brought up
                       (wrist about 70% of the way to its highest point)
      release        = first frame where the elbow is 90% of the way from
                       its set angle to its straightest angle
      follow_through = frame where the elbow is straightest after the lift
      shot_end       = frame where the wrist drops back below the shoulder
    Returns a dictionary of frame numbers, or None if too few good frames.
    """
    detected_frames = []
    for row in rows:
        if row["detected"] == 1:
            detected_frames.append(row["frame"])

    if len(detected_frames) < MIN_DETECTED_FRAMES:
        return None

    first_frame = detected_frames[0]
    last_frame = detected_frames[-1]

    # 1. Peak of the motion: the frame where the wrist is highest
    peak_frame = first_frame
    for frame in detected_frames:
        if rows[frame]["wrist_rise_smooth"] > rows[peak_frame]["wrist_rise_smooth"]:
            peak_frame = frame

    # 2. End of the shot: first frame after the peak where the wrist drops below the shoulder
    shot_end = last_frame
    for frame in detected_frames:
        if frame > peak_frame and rows[frame]["wrist_rise_smooth"] < 0:
            shot_end = frame
            break

    # 3. Lift frame: first frame where the wrist has gone 70% of the way
    #    from its lowest height (before the peak) up to the peak height
    lowest_rise = rows[peak_frame]["wrist_rise_smooth"]
    for frame in detected_frames:
        if frame <= peak_frame and rows[frame]["wrist_rise_smooth"] < lowest_rise:
            lowest_rise = rows[frame]["wrist_rise_smooth"]
    peak_rise = rows[peak_frame]["wrist_rise_smooth"]
    lift_height = lowest_rise + LIFT_FRACTION * (peak_rise - lowest_rise)

    lift_frame = peak_frame
    for frame in detected_frames:
        if rows[frame]["wrist_rise_smooth"] >= lift_height:
            lift_frame = frame
            break

    # 4. Follow-through: the frame with the straightest elbow between the lift and the end of the shot
    follow_frame = lift_frame
    for frame in detected_frames:
        if lift_frame <= frame <= shot_end:
            if rows[frame]["elbow_smooth"] > rows[follow_frame]["elbow_smooth"]:
                follow_frame = frame
    max_extension = rows[follow_frame]["elbow_smooth"]

    # 5. Set point: the most bent elbow between the lift and the peak
    set_frame = lift_frame
    for frame in detected_frames:
        if lift_frame <= frame <= peak_frame:
            if rows[frame]["elbow_smooth"] < rows[set_frame]["elbow_smooth"]:
                set_frame = frame

    # 6. Release: first frame (after the set point) where the elbow is nearly fully extended
    set_angle = rows[set_frame]["elbow_smooth"]
    target_angle = set_angle + RELEASE_FRACTION * (max_extension - set_angle)
    release_frame = follow_frame
    for frame in detected_frames:
        if frame >= set_frame and rows[frame]["elbow_smooth"] >= target_angle:
            release_frame = frame
            break

    return {"preparation": first_frame, "set": set_frame, "release": release_frame,
            "follow_through": follow_frame, "shot_end": shot_end}


def add_phase_labels(rows, phases):
    """Write the name of the shot phase into every row."""
    for row in rows:
        frame = row["frame"]
        if frame < phases["set"]:
            row["phase"] = "Preparation"
        elif frame == phases["set"]:
            row["phase"] = "Set point"
        elif frame < phases["release"]:
            row["phase"] = "Upward movement"
        elif frame == phases["release"]:
            row["phase"] = "Release"
        elif frame <= phases["shot_end"]:
            row["phase"] = "Follow-through"
        else:
            row["phase"] = "Arm lowered"


# ==========================================
# REFERENCE RANGES AND EVALUATION
# ==========================================

def load_reference_ranges(filename):
    """
    Read the reference ranges from a CSV file.
    Returns a dictionary {measurement name: {min, max, source}},
    or None if the file is missing or badly formatted.
    """
    if not os.path.isfile(filename):
        return None

    try:
        table = read_csv(filename)
        ranges = {}
        for row in table:
            ranges[row["measurement"]] = {
                "min": float(row["min"]),
                "max": float(row["max"]),
                "source": row["source"],
            }
    except (KeyError, ValueError):
        return None

    if len(ranges) == 0:
        return None
    return ranges


def collect_measurements(rows, phases):
    """Pull the numbers we will evaluate out of the per-frame rows."""
    values = {}
    values["elbow_angle_set"] = rows[phases["set"]]["elbow_smooth"]
    values["elbow_angle_release"] = rows[phases["release"]]["elbow_smooth"]
    values["extension_ratio_release"] = rows[phases["release"]]["extension_smooth"]

    max_lean = 0.0
    for frame in range(phases["set"], phases["follow_through"] + 1):
        lean = rows[frame]["lean_smooth"]
        if lean is not None and lean > max_lean:
            max_lean = lean
    values["lean_angle_max"] = round(max_lean, 2)
    return values


def evaluate_form(values, ranges):
    """
    Compare each measurement with its reference range.
    Returns a list of dictionaries (one per measurement) with a status
    of "Within range", "Below range", or "Above range" and a message.
    """
    findings = []
    for name in values:
        if name not in ranges:
            continue

        low = ranges[name]["min"]
        high = ranges[name]["max"]
        value = values[name]
        label = MEASUREMENT_LABELS[name]

        if value < low:
            status = "Below range"
            message = label + " is below the reference range. " + FEEDBACK_TIPS[name]
        elif value > high:
            status = "Above range"
            message = label + " is above the reference range. " + FEEDBACK_TIPS[name]
        else:
            status = "Within range"
            message = "Within range"

        findings.append({"name": name, "label": label, "value": value,
                         "min": low, "max": high, "status": status,
                         "message": message, "source": ranges[name]["source"]})
    return findings


# ==========================================
# REPORT TEXT
# ==========================================

def format_value(name, value):
    """Text for a measurement with its unit."""
    if MEASUREMENT_UNITS[name] == "":
        return str(round(value, 2))
    return str(round(value, 1)) + " " + MEASUREMENT_UNITS[name]


def find_finding(findings, name):
    """Return the finding dictionary for one measurement (or None)."""
    for finding in findings:
        if finding["name"] == name:
            return finding
    return None


def build_report(video_name, hand, rows, phases, findings):
    """Build the full text report as one string."""
    detected_count = 0
    for row in rows:
        if row["detected"] == 1:
            detected_count += 1

    lines = []
    lines.append("BASKETBALL SHOOTING ANALYSIS")
    lines.append("")
    lines.append("Shooting Hand: " + hand.capitalize())
    lines.append("Video: " + video_name)
    lines.append("Frames with the shooting arm tracked: " + str(detected_count)
                 + " of " + str(len(rows)))

    lines.append("")
    lines.append("MECHANICS ANALYSIS")
    lines.append("Elbow Angle:")
    phase_names = [("Preparation", "preparation"), ("Set point", "set"),
                   ("Release", "release"), ("Follow-through", "follow_through")]
    for title, key in phase_names:
        angle = rows[phases[key]]["elbow_smooth"]
        lines.append("- " + title + ": " + str(round(angle, 1)) + " degrees")

    extension = find_finding(findings, "extension_ratio_release")
    if extension is not None:
        lines.append("")
        lines.append("Arm Extension:")
        lines.append("- Status: " + extension["status"])
        lines.append("- Observation: " + extension["message"])

    lean = find_finding(findings, "lean_angle_max")
    if lean is not None:
        lines.append("")
        lines.append("Upper-Body Alignment:")
        lines.append("- Status: " + lean["status"])
        lines.append("- Observation: " + lean["message"])

    lines.append("")
    lines.append("COMPARISON WITH REFERENCE RANGES")
    for finding in findings:
        lines.append("- " + finding["label"] + ": "
                     + format_value(finding["name"], finding["value"])
                     + " (reference " + str(finding["min"]) + " to " + str(finding["max"])
                     + ", source: " + finding["source"] + ")")

    lines.append("")
    lines.append("OVERALL FEEDBACK")
    number = 1
    for finding in findings:
        if finding["status"] != "Within range":
            lines.append(str(number) + ". " + finding["message"])
            number += 1
    if number == 1:
        lines.append("All measured values are inside the reference ranges.")

    return "\n".join(lines)