"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Stage 3 test program for the Basketball Shooting Motion Coach.
    Reads a recorded video, uses MediaPipe pose estimation to find
    body landmarks in every frame, and draws a skeleton on the video.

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
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "pose_landmarker_full.task"

# Landmark numbers used by the MediaPipe pose model (it has 33 in total)
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

JOINTS = [NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
          LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP,
          LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE]

# Pairs of landmarks that get a line drawn between them
CONNECTIONS = [
    (LEFT_SHOULDER, RIGHT_SHOULDER), (LEFT_HIP, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_HIP, LEFT_KNEE), (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE), (RIGHT_KNEE, RIGHT_ANKLE),
]


def get_video_capture():
    """Keep asking for a video path until OpenCV can open it."""
    while True:
        path = input("Enter the path to your video (example: videos/shot1.mp4): ")
        path = path.strip().strip('"')

        if not os.path.isfile(path):
            print("Error: that file does not exist. Please try again.")
            continue

        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            print("Error: that file could not be opened as a video. Please try again.")
            capture.release()
            continue

        return path, capture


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
    return result.pose_landmarks[0]    # first (and only) person


def draw_skeleton(frame, landmarks):
    """Draw lines between connected joints and dots on each joint."""
    height, width = frame.shape[:2]

    for start, end in CONNECTIONS:
        x1 = int(landmarks[start].x * width)    # normalized (0-1) -> pixels
        y1 = int(landmarks[start].y * height)
        x2 = int(landmarks[end].x * width)
        y2 = int(landmarks[end].y * height)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

    for joint in JOINTS:
        x = int(landmarks[joint].x * width)
        y = int(landmarks[joint].y * height)
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


def main():
    # Error check: make sure the model file is in the project folder
    if not os.path.isfile(MODEL_PATH):
        print("Error: cannot find", MODEL_PATH, "in the project folder.")
        return

    path, capture = get_video_capture()
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30

    detector = create_pose_detector()
    frame_number = 0
    detected_count = 0

    while True:
        success, frame = capture.read()
        if not success:
            break

        timestamp_ms = int(frame_number * 1000 / fps)
        landmarks = detect_pose(detector, frame, timestamp_ms)

        if landmarks is not None:
            detected_count += 1
            draw_skeleton(frame, landmarks)
            if detected_count == 1:
                wrist = landmarks[RIGHT_WRIST]
                print("First detection, right wrist (x, y, visibility):",
                      round(wrist.x, 3), round(wrist.y, 3), round(wrist.visibility, 3))

        cv2.putText(frame, "Frame " + str(frame_number), (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Pose check (press q to quit)", frame)

        if cv2.waitKey(50) & 0xFF == ord("q"):
            break
        frame_number += 1

    capture.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Frames processed:", frame_number)
    print("Frames with a person detected:", detected_count)


main()