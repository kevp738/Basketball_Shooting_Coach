"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Visualization functions for the Basketball Shooting Motion Coach.
        make_report_figure    - Matplotlib figure with two graphs of the shot
                                (elbow angle, and arm extension with wrist height)
        write_annotated_video - writes a copy of the video with the shooting
                                arm, elbow angle, shot phase, and feedback
                                drawn on every frame
        play_video            - plays a video file in a window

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

import cv2
import matplotlib.pyplot as plt

from analysis import find_finding, format_value

# Colors are in BGR order because OpenCV uses Blue-Green-Red
COLOR_GREEN = (0, 200, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)

# Which color to draw the arm in for each shot phase
PHASE_COLORS = {
    "Preparation": (255, 200, 0),
    "Set point": (0, 255, 255),
    "Upward movement": (255, 200, 0),
    "Release": (0, 140, 255),
    "Follow-through": (0, 200, 0),
    "Arm lowered": (180, 180, 180),
}


def make_report_figure(rows, phases):
    """
    Build a Matplotlib figure with two graphs:
      top    - elbow angle versus frame, with the shot phases marked
      bottom - arm straightness and wrist height versus frame
    Returns the figure (the caller saves or shows it).
    """
    frames = []
    elbow = []
    straightness = []
    wrist_height = []
    for row in rows:
        if row["detected"] == 1:
            frames.append(row["frame"])
            elbow.append(row["elbow_smooth"])
            straightness.append(row["extension_smooth"])
            wrist_height.append(row["wrist_rise_smooth"])

    figure, (axis_top, axis_bottom) = plt.subplots(2, 1, figsize=(10, 7))

    # ---- Top graph: elbow angle with phase lines ----
    axis_top.plot(frames, elbow, color="tab:blue", label="Elbow angle")
    phase_lines = [("Set point", "set", "gold"), ("Release", "release", "tab:red"),
                   ("Follow-through", "follow_through", "tab:green")]
    for title, key, color in phase_lines:
        axis_top.axvline(phases[key], color=color, linestyle="--", label=title)
    axis_top.set_title("Elbow angle during the shot")
    axis_top.set_xlabel("Video frame")
    axis_top.set_ylabel("Angle (degrees)")
    axis_top.legend(loc="lower right", fontsize=8)
    axis_top.grid(True, alpha=0.3)

    # ---- Bottom graph: arm straightness and wrist height ----
    axis_bottom.plot(frames, straightness, color="tab:purple", label="Arm straightness (1 = straight)")
    axis_bottom.plot(frames, wrist_height, color="tab:orange", label="Wrist height above shoulder")
    axis_bottom.axvline(phases["release"], color="tab:red", linestyle="--")
    axis_bottom.set_title("Arm extension and wrist height")
    axis_bottom.set_xlabel("Video frame")
    axis_bottom.set_ylabel("Ratio (torso lengths)")
    axis_bottom.legend(loc="lower right", fontsize=8)
    axis_bottom.grid(True, alpha=0.3)

    figure.tight_layout()
    return figure


def draw_arm(frame, row, color):
    """Draw the shoulder-elbow-wrist lines and dots on one frame."""
    shoulder = (int(row["shoulder_x"]), int(row["shoulder_y"]))
    elbow = (int(row["elbow_x"]), int(row["elbow_y"]))
    wrist = (int(row["wrist_x"]), int(row["wrist_y"]))

    cv2.line(frame, shoulder, elbow, color, 4)
    cv2.line(frame, elbow, wrist, color, 4)
    for point in (shoulder, elbow, wrist):
        cv2.circle(frame, point, 7, COLOR_WHITE, -1)
        cv2.circle(frame, point, 7, (0, 0, 0), 1)

    # Elbow angle written beside the elbow (the font cannot draw a degree sign)
    angle_text = str(int(round(row["elbow_smooth"]))) + " deg"
    cv2.putText(frame, angle_text, (elbow[0] + 12, elbow[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_YELLOW, 2)


def write_annotated_video(video_path, rows, phases, findings, output_path):
    """
    Copy the video to output_path with the analysis drawn on each frame.
    Uses the measurements already stored in rows (the pose model is not run again).
    Returns True if the video was written, False if it could not be.
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return False

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        capture.release()
        return False

    frame_number = 0
    while frame_number < len(rows):
        success, frame = capture.read()
        if not success:
            break

        row = rows[frame_number]
        color = PHASE_COLORS.get(row["phase"], COLOR_WHITE)
        if row["detected"] == 1:
            draw_arm(frame, row, color)

        # Top-left: frame number and shot phase
        cv2.putText(frame, "Frame " + str(frame_number) + "  " + str(row["phase"]),
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        # Bottom-left: feedback for the most recent key phase
        finding = None
        if frame_number >= phases["release"]:
            finding = find_finding(findings, "elbow_angle_release")
            prefix = "Release elbow: "
        elif frame_number >= phases["set"]:
            finding = find_finding(findings, "elbow_angle_set")
            prefix = "Set point elbow: "

        if finding is not None:
            if finding["status"] == "Within range":
                text_color = COLOR_GREEN
            else:
                text_color = COLOR_RED
            text = prefix + format_value(finding["name"], finding["value"]) + " - " + finding["status"]
            cv2.putText(frame, text, (20, height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)

        writer.write(frame)
        frame_number += 1

    capture.release()
    writer.release()
    return True


def play_video(path):
    """Play a video file in a window. Press q to close it."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        return

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    delay = int(1000 / fps)

    while True:
        success, frame = capture.read()
        if not success:
            break
        cv2.imshow("Annotated video (press q to close)", frame)
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()