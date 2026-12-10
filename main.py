"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Main program for the Basketball Shooting Motion Coach.
    Asks the user for a recorded basketball shooting video and the
    shooting hand, finds the shooter's arm in every frame with MediaPipe
    pose estimation, measures the elbow angle, arm straightness, and
    torso lean, finds the shot phases (set point, release, follow-through),
    and compares the measurements with reference ranges from a CSV file.
    It prints a report and saves a CSV file of all measurements, a text
    report, a graph image, and an annotated video in the outputs folder.
    Then it plays the annotated video and shows the graphs.

    Key components:
        get_video_capture / get_shooting_hand - input with error checking
        analysis.py      - measuring, finding shot phases, feedback, report
        visualization.py - graphs and annotated video
        image_tools.py   - CSV reading and writing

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
import matplotlib.pyplot as plt
from image_tools import write_csv
from analysis import (open_video, analyze_video, add_smoothed_columns,
                      find_phases, add_phase_labels, load_reference_ranges,
                      collect_measurements, evaluate_form, build_report)
from visualization import make_report_figure, write_annotated_video, play_video

REFERENCE_FILE = "reference_ranges.csv"


def get_video_capture():
    """Keep asking for a video path until it can be opened."""
    while True:
        path = input("Enter the path to your video (example: videos/shot1.mp4): ")
        path = path.strip().strip('"')

        capture = open_video(path)
        if capture is None:
            print("Error: that file does not exist or is not a readable video. Please try again.")
            continue
        return path, capture


def get_shooting_hand():
    """Keep asking until the user types right or left."""
    while True:
        answer = input("Which hand does the player shoot with? (right/left): ")
        answer = answer.strip().lower()
        if answer == "right" or answer == "left":
            return answer
        print("Error: please type exactly 'right' or 'left'.")


def main():
    ranges = load_reference_ranges(REFERENCE_FILE)
    if ranges is None:
        print("Error: reference_ranges.csv is missing or badly formatted.")
        return

    # Keep asking for a video until the shooting arm is tracked in enough frames
    while True:
        path, capture = get_video_capture()
        hand = get_shooting_hand()

        print("Analyzing video... this may take a moment.")
        rows = analyze_video(capture, hand)
        capture.release()

        add_smoothed_columns(rows)
        phases = find_phases(rows)
        if phases is None:
            print("Error: the shooting arm was tracked in too few frames.")
            print("Please try a video where the whole body is clearly visible.")
        else:
            break

    add_phase_labels(rows, phases)
    values = collect_measurements(rows, phases)
    findings = evaluate_form(values, ranges)
    report = build_report(os.path.basename(path), hand, rows, phases, findings)

    print()
    print(report)

    # Save the CSV and the text report
    os.makedirs("outputs", exist_ok=True)
    write_csv("outputs/shooting_analysis.csv", rows)
    with open("outputs/shooting_report.txt", "w", encoding="utf-8") as report_file:
        report_file.write(report)

    # Save the graphs as an image
    figure = make_report_figure(rows, phases)
    figure.savefig("outputs/shooting_graphs.png", dpi=120)

    # Save the annotated video
    video_saved = write_annotated_video(path, rows, phases, findings,
                                        "outputs/annotated_video.mp4")
    print()
    print("Saved outputs/shooting_analysis.csv, outputs/shooting_report.txt,")
    print("      and outputs/shooting_graphs.png")
    if video_saved:
        print("Saved outputs/annotated_video.mp4 - playing it now (press q to close).")
        play_video("outputs/annotated_video.mp4")
    else:
        print("Error: the annotated video could not be written.")

    print("Showing the graphs - close the graph window to finish.")
    plt.show()


main()