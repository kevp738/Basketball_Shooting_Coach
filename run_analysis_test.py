"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Console test program for Stages 5, 6, and 7 of the Basketball Shooting
    Motion Coach. Asks for a video and the shooting hand, measures the
    shooting arm in every frame, finds the shot phases, compares the
    measurements with the reference ranges, prints a report, saves a CSV
    file, a text report, a graph image, and an annotated video in the
    outputs folder, and then shows the annotated video and the graphs.
    (The GUI will replace this program later.)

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

PRINT_TABLE = False     # change to True to print a table of every 3rd frame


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


def print_frame_table(rows):
    """Print every 3rd frame so the numbers can be checked by eye."""
    print("frame detected elbow ext_ratio wrist_rise lean phase")
    for row in rows:
        if row["frame"] % 3 == 0:
            print(row["frame"], row["detected"], row["elbow_smooth"],
                  row["extension_smooth"], row["wrist_rise_smooth"],
                  row["lean_smooth"], row["phase"])


def main():
    path, capture = get_video_capture()
    hand = get_shooting_hand()

    print("Analyzing video... this may take a moment.")
    rows, info = analyze_video(capture, hand)
    capture.release()

    add_smoothed_columns(rows)
    phases = find_phases(rows)
    if phases is None:
        print("Error: the shooting arm was tracked in too few frames to analyze.")
        print("Try a video where the player's whole body and shooting arm are clearly visible.")
        return

    add_phase_labels(rows, phases)
    if PRINT_TABLE:
        print_frame_table(rows)

    ranges = load_reference_ranges("reference_ranges.csv")
    if ranges is None:
        print("Error: reference_ranges.csv is missing or badly formatted.")
        return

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
    figure = plt.figure(figsize=(11, 9))
    make_report_figure(figure, rows, phases, findings)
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