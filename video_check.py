"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Stage 2 test program for the Basketball Shooting Motion Coach.
    Asks the user for a video file, checks that it can be opened,
    prints basic information about the video, and plays it frame
    by frame in a window.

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


def get_video_capture():
    """
    Keep asking the user for a video path until OpenCV can open it.
    Prints an error message (without quitting) when the input is bad.
    Returns the path and the opened VideoCapture object.
    """
    while True:
        # strip() removes spaces; strip('"') removes quotes from "Copy as path"
        path = input("Enter the path to your video (example: videos/shot1.mp4): ")
        path = path.strip().strip('"')

        # Error check 1: does the file exist?
        if not os.path.isfile(path):
            print("Error: that file does not exist. Please try again.")
            continue

        capture = cv2.VideoCapture(path)

        # Error check 2: can OpenCV open it as a video?
        if not capture.isOpened():
            print("Error: that file could not be opened as a video. Please try again.")
            capture.release()
            continue

        return path, capture


def print_video_info(capture):
    """Print the width, height, frame rate, and length of the video."""
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    print("Width x Height:", width, "x", height)
    print("Frames per second:", fps)
    print("Frame count reported by file:", total_frames)
    if fps > 0:
        print("Approximate length (seconds):", round(total_frames / fps, 2))
    return fps


def play_video(capture, fps):
    """
    Read the video one frame at a time and show it.
    Press q in the video window to stop early.
    Returns how many frames were actually read.
    """
    frames_read = 0

    # Wait time between frames in milliseconds (default 30 fps if unknown)
    delay = int(1000 / fps) if fps > 0 else 33

    while True:
        success, frame = capture.read()   # success is False at the end of the video
        if not success:
            break

        frames_read += 1

        # Write the frame number onto the picture
        cv2.putText(frame, "Frame " + str(frames_read), (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Video check (press q to quit)", frame)

        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
    return frames_read


def main():
    path, capture = get_video_capture()
    print("Opened:", path)
    fps = print_video_info(capture)
    frames_read = play_video(capture, fps)
    capture.release()
    print("Frames actually read:", frames_read)


main()