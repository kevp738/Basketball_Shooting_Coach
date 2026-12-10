"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Main program (GUI) for the Basketball Shooting Motion Coach.
    The user chooses a recorded shooting video and the shooting hand,
    then presses Analyze. The program finds the shooter's arm in every
    frame with MediaPipe pose estimation, measures the elbow angle, arm
    straightness, and torso lean, finds the shot phases (set point,
    release, follow-through), compares the measurements with reference
    ranges, and shows a video viewer, a written report, graphs, and a
    reference-range table. The user can correct the set point and
    release frames by hand and export the results.

    Key components:
        choose_video / run_analysis   - input and the analysis steps
        show_frame / toggle_play      - video viewer with phase overlay
        apply_phases / apply_manual_phases - update every result display
        save_* functions              - export CSV, report, graph, video
    Functions from analysis.py, visualization.py, and image_tools.py
    do the measuring, drawing, and file work.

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
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import cv2
from PIL import Image, ImageTk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from image_tools import resize_image, write_csv
from analysis import (MODEL_PATH, open_video, analyze_video, add_smoothed_columns,
                      find_phases, add_phase_labels, load_reference_ranges,
                      collect_measurements, evaluate_form, build_report, format_value)
from visualization import make_report_figure, write_annotated_video, draw_arm, PHASE_COLORS

PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))
REFERENCE_FILE = os.path.join(PROJECT_FOLDER, "reference_ranges.csv")
DISPLAY_WIDTH = 600     # width of the video picture in the window (pixels)

# One dictionary remembers everything the program is working with
state = {
    "path": None,           # path of the chosen video
    "capture": None,        # the opened video
    "rows": None,           # one dictionary of measurements per frame
    "info": None,           # fps, width, height of the video
    "hand": "right",        # hand used in the last analysis
    "auto_phases": None,    # phases found automatically
    "phases": None,         # phases currently in use (may be corrected by hand)
    "findings": None,       # comparison with the reference ranges
    "report": "",           # report text
    "ranges": None,         # reference ranges from the CSV file
    "playing": False,       # True while the video is playing
    "photo": None,          # keeps the displayed picture alive
}

# One dictionary holds the window's widgets so every function can reach them
widgets = {}


# ==========================================
# VIDEO VIEWER
# ==========================================

def display_frame(frame):
    """Shrink a frame to fit the window and show it."""
    height, width = frame.shape[:2]
    new_height = int(DISPLAY_WIDTH * height / width)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # resize_image (from my earlier assignment) works on values between 0 and 1
    small = resize_image(rgb_frame / 255.0, DISPLAY_WIDTH, new_height)
    picture = Image.fromarray(np.uint8(np.round(small * 255)))

    photo = ImageTk.PhotoImage(picture)
    widgets["video_label"].configure(image=photo, text="")
    state["photo"] = photo      # without this, Tkinter forgets the picture


def show_frame(index):
    """Show one video frame, with the arm and shot phase drawn on it if analyzed."""
    capture = state["capture"]
    if capture is None:
        return

    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    success, frame = capture.read()
    if not success:
        return

    rows = state["rows"]
    if rows is not None and index < len(rows):
        row = rows[index]
        color = PHASE_COLORS.get(row["phase"], (255, 200, 0))
        if row["detected"] == 1:
            draw_arm(frame, row, color)
        cv2.putText(frame, "Frame " + str(index) + "  " + str(row["phase"]),
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    display_frame(frame)


def on_frame_slider(value):
    """Called when the frame slider moves."""
    show_frame(int(float(value)))


def on_phase_slider(value):
    """Called when a phase slider moves: preview that frame."""
    show_frame(int(float(value)))


def play_step():
    """Advance the video by one frame, then schedule the next step."""
    if not state["playing"]:
        return

    scale = widgets["frame_scale"]
    current = int(scale.get())
    last = int(float(scale.cget("to")))
    if current >= last:
        state["playing"] = False
        widgets["play_button"].configure(text="Play")
        return

    scale.set(current + 1)      # moving the slider also shows the new frame

    fps = 30.0
    if state["info"] is not None:
        fps = state["info"]["fps"]
    widgets["root"].after(int(1000 / fps), play_step)


def toggle_play():
    """Start or pause the video."""
    if state["capture"] is None:
        messagebox.showwarning("No video", "Please choose a video first (Step 1).")
        return

    state["playing"] = not state["playing"]
    if state["playing"]:
        widgets["play_button"].configure(text="Pause")
        play_step()
    else:
        widgets["play_button"].configure(text="Play")


# ==========================================
# CHOOSING A VIDEO AND RUNNING THE ANALYSIS
# ==========================================

def choose_video():
    """Let the user pick a video file and show its first frame."""
    path = filedialog.askopenfilename(
        title="Choose a basketball shooting video",
        filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv"), ("All files", "*.*")])
    if path == "":
        return      # the user pressed Cancel

    # Error check: the file must be a video OpenCV can open
    capture = open_video(path)
    if capture is None:
        messagebox.showerror("Video problem",
                             "That file could not be opened as a video.\n"
                             "Please choose a different file.")
        return

    state["playing"] = False
    widgets["play_button"].configure(text="Play")
    if state["capture"] is not None:
        state["capture"].release()

    state["capture"] = capture
    state["path"] = path
    state["rows"] = None
    state["info"] = None
    state["phases"] = None
    clear_results()

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    widgets["frame_scale"].configure(from_=0, to=max(total_frames - 1, 0))
    widgets["frame_scale"].set(0)
    widgets["video_name"].configure(text=os.path.basename(path))
    widgets["status"].configure(text="Video loaded. Choose the hand, then press Analyze.")
    widgets["progress"]["value"] = 0
    show_frame(0)


def ask_for_reference_ranges():
    """
    Load the reference ranges. If the file is missing or badly formatted,
    show an error and let the user pick another file (repeats until it works
    or the user cancels). Returns the ranges, or None.
    """
    ranges = load_reference_ranges(REFERENCE_FILE)
    while ranges is None:
        messagebox.showerror("Reference ranges",
                             "reference_ranges.csv is missing or badly formatted.\n"
                             "Please choose a valid reference ranges CSV file.")
        path = filedialog.askopenfilename(title="Choose a reference ranges CSV file",
                                          filetypes=[("CSV files", "*.csv")])
        if path == "":
            return None
        ranges = load_reference_ranges(path)
    return ranges


def update_progress(frames_done, total_frames):
    """Called by analyze_video after each frame to move the progress bar."""
    widgets["progress"]["maximum"] = max(total_frames, 1)
    widgets["progress"]["value"] = frames_done
    widgets["root"].update()    # lets the window redraw while the analysis runs


def run_analysis():
    """Measure the whole video, find the shot phases, and show the results."""
    # Error check: a video must be chosen first
    if state["capture"] is None:
        messagebox.showwarning("No video", "Please choose a video first (Step 1).")
        return

    # Error check: the pose model file must be in the project folder
    if not os.path.isfile(MODEL_PATH):
        messagebox.showerror("Model file missing",
                             "Could not find " + MODEL_PATH + ".\n"
                             "Put it in the same folder as gui.py and try again.")
        return

    # Error check: the reference ranges must load
    if state["ranges"] is None:
        state["ranges"] = ask_for_reference_ranges()
        if state["ranges"] is None:
            return

    state["playing"] = False
    widgets["play_button"].configure(text="Play")
    state["hand"] = widgets["hand_var"].get()
    widgets["analyze_button"].configure(state="disabled")
    widgets["status"].configure(text="Analyzing... please wait.")
    widgets["progress"]["value"] = 0

    state["capture"].set(cv2.CAP_PROP_POS_FRAMES, 0)
    try:
        rows, info = analyze_video(state["capture"], state["hand"], update_progress)
    except Exception as error:
        widgets["analyze_button"].configure(state="normal")
        widgets["status"].configure(text="The analysis failed.")
        messagebox.showerror("Analysis problem", "The analysis could not finish:\n" + str(error))
        return
    widgets["analyze_button"].configure(state="normal")

    add_smoothed_columns(rows)
    phases = find_phases(rows)

    # Error check: the arm must be tracked in enough frames
    if phases is None:
        widgets["status"].configure(text="Too few frames with the shooting arm tracked.")
        messagebox.showwarning("Not enough data",
                               "The shooting arm was tracked in too few frames.\n"
                               "Try a video where the whole body and shooting arm are clearly visible,\n"
                               "or check that the correct shooting hand is selected.")
        return

    state["rows"] = rows
    state["info"] = info
    state["auto_phases"] = dict(phases)

    # Set up the sliders for this video
    last_frame = len(rows) - 1
    widgets["frame_scale"].configure(from_=0, to=last_frame)
    widgets["set_scale"].configure(from_=0, to=last_frame)
    widgets["release_scale"].configure(from_=0, to=last_frame)

    apply_phases(phases)
    widgets["set_scale"].set(phases["set"])
    widgets["release_scale"].set(phases["release"])
    widgets["frame_scale"].set(phases["release"])
    widgets["status"].configure(text="Done. Press Play or drag the slider to review the shot.")


# ==========================================
# SHOWING THE RESULTS
# ==========================================

def clear_results():
    """Empty the report, graph, and table (used when a new video is chosen)."""
    set_report_text("Choose a video, pick the shooting hand, and press Analyze Shot.")
    widgets["figure"].clear()
    widgets["canvas"].draw()
    for item in widgets["table"].get_children():
        widgets["table"].delete(item)


def set_report_text(text):
    """Put text into the (read-only) report box."""
    box = widgets["report_text"]
    box.configure(state="normal")
    box.delete("1.0", "end")
    box.insert("1.0", text)
    box.configure(state="disabled")


def show_table(findings):
    """Fill the reference-range table, one row per measurement."""
    table = widgets["table"]
    for item in table.get_children():
        table.delete(item)

    for finding in findings:
        reference = str(finding["min"]) + " to " + str(finding["max"])
        if finding["status"] == "Within range":
            tag = "good"
        else:
            tag = "bad"
        table.insert("", "end", tags=(tag,),
                     values=(finding["label"],
                             format_value(finding["name"], finding["value"]),
                             reference, finding["status"], finding["source_type"]))


def apply_phases(phases):
    """Recalculate and redraw every result for the given shot phases."""
    rows = state["rows"]
    add_phase_labels(rows, phases)
    values = collect_measurements(rows, phases)
    findings = evaluate_form(values, state["ranges"])
    report = build_report(os.path.basename(state["path"]), state["hand"],
                          rows, phases, findings)

    state["phases"] = phases
    state["findings"] = findings
    state["report"] = report

    set_report_text(report)
    show_table(findings)

    figure = widgets["figure"]
    figure.clear()
    make_report_figure(figure, rows, phases, findings)
    widgets["canvas"].draw()

    show_frame(int(widgets["frame_scale"].get()))


def nearest_detected_frame(rows, frame):
    """Return the tracked frame closest to the requested frame number."""
    best = None
    for row in rows:
        if row["detected"] == 1:
            if best is None or abs(row["frame"] - frame) < abs(best - frame):
                best = row["frame"]
    return best


def apply_manual_phases():
    """Use the frames chosen with the phase sliders instead of the automatic ones."""
    rows = state["rows"]
    if rows is None:
        messagebox.showwarning("Nothing to adjust", "Analyze a video first (Step 3).")
        return

    set_frame = nearest_detected_frame(rows, int(widgets["set_scale"].get()))
    release_frame = nearest_detected_frame(rows, int(widgets["release_scale"].get()))

    # Error check: the set point has to come before the release
    if set_frame >= release_frame:
        messagebox.showwarning("Check the phases",
                               "The set point must come before the release.\n"
                               "Please move the sliders and press Apply again.")
        return

    phases = find_phases(rows, release_override=release_frame)
    phases["set"] = set_frame
    apply_phases(phases)
    widgets["status"].configure(text="Phases updated by hand.")


def reset_phases():
    """Go back to the automatically detected phases."""
    if state["auto_phases"] is None:
        messagebox.showwarning("Nothing to reset", "Analyze a video first (Step 3).")
        return

    phases = dict(state["auto_phases"])
    widgets["set_scale"].set(phases["set"])
    widgets["release_scale"].set(phases["release"])
    apply_phases(phases)
    widgets["status"].configure(text="Phases reset to the automatic values.")


# ==========================================
# EXPORTING RESULTS
# ==========================================

def have_results():
    """True if an analysis has been done; otherwise show a message."""
    if state["rows"] is None:
        messagebox.showwarning("No results yet", "Analyze a video first (Step 3).")
        return False
    return True


def ask_save_path(default_name, extension, type_name):
    """Ask where to save a file. Returns "" if the user cancels."""
    return filedialog.asksaveasfilename(
        initialfile=default_name, defaultextension=extension,
        filetypes=[(type_name, "*" + extension)])


def save_csv():
    """Save the per-frame measurements as a CSV file."""
    if not have_results():
        return
    path = ask_save_path("shooting_analysis.csv", ".csv", "CSV files")
    if path == "":
        return
    try:
        write_csv(path, state["rows"])
    except PermissionError:
        messagebox.showerror("Could not save",
                             "The file could not be written. If it is open in Excel, close it and try again.")
        return
    messagebox.showinfo("Saved", "Saved " + path)


def save_report():
    """Save the written report as a text file."""
    if not have_results():
        return
    path = ask_save_path("shooting_report.txt", ".txt", "Text files")
    if path == "":
        return
    try:
        with open(path, "w", encoding="utf-8") as report_file:
            report_file.write(state["report"])
    except PermissionError:
        messagebox.showerror("Could not save", "The file could not be written. Try another name.")
        return
    messagebox.showinfo("Saved", "Saved " + path)


def save_graphs():
    """Save the graphs as a PNG picture."""
    if not have_results():
        return
    path = ask_save_path("shooting_graphs.png", ".png", "PNG pictures")
    if path == "":
        return
    try:
        widgets["figure"].savefig(path, dpi=120)
    except PermissionError:
        messagebox.showerror("Could not save", "The file could not be written. Try another name.")
        return
    messagebox.showinfo("Saved", "Saved " + path)


def save_video():
    """Save a copy of the video with the analysis drawn on it."""
    if not have_results():
        return
    path = ask_save_path("annotated_video.mp4", ".mp4", "MP4 videos")
    if path == "":
        return

    widgets["status"].configure(text="Writing the annotated video...")
    widgets["root"].update()
    saved = write_annotated_video(state["path"], state["rows"], state["phases"],
                                  state["findings"], path)
    if saved:
        widgets["status"].configure(text="Annotated video saved.")
        messagebox.showinfo("Saved", "Saved " + path)
    else:
        widgets["status"].configure(text="The annotated video could not be saved.")
        messagebox.showerror("Could not save",
                             "The annotated video could not be written. Try a different file name.")


# ==========================================
# BUILDING THE WINDOW
# ==========================================

def build_control_panel(root):
    """Left column: the numbered steps."""
    panel = ttk.Frame(root, padding=8)
    panel.grid(row=1, column=0, sticky="ns")

    step1 = ttk.LabelFrame(panel, text="1. Choose a video", padding=6)
    step1.pack(fill="x", pady=4)
    ttk.Button(step1, text="Browse...", command=choose_video).pack(fill="x")
    widgets["video_name"] = ttk.Label(step1, text="No video chosen", wraplength=220)
    widgets["video_name"].pack(anchor="w", pady=(4, 0))

    step2 = ttk.LabelFrame(panel, text="2. Shooting hand", padding=6)
    step2.pack(fill="x", pady=4)
    widgets["hand_var"] = tk.StringVar(value="right")
    ttk.Radiobutton(step2, text="Right hand", variable=widgets["hand_var"],
                    value="right").pack(anchor="w")
    ttk.Radiobutton(step2, text="Left hand", variable=widgets["hand_var"],
                    value="left").pack(anchor="w")

    step3 = ttk.LabelFrame(panel, text="3. Analyze", padding=6)
    step3.pack(fill="x", pady=4)
    widgets["analyze_button"] = ttk.Button(step3, text="Analyze Shot", command=run_analysis)
    widgets["analyze_button"].pack(fill="x")
    widgets["progress"] = ttk.Progressbar(step3, mode="determinate")
    widgets["progress"].pack(fill="x", pady=4)
    widgets["status"] = ttk.Label(step3, text="Waiting for a video.", wraplength=220)
    widgets["status"].pack(anchor="w")

    step4 = ttk.LabelFrame(panel, text="4. Fine-tune phases (optional)", padding=6)
    step4.pack(fill="x", pady=4)
    ttk.Label(step4, text="Drag a slider to preview that frame, then press Apply.",
              wraplength=220).pack(anchor="w")
    widgets["set_scale"] = tk.Scale(step4, from_=0, to=1, orient="horizontal",
                                    label="Set point frame", command=on_phase_slider)
    widgets["set_scale"].pack(fill="x")
    widgets["release_scale"] = tk.Scale(step4, from_=0, to=1, orient="horizontal",
                                        label="Release frame", command=on_phase_slider)
    widgets["release_scale"].pack(fill="x")
    ttk.Button(step4, text="Apply", command=apply_manual_phases).pack(fill="x", pady=(4, 0))
    ttk.Button(step4, text="Reset to automatic", command=reset_phases).pack(fill="x", pady=(4, 0))

    step5 = ttk.LabelFrame(panel, text="Export results", padding=6)
    step5.pack(fill="x", pady=4)
    ttk.Button(step5, text="Save CSV (all measurements)", command=save_csv).pack(fill="x")
    ttk.Button(step5, text="Save report (text)", command=save_report).pack(fill="x", pady=2)
    ttk.Button(step5, text="Save graphs (PNG)", command=save_graphs).pack(fill="x")
    ttk.Button(step5, text="Save annotated video", command=save_video).pack(fill="x", pady=2)


def build_video_panel(root):
    """Center column: the video picture, the frame slider, and the play button."""
    panel = ttk.Frame(root, padding=8)
    panel.grid(row=1, column=1, sticky="n")

    widgets["video_label"] = tk.Label(panel, text="Choose a video to begin",
                                      bg="black", fg="white", padx=150, pady=120)
    widgets["video_label"].pack()

    controls = ttk.Frame(panel)
    controls.pack(fill="x", pady=6)
    widgets["play_button"] = ttk.Button(controls, text="Play", command=toggle_play)
    widgets["play_button"].pack(side="left", padx=(0, 8))
    widgets["frame_scale"] = tk.Scale(controls, from_=0, to=1, orient="horizontal",
                                      showvalue=True, command=on_frame_slider)
    widgets["frame_scale"].pack(side="left", fill="x", expand=True)

    legend = ("Arm colors: blue = preparation / upward, yellow = set point, "
              "orange = release, green = follow-through, gray = arm lowered")
    ttk.Label(panel, text=legend, wraplength=DISPLAY_WIDTH).pack(anchor="w")


def build_results_panel(root):
    """Right column: tabs for the report, the graphs, and the reference table."""
    notebook = ttk.Notebook(root)
    notebook.grid(row=1, column=2, sticky="nsew", padx=8, pady=8)

    # --- Report tab ---
    report_tab = ttk.Frame(notebook)
    notebook.add(report_tab, text="Report")
    widgets["report_text"] = tk.Text(report_tab, width=64, wrap="word",
                                     font=("Consolas", 10), state="disabled")
    scrollbar = ttk.Scrollbar(report_tab, command=widgets["report_text"].yview)
    widgets["report_text"].configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    widgets["report_text"].pack(side="left", fill="both", expand=True)

    # --- Graphs tab ---
    graph_tab = ttk.Frame(notebook)
    notebook.add(graph_tab, text="Graphs")
    widgets["figure"] = Figure(figsize=(6.2, 7.2), dpi=100)
    widgets["canvas"] = FigureCanvasTkAgg(widgets["figure"], master=graph_tab)
    widgets["canvas"].get_tk_widget().pack(fill="both", expand=True)

    # --- Reference ranges tab ---
    table_tab = ttk.Frame(notebook)
    notebook.add(table_tab, text="Reference Ranges")
    columns = ("measurement", "value", "reference", "status", "source")
    widgets["table"] = ttk.Treeview(table_tab, columns=columns, show="headings", height=8)
    headings = ["Measurement", "Your value", "Reference range", "Status", "Source of range"]
    widths = [170, 80, 100, 80, 160]
    for i in range(len(columns)):
        widgets["table"].heading(columns[i], text=headings[i])
        widgets["table"].column(columns[i], width=widths[i], anchor="w")
    widgets["table"].tag_configure("good", background="#d6f5d6")
    widgets["table"].tag_configure("bad", background="#f8d3d3")
    widgets["table"].pack(fill="x", padx=4, pady=4)

    note = ("Your values are measured from the video. The reference ranges come from "
            "reference_ranges.csv: they are configurable guidelines (some are only "
            "placeholders), not validated standards and not a comparison with any real "
            "player. Edit the CSV file to change them.")
    ttk.Label(table_tab, text=note, wraplength=520).pack(anchor="w", padx=6, pady=6)


def on_close():
    """Stop playing, release the video, and close the window."""
    state["playing"] = False
    if state["capture"] is not None:
        state["capture"].release()
    widgets["root"].destroy()


def build_window():
    """Create the main window and all of its parts."""
    root = tk.Tk()
    root.title("Basketball Shooting Motion Coach")
    root.geometry("1500x820")
    widgets["root"] = root

    title = ttk.Label(root, text="Basketball Shooting Motion Coach",
                      font=("Segoe UI", 16, "bold"))
    title.grid(row=0, column=0, columnspan=3, pady=(8, 2))

    build_control_panel(root)
    build_video_panel(root)
    build_results_panel(root)

    root.columnconfigure(2, weight=1)
    root.rowconfigure(1, weight=1)
    root.protocol("WM_DELETE_WINDOW", on_close)
    return root


def main():
    root = build_window()
    set_report_text("Choose a video, pick the shooting hand, and press Analyze Shot.")
    root.mainloop()


main()