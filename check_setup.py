# check_setup.py
# Stage 1 test: confirms every library imports and prints its version.
import sys

print("Python version:", sys.version)

try:
    import cv2
    print("OpenCV:", cv2.__version__)
    import numpy
    print("NumPy:", numpy.__version__)
    import matplotlib
    print("Matplotlib:", matplotlib.__version__)
    import pandas
    print("Pandas:", pandas.__version__)
    import PIL
    print("Pillow:", PIL.__version__)
    import tkinter
    print("Tkinter Tk version:", tkinter.TkVersion)
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    print("MediaPipe:", mp.__version__)
    # The pose model class we plan to use
    print("PoseLandmarker available:", hasattr(vision, "PoseLandmarker"))
except ImportError as error:
    print("MISSING LIBRARY ->", error)