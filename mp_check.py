# mp_check.py - scratch test: does MediaPipe 1.2.3 have the names we plan to use?
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

print("BaseOptions:", hasattr(mp_python, "BaseOptions"))
print("PoseLandmarker:", hasattr(vision, "PoseLandmarker"))
print("PoseLandmarkerOptions:", hasattr(vision, "PoseLandmarkerOptions"))
print("RunningMode:", hasattr(vision, "RunningMode"))
print("RunningMode choices:", [mode.name for mode in vision.RunningMode])
print("create_from_options:", hasattr(vision.PoseLandmarker, "create_from_options"))
print("detect_for_video:", hasattr(vision.PoseLandmarker, "detect_for_video"))
print("mp.Image:", hasattr(mp, "Image"), " mp.ImageFormat:", hasattr(mp, "ImageFormat"))