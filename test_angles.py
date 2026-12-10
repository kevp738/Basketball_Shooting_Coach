# test_angles.py - Stage 4 test: checks the angle math with known coordinates
from analysis import (calculate_angle, calculate_extension_ratio,
                      calculate_lean_angle, calculate_distance)

def check(test_name, actual, expected):
    """Print PASS if actual is within 0.01 of expected, otherwise FAIL."""
    if actual is not None and abs(actual - expected) < 0.01:
        print("PASS:", test_name, "->", round(actual, 3))
    else:
        print("FAIL:", test_name, "-> got", actual, "expected", expected)

# Elbow angle tests: calculate_angle(shoulder, elbow, wrist), elbow in the middle
check("right angle (should be 90)", calculate_angle((0, 1), (0, 0), (1, 0)), 90)
check("straight arm (should be 180)", calculate_angle((1, 0), (0, 0), (-1, 0)), 180)
check("folded flat (should be 0)", calculate_angle((1, 0), (0, 0), (2, 0)), 0)
check("45 degrees", calculate_angle((1, 0), (0, 0), (1, 1)), 45)

# Distance test: 3-4-5 triangle
check("distance 3-4-5 triangle (should be 5)", calculate_distance((0, 0), (3, 4)), 5)

# Arm straightness tests
check("straight arm ratio (should be 1.0)",
      calculate_extension_ratio((0, 0), (1, 0), (2, 0)), 1.0)
check("bent arm ratio 5/7", calculate_extension_ratio((0, 0), (3, 0), (3, 4)), 5 / 7)

# Torso lean tests: calculate_lean_angle(hip, shoulder); y grows downward in images
check("upright torso (should be 0)", calculate_lean_angle((100, 200), (100, 100)), 0)
check("leaning 45 degrees", calculate_lean_angle((100, 200), (200, 100)), 45)

# Error-handling test: two points in the same place cannot make an angle
print("None expected for identical points:", calculate_angle((1, 1), (1, 1), (2, 2)))