"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Helper functions used by the Basketball Shooting Motion Coach.
    These two functions were written for earlier ENGR 13300 assignments
    and are reused here:
        read_csv  - reads a CSV file into a list of dictionaries
                    (used to load the reference ranges)
        write_csv - writes a list of dictionaries to a CSV file
                    (used to export the shooting measurements)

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

import csv


# ==========================================
# 10. READ CSV
# ==========================================

def read_csv(filename):
    """
    Read data from a CSV file.
    """

    data = []

    with open(filename, "r", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:
            data.append(row)

    return data


# ==========================================
# 11. WRITE CSV
# ==========================================

def write_csv(filename, data):
    """
    Write feature data into a CSV file.
    """

    if len(data) == 0:
        return

    with open(filename, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=data[0].keys()
        )

        writer.writeheader()
        writer.writerows(data)