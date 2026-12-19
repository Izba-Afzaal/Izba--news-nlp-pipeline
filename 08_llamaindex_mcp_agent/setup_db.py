"""Create a temporary SQLite database (students.db) with 100 student records."""

import random
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "students.db"

FIRST_NAMES = [
    "Ayesha", "Ali", "Fatima", "Hassan", "Zainab", "Bilal", "Hira", "Usman",
    "Maryam", "Hamza", "Sana", "Omar", "Noor", "Saad", "Amna", "Taha",
    "Laiba", "Daniyal", "Mahnoor", "Salman", "Khadija", "Fawad", "Anum", "Tariq",
    "Iqra", "Zohaib", "Rida", "Kamran", "Sidra", "Waqas",
]

LAST_NAMES = [
    "Khan", "Ahmed", "Malik", "Raza", "Siddiqui", "Butt", "Sheikh", "Qureshi",
    "Farooq", "Chaudhry", "Javed", "Nawaz", "Hussain", "Iqbal", "Akram",
]

DEPARTMENTS = [
    "Computer Science",
    "Artificial Intelligence",
    "Data Science",
    "Software Engineering",
    "Electrical Engineering",
    "Business Administration",
]

STATUSES = ["Active", "Active", "Active", "Graduated", "On Probation", "Suspended"]


def create_student_db(num_students: int = 100) -> None:
    """Populate students.db with 100 reproducible student records."""
    rng = random.Random(42)

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE students (
            student_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            semester INTEGER NOT NULL,
            gpa REAL NOT NULL,
            status TEXT NOT NULL
        )
        """
    )

    rows = []
    for sid in range(1, num_students + 1):
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        dept = rng.choice(DEPARTMENTS)
        status = rng.choice(STATUSES)
        semester = 8 if status == "Graduated" else rng.randint(1, 8)
        gpa = round(
            rng.uniform(1.6, 2.2) if status == "On Probation" else rng.uniform(2.3, 3.98),
            2,
        )
        rows.append((sid, name, dept, semester, gpa, status))

    cur.executemany(
        "INSERT INTO students (student_id, name, department, semester, gpa, status) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    print(f"Created temporary database '{DB_PATH}' with {num_students} students.")


if __name__ == "__main__":
    create_student_db(100)
