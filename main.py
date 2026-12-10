"""
Entry point for the AI-Based Disease Detection desktop app.

Run with:  python main.py

The GUI is added in Phase 2. For now this file only checks that the
project folders are in place.
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"


def main():
    print("AI-Based Disease Detection Through Symptoms (CS344L)")
    print("Data folder:", DATA_DIR)
    print("The Tkinter GUI will be added in Phase 2.")


if __name__ == "__main__":
    main()
