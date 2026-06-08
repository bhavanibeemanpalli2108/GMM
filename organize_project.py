"""Small helper to create ML_Project structure and copy/move existing files.
Run from the repository root (the folder that contains Data/ and app.py).
"""
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC_DATA = ROOT / 'Data' / 'CC GENERAL.csv'
TARGET = ROOT / 'ML_Project'


def ensure_dirs():
    (TARGET / 'data').mkdir(parents=True, exist_ok=True)
    (TARGET / 'models').mkdir(parents=True, exist_ok=True)
    (TARGET / 'app').mkdir(parents=True, exist_ok=True)
    (TARGET / 'src').mkdir(parents=True, exist_ok=True)
    (TARGET / 'notebooks').mkdir(parents=True, exist_ok=True)


def copy_csv():
    if SRC_DATA.exists():
        dest = TARGET / 'data' / 'CC GENERAL.csv'
        if not dest.exists():
            shutil.copy2(SRC_DATA, dest)
            print(f"Copied CSV to {dest}")
        else:
            print(f"CSV already exists at {dest}")
    else:
        print(f"Source CSV not found at {SRC_DATA}. Please place it in Data/ or upload via the app.")


def move_app():
    src_app = ROOT / 'app.py'
    dest = TARGET / 'app' / 'app.py'
    if src_app.exists() and not dest.exists():
        shutil.copy2(src_app, dest)
        print(f"Copied app.py to {dest}")
    else:
        print("No app.py found in repo root or app already copied.")


def main():
    ensure_dirs()
    copy_csv()
    move_app()
    print("Scaffold completed. Open ML_Project/ for the organized project.")


if __name__ == '__main__':
    main()
