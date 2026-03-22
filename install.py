"""Minimal installer for the chronic-disease SurvAgent prototype."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def install_dependencies() -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


def setup_directories() -> None:
    for directory in ["data/simulated", "output", "docs"]:
        Path(directory).mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("Installing chronic-disease SurvAgent prototype...")
    install_dependencies()
    setup_directories()
    print("Installation complete. Run: python main.py --mode single")


if __name__ == "__main__":
    main()
