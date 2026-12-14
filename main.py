import os
import sys

# Ensure railway_terminal_marl is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(BASE_DIR, "railway_terminal_marl")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# Switch working directory to railway_terminal_marl so relative paths resolve cleanly
os.chdir(APP_DIR)

from main import main

if __name__ == "__main__":
    main()

