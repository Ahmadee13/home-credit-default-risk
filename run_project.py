"""Rebuild all analysis results, figures and the consolidated report."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
import prepare
import explore
import model
import report


if __name__ == '__main__':
    prepare.run()
    explore.run()
    model.run()
    report.run()
