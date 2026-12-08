"""Test configuration to ensure project root is on PYTHONPATH for imports."""
import sys
from pathlib import Path
# Add the project root (two levels up from this file) to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
