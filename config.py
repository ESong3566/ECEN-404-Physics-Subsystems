"""Repository-local circuit locations; executable selection is runtime-only."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
NETLIST_DIR = PROJECT_ROOT / "netlists"
XYCE_DIR = NETLIST_DIR
# Use --xyce-exe, XYCE_EXE, or safe discovery. No installation is project-owned.
