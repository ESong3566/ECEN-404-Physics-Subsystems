"""Train independent whole-shot folds; see python -m radiation_pinn run --help."""
import sys
from radiation_pinn.__main__ import main

if __name__ == '__main__':
    raise SystemExit(main(['run', *sys.argv[1:]]))
