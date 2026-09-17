"""Export a frozen checkpoint without reading measured held-out responses."""
import sys
from radiation_pinn.__main__ import main as package_main


def main(argv=None):
    return package_main(["export", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
