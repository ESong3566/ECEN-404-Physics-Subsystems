"""Score frozen fold artifacts using the package evaluation workflow."""
import sys
from radiation_pinn.__main__ import main as package_main


def main(argv=None):
    return package_main(["evaluate", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
