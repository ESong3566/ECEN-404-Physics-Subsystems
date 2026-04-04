import sys
import subprocess
from pathlib import Path

import currentsource_2
import xycecompare
from experiment_config import EXPERIMENTS


def main():
    shot = sys.argv[1] if len(sys.argv) > 1 else "shot27294"
    cfg = EXPERIMENTS[shot]

    # 1. Generate pulse.txt from the learned radiation-source model
    currentsource_2.main(shot)

    # 2. Run Xyce
    xyce_exe = Path("/mnt/c/Program Files/XyceNF_7.10/bin/xyce.exe")
    xyce_dir = Path("/mnt/c/Users/esong/Desktop/Xyce")

    print(f"Running Xyce for {shot}...")
    subprocess.run(
        [str(xyce_exe), cfg.xyce_circuit],
        cwd=xyce_dir,
        check=True
    )

    # 3. Compare sim result against experiment
    xycecompare.main(shot)
    print("Done.")


if __name__ == "__main__":
    main()