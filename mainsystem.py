import sys
import subprocess
from pathlib import Path

import currentsource as currentsource
import xycecompare as xycecompare
from experiment_config import EXPERIMENTS


def main():
    shot = sys.argv[1] if len(sys.argv) > 1 else "shot27294"
    cfg = EXPERIMENTS[shot]

    # 1. Generate pulse.txt from the learned radiation-source model
    currentsource.main(shot)

    # 2. Run Xyce with the generated pulse.txt from PINN and BruteForce
    xyce_exe = Path("/mnt/c/Program Files/XyceNF_7.10/bin/xyce.exe")
    xyce_dir = Path("/mnt/c/Users/esong/Desktop/Xyce")

    main_circuit = cfg.xyce_circuit
    bf_circuit = cfg.xyce_circuit.replace(".cir", "bf.cir")

    print(f"Running Xyce for {shot} main circuit...")
    subprocess.run(
        [str(xyce_exe), main_circuit],
        cwd=xyce_dir,
        check=True
    )

    print(f"Running Xyce for {shot} brute-force circuit...")
    subprocess.run(
        [str(xyce_exe), bf_circuit],
        cwd=xyce_dir,
        check=True
    )

    # 3. Compare sim result against experiment
    xycecompare.main(shot)
    print("Done.")


if __name__ == "__main__":
    main()