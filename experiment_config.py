from dataclasses import dataclass
from pathlib import Path

"""
This file contains a directory of experiment configurations, which can be imported 
by the the training and simulation scripts. Each set contains the directory for the
dataset itself alongside the parameters for the experiment (e.g. diode type, bias 
voltage, load resistance, etc). 

From Sandia themselves, all 50 ohm loads are actually 81.3 ohm loads

These were the 4 chosen for training so far. This file will eventually contain
all the experiments we have data for. 
"""


@dataclass
class ExperimentConfig:
    shot_name: str
    csv_path: Path
    time_col: str
    voltage_col: str
    xyce_circuit: str
    diode_key: str
    diode_instance: str   # "subckt" or "model"
    bias: float
    load: float
    dose_rate: float
    exposure: float
    pulse_scale: float = 1.0
    current_clip: float = 5e-3
    invert_voltage: bool = True

EXPERIMENTS = {
    "shot27294": ExperimentConfig(
        shot_name="shot27294",
        csv_path=Path("data/data_27294.csv"),
        time_col="time1",
        voltage_col="Diode",
        xyce_circuit="shot27294.cir",
        diode_key="MMSZ5226BT1G",
        diode_instance="subckt",
        bias=0.0,
        load=81.3,
        dose_rate=5.43e10,
        exposure=43.6e-9,
        pulse_scale=1.0,
        current_clip=1,
        invert_voltage = True,
    ),
    "shot27271": ExperimentConfig(
        shot_name="shot27271",
        csv_path=Path("data/data_27271.csv"),
        time_col="time1",
        voltage_col="Diode",
        xyce_circuit="shot27271.cir",
        diode_key="SMAJ400A",
        diode_instance="model",
        bias=0.0,
        load=1000000.0,
        dose_rate=1.28e10,
        exposure=40.8e-9,
        pulse_scale=1.0,
        current_clip=5,
        invert_voltage = False,
    ),
    "shot27290": ExperimentConfig(
        shot_name="shot27290",
        csv_path=Path("data/data_27290.csv"),
        time_col="time1",
        voltage_col="Diode",
        xyce_circuit="shot27290.cir",
        diode_key="MMSZ5226BT1G",
        diode_instance="subckt",
        bias=0.0,
        load=81.3,
        dose_rate=1.22e10,
        exposure=39.6e-9,
        pulse_scale=1.0,
        current_clip=5,
        invert_voltage = True,
    ),
    "shot27291": ExperimentConfig(
        shot_name="shot27291",
        csv_path=Path("data/data_27291.csv"),
        time_col="time1",
        voltage_col="Diode",
        xyce_circuit="shot27291.cir",
        diode_key="MMSZ5226BT1G",
        diode_instance="subckt",
        bias=0.0,
        load=1000000,
        dose_rate=9.31e9,
        exposure=39.7e-9,
        pulse_scale=1.0,
        current_clip=5,
        invert_voltage = True,
    )
}