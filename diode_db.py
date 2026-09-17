from dataclasses import dataclass
import math
from typing import List

# Diode SPICE parameters database. This holds the structure 

@dataclass
class DiodeSPICEParameters:
    name: str
    spice_kind: str          # "model" or "subckt"
    core_model: str          # representative internal diode model name

    Is: float
    N: float
    Rs: float = 0.0
    Cjo: float = 0.0
    Vj: float = 0.7
    M: float = 0.5

    Eg: float = 1.11
    Xti: float = 3.0
    Bv: float = 0.0
    Ibv: float = 0.0
    Tt: float = 0.0

    Ikf: float = 0.0
    Isr: float = 0.0
    Nr: float = 1.0

    def feature_vector(self) -> List[float]:
        """
        PINN-friendly numeric features.
        Use logs for wide-range positive quantities.
        """
        return [
            math.log(max(self.Is, 1e-30)),
            self.N,
            math.log1p(max(self.Rs, 0.0)),
            math.log1p(max(self.Cjo, 0.0)),
            self.Vj,
            self.M,
            self.Eg,
            self.Xti,
            math.log1p(max(self.Bv, 0.0)),
            math.log1p(max(self.Ibv, 0.0)),
            math.log1p(max(self.Tt, 0.0)),
            math.log1p(max(self.Ikf, 0.0)),
            math.log1p(max(self.Isr, 0.0)),
            self.Nr,
        ]


DIODE_DB = {
    "SMAJ400A": DiodeSPICEParameters(
        name="SMAJ400A",
        spice_kind="subckt",
        core_model="DFOR",
        Is=3.589e-10,
        N=2.906,
        Rs=0.5194,
        Cjo=5.013e-11,
        Vj=1.013,
        M=0.3593,
        Eg=1.11,
        Xti=3.0,
        Bv=1000.0,
        Ibv=1e-3,
        Tt=5.634e-9,
    ),

    "MMSZ5226BT1G": DiodeSPICEParameters(
        name="MMSZ5226BT1G",
        spice_kind="subckt",
        core_model="MD1",
        Is=2.4305e-11,
        N=1.5,
        Rs=13.1246,
        Cjo=2.05e-9,
        Vj=0.45,
        M=0.92,
        Eg=1.16,
        Xti=1.0,
    ),

    "CSD01060": DiodeSPICEParameters(
        name="CSD01060",
        spice_kind="model",
        core_model="CSD01060",
        Is=22.008e-18,
        N=1.0313,
        Rs=0.34849,
        Cjo=118.40e-12,
        Vj=0.46094,
        M=0.39104,
        Bv=800.13,
        Ibv=0.12955,
        Tt=21.668e-12,
        Ikf=65.284,
        Isr=372.48e-9,
        Nr=4.4145,
    ),
}

DIODE_ORDER = ["SMAJ400A", "MMSZ5226BT1G", "CSD01060"]