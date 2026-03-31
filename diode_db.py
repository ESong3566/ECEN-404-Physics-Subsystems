from dataclasses import dataclass
import math

@dataclass
class DiodeSPICEParameters:
    name: str
    Is: float
    N: float
    # Add the new SPICE parameters here!
    Rs: float = 0.0
    Cjo: float = 0.0
    Vj: float = 0.7
    M: float = 0.5

    @property
    def log_Is(self) -> float:
        return math.log(self.Is)

    @property
    def n_raw(self) -> float:
        target = self.N - 1.0
        if target <= 1e-4: return -10.0 
        return math.log(math.exp(target) - 1.0)

# ==========================================
# DIODE SPICE DATABASE
# ==========================================
DIODE_DB = {
    "SMAJ400A": DiodeSPICEParameters(
        name="SMAJ400A",
        Is=3.589e-10,  # From DFOR model
        N=2.906        # From DFOR model
    ),
    
    "MMSZ5226BT1G": DiodeSPICEParameters(
        name="MMSZ5226BT1G",
        Is=2.4305e-11, 
        N=1.5,          
        Rs=13.1246,    # Added from your SPICE file!
        Cjo=2.05e-9,   # Added from your SPICE file!
        Vj=0.45,
        M=0.92
    ),
    
    "CSD01060": DiodeSPICEParameters(
        name="CSD01060",
        Is=22.008e-18, # From CSD01060 model
        N=1.0313       # From CSD01060 model
    )
}

# DO NOT CHANGE THIS ORDER. It maps perfectly to your diode_oh tensors in train_pinn.py
# (Index 0 = SMAJ, Index 1 = MMSZ, Index 2 = CSD)
DIODE_ORDER = ["SMAJ400A", "MMSZ5226BT1G", "CSD01060"]