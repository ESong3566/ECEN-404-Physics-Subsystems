from experiment_config import EXPERIMENTS

# A small helper function to generate the correct diode instance line for 
# the Xyce circuit based on the experiment configuration. This is used in 
# mainsystem.py when preparing the Xyce input file.

def diode_instance_line(cfg):
    if cfg.diode_instance == "subckt":
        return f"XD1 TRIG 0 {cfg.diode_key}"
    elif cfg.diode_instance == "model":
        return f"DD1 TRIG 0 {cfg.diode_key}"
    else:
        raise ValueError(f"Unknown diode_instance: {cfg.diode_instance}")