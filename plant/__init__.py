from .model import CMD_NAMES, DIST_NAMES, SENSORS, Plant, advance, apply_actuators, linearize, make_layout, outputs, steady_state
from .params import N_RACKS, PARAMS, values

NOMINAL_POS = [0.7, 0.82, 0.7, 0.7, 0.7, 0.7]
NOMINAL_Q = [100.0] * N_RACKS
NOMINAL_TFW = 30.0
