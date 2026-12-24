import time, sys
import numpy as np
from rlm3d.basis import Params
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.tuning import wigner_couplings
from rlm3d.prop_dict import normalized_source

def setup(l_max, n_r, name="3S1"):
    p = wigner_couplings(Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0))
    ch = CHANNELS[name]
    return p, ch, normalized_source(pair_source(p, ch, weight=ch.coupling(p)))[0]
