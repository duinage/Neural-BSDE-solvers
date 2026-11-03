"""
The solver for BSDE via 'backward DNN' method.

Author: Vadym Tunik
Reference: https://doi.org/10.1080/14697688.2021.1881149
"""

import numpy as np
import torch as pt