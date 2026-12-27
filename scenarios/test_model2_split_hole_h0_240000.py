"""
Run ToyModel 2 (split-hole XPINN, linear mu_r = 1000, FPI off, 25000 epochs)
with the theoretical geometric-mean scaling constant:

    H0 = sqrt((Jz * L0) * (B_sat * nu0)) ~= 240,000 A/m
"""
import os
import sys

current_directory = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if current_directory not in sys.path:
    sys.path.insert(0, current_directory)

import test_model2_split_hole_h0_sweep as sweep

THEORETICAL_H0 = 240000.0


def main():
    sweep.SELECTED_H0 = THEORETICAL_H0
    sweep.main()


if __name__ == "__main__":
    main()
