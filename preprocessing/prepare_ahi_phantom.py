#!/usr/bin/env python3
"""Create an initial AHI-ready axis layout from the four-target FEM field."""

import argparse
import os

import numpy as np
from scipy.io import loadmat

# Check if data is not in the right format
def load_data(input_file):
    field = loadmat(input_file)["u_ft"]
    if field.shape != (100, 80, 10, 3, 6):
        raise ValueError("Expected u_ft axes (y, x, z, direction, frequency) with shape (100, 80, 10, 3, 6)")
    return field

# Change the axis order to match AHI adapter layout
def prepare_ahi_field(field):
    # MATLAB: (y, x, z, direction[y, x, z], frequency)
    # AHI adapter layout: (frequency index, x, y, z, component[x, y, z])
    return field.transpose(4, 1, 0, 2, 3)[..., [1, 0, 2]].astype(np.complex64)

# Feed input and output file paths to the script to generate an initial AHI-ready NPZ file.
# Output file does not need to exist
# Input file needs to be the four_target_phantom.mat file 
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", help="four_target_phantom.mat")
    parser.add_argument("output_file", help="Output NPZ path")
    args = parser.parse_args()

    field = prepare_ahi_field(load_data(args.input_file))
    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
# Here are the parameters that are saved in the NPZ file. 
# The frequency values are not specified in the input data, so they are left empty, 
# and a note is added to indicate that the displacement units are unspecified.
    np.savez_compressed(
        args.output_file,
        u_by_frequency=field,
        axis_order=np.array(["frequency_index", "x", "y", "z", "component"]),
        component_order=np.array(["x", "y", "z"]),
        spacing_mm_xyz=np.array([1.0, 1.0, 1.0]),
        frequency_values_hz=np.array([], dtype=float),
        frequencies_listed_in_description_hz=np.array([50, 60, 70, 80], dtype=float),
        displacement_units="unspecified",
        limitations="Six frequency entries are present, but only four frequency values are listed; displacement units are unspecified.",
    )
    print("Saved initial AHI preprocessing prototype:", args.output_file, field.shape)


if __name__ == "__main__":
    main()
