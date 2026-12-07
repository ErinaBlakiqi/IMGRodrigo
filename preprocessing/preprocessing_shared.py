"""Preprocess all frequencies of the four-target FEM MRE phantom."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter


RAW_SHAPE = (100, 80, 10, 3, 6)
FREQUENCIES_HZ = (50, 60, 70, 80, 90, 100)

#remove a low-order polynomial to remove the constant term
#alternative to removing the mean, which is equivalent to a degree-0 polynomial
def fit_polynomial(field, degree):
    """Fit a spatial background separately for each frequency and component."""
    if degree not in (1, 2):
        raise ValueError("Polynomial degree must be 1 or 2")
    if field.ndim != 5:
        raise ValueError("Expected (frequency, x, y, z, component)")

    frequencies, nx, ny, nz, components = field.shape

    x, y, z = np.meshgrid(
        np.linspace(-1, 1, nx),
        np.linspace(-1, 1, ny),
        np.linspace(-1, 1, nz),
        indexing="ij",
    )

    terms = [
        p for p in product(range(degree + 1), repeat=3)
        if sum(p) <= degree
    ]
    design = np.column_stack([
        (x**a * y**b * z**c).ravel()
        for a, b, c in terms
    ])

    background = np.empty_like(field)

    for frequency in range(frequencies):
        for component in range(components):
            values = field[frequency, ..., component].ravel()
            coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
            background[frequency, ..., component] = np.einsum(
                "ij,j->i", design, coefficients
            ).reshape(nx, ny, nz)

    return background

#"options" is the dictionary that is built in the main function
def preprocess(raw, options):
    """Select, reorder, and preprocess one complex frequency field."""
    if raw.shape != RAW_SHAPE:
        raise ValueError(f"Expected u_ft shape {RAW_SHAPE}, got {raw.shape}")
    if not np.iscomplexobj(raw):
        raise TypeError("u_ft must contain a complex-valued frequency-domain field")

    field = raw.transpose(4, 1, 0, 2, 3)[..., [1, 0, 2]]
    field = field.astype(np.complex128, copy=True)

    phase_offset = options["phase_offset_rad"]
    if phase_offset is not None:
        if not np.isfinite(phase_offset):
            raise ValueError("Phase offset must be finite")
        field *= np.exp(-1j * phase_offset)


    #three alternatives to remove the constant term: do nothing, remove the mean, or fit a low-order polynomial
    mean = np.mean(field, axis=(1, 2, 3), keepdims=True)
    mean_rms = float(np.sqrt(np.mean(np.abs(mean) ** 2)))
    strategy = options["offset_strategy"]
    if strategy == "none":
        background = np.zeros_like(field)
    elif strategy == "mean":
        background = mean
    elif strategy == "polynomial":
        background = fit_polynomial(field, options["polynomial_degree"])
    else:
        raise ValueError("Offset strategy must be none, mean, or polynomial")

    removed_rms = float(np.sqrt(np.mean(np.abs(background) ** 2)))
    field -= background
    signal_rms = float(np.sqrt(np.mean(np.abs(field) ** 2)))

    #adds noise to the field
    noise_mode = options["noise_mode"]
    noise_level = options["noise_level"]
    noise_rms = 0.0
    if noise_mode != "none":
        if noise_mode not in ("snr", "percent") or noise_level is None or not np.isfinite(noise_level):
            raise ValueError("Set noise mode to snr or percent and provide a finite noise level")
        if noise_mode == "snr":
            noise_rms = signal_rms * 10 ** (-noise_level / 20)
        else:
            if noise_level < 0:
                raise ValueError("Percentage noise level must be nonnegative")
            noise_rms = signal_rms * noise_level / 100
        rng = np.random.default_rng(options["noise_seed"])
        scale = noise_rms / np.sqrt(2)
        field += scale * (rng.standard_normal(field.shape) + 1j * rng.standard_normal(field.shape))

    filter_name = options["filter"]
    sigma = options["gaussian_sigma_vox"]
    if filter_name == "gaussian":
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Gaussian sigma must be positive when the filter is enabled")
        
        sigma_axes = (0, sigma, sigma, sigma)
        for component in range(field.shape[-1]):
            volume = field[..., component]
            field[..., component] = (
                gaussian_filter(volume.real, sigma=sigma_axes, mode="reflect")
                + 1j * gaussian_filter(volume.imag, sigma=sigma_axes, mode="reflect")
            )
    elif filter_name != "none":
        raise ValueError("Filter must be none or gaussian")
    elif sigma != 0:
        raise ValueError("Set Gaussian sigma to 0 when the filter is none")

    spacing = options["spacing_mm_xyz"]
    if len(spacing) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing):
        raise ValueError("Voxel spacing must contain three positive values in mm")

    metadata = {
        "frequency_values_hz": list(FREQUENCIES_HZ),
        "frequency_axis_retained": True,
        "input_axis_order": ["y", "x", "z", "motion_direction", "frequency"],
        "output_axis_order": [ "frequency", "x", "y", "z", "component"],
        "component_order": ["x", "y", "z"],
        "output_shape": list(field.shape),
        "spacing_mm_xyz": list(spacing),
        "offset_strategy": strategy,
        "polynomial_degree": options["polynomial_degree"] if strategy == "polynomial" else None,
        "mean_offset_rms_before": mean_rms,
        "offset_rms_removed": removed_rms,
        "phase_offset_rad_removed": phase_offset,
        "noise_mode": noise_mode,
        "noise_level": noise_level,
        "noise_seed": options["noise_seed"] if noise_mode != "none" else None,
        "noise_rms_added": float(noise_rms),
        "filter": filter_name,
        "gaussian_sigma_vox": sigma if filter_name == "gaussian" else None,
        "field_rms_after_preprocessing": float(np.sqrt(np.mean(np.abs(field) ** 2))),
        "displacement_units": "as supplied; no unit conversion or amplitude normalization applied",
   }
    return field.astype(np.complex64), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_mat", help="MAT file containing u_ft")
    parser.add_argument("output_npz", help="Output file for the processed field and metadata")
    parser.add_argument("--offset-strategy", choices=("none", "mean", "polynomial"), default="none")
    parser.add_argument("--polynomial-degree", type=int, choices=(1, 2), default=1)
    parser.add_argument("--phase-offset-rad", type=float)
    parser.add_argument("--noise-mode", choices=("none", "snr", "percent"), default="none")
    parser.add_argument("--noise-level", type=float)
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--filter", choices=("none", "gaussian"), default="none")
    parser.add_argument("--gaussian-sigma-vox", type=float, default=0.0)
    parser.add_argument("--spacing-mm-xyz", type=float, nargs=3, default=(1, 1, 1))
    args = parser.parse_args()

    options = vars(args).copy()
    options.pop("input_mat")
    output_path = options.pop("output_npz")
    raw = loadmat(args.input_mat, variable_names=["u_ft"])["u_ft"]
    field, metadata = preprocess(raw, options)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        y_data=field,
        metadata_json=json.dumps(metadata),
    )
    print(f"Saved {field.shape} field and metadata to {output_path}")


if __name__ == "__main__":
    main()

