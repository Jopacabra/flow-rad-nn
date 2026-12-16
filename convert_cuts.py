r"""
convert_cuts.py

Converts training data of the leading term T1 from kinematic cuts at E to cuts at p . u = E / sqrt(1 - u_perp^2), without
new integrations. See "Kinematic cuts" in integration.py.

Why this works
--------------
An old point was integrated with energy E_old everywhere: in the phases z / (x E), in the 1 / (x E) of the flow part, and in
the cuts. With s = 1 / sqrt(1 - u_perp^2), the cuts of an old point are the new cuts for the energy

    E = E_old / s,      because p . u = s E = E_old.

Scaling z by the same factor leaves all phases unchanged. A0 contains the GLV part of T1, which depends on E and z only
through them. A1 contains the flow part, which has one more factor 1 / (x E) = s / (x E_old). So the same integrals are

    A0 = A0_old,    A1 = s A1_old,    at (x, k_perp, E_old / s, z_old / s, u_perp, mu).

One approximation: the old step of 0.1 fm becomes 0.1 fm / s. We centre the new step of 0.1 fm on it. This keeps the mean
phase and changes only how much the phase is averaged within a step.

Points whose new step would start before the parton's production (z0 < 0) are dropped. The new points cover p . u and
s z0 in the ranges that E and z0 had before.

Usage:
    python convert_cuts.py old.h5 new.h5
"""

import argparse
import numpy as np
import h5py
from integration import CUT_CONVENTION, cut_energy

NEEDED = ('x', 'k_perp', 'E', 'z0', 'zf', 'u_perp', 'mu', 'A0', 'A0_err', 'A1', 'A1_err')


def convert(old: dict) -> dict:
    """Convert a dictionary of columns. Columns that are not listed here stay as they are."""
    new = dict(old)
    s = cut_energy(1.0, old['u_perp'])
    step = old['zf'] - old['z0']
    new['E'] = old['E'] / s
    new['z0'] = (old['z0'] + step / 2) / s - step / 2
    new['zf'] = new['z0'] + step
    for name in ('A1', 'A1_err', 'A0A1_err'):  # A1_err^2 = A0A1_err^2 + A0_err^2 no longer holds exactly
        if name in old:
            new[name] = s * old[name]
    keep = new['z0'] >= 0.0
    return {name: column[keep] for name, column in new.items()}


def convert_file(src: str, dst: str, chunk: int = 4_194_304):
    """Converts in chunks, so the file does not have to fit into memory."""
    with h5py.File(src, 'r') as f_in, h5py.File(dst, 'x') as f_out:
        if f_in.attrs.get('cuts') is not None:
            raise ValueError(f"{src} already has kinematic cuts '{f_in.attrs['cuts']}'.")
        missing = [name for name in NEEDED if name not in f_in]
        if missing:
            raise ValueError(f"{src} has no {missing}. Only data with separate harmonics of T1 can be converted.")

        names = [name for name in f_in if isinstance(f_in[name], h5py.Dataset)]
        n_old, n_new = len(f_in['A0']), 0
        for name in names:
            f_out.create_dataset(name, shape=(0,), maxshape=(None,), dtype=f_in[name].dtype, chunks=(65_536,))
        for start in range(0, n_old, chunk):
            new = convert({name: f_in[name][start:start + chunk] for name in names})
            n = len(new['A0'])
            for name in names:
                f_out[name].resize((n_new + n,))
                f_out[name][n_new:] = new[name]
            n_new += n
            print(f"  {min(start + chunk, n_old):,} / {n_old:,} points", flush=True)

        for name, value in f_in.attrs.items():
            f_out.attrs[name] = value
        f_out.attrs['n_original'] = f_out.attrs['n_samples'] = n_new
        f_out.attrs['cuts'] = CUT_CONVENTION
        f_out.attrs['converted_from'] = src
    print(f"Saved {n_new:,} points to {dst}. Dropped {n_old - n_new:,} with z0 < 0.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert T1 training data from cuts at E to cuts at p.u.")
    parser.add_argument("input", help="HDF5 file with cuts at E")
    parser.add_argument("output", help="HDF5 file to create")
    args = parser.parse_args()
    convert_file(args.input, args.output)
