"""
Training-data generation for the photon-propagation-approximation package.

Builds a DataFrame of per-flash, per-module photon-arrival records
(count + residual arrival times) for POCAM flasher simulations on
string 79, tagged with the ice-model scattering/absorption params
used for that configuration.

Run modes (see __main__ at the bottom):
    python generate_training_data.py --smoke-test        # 1 file, prints diagnostics, no save
    python generate_training_data.py --smoke-test -n 3    # 3 files
    python generate_training_data.py                      # full run, saves to --output
"""

import argparse
import os
import re

import numpy as np
import pandas as pd
from icecube import icetray, dataio, dataclasses, clsim, simclasses


# ---------------------------------------------------------------------------
# Paths (adjust here rather than scattering literals through the script)
# ---------------------------------------------------------------------------
GEOFILE_PATH = (
    "/cvmfs/icecube.opensciencegrid.org/data/GCD/"
    "GeoCalibDetectorStatus_AVG_55697-57531_PASS2_SPE_withScaledNoise.i3.gz"
)
ICEMODELS_PATH = (
    "/data/user/amithan/software/icetray_POCAM/build/ice-models/"
    "resources/models/ICEMODEL/icemodel_changes_iter1/"
)
PHOTON_DIR = "/data/user/amithan/POCAM_icemodel_changes_iter1/photons/"
NU_LOOKUP_PATH = "/home/amithan/Surrogate_NN/full.npy"

STRING_NUM = 79
Z_LOOKUP_MIN = 1448.47
Z_LOOKUP_MAX = 2458.0
COORD_OFFSET = 1948.07


# ---------------------------------------------------------------------------
# Small helpers for config <-> filename parsing
# ---------------------------------------------------------------------------
def get_config_num(filename):
    match = re.search(r"configuration_(\d+)", filename)
    return int(match.group(1)) if match else None


# ---------------------------------------------------------------------------
# Geometry / ice-model / nu-value loaders
# ---------------------------------------------------------------------------
def load_omgeo(geofile_path=GEOFILE_PATH):
    geofile = dataio.I3File(geofile_path)
    for geoframe in geofile:
        if geoframe.Stop == geoframe.Geometry:
            break
    omgeo = geoframe["I3Geometry"].omgeo
    geofile.close()
    return omgeo


def load_icemodel_values(icemodels_path=ICEMODELS_PATH, config_nums=None):
    """
    Load icemodel.dat for each 'configuration_N' folder under icemodels_path.
    If config_nums is given, only load folders whose N is in that set.
    """
    icemodel_folders = [f for f in os.listdir(icemodels_path) if "configuration" in f]
    icemodel_folders = sorted(
        icemodel_folders, key=lambda x: int(re.search(r"\d+$", x).group())
    )

    if config_nums is not None:
        icemodel_folders = [
            f for f in icemodel_folders if get_config_num(f) in config_nums
        ]

    return {
        get_config_num(folder): pd.read_csv(
            f"{icemodels_path}/{folder}/icemodel.dat", sep=" ", header=None
        )
        for folder in icemodel_folders
    }


def load_nu_lookup(path=NU_LOOKUP_PATH, n_configs=200):
    full = np.load(path)
    return {cfg: (full[cfg - 1][0], full[cfg - 1][1]) for cfg in range(1, n_configs + 1)}


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------
class Photon:
    def __init__(self, filepath, scattering_file, nu_sca, nu_abs, config_num, omgeo):
        self.filepath = filepath
        self.scattering_file = scattering_file
        self.nu_sca = nu_sca
        self.nu_abs = nu_abs
        self.config_num = config_num
        self.omgeo = omgeo
        self.frame = None
        self.frames = None
        self.module = None
        self.pulse = None

    # -----------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------
    def _get_module_position(self, mod):
        """Return the OMGeo position for a given module on the string."""
        return self.omgeo.get(icetray.OMKey(STRING_NUM, mod)).position

    def _offset(self, value):
        return COORD_OFFSET - value

    def _lookup_ice_properties(self, module_z_positions):
        mask = (self.scattering_file[0] > Z_LOOKUP_MIN) & (
            self.scattering_file[0] < Z_LOOKUP_MAX
        )
        filtered = self.scattering_file[mask].reset_index(drop=True)

        z_vals = filtered[0].values
        sca_vals = filtered[1].values
        abs_vals = filtered[2].values

        indices = np.searchsorted(z_vals, module_z_positions, side="right") - 1
        indices = np.clip(indices, 0, len(z_vals) - 1)

        return sca_vals[indices], abs_vals[indices]

    # -----------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------
    def extract_all_frames(self):
        """Read all DAQ frames from file and cache them."""
        file = dataio.I3File(self.filepath)
        frames = []
        while file.more():
            frame = file.pop_daq()
            if frame is not None:
                frames.append(frame)
        file.close()

        if not frames:
            raise ValueError(f"No DAQ frames found in {self.filepath}")

        self.frames = frames
        self.frame = frames[0]
        return self.frames

    def nearest_mod(self):
        """Find and cache the module on the string nearest to the flash."""
        if self.frames is None:
            self.extract_all_frames()

        self.pulse = self.frame["I3FlasherPulseSeries"]
        z_dist = np.array(
            [
                self._get_module_position(m).z - self.pulse[0].pos.z
                for m in range(1, 61)
            ]
        )
        self.module = int(np.argmin(np.abs(z_dist))) + 1
        return self.module

    def generate_per_flash(self, mod, dx, dy):
        if self.frames is None:
            self.extract_all_frames()

        records = []
        for flash_id, frame in enumerate(self.frames):
            pulse = frame["I3FlasherPulseSeries"]
            photons = frame["I3PhotonSeriesMap"]
            signal = photons.get(dataclasses.ModuleKey(STRING_NUM, mod))

            dz = self._get_module_position(mod).z - pulse[0].pos.z
            dist = np.sqrt(dx**2 + dy**2 + dz**2)
            tof = dist / dataclasses.I3Constants.c_ice

            if signal is None:
                times = np.array([])
            else:
                times = np.array([signal[i].time for i in range(len(signal))]) - tof

            records.append(
                {
                    "flash_id": flash_id,
                    "module": mod,
                    "distance": dist,
                    "nu_sca": self.nu_sca,
                    "nu_abs": self.nu_abs,
                    "count": len(times),
                    "residual_times": times,
                }
            )
        return records

    def _build_data(self):
        if self.frames is None:
            self.extract_all_frames()
        if self.pulse is None:
            self.nearest_mod()

        string_pos = self._get_module_position(1)
        dx = string_pos.x - self.pulse[0].pos.x
        dy = string_pos.y - self.pulse[0].pos.y

        pocam_z = self._offset(self.pulse[0].pos.z)
        pocam_x = self._offset(self.pulse[0].pos.x)
        pocam_y = self._offset(self.pulse[0].pos.y)

        all_records = []
        z_offsets = []
        mods = list(range(1, 61))

        for mod in mods:
            per_flash = self.generate_per_flash(mod, dx, dy)
            mod_z = self._get_module_position(mod).z
            z_off = self._offset(mod_z)
            z_offsets.append(z_off)

            for rec in per_flash:
                rec.update(
                    {
                        "String": STRING_NUM,
                        "configuration": self.config_num,
                        "nu_sca": self.nu_sca,
                        "nu_abs": self.nu_abs,
                        "POCAM_zPosition": pocam_z,
                        "POCAM_xPosition": pocam_x,
                        "POCAM_yPosition": pocam_y,
                        "Module_xPosition": self._offset(string_pos.x),
                        "Module_yPosition": self._offset(string_pos.y),
                        "Module_zPosition": z_off,
                    }
                )
            all_records.extend(per_flash)

        data = pd.DataFrame(all_records)

        sca, ab = self._lookup_ice_properties(np.array(z_offsets))
        sca_map = dict(zip(mods, sca))
        abs_map = dict(zip(mods, ab))
        data["Scattering"] = data["module"].map(sca_map)
        data["Absorption"] = data["module"].map(abs_map)

        expected_rows = 60 * len(self.frames)
        if len(data) != expected_rows:
            raise AssertionError(
                f"Expected {expected_rows} rows (60 modules x "
                f"{len(self.frames)} flashes) but got {len(data)}"
            )

        self.frame = None
        self.frames = None
        self.pulse = None
        self.module = None

        return data

    def Data_sca(self):
        """Return the full dataset for this file."""
        return self._build_data()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def build_dataset(photon_dir=PHOTON_DIR, n_files=None, verbose=False):
    """
    Build the concatenated training DataFrame.

    n_files: if given, only process the first n_files entries of
             photon_sim_files (useful for smoke tests). None = all files.
    """
    photon_sim_files = os.listdir(photon_dir)
    if n_files is not None:
        photon_sim_files = photon_sim_files[:n_files]

    pocam_config_nums = {get_config_num(f) for f in photon_sim_files}
    icemodel_values = load_icemodel_values(config_nums=pocam_config_nums)
    nu_lookup = load_nu_lookup()
    omgeo = load_omgeo()

    all_data = []
    for pf in photon_sim_files:
        cfg = get_config_num(pf)

        if cfg not in icemodel_values:
            print(f"Skipping {pf}: no matching icemodel folder for config {cfg}")
            continue
        if cfg not in nu_lookup:
            print(f"Skipping {pf}: no nu_sca/nu_abs entry for config {cfg}")
            continue

        nu_sca, nu_abs = nu_lookup[cfg]
        scattering_file = icemodel_values[cfg]

        p = Photon(
            filepath=os.path.join(photon_dir, pf),
            scattering_file=scattering_file,
            nu_sca=nu_sca,
            nu_abs=nu_abs,
            config_num=cfg,
            omgeo=omgeo,
        )
        data = p.Data_sca()

        if verbose:
            print(
                f"{pf}: cfg={cfg} rows={len(data)} "
                f"nonzero_count_frac={(data['count'] > 0).mean():.3f}"
            )

        all_data.append(data)

    if not all_data:
        raise RuntimeError("No files produced data - check paths and configs.")

    return pd.concat(all_data, ignore_index=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run on a small number of files and print diagnostics instead of saving.",
    )
    parser.add_argument(
        "-n",
        "--n-files",
        type=int,
        default=1,
        help="Number of files to process in smoke-test mode (default: 1).",
    )
    parser.add_argument(
        "--photon-dir",
        default=PHOTON_DIR,
        help="Directory containing photon simulation files.",
    )
    parser.add_argument(
        "--output",
        default="full_df.pkl",
        help="Output path for the full dataset (pickle, since residual_times is object dtype).",
    )
    args = parser.parse_args()

    if args.smoke_test:
        print(f"Running smoke test on {args.n_files} file(s)...")
        df = build_dataset(
            photon_dir=args.photon_dir, n_files=args.n_files, verbose=True
        )
        print("\n--- Smoke test summary ---")
        print("shape:", df.shape)
        print("columns:", df.columns.tolist())
        print(df.head())
        print("\nPer-config row counts:")
        print(df.groupby("configuration").size())
        # Basic sanity checks - fail loudly if something looks wrong
        assert df["module"].between(1, 60).all(), "module index out of range"
        assert df["count"].ge(0).all(), "negative photon counts found"
        assert not df["distance"].isna().any(), "NaN distances found"
        print("\nAll smoke-test sanity checks passed.")
    else:
        print("Running full dataset build...")
        df = build_dataset(photon_dir=args.photon_dir, verbose=True)
        print("Final shape:", df.shape)
        df.to_pickle(args.output)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()