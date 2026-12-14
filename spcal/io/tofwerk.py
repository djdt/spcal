"""Loading data from TOFWERK ICP-ToF."""
# Copyright 2023 Thomas Lockwood
# SPDX-License-Identifier: GPL-3.0-or-later

import logging
from pathlib import Path

import h5py
import h5py._hl.files
import numpy as np

logger = logging.getLogger()


def is_tofwerk_file(path: Path) -> bool:
    """Checks if the file is a .h5 file."""
    if not path.exists():
        return False
    return path.suffix.lower() == ".h5"


def calibrate_index_to_mass(
    indices: np.ndarray, mode: int, p: list[float]
) -> np.ndarray:
    """Calibrate sample indicies to mass / charge.

    Args:
        indices: array of sample incidies
        mode: mode from `/FullSpectra/MassCalibMode`
        ps: coefficients from `/FullSpectra/MassCalibration p_`

    Returns:
        calibrated masses
    """

    match mode:
        case 0:  # i = p1 * sqrt(m) + p2
            return np.square((indices - p[1]) / p[0])
        case 1:  # i = p1 / sqrt(m) + p2
            return np.square(p[0] / (indices - p[1]) / p[0])
        case 2:  # i = p1 * m ^ p3 + p2
            return np.power((indices - p[1]) / p[0], 1.0 / p[2])
        case 3:  # i = p1 * sqrt(m) + p2 + p3 * (m - p4) ^ 2
            raise ValueError("perform_mass_calibration: mode 3 not supported.")
        case 4:  # i = p1 * sqrt(m) + p2 + p3 * m ^ 2 + p4 * m + p5
            raise ValueError("perform_mass_calibration: mode 4 not supported.")
        case 5:  # m = p1 * i ^ 2 + p3
            return p[0] * np.square(indices) + p[2]
        case _:
            raise ValueError(f"perform_mass_calibration: unknown mode {mode}.")


def calibrate_mass_to_index(
    masses: np.ndarray, mode: int, p: list[float]
) -> np.ndarray:
    """Calibrate mass / charge to sample indicies.

    Args:
        masses: array of masses
        mode: mode from `/FullSpectra/MassCalibMode`
        ps: coefficients from `/FullSpectra/MassCalibration p_`

    Returns:
        sample indicies
    """

    match mode:
        case 0:  # i = p1 * sqrt(m) + p2
            idx = p[0] * np.sqrt(masses) + p[1]
        case 1:  # i = p1 / sqrt(m) + p2
            idx = p[0] / np.sqrt(masses) + p[1]
        case 2:  # i = p1 * m ^ p3 + p2
            idx = p[0] * np.power(masses, p[2]) + p[1]
        case 3:  # i = p1 * sqrt(m) + p2 + p3 * (m - p4) ^ 2
            raise ValueError("perform_mass_calibration: mode 3 not supported.")
        case 4:  # i = p1 * sqrt(m) + p2 + p3 * m ^ 2 + p4 * m + p5
            raise ValueError("perform_mass_calibration: mode 4 not supported.")
        case 5:  # m = p1 * i ^ 2 + p3
            idx = np.sqrt(masses - p[2] / p[0])
        case _:
            raise ValueError(f"perform_mass_calibration: unknown mode {mode}.")

    return np.around(idx, 0).astype(np.uint32)


def factor_extraction_to_acquisition(h5: h5py._hl.files.File) -> float:
    return float(
        h5.attrs["NbrWaveforms"][0]
        * h5.attrs["NbrBlocks"][0]
        * h5.attrs["NbrMemories"][0]
        * h5.attrs["NbrCubes"][0]
    )


def integrate_tof_data(
    h5: h5py._hl.files.File, idx: np.ndarray | None = None
) -> np.ndarray:
    """Integrates TofData to recreate PeakData.
    Returned data is in ions/extraction for compatibility with PeakData, it can be
    converted to ions/acquisition by via * ``factor_extraction_to_acquisition``.
    Integration is summing from int(lower index limit) + 1 to int(upper index limit).

    Args:
        h5: opened h5 file
        idx: only integrate these peak idx

    Returns:
        data equivilent to PeakData
    """
    tof_data = h5["FullSpectra"]["TofData"]
    peak_table = h5["PeakData"]["PeakTable"]

    if idx is None:
        idx = np.arange(peak_table.shape[0])
    idx = np.asarray(idx)

    mode = h5["FullSpectra"].attrs["MassCalibMode"][0]
    ps = [
        h5["FullSpectra"].attrs["MassCalibration p1"][0],
        h5["FullSpectra"].attrs["MassCalibration p2"][0],
    ]
    if mode in [2, 5]:
        ps.append(h5["FullSpectra"].attrs["MassCalibration p3"][0])

    lower = calibrate_mass_to_index(
        peak_table["lower integration limit"][idx], mode, ps
    )
    upper = calibrate_mass_to_index(
        peak_table["upper integration limit"][idx], mode, ps
    )
    indicies = np.stack((lower - 1, upper), axis=1)

    peaks = np.empty((*tof_data.shape[:-1], lower.size), dtype=np.float32)
    # This is slow since we need to acces many GB of info.
    for i, sample in enumerate(tof_data):
        peaks[i] = np.add.reduceat(sample, indicies.flat, axis=-1)[..., ::2]

    scale_factor = float(
        (h5["FullSpectra"].attrs["SampleInterval"][0] * 1e9)  # mV * index -> mV * ns
        / h5["FullSpectra"].attrs["Single Ion Signal"][0]  # mV * ns -> ions
        / factor_extraction_to_acquisition(h5)  # ions -> ions/extraction
    )

    return peaks * scale_factor


def read_tofwerk_file(
    path: Path | str,
    indicies: np.ndarray | None = None,
    max_size: int | None = None,
    integration: str = "warn",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Reads a TOFWERK TofDaq .hdf and returns peak data and peak info.

    Args:
        path: path to .hdf archive
        indicies: limit extraction to these indexs in the peak table
        max_size: read only this many acquistions
        integration: control re-integration, ('force', 'warn', 'raise')

    Returns:
        array of signals, possibly re-integrated
        array of data in PeakTable
        array of acquisition times
        dict of top level attributes

    """
    if isinstance(path, str):  # pragma: no cover, trivial
        path = Path(path)

    with h5py.File(path) as h5:
        if "PeakData" in h5["PeakData"] and integration != "force":
            peak_data: np.ndarray = h5["PeakData"]["PeakData"][:max_size]
        elif (
            "TofData" in h5["FullSpectra"]
        ):  # pragma: no cover, covered in integrate_tof_data
            if integration == "warn":  # pragma: no cover
                logger.warning(
                    f"PeakData missing from TOFWERK file {path.stem}, integrating"
                )
            elif integration == "raise":  # pragma: no cover
                raise ValueError(f"PeakData missing from TOFWERK file {path.stem}")
            peak_data = integrate_tof_data(h5)[:max_size]
        else:  # pragma: no cover
            raise ValueError(
                f"PeakData and ToFData are missing, {path.stem} is an invalid file"
            )

        peak_data = np.reshape(peak_data, (-1, peak_data.shape[-1]))
        peak_data *= factor_extraction_to_acquisition(h5)

        peak_table: np.ndarray = h5["PeakData"]["PeakTable"][:]

        time_per_buf: float = h5["TimingData"].attrs["BlockPeriod"][0]
        times: np.ndarray = h5["TimingData"]["BufTimes"][:max_size]
        times = (
            times[:, :, None]
            + np.linspace(
                0.0, time_per_buf * 1e-9, h5.attrs["NbrSegments"][0], endpoint=False
            )[None, None, :]
        ).ravel()

        attrs = {
            key: val.decode() if isinstance(val, bytes) else str(val)
            for key, val in h5.attrs.items()
        }

    if indicies is not None:
        peak_data = peak_data[:, indicies]
        peak_table = peak_table[indicies]

    return peak_data, peak_table, times, attrs
