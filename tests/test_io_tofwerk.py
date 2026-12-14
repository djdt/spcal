from pathlib import Path

import h5py
import numpy as np
import pytest

from spcal.io.tofwerk import (
    calibrate_index_to_mass,
    calibrate_mass_to_index,
    factor_extraction_to_acquisition,
    integrate_tof_data,
    is_tofwerk_file,
    read_tofwerk_file,
)


def test_is_tofwerk_file(test_data_path: Path):
    assert is_tofwerk_file(test_data_path.joinpath("tofwerk/tofwerk_testdata.h5"))
    assert not is_tofwerk_file(test_data_path.joinpath("text/text_normal.csv"))
    assert not is_tofwerk_file(test_data_path.joinpath("tofwerk/non_existant.h5"))


def test_calibration_modes():
    x = np.arange(1, 10)
    for mode in [0, 1, 2, 5]:
        masses = calibrate_index_to_mass(x, mode, [1.0, -2.0, 3.0])
        idx = calibrate_mass_to_index(masses, mode, [1.0, -2.0, 3.0])
        assert np.all(x == idx)

    for mode in [3, 4, -1]:
        with pytest.raises(ValueError):
            calibrate_index_to_mass(x, mode, [1.0, -2.0, 3.0])
        with pytest.raises(ValueError):
            calibrate_mass_to_index(x, mode, [1.0, -2.0, 3.0])


def test_calibration(test_data_path: Path):
    path = test_data_path.joinpath("tofwerk/tofwerk_testdata.h5")
    with h5py.File(path, "r") as h5:
        mass: np.ndarray = h5["FullSpectra"]["MassAxis"][:]
        ps = [
            h5["FullSpectra"].attrs["MassCalibration p1"][0],
            h5["FullSpectra"].attrs["MassCalibration p2"][0],
            h5["FullSpectra"].attrs["MassCalibration p3"][0],
        ]
    idx = np.arange(mass.size)

    # From file, unable to test other modes
    mode = 2

    mass_to_idx = np.around(calibrate_mass_to_index(mass, mode, ps), 0).astype(int)
    assert np.all(mass_to_idx == idx)

    idx_to_mass = calibrate_index_to_mass(idx, mode, ps)
    assert np.allclose(idx_to_mass, mass)


def test_integrate(test_data_path: Path):
    path = test_data_path.joinpath("tofwerk/tofwerk_integ.h5")
    with h5py.File(path, "r") as h5:
        data = integrate_tof_data(h5)
        peak_data: np.ndarray = h5["PeakData"]["PeakData"][:]

    assert data.shape[-1] == 1
    assert data.shape == peak_data.shape

    assert np.allclose(data, peak_data)


def test_factor_extraction_to_acquisition(test_data_path: Path):
    path = test_data_path.joinpath("tofwerk/tofwerk_testdata.h5")
    with h5py.File(path, "r") as h5:
        assert factor_extraction_to_acquisition(h5) == 2

    path = test_data_path.joinpath("tofwerk/tofwerk_integ.h5")
    with h5py.File(path, "r") as h5:
        assert factor_extraction_to_acquisition(h5) == 66


def test_read_tofwerk_file_au(test_data_path: Path):
    path = test_data_path.joinpath("tofwerk/tofwerk_integ.h5")
    signals, peak_table, times, _ = read_tofwerk_file(path)

    assert len(peak_table) == 1
    assert peak_table["label"][-1] == b"[197Au]+"
    assert peak_table["mass"][-1] == 196.96602

    assert signals.shape == (5010, 1)
    assert np.isclose(signals[:, -1].mean(), 0.128965)
    assert np.isclose(signals[:, -1].max(), 216.76889)

    assert np.isclose(np.mean(np.diff(times)), 2e-3, atol=1e-6)


def test_read_tofwerk_file(test_data_path: Path):
    path = test_data_path.joinpath("tofwerk/tofwerk_testdata.h5")
    signals, peak_table, times, attrs = read_tofwerk_file(path)

    assert len(peak_table) == 7
    assert peak_table["label"][-1] == b"[104Ru]+"
    assert peak_table["mass"][-1] == 103.90488

    assert signals.shape == (110000, 7)
    assert np.isclose(signals[:, -1].mean(), 4.40449)
    assert np.isclose(signals[:, -1].max(), 3031.427)

    assert np.isclose(np.mean(np.diff(times)), 92e-6)

    assert attrs["IonMode"] == "positive"
    assert attrs["NbrSamples"] == "[63232]"


def test_read_tofwerk_file_index(test_data_path: Path):
    path = test_data_path.joinpath("tofwerk/tofwerk_testdata.h5")
    signals, peak_table, _, _ = read_tofwerk_file(path, indicies=np.array([0, 1]))

    assert len(peak_table) == 2
    assert peak_table["label"][0] == b"[32S]+"

    assert signals.shape == (110000, 2)
