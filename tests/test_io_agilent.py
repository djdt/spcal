import tarfile
from pathlib import Path

import numpy as np
import pytest

from spcal.io import agilent, text


@pytest.fixture(scope="module")
def agilent_datafile_path(tmp_path_factory, test_data_path: Path) -> Path:
    outpath = tmp_path_factory.mktemp("agilent")
    with tarfile.open(test_data_path.joinpath("agilent/test_au.tar.gz")) as tar:
        tar.extractall(outpath)
    return outpath.joinpath("test_au.d")


def test_is_agilent_datafile(agilent_datafile_path: Path):
    assert agilent.is_agilent_datafile(agilent_datafile_path)


def test_agilent_datafile_mass_info(agilent_datafile_path: Path):
    massinfo = agilent.datafile_mass_info(agilent_datafile_path)

    assert massinfo.size == 1
    assert massinfo["segment"] == 1
    assert massinfo["name"] == "Au"
    assert massinfo["mz"] == 197
    assert massinfo["mz2"] == 197
    assert np.isclose(massinfo["acctime"], 0.001)


def test_agilent_read_datafile(agilent_datafile_path: Path):
    # massinfo tested above
    signals, _, times = agilent.read_datafile(agilent_datafile_path)

    assert signals.size == times.size == 60000
    assert signals.shape[1] == 1
    assert np.isclose(np.mean(signals), 62.138)
    assert np.isclose(np.amax(signals), 149841)

    assert np.isclose(times[1] - times[0], 0.001)
    assert np.isclose(times[-1], 60.0211)


def test_agilent_read_datafile_versus_text(
    test_data_path: Path, agilent_datafile_path: Path
):
    # massinfo tested above
    signals, _, times = agilent.read_datafile(agilent_datafile_path)

    data = text.read_single_particle_file(  # file is in CPS
        test_data_path.joinpath("agilent/test_au.csv"), skip_rows=4
    )
    csv_signals = data["Au197"]
    csv_times = data["Time_[Sec]"]

    assert np.allclose(
        signals[:1000, 0], csv_signals / 1e3, atol=1e-4
    )  # only 1000 points in csv, only 4 d.p.
    assert np.allclose(times[:1000], csv_times, atol=1e-4)


# @pytest.mark.skip("tested in test_read_agilent_datafile")
# def test_agilent_read_msscan():
#     pass
#
# @pytest.mark.skip("tested in test_read_agilent_datafile")
# def test_agilent_read_msprofile():
#     pass


def test_agilent_read_xml_devices(agilent_datafile_path: Path):
    info = agilent.read_xml_devices(
        agilent_datafile_path.joinpath("AcqData/Devices.xml")
    )
    assert "Device 1" in info
    assert info["Device 1"]["Name"] == "ICPQQQ"
    assert info["Device 1"]["ModelNumber"] == "G3665A"
    assert info["Device 1"]["SerialNumber"] == "SG00000000"
