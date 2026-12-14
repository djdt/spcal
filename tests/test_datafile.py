import tarfile
from pathlib import Path

import numpy as np
import pytest

from spcal import datafile
from spcal.isotope import ISOTOPE_TABLE, SPCalIsotopeExpression


@pytest.fixture(scope="module")
def agilent_datafile_path(tmp_path_factory, test_data_path: Path) -> Path:
    outpath = tmp_path_factory.mktemp("agilent")
    with tarfile.open(test_data_path.joinpath("agilent/test_au.tar.gz")) as tar:
        tar.extractall(outpath)
    return outpath.joinpath("test_au.d")


def test_spcal_datafile():
    df = datafile.SPCalDataFile("text", Path(), np.linspace(1, 2, 101))

    assert df._event_time is None
    assert df.event_time == 0.01
    assert df.total_time == 1.01
    assert not df.isTOF()
    assert df._event_time is not None  # test cache


def test_spcal_datafile_text_agilent(test_data_path: Path):
    path = test_data_path.joinpath("text/agilent_au50nm.csv")
    df = datafile.SPCalTextDataFile.load(path, skip_rows=4)

    assert df.num_events == 9996
    assert np.isclose(df.event_time, 100e-6)
    assert np.isclose(df.total_time, 9996 * 100e-6)
    assert not df.isTOF()
    assert not df.cps

    assert df.isotopes == [ISOTOPE_TABLE[("Au", 197)]]
    assert list(df.isotope_table.values()) == ["Au197"]

    assert np.isclose(np.median(df[df.isotopes[0]]), 1.0)
    assert np.isclose(df[df.isotopes[0]].max(), 439.67)

    info = df.information()
    assert info["DataFile"]["format"] == "text"
    assert info["DataFile"]["event time"] == "100 µs"
    assert info["DataFile"]["total time"] == "0:00:00.999600"
    assert info["DataFile"]["number events"] == "9996"
    assert info["DataFile"]["number isotopes"] == "1"

    assert info["TextOptions"]["delimiter"] == ","
    assert info["TextOptions"]["skip rows"] == "4"
    assert info["TextOptions"]["intensity units"] == "Counts"
    assert info["TextOptions"]["original isotope names"] == "Au197"

    df = datafile.SPCalTextDataFile.load(path, skip_rows=4, override_event_time=1.0)
    assert np.isclose(df.event_time, 1.0)
    assert np.isclose(df.total_time, 9996.0)


def test_spcal_datafile_text_agilent_cps(test_data_path: Path):
    path = test_data_path.joinpath("text/agilent_negative_test.csv")
    df = datafile.SPCalTextDataFile.load(path, skip_rows=4, cps=True)

    assert np.all(np.isfinite(df[df.isotopes[0]]))
    assert np.all(df[df.isotopes[0]] >= 0.0)
    assert np.isclose(np.max(df[df.isotopes[0]]), 39.62782)

    info = df.information()
    assert info["TextOptions"]["intensity units"] == "CPS"


def test_spcal_datafile_text_icap(test_data_path: Path):
    path = test_data_path.joinpath("text/thermo_icap_export.csv")

    with pytest.raises(NameError):
        datafile.SPCalTextDataFile.load(path, skip_rows=2)

    df = datafile.SPCalTextDataFile.load(
        path,
        skip_rows=2,
        drop_fields=["Number", "Time_80Se_|_80Se.16O"],
        isotope_table={ISOTOPE_TABLE[("Se", 80)]: "Intensity_(cps)_80Se_|_80Se.16O"},
        cps=True,
    )
    assert df.num_events == 1000
    assert np.isclose(df.event_time, 50e-6)
    assert np.isclose(df.total_time, 1000 * 50e-6)
    assert not df.isTOF()
    assert df.cps

    assert df.isotopes == [ISOTOPE_TABLE[("Se", 80)]]

    assert np.isclose(df[df.isotopes[0]].max(), 2.0, atol=0.1)  # check cps

    info = df.information()
    assert info["DataFile"]["format"] == "text"

    assert info["TextOptions"]["delimiter"] == ","
    assert info["TextOptions"]["skip rows"] == "2"
    assert info["TextOptions"]["intensity units"] == "CPS"
    assert (
        info["TextOptions"]["original isotope names"]
        == "Intensity_(cps)_80Se_|_80Se.16O"
    )


def test_spcal_datafile_text_nu(test_data_path: Path):
    path = test_data_path.joinpath("text/nu_export_auag.csv")

    df = datafile.SPCalTextDataFile.load(
        path,
        skip_rows=1,
        drop_fields=["Time_(ms)"],
        isotope_table={
            ISOTOPE_TABLE[("Ag", 107)]: "106.905_-_seg_Full_mass_spectrum_att_1",
            ISOTOPE_TABLE[("Ag", 109)]: "108.905_-_seg_Full_mass_spectrum_att_1",
            ISOTOPE_TABLE[("Au", 197)]: "196.967_-_seg_Full_mass_spectrum_att_1",
        },
    )
    assert df.times.size == 999
    assert df.num_events == 999
    assert np.isclose(df.event_time, 4.852e-5)
    assert np.isclose(df.total_time, 999 * 4.852e-5)
    assert df.isTOF()

    assert np.isclose(np.mean(df[ISOTOPE_TABLE[("Ag", 107)]]), 0.006001689)
    assert np.isclose(np.mean(df[ISOTOPE_TABLE[("Ag", 109)]]), 0.004975563)
    assert np.isclose(np.mean(df[ISOTOPE_TABLE[("Au", 197)]]), 0.002678757)

    assert df.spectra(np.array([[10, 20]])).shape == (1, 3)

    info = df.information()
    assert info["DataFile"]["format"] == "text"
    assert info["DataFile"]["number isotopes"] == "3"

    assert info["TextOptions"]["delimiter"] == ","
    assert info["TextOptions"]["skip rows"] == "1"
    assert info["TextOptions"]["intensity units"] == "Counts"
    assert (
        info["TextOptions"]["original isotope names"]
        == "106.905_-_seg_Full_mass_spectrum_att_1,108.905_-_seg_Full_mass_spectrum_att_1,196.967_-_seg_Full_mass_spectrum_att_1"
    )


def test_spcal_datafile_text_tofwerk(test_data_path: Path):
    path = test_data_path.joinpath("text/tofwerk_export_au.csv")
    df = datafile.SPCalTextDataFile.load(
        path,
        skip_rows=1,
        drop_fields=["Index", "timestamp_(s)"],
        isotope_table={ISOTOPE_TABLE[("Au", 197)]: "[197Au]+_(cts)"},
    )

    assert df.num_events == 999
    assert np.isclose(df.event_time, 0.9999e-3)
    assert np.isclose(df.total_time, 999 * 0.9999e-3)

    assert np.isclose(np.mean(df[ISOTOPE_TABLE[("Au", 197)]]), 2.142439)

    assert df.spectra(np.array([[10, 20]])).shape == (1, 1)


def test_spcal_datafile_agilent(agilent_datafile_path: Path):
    df = datafile.SPCalAgilentDataFile.load(agilent_datafile_path, channel="Counts")

    assert df.channel == "Counts"

    assert len(df.isotopes) == 1

    assert np.isclose(np.mean(df.dataForIsotope(df.isotopes[0])), 62.138)
    assert np.isclose(df.masses[0], 196.96656)
    assert df.num_events == 60000
    assert df.signals.shape == (60000, 1)
    assert np.isclose(df.event_time, 1e-3)
    assert not df.isTOF()

    info = df.information()
    assert info["DataFile"]["format"] == "agilent"
    assert info["AgilentOptions"]["channel"] == "Counts"
    assert "Device 1" in info


def test_spcal_datafile_nu(test_data_path: Path):
    path = test_data_path.joinpath("nu/normal/run.info")
    df = datafile.SPCalNuDataFile.load(path)

    assert df.times.size == 40
    assert df.num_events == 40
    assert df.event_time == 9.824e-5

    assert len(df.masses) == 127
    assert df.signals.shape == (40, 127)
    assert len(df.isotopes) == 188

    assert np.isclose(np.nanmean(df[ISOTOPE_TABLE[("Au", 197)]]), 3.9454572)
    assert df.isotope_table[ISOTOPE_TABLE[("Au", 197)]] == 114

    assert df.spectra(np.array([[10, 20]])).shape == (1, 127)

    info = df.information()
    assert info["DataFile"]["format"] == "nu"
    assert info["DataFile"]["event time"] == "98.24 µs"
    assert info["DataFile"]["number events"] == "40"
    assert info["DataFile"]["number isotopes"] == "188"

    assert info["NuOptions"]["cycle number"] == "All"
    assert info["NuOptions"]["segment number"] == "All"
    assert info["NuOptions"]["max mass diff"] == "0.0500"
    assert info["NuOptions"]["integ files used"] == "0 to end"

    assert "RunInfo" in info


def test_spcal_datafile_nu_blanking(test_data_path: Path):
    path = test_data_path.joinpath("nu/autoblank/run.info")
    df = datafile.SPCalNuDataFile.load(path, autoblank="off")

    regions = df.blankingForIsotope(ISOTOPE_TABLE[("Fe", 56)])
    assert len(regions) == 0

    df.autoblanking = "regions"
    regions = df.blankingForIsotope(ISOTOPE_TABLE[("Fe", 56)])
    assert len(regions) == 6
    regions = df.blankingForIsotope(ISOTOPE_TABLE[("Zr", 90)])
    assert len(regions) == 26

    expr = SPCalIsotopeExpression(
        "FeZr", ("+", ISOTOPE_TABLE[("Fe", 56)], ISOTOPE_TABLE[("Zr", 90)])
    )
    regions = df.blankingForIsotope(expr)
    assert len(regions) == 32

    # this data is not tuned correctly so without diff the Zr90 is not blanked
    df.max_mass_diff = 0.01
    regions = df.blankingForIsotope(ISOTOPE_TABLE[("Zr", 90)])
    assert len(regions) == 0

    df.autoblanking = "all"
    regions = df.blankingForIsotope(ISOTOPE_TABLE[("Fe", 56)])
    assert len(regions) == 64

    regions = df.blankingForIsotope(expr)
    assert len(regions) == 64  # no duplication


def test_spcal_datafile_nu_integ_range(test_data_path: Path):

    path = test_data_path.joinpath("nu/normal")
    df = datafile.SPCalNuDataFile.load(path, first_integ_file=1, last_integ_file=2)
    assert not np.any(np.isnan(df.signals))
    assert df.times.size == 10
    assert df.num_events == 10


def test_spcal_datafile_tofwerk(test_data_path: Path):
    path = test_data_path.joinpath("tofwerk/tofwerk_testdata.h5")
    df = datafile.SPCalTOFWERKDataFile.load(path)

    assert df.signals.shape[-1] == 7
    assert df.masses.shape[0] == 7
    # assert len(df.isotopes) == 7  # ions are removed

    assert df.num_events == 110000
    assert np.isclose(df.event_time, 9.2e-5)

    assert np.isclose(np.mean(df[ISOTOPE_TABLE[("Ru", 104)]]), 4.40449)

    assert df.spectra(np.array([[10, 20]])).shape == (1, 7)

    info = df.information()
    assert info["DataFile"]["format"] == "tofwerk"
    assert info["DataFile"]["event time"] == "92 µs"
    assert info["DataFile"]["number events"] == "110000"
    assert info["DataFile"]["number isotopes"] == "7"

    assert "HDF5" in info
