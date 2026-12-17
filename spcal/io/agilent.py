"""Agilent batch binary data import"""
# Copyright 2026 Thomas Lockwood
# SPDX-License-Identifier: GPL-3.0-or-later

from pathlib import Path
from xml.etree import ElementTree

import numpy as np


# === Batch .b ===
def is_agilent_batch(path: Path) -> bool:
    """Tests if the path is an Agilent batch directory."""
    if not path.is_dir():
        return False

    if not path.joinpath("Method/BatchLog.xml").exists():
        return False

    for p in path.iterdir():
        if is_agilent_datafile(p):
            return True

    return False


def read_xml_acquisition_method(
    path: Path,
) -> tuple[dict[str, str], list[dict[str, str]], list[dict[str, str]]]:
    """Reads the AcqMethod.xml.

    Args:
        path: to AcqMethod.xml, in the Method folder

    Returns:
        acq method, elements, tunes
    """

    xml = ElementTree.parse(path)
    ns = "{Acquistion}"
    method = {}
    elem = xml.find(f"{ns}AcquisitionMethod")
    if elem is not None:
        method = {child.tag.lstrip(ns): child.text or "" for child in elem}

    elements = []
    for elem in xml.iter(f"{ns}IcpmsElement"):
        tags = {child.tag.lstrip(ns): child.text or "" for child in elem}
        elements.append(tags)

    tunes = []
    for elem in xml.iter(f"{ns}IcpmsOptimize"):
        tags = {child.tag.lstrip(ns): child.text or "" for child in elem}
        tunes.append(tags)

    return method, elements, tunes


def read_xml_batch_log(path: Path) -> list[dict[str, str]]:
    """Reads the BatchLog.xml into a list of dictionaries.

    Keys include 'BatchLogID', 'SampleLogID', 'AcqDateTime', 'AcqResult', 'DataFileName',
    'DilutionResult', 'OperatorName', 'SampleName', 'SamplePosition', 'SampleType', 'CalibrationLevel'.

    Args:
        path: to BatchLog.xml, in the Method folder

    Returns:
        list of dicts
    """

    xml = ElementTree.parse(path)
    batch_log = []
    for elem in xml.iter("{BatchLog}BatchLogInfo"):
        tags = {child.tag.lstrip("{BatchLog}"): child.text or "" for child in elem}
        batch_log.append(tags)
    return batch_log


def read_xml_data_acquisition_method(
    path: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Reads the DAMethod.batch.xml into two lists of dictionaries.

    The first contains 'TargetCompound's, including keys: 'BatchLogID', 'SampleLogID', 'CompoundID', 'CompoundName',
    'CompoundType', 'ConcentrationUnits', 'ISTDCompoundID', 'ISTDFlag', 'Multiplier', 'MZ', 'SelectedMZ', "ISTDMZ'.

    The second contains 'Calibration's including keys: 'BatchLogID', 'SampleLogID', 'CompoundID', 'LevelID',
    'CalibrationID', 'LevelConcentration', LevelEnable', 'LevelName', 'LevelNameForDisplay'.

    Args:
        path: to DAMethod.batch.xml, in the Method folder

    Returns:
        tuple of two list of dicts
    """

    xml = ElementTree.parse(path)
    ns = "{Quantitation}"
    targets = []
    calibrations = []
    for elem in xml.iter(f"{ns}TargetCompound"):
        tags = {child.tag.lstrip(ns): child.text or "" for child in elem}
        targets.append(tags)

    for elem in xml.iter(f"{ns}Calibration"):
        tags = {child.tag.lstrip(ns): child.text or "" for child in elem}
        calibrations.append(tags)

    return targets, calibrations


# === Datafile .d ===
def is_agilent_datafile(path: Path) -> bool:
    """Tests if ``path`` is an Agilent .d directory.

    Returns:
        True if valid path
    """
    if not path.is_dir():  # pragma: no cover, trivial
        return False

    required_paths = [
        "AcqData/MSTS_XSpecific.xml",
        "AcqData/MSScan.bin",
        "AcqData/MSProfile.bin",
    ]
    return all(path.joinpath(x).exists() for x in required_paths)


def datafile_mass_info(path: Path) -> np.ndarray:
    """Reads the names and masses from `MSTS_XSpecific.xml`.

    If a MS/MS instrument is used, the masses are updated using `MSTS_XAddition.xml`.

    Args:
        path: path to datafile firectory

    Returns:
        structured array of type (time_segment, name, mz, mz2, acctime)
    """

    msts_xspecific_path = path.joinpath("AcqData", "MSTS_XSpecific.xml")
    msts_xaddition_path = path.joinpath("MSTS_XAddition.xml")

    if msts_xspecific_path.exists():
        masses = read_xml_msts_xspecific(msts_xspecific_path)
    else:  # pragma: no cover
        raise FileNotFoundError("MSTS_XSpecific.xml not found.")

    if msts_xaddition_path.exists():
        xaddition = read_xml_msts_xaddition(msts_xaddition_path)
        for record in xaddition:
            masses["mz"][masses["segment"] == record["segment"]] = record["mz"]
            masses["mz2"][masses["segment"] == record["segment"]] = record["mz2"]

    return masses


def read_datafile(
    path: Path, time_segment: int = 1, channel: str = "Counts"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reads a .d data directory.

    Args:
        path: path to .d dir
        time_segment: filter to this time segment

    Returns:
        array of signals for M elements, shape (N, M)
        array of mass info, see ``spcal.io.agilent.datafile_mass_info``
        array of times in seconds, shape N
    """
    masses = datafile_mass_info(path)
    msscan = read_msscan(path.joinpath("AcqData", "MSScan.bin"))
    msprofile = read_msprofile(path.joinpath("AcqData", "MSProfile.bin"), len(masses))

    mask = msscan["TimeSegmentID"] == time_segment

    offsets = (msscan["SpectrumParamValues"]["SpectrumOffset"] - 68) // msscan[
        "SpectrumParamValues"
    ]["ByteCount"][mask]
    signals = msprofile[offsets][channel]
    return signals, masses, msscan["ScanTime"][mask] * 60.0


# binary import
def read_msscan(path: Path):
    """Reads information from a `MSScan.bin` file, located in the AcqData directory.

    This binary file contains the information about each acquisition event,
    including the offsets to the data stored in `MSProfile.bin`.

    Args:
        path: path to file

    Returns:
        structured array of data
    """
    msscan_magic_number = 257
    msscan_header_size = 68
    msscan_dtype = np.dtype(
        [
            ("ScanID", np.int32),
            ("ScanMethodID", np.int32),
            ("TimeSegmentID", np.int32),
            ("ScanTime", np.float64),
            ("MSLevel", np.int32),
            ("ScanType", np.int32),
            ("TIC", np.float64),
            ("BasePeakMZ", np.float64),
            ("BasePeakValue", np.float64),
            ("Status", np.int32),
            ("IonMode", np.int32),
            ("IonPolarity", np.int32),
            ("SamplingPeriod", np.float64),
            (
                "SpectrumParamValues",
                np.dtype(
                    [
                        ("SpectrumFormatID", np.int32),
                        ("SpectrumOffset", np.int64),
                        ("ByteCount", np.int32),
                        ("PointCount", np.int32),
                        ("MinX", np.float64),
                        ("MaxX", np.float64),
                        ("MinY", np.float64),
                        ("MaxY", np.float64),
                    ]
                ),
            ),
            (
                "XSpecificParamType",
                np.dtype([("Offset", np.int64), ("ByteCount", np.int32)]),
            ),
        ]
    )

    with path.open("rb") as fp:
        if (
            int.from_bytes(fp.read(4), "little") != msscan_magic_number
        ):  # pragma: no cover
            raise OSError("Invalid header for MSScan.")
        fp.seek(msscan_header_size + 20)
        offset = int.from_bytes(fp.read(4), "little")
        fp.seek(offset)
        return np.frombuffer(fp.read(), dtype=msscan_dtype)


def read_msscan_xspecific(path: Path) -> np.ndarray:  # pragma: no cover
    """Reads the `MSScan_XSpecific.bin` binary.

    This is unused here as it seems to only contain `IonDetectorMode`, so is only included for completeness.

    Args:
        path: path to file

    Returns:
        structred array of data
    """
    msscan_xspecific_magic_number = 275
    msscan_xspecific_header_size = 68
    msscan_xspecific_dtype = np.dtype([("_", np.int32), ("mz", np.float64)])

    with path.open("rb") as fp:
        if int.from_bytes(fp.read(4), "little") != msscan_xspecific_magic_number:
            raise OSError("Invalid header for MSScan.")
        fp.seek(msscan_xspecific_header_size)
        return np.frombuffer(fp.read(), dtype=msscan_xspecific_dtype)


def read_msprofile(path: Path, n: int) -> np.ndarray:
    """Reads the `MSProfile.bin` file, that contains recorded signals.

    The offsets for each element / ID can be found in `MSScan.bin`.
    It is recommended to read the 'Counts' signal, as this has the P/A factors applied.

    Args:
        path: path to file
        n: number of acquired channels / elements

    Returns:
        structred array of data ('ID', 'Counts', 'Digital', 'Analog')
    """

    msprofile_magic_number = 258
    msprofile_header_size = 68

    def get_msprofile_dtype(n: int):
        return np.dtype(
            [
                ("ID", np.float32, n),
                ("Counts", np.float64, n),
                ("Analog", np.float64, n),
                ("Digital", np.float64, n),
            ]
        )

    with path.open("rb") as fp:
        if (
            int.from_bytes(fp.read(4), "little") != msprofile_magic_number
        ):  # pragma: no cover
            raise OSError("Invalid header for MSProfile.")
        fp.seek(msprofile_header_size)
        return np.frombuffer(fp.read(), dtype=get_msprofile_dtype(n))


# xml import
def read_xml_devices(path: Path) -> dict[str, dict[str, str]]:
    """Reads device information to a dictionary.

    Args:
        path: path to the .d directory

    Returns:
        dict of subdicts for each device
    """
    info = {}
    xml = ElementTree.parse(path)
    for device in xml.iter("Device"):
        info[f"Device {device.attrib['DeviceID']}"] = {}
        for child in device:
            if child.text is not None:
                info[f"Device {device.attrib['DeviceID']}"][child.tag] = child.text
    return info


def read_xml_msts_xspecific(path: Path) -> np.ndarray:
    """Reads the `MSTS_XSpecific.xml` file.

    This file contains the names and accumulation time for each channel / isotope.
    The returned array contains the field 'mz2', this is not read here but must be populated
    using the `MSTS_XAddition.xml` file.

    Args:
        path: path to file

    Returns:
        array of type ('segment', 'name', 'mz', 'mz2', 'acctime')
    """

    xspecific_dtype = np.dtype(
        [
            # ("id", np.int32),
            ("segment", np.int32),
            ("name", "U32"),
            ("mz", np.int32),
            ("mz2", np.int32),
            ("acctime", np.float64),
        ]
    )
    xml = ElementTree.parse(path)
    mass_list = []
    for record in xml.iter("IonRecord"):
        segment = int(record.attrib["TimeSegmentID"])
        for mass in record.iter("Masses"):
            mz = int(mass.findtext("Mass", "-1"))
            name = mass.findtext("Name", "")
            acctime = float(mass.findtext("AccumulationTime", np.nan))
            mass_list.append((segment, name, mz, -1, acctime))
    return np.array(mass_list, dtype=xspecific_dtype)


def read_xml_msts_xaddition(path: Path) -> np.ndarray:
    """Reads the `MSTS_XAddition.xml` file.

    This file contains the precursor and product ion for MS/MS instruments.

    Args:
        path: path to file

    Returns:
        array of type ('segment', 'index', 'mz', 'mz2')
    """
    xaddition_dtype = np.dtype(
        [
            # ("id", np.int32),
            ("segment", np.int32),
            ("index", np.int32),
            ("mz", np.int32),
            ("mz2", np.int32),
        ]
    )
    xml = ElementTree.parse(path)
    mass_list = []
    for record in xml.iter("MSTS_XAddition"):
        segment = int(record.attrib["TimeSegmentID"])
        indexed_masses = record.find("IndexedMasses")
        if indexed_masses is None:  # pragma: no cover
            raise ValueError("could not find IndexedMasses")
        for msts_index in indexed_masses.iter("MSTS_XAddition_IndexedMasses"):
            index = int(msts_index.findtext("Index", "-1"))
            mz = int(msts_index.findtext("PrecursorIonMZ", "-1"))
            mz2 = int(msts_index.findtext("ProductIonMZ", "-1"))
            mass_list.append((segment, index, mz, mz2))
    return np.array(mass_list, dtype=xaddition_dtype)
