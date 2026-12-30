import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from spcal.datafile import SPCalDataFile
from spcal.gui.modelviews import DataFileRole, IsotopeRole
from spcal.isotope import SPCalIsotopeBase, SPCalIsotopeExpression

logger = logging.getLogger(__name__)


class ResponseModel(QtCore.QAbstractTableModel):
    def __init__(self, read_only: bool = False, parent: QtCore.QObject | None = None):
        super().__init__(parent)
        self.isotopes: Sequence[SPCalIsotopeBase] = []
        self.values: dict[SPCalDataFile, dict[SPCalIsotopeBase, float | None]] = {}

        self.read_only = read_only
        self.value_flags: dict[
            SPCalDataFile, dict[SPCalIsotopeBase, tuple[QtGui.QIcon, str]]
        ] = {}

    def columnCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex | None = None,
    ) -> int:
        if parent is None:
            parent = QtCore.QModelIndex()
        if parent.isValid():
            return 0
        return len(self.isotopes)

    def rowCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex | None = None,
    ) -> int:
        if parent is None:
            parent = QtCore.QModelIndex()
        if parent.isValid():
            return 0
        return len(self.values)

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.ItemDataRole.DisplayRole,
    ):
        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            if orientation == QtCore.Qt.Orientation.Horizontal:
                return str(self.isotopes[section])
            else:
                return list(self.values.keys())[section].path.stem

    def flags(
        self, index: QtCore.QModelIndex | QtCore.QPersistentModelIndex
    ) -> QtCore.Qt.ItemFlag:
        flags = super().flags(index)
        if index.isValid():
            data_file = list(self.values.keys())[index.row()]
            isotope = self.isotopes[index.column()]
            if (
                isinstance(isotope, SPCalIsotopeExpression)
                and isotope.validForIsotopes(data_file.isotopes)
                or isotope in data_file.selected_isotopes
            ):
                if not self.read_only:
                    flags |= QtCore.Qt.ItemFlag.ItemIsEditable
            else:
                flags &= ~QtCore.Qt.ItemFlag.ItemIsEnabled
        return flags

    def data(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        role: int = QtCore.Qt.ItemDataRole.EditRole,
    ) -> Any:
        if not index.isValid():
            return None

        if role in [
            QtCore.Qt.ItemDataRole.DisplayRole,
            QtCore.Qt.ItemDataRole.EditRole,
        ]:
            data_file = list(self.values.keys())[index.row()]
            isotope = self.isotopes[index.column()]
            return self.values[data_file].get(isotope, None)
        elif role == QtCore.Qt.ItemDataRole.BackgroundRole:
            if not index.flags() & QtCore.Qt.ItemFlag.ItemIsEnabled:
                return QtGui.QBrush(
                    QtWidgets.QApplication.palette().color(
                        QtGui.QPalette.ColorGroup.Inactive,
                        QtGui.QPalette.ColorRole.Window,
                    )
                )
        elif role == DataFileRole:
            return list(self.values.keys())[index.row()]
        elif role == IsotopeRole:
            return self.isotopes[index.column()]
        elif role in [
            QtCore.Qt.ItemDataRole.DecorationRole,
            QtCore.Qt.ItemDataRole.ToolTipRole,
        ]:
            data_file = list(self.values.keys())[index.row()]
            isotope = self.isotopes[index.column()]
            if data_file in self.value_flags:
                flag = self.value_flags[data_file].get(isotope, None)
                if flag is not None:
                    return (
                        flag[0]
                        if role == QtCore.Qt.ItemDataRole.DecorationRole
                        else flag[1]
                    )

    def setData(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        value: Any,
        role: int = QtCore.Qt.ItemDataRole.EditRole,
    ) -> bool:
        if not index.isValid():
            return False

        if role == QtCore.Qt.ItemDataRole.EditRole:
            data_file = list(self.values.keys())[index.row()]
            isotope = self.isotopes[index.column()]
            if value is not None:
                value = float(value)
            self.values[data_file][isotope] = value
            self.dataChanged.emit(index, index)
            return True

        return False


class ResponseIntensityModel(ResponseModel):
    """A DataFileIsotopeModel used to calculate and store calibration intensities"""

    def __init__(self, parent: QtCore.QObject | None = None):
        super().__init__(True, parent)

    def calculateIntensities(
        self,
        data_file: SPCalDataFile | None = None,
        exclusion_regions: list[tuple[float, float]] | None = None,
    ):
        """Fills the table with intensities calculated from the `data_file`.

        Also sets the drift and RSD flags in the table.

        Args:
            data_file: file to calculate, or None for all exisiting
            exclusion_regions: any excludion regions from the file
        """

        if exclusion_regions is None:
            exclusion_regions = []

        def drift_stat(x: np.ndarray, nblocks: int = 100):
            n = x.size // nblocks
            view = np.reshape(x[: nblocks * n], (nblocks, n))

            means = np.mean(view, axis=1)
            std = np.median(np.std(view, axis=1)) / np.sqrt(n)

            z = (means - np.mean(means)) / std
            return np.amax(np.abs(z))

        if data_file is not None:
            data_files = [data_file]
        else:
            data_files = list(self.values.keys())

        for i, df in enumerate(data_files):
            self.values[df] = {}
            self.value_flags[df] = {}
            for isotope in self.isotopes:
                if (
                    isinstance(isotope, SPCalIsotopeExpression)
                    and isotope.validForIsotopes(df.isotopes)
                ) or isotope in df.selected_isotopes:
                    mask = np.ones(df[isotope].shape, dtype=bool)
                    for start, end in exclusion_regions:
                        istart, iend = np.searchsorted(df.times, [start, end])
                        mask[istart:iend] = False
                    signals = df[isotope][mask]
                    val = float(np.nanmean(signals))
                    err = float(np.nanstd(signals, mean=val))

                    drift = drift_stat(signals)
                else:
                    val, err, drift = None, None, None

                self.values[df][isotope] = val
                if (
                    val is not None and err is not None and abs(err / val) > 0.50
                ):  # 50% RSD
                    self.value_flags[df][isotope] = (
                        QtGui.QIcon.fromTheme("flag-red"),
                        "RSD is greater than 50 %",
                    )
                if drift is not None and abs(drift) > 10.0:  # z-score of 10
                    self.value_flags[df][isotope] = (
                        QtGui.QIcon.fromTheme("flag-yellow"),
                        "Possible drift detected",
                    )

            self.dataChanged.emit(
                self.index(i, 0),
                self.index(i, self.columnCount() - 1),
            )
