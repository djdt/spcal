import logging
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from spcal.calc import weighted_linreg
from spcal.datafile import SPCalDataFile
from spcal.gui.dialogs.io.base import ImportDialogBase
from spcal.gui.graphs.calibration import CalibrationView
from spcal.gui.graphs.colors import current_graph_palette
from spcal.gui.graphs.particle import ParticleView
from spcal.gui.io import (
    get_import_dialog_for_path,
    get_open_spcal_path,
    get_save_spcal_path,
    is_spcal_path,
    most_recent_spcal_path,
)
from spcal.gui.modelviews import DataFileRole, IsotopeRole
from spcal.gui.modelviews.basic import BasicTableView
from spcal.gui.modelviews.response import DataFileIsotopeModel
from spcal.gui.modelviews.values import ValueWidgetDelegate
from spcal.isotope import SPCalIsotope, SPCalIsotopeBase, SPCalIsotopeExpression
from spcal.siunits import mass_concentration_units

logger = logging.getLogger(__name__)


class ResponseDialog(QtWidgets.QDialog):
    responsesSelected = QtCore.Signal(object)

    def __init__(
        self,
        expressions: list[SPCalIsotopeExpression],
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent=parent)
        self.setWindowTitle("Ionic Response Calculator")
        self.setMinimumSize(640, 480)
        self.setAcceptDrops(True)

        self.expressions = expressions

        self.intensity = ParticleView()
        self.intensity.fileExclusionRegionsChanged.connect(self.updateExclusionRegions)

        self.calibration = CalibrationView()

        self.model_concs = DataFileIsotopeModel()
        self.model_concs.isotopes = expressions
        self.model_intensity = DataFileIsotopeModel(True)
        self.model_intensity.isotopes = expressions

        self.exclusion_regions: dict[SPCalDataFile, list[tuple[float, float]]] = {}

        sf = int(QtCore.QSettings().value("SigFigs", 4))  # type: ignore

        self.table_concs = BasicTableView()
        self.table_concs.setModel(self.model_concs)

        self.table_intensity = BasicTableView()
        self.table_intensity.setModel(self.model_intensity)

        for table in [self.table_concs, self.table_intensity]:
            table.setItemDelegate(ValueWidgetDelegate(sigfigs=sf))
            table.selectionModel().selectionChanged.connect(self.tableSelectionChanged)

            table.setSizeAdjustPolicy(
                QtWidgets.QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents
            )

        self.model_intensity.dataChanged.connect(self.updateCalibration)

        self.model_concs.dataChanged.connect(self.completeChanged)
        self.model_concs.dataChanged.connect(self.updateCalibration)

        self.button_add_level = QtWidgets.QPushButton("Add Level")
        self.button_add_level.setIcon(QtGui.QIcon.fromTheme("list-add"))
        self.button_add_level.pressed.connect(self.dialogLoadFile)

        self.combo_unit = QtWidgets.QComboBox()
        self.combo_unit.addItems(list(mass_concentration_units.keys()))
        self.combo_unit.setCurrentText("µg/L")

        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save
            | QtWidgets.QDialogButtonBox.StandardButton.Open
            | QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Reset
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        )
        self.button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setEnabled(
            False
        )
        self.button_box.button(
            QtWidgets.QDialogButtonBox.StandardButton.Save
        ).setEnabled(False)

        self.button_box.clicked.connect(self.buttonClicked)
        self.button_box.rejected.connect(self.reject)

        layout_conc_bar = QtWidgets.QHBoxLayout()
        layout_conc_bar.addStretch(1)
        layout_conc_bar.addWidget(
            self.button_add_level, 0, QtCore.Qt.AlignmentFlag.AlignRight
        )
        layout_conc_bar.addWidget(
            self.combo_unit, 0, QtCore.Qt.AlignmentFlag.AlignRight
        )

        box_concs = QtWidgets.QGroupBox("Concentrations")
        box_concs_layout = QtWidgets.QVBoxLayout()
        box_concs_layout.addWidget(self.table_concs, 1)
        box_concs_layout.addLayout(layout_conc_bar, 0)
        box_concs.setLayout(box_concs_layout)

        box_intensity = QtWidgets.QGroupBox("Intensities")
        box_intensity_layout = QtWidgets.QVBoxLayout()
        box_intensity_layout.addWidget(self.table_intensity, 1)
        box_intensity.setLayout(box_intensity_layout)

        table_layout = QtWidgets.QHBoxLayout()
        table_layout.addWidget(box_concs)
        table_layout.addWidget(box_intensity)

        layout_graphs = QtWidgets.QHBoxLayout()
        layout_graphs.addWidget(self.intensity, 3)
        layout_graphs.addWidget(self.calibration, 2)

        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(layout_graphs, 3)
        layout.addLayout(table_layout, 2)
        layout.addWidget(self.button_box, 0)
        self.setLayout(layout)

    def isComplete(self) -> bool:
        if self.model_concs.rowCount() == 0:
            return False

        return any(
            np.count_nonzero(~np.isnan(concs)) > 0
            for concs in self.concentrations().values()
        )

    def completeChanged(self):
        self.button_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setEnabled(
            self.isComplete()
        )
        self.button_box.button(
            QtWidgets.QDialogButtonBox.StandardButton.Save
        ).setEnabled(self.isComplete())

    def concentrations(self) -> dict[SPCalIsotopeBase, np.ndarray]:
        concs = {}
        for col, isotope in enumerate(self.model_concs.isotopes):
            concs[isotope] = np.array(
                [
                    self.model_concs.data(self.model_concs.index(row, col))
                    for row in range(self.model_concs.rowCount())
                ],
                dtype=float,
            )
        return concs

    def intensities(self) -> dict[SPCalIsotopeBase, np.ndarray]:
        intensity = {}
        for col, isotope in enumerate(self.model_intensity.isotopes):
            intensity[isotope] = np.array(
                [
                    self.model_intensity.data(self.model_intensity.index(row, col))
                    for row in range(self.model_intensity.rowCount())
                ],
                dtype=float,
            )
        return intensity

    def tableSelectionChanged(
        self, selected: QtCore.QItemSelection, deselected: QtCore.QItemSelection
    ):
        self.table_concs.selectionModel().selectionChanged.disconnect(
            self.tableSelectionChanged
        )
        self.table_intensity.selectionModel().selectionChanged.disconnect(
            self.tableSelectionChanged
        )

        self.table_concs.selectionModel().select(
            selected, QtCore.QItemSelectionModel.SelectionFlag.Select
        )
        self.table_concs.selectionModel().select(
            deselected, QtCore.QItemSelectionModel.SelectionFlag.Deselect
        )

        self.table_intensity.selectionModel().select(
            selected, QtCore.QItemSelectionModel.SelectionFlag.Select
        )
        self.table_intensity.selectionModel().select(
            deselected, QtCore.QItemSelectionModel.SelectionFlag.Deselect
        )

        self.table_concs.selectionModel().selectionChanged.connect(
            self.tableSelectionChanged
        )
        self.table_intensity.selectionModel().selectionChanged.connect(
            self.tableSelectionChanged
        )
        if len(selected.indexes()) > 0:
            self.drawDataFile(selected.indexes()[0])

    def calculateIntensities(self, data_file: SPCalDataFile | None = None):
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
            data_files = list(self.model_concs.values.keys())

        for i, df in enumerate(data_files):
            self.model_intensity.values[df] = {}
            self.model_intensity.value_flags[df] = {}
            for isotope in self.model_intensity.isotopes:
                if (
                    isinstance(isotope, SPCalIsotopeExpression)
                    and isotope.validForIsotopes(df.isotopes)
                ) or isotope in df.selected_isotopes:
                    mask = np.ones(df[isotope].shape, dtype=bool)
                    for start, end in self.exclusion_regions.get(df, []):
                        istart, iend = np.searchsorted(df.times, [start, end])
                        mask[istart:iend] = False
                    signals = df[isotope][mask]
                    val = float(np.nanmean(signals))
                    err = float(np.nanstd(signals, mean=val))

                    drift = drift_stat(signals)
                else:
                    val, err, drift = None, None, None

                self.model_intensity.values[df][isotope] = val
                if (
                    val is not None and err is not None and abs(err / val) > 0.50
                ):  # 50% RSD
                    self.model_intensity.value_flags[df][isotope] = (
                        QtGui.QIcon.fromTheme("flag-red"),
                        "RSD is greater than 50 %",
                    )
                if drift is not None and abs(drift) > 10.0:  # z-score of 10
                    self.model_intensity.value_flags[df][isotope] = (
                        QtGui.QIcon.fromTheme("flag-yellow"),
                        "Possible drift detected",
                    )

            self.model_intensity.dataChanged.emit(
                self.model_intensity.index(i, 0),
                self.model_intensity.index(i, self.model_intensity.columnCount() - 1),
            )

    def updateExclusionRegions(self):
        index = self.table_concs.selectedIndexes()[0]
        data_file = index.data(DataFileRole)
        regions = self.intensity.fileExclusionRegions()

        self.exclusion_regions[data_file] = regions
        print(data_file, regions)
        self.calculateIntensities(data_file)

    def drawDataFile(self, index: QtCore.QModelIndex):
        self.intensity.clear()
        if not index.isValid():
            return

        data_file = index.data(DataFileRole)
        isotope = index.data(IsotopeRole)

        pen = QtGui.QPen(self.palette().text().color(), 1.0)
        pen.setCosmetic(True)

        # Draw the trace
        self.intensity.plot.drawCurve(data_file.times, data_file[isotope], pen=pen)

        pen = QtGui.QPen(QtCore.Qt.GlobalColor.red, 1.0)
        pen.setCosmetic(True)

        # Draw mean line
        self.intensity.plot.drawLine(
            np.nanmean(data_file[isotope]), QtCore.Qt.Orientation.Horizontal, pen=pen
        )
        # Rescale
        self.intensity.setDataLimits(0.0, 1.0)

        for start, end in self.exclusion_regions.get(data_file, []):
            self.intensity.addExclusionRegion(start, end)

    def dialogLoadFile(self, path: str | Path | None = None) -> ImportDialogBase | None:
        if path is None:
            path = get_open_spcal_path(self)
            if path is None:
                return None
        else:
            path = Path(path)

        existing = (
            None
            if len(self.model_concs.values) == 0
            else list(self.model_concs.values.keys())[-1]
        )
        dlg = get_import_dialog_for_path(self, path, existing)
        dlg.dataImported.connect(self.addDataFile)

        dlg.open()

        return dlg

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent):
        for url in event.mimeData().urls():
            if is_spcal_path(Path(url.toLocalFile())):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event: QtGui.QDropEvent):
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if is_spcal_path(path):
                self.dialogLoadFile(path)
                event.accept()

    @QtCore.Slot()
    def addDataFile(self, data_file: SPCalDataFile):
        new_isotopes = set(self.model_concs.isotopes)
        new_isotopes = new_isotopes.union(data_file.selected_isotopes)
        new_isotopes = sorted(new_isotopes)

        self.model_concs.beginResetModel()
        self.model_concs.values[data_file] = {}
        self.model_concs.isotopes = new_isotopes
        self.model_concs.endResetModel()
        self.model_intensity.beginResetModel()
        self.model_intensity.isotopes = new_isotopes
        self.calculateIntensities(data_file)
        self.model_intensity.endResetModel()

    def updateCalibration(self):
        self.calibration.clear()

        palette = current_graph_palette()

        concs = self.concentrations()
        intensities = self.intensities()

        for i, isotope in enumerate(concs.keys()):
            nans = np.logical_or(
                np.isnan(concs[isotope]), np.isnan(intensities[isotope])
            )
            x, y = concs[isotope][~nans], intensities[isotope][~nans]
            if x.size == 0:
                continue
            elif x.size == 1:
                x = np.concatenate(([0.0], x))
                y = np.concatenate(([0.0], y))

            brush = QtGui.QBrush(palette[i % len(palette)])

            self.calibration.plot.drawScatter(
                x, y, size=6.0 * self.devicePixelRatio(), brush=brush, name=str(isotope)
            )

            pen = QtGui.QPen(palette[i % len(palette)], 1.0 * self.devicePixelRatio())
            pen.setCosmetic(True)
            self.calibration.drawTrendline(x, y, pen=pen)

    def calibrationResult(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[float | None, float | None, float | None, float | None]:
        factor = mass_concentration_units[self.combo_unit.currentText()]

        nans = np.logical_or(np.isnan(x), np.isnan(y))
        x, y = x[~nans] * factor, y[~nans]
        if x.size == 1:  # single point, force 0
            return y[0] / x[0], 0.0, None, None
        elif x.size == 0 or np.all(x == x[0]):
            return None, None, None, None
        else:
            return weighted_linreg(x, y)

    def buttonClicked(self, button: QtWidgets.QAbstractButton):
        sb = self.button_box.standardButton(button)
        if sb == QtWidgets.QDialogButtonBox.StandardButton.Ok:
            self.accept()
        elif sb == QtWidgets.QDialogButtonBox.StandardButton.Save:
            self.dialogSaveToFile()
        elif sb == QtWidgets.QDialogButtonBox.StandardButton.Open:
            self.dialogLoadFromFile()
        elif sb == QtWidgets.QDialogButtonBox.StandardButton.Reset:
            self.reset()

    def accept(self):
        responses = {}
        concs = self.concentrations()
        intensities = self.intensities()
        for isotope in concs:
            response, _, _, _ = self.calibrationResult(
                concs[isotope], intensities[isotope]
            )
            if response is not None:
                responses[isotope] = response

        if len(responses) > 0:
            self.responsesSelected.emit(responses)
        super().accept()

    def reset(self):
        self.model_concs.beginResetModel()
        self.model_concs.isotopes = []
        self.model_concs.values.clear()
        self.model_concs.endResetModel()

        self.model_intensity.beginResetModel()
        self.model_intensity.isotopes = []
        self.model_intensity.values.clear()
        self.model_intensity.endResetModel()
        self.exclusion_regions.clear()

    def dialogSaveToFile(self):
        if len(self.model_concs.values) == 0:
            return
        path = next(iter(self.model_concs.values.keys())).path.parent.joinpath(
            "responses.csv"
        )
        path = get_save_spcal_path(self, [("CSV Documents", ".csv")], path=path)
        if path is None:
            return
        self.saveToFile(path)

    def dialogLoadFromFile(self):
        dir = str(most_recent_spcal_path() or "")
        file, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Calibration", dir=dir, filter="CSV Documents(*.csv)"
        )
        if file == "":
            return

        self.loadFromFile(Path(file))

    def saveToFile(self, path: Path):
        concs = self.concentrations()
        intensities = self.intensities()

        with path.open("w") as fp:
            fp.write(f"#SPCal Calibration {version('spcal')}\n")
            fp.write("Isotope,Slope,Intercept,r2,Error\n")
            for isotope in concs:
                m, b, r2, err = self.calibrationResult(
                    concs[isotope], intensities[isotope]
                )
                fp.write(f"{isotope},{m or ''},{b or ''},{r2 or ''},{err or ''}\n")

            fp.write(
                f"#Concentrations ({self.combo_unit.currentText()}/L),"
                + ",".join(str(i + 1) for i in range(self.model_concs.rowCount()))
                + "\n"
            )
            for isotope, vals in concs.items():
                fp.write(
                    f"{isotope},"
                    + ",".join("" if np.isnan(x) else str(x) for x in vals)
                    + "\n"
                )
            fp.write(
                "#Intensities (cts),"
                + ",".join(str(i + 1) for i in range(self.model_intensity.rowCount()))
                + "\n"
            )
            for isotope, vals in intensities.items():
                fp.write(
                    f"{isotope},"
                    + ",".join("" if np.isnan(x) else str(x) for x in vals)
                    + "\n"
                )

    def loadFromFile(self, path: Path):
        responses = {}

        with path.open("r") as fp:
            header = fp.readline()
            if not header.strip("#").startswith("SPCal Calibration"):
                QtWidgets.QMessageBox.warning(
                    self, "Invalid File", "This file is not an SPCal Calibration."
                )
                return

            fp.readline()
            line = fp.readline()
            while not line.startswith("#"):
                isotope, slope, _, _, _ = line.strip().split(",")
                try:
                    responses[SPCalIsotope.fromString(isotope)] = float(slope)
                except (NameError, ValueError):
                    logger.warning("could not read {isotope}")
                line = fp.readline()

        if len(responses) > 0:
            self.responsesSelected.emit(responses)
            super().accept()
        else:
            QtWidgets.QMessageBox.information(
                self, "No Responses", "No responses could be read from the file."
            )
