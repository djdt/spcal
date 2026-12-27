import typing
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from spcal.datafile import SPCalAgilentDataFile
from spcal.gui.graphs.calibration import CalibrationView
from spcal.gui.graphs.colors import current_graph_palette
from spcal.gui.modelviews.basic import BasicTableView
from spcal.gui.modelviews.response import ConcentrationModel, IntensityModel
from spcal.gui.modelviews.values import ValueWidgetDelegate
from spcal.gui.objects import DoubleOrEmptyValidator, IntOrEmptyValidator
from spcal.io.agilent import (
    BatchLogInfo,
    DATargetCompound,
    datafile_mass_info,
    is_agilent_batch,
    read_datafile,
    read_xml_batch_log,
    read_xml_data_acquisition_method,
)
from spcal.isotope import ISOTOPE_TABLE, SPCalIsotope
from spcal.siunits import mass_concentration_units


def isotope_from_target_compound(tc: DATargetCompound) -> SPCalIsotope:
    return ISOTOPE_TABLE[(tc.compound_name, tc.mz)]


class AgilentBatchModel(QtCore.QAbstractTableModel):
    COLUMN_LABELS: typing.ClassVar = {
        0: "Sample Name",
        1: "Acq. Time",
        2: "Sample Type",
        3: "Cal. Level",
    }
    COLUMN_KEYS: typing.ClassVar = {
        0: "SampleName",
        1: "AcqDateTime",
        2: "SampleType",
        3: "CalibrationLevel",
    }

    def __init__(
        self, batch_log: list[BatchLogInfo], parent: QtCore.QObject | None = None
    ):
        super().__init__(parent)
        self.batch_log = batch_log

    def columnCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex | None = None,
    ) -> int:
        if parent is None:
            parent = QtCore.QModelIndex()
        if parent.isValid():
            return 0
        return len(AgilentBatchModel.COLUMN_LABELS)

    def rowCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex | None = None,
    ) -> int:
        if parent is None:
            parent = QtCore.QModelIndex()
        if parent.isValid():
            return 0
        return len(self.batch_log)

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.ItemDataRole.DisplayRole,
    ):
        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            if orientation == QtCore.Qt.Orientation.Horizontal:
                return AgilentBatchModel.COLUMN_LABELS[section]
            else:
                return str(self.batch_log[section].sample_log_id)

    def flags(
        self, index: QtCore.QModelIndex | QtCore.QPersistentModelIndex
    ) -> QtCore.Qt.ItemFlag:
        flags = super().flags(index)
        if index.isValid():
            if index.column() in [0, 2, 3]:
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
            key = AgilentBatchModel.COLUMN_KEYS[index.column()]
            if key == "SampleName":
                return self.batch_log[index.row()].sample_name
            elif key == "SampleType":
                return self.batch_log[index.row()].sample_type
            elif key == "CalibrationLevel":
                value = self.batch_log[index.row()].calibration_level
                if role == QtCore.Qt.ItemDataRole.DisplayRole:
                    return "" if value is None else str(value)
                return value
            elif key == "AcqDateTime":
                return self.batch_log[index.row()].acq_datetime

    def setData(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        value: Any,
        role: int = QtCore.Qt.ItemDataRole.EditRole,
    ) -> bool:
        if not index.isValid():
            return False

        if role == QtCore.Qt.ItemDataRole.EditRole:
            key = AgilentBatchModel.COLUMN_KEYS[index.column()]
            if key == "SampleName":
                self.batch_log[index.row()].sample_name = value
            elif key == "CalibrationLevel":
                if value == "":
                    self.batch_log[index.row()].calibration_level = None
                else:
                    self.batch_log[index.row()].calibration_level = int(value)
            self.dataChanged.emit(index, index)
            return True

        return False


class AgilentSampleTypeDelegate(QtWidgets.QStyledItemDelegate):
    def createEditor(
        self,
        parent: QtWidgets.QWidget,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtWidgets.QWidget:
        editor = QtWidgets.QComboBox(parent=parent)
        editor.addItems(["Unknown", "Blank", "Sample", "CalBlk", "CalStd"])
        editor.setCurrentText(index.data(QtCore.Qt.ItemDataRole.EditRole))
        return editor

    def setEditorData(
        self,
        editor: QtWidgets.QWidget,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        assert isinstance(editor, QtWidgets.QComboBox)
        editor.setCurrentText(index.data(QtCore.Qt.ItemDataRole.EditRole))

    def setModelData(
        self,
        editor: QtWidgets.QWidget,
        model: QtCore.QAbstractItemModel,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        assert isinstance(editor, QtWidgets.QComboBox)
        model.setData(index, editor.currentText(), QtCore.Qt.ItemDataRole.EditRole)


class AgilentCalibrationLevelDelegate(QtWidgets.QStyledItemDelegate):
    def createEditor(
        self,
        parent: QtWidgets.QWidget,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtWidgets.QWidget:
        editor = QtWidgets.QLineEdit(parent=parent)
        editor.setValidator(IntOrEmptyValidator(1, 99))
        editor.setText(index.data(QtCore.Qt.ItemDataRole.DisplayRole))
        return editor

    def setEditorData(
        self,
        editor: QtWidgets.QWidget,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        assert isinstance(editor, QtWidgets.QLineEdit)
        editor.setText(index.data(QtCore.Qt.ItemDataRole.DisplayRole))

    def setModelData(
        self,
        editor: QtWidgets.QWidget,
        model: QtCore.QAbstractItemModel,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        assert isinstance(editor, QtWidgets.QLineEdit)
        model.setData(index, editor.text(), QtCore.Qt.ItemDataRole.EditRole)


class DoubleOrEmptyDelegate(QtWidgets.QStyledItemDelegate):
    def createEditor(
        self,
        parent: QtWidgets.QWidget,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> QtWidgets.QWidget:
        editor = QtWidgets.QLineEdit(parent=parent)
        editor.setValidator(DoubleOrEmptyValidator(0.0, 1e9, 6))
        editor.setText(index.data(QtCore.Qt.ItemDataRole.DisplayRole))
        return editor

    def setEditorData(
        self,
        editor: QtWidgets.QWidget,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        assert isinstance(editor, QtWidgets.QLineEdit)
        editor.setText(index.data(QtCore.Qt.ItemDataRole.DisplayRole))

    def setModelData(
        self,
        editor: QtWidgets.QWidget,
        model: QtCore.QAbstractItemModel,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        assert isinstance(editor, QtWidgets.QLineEdit)
        model.setData(index, editor.text(), QtCore.Qt.ItemDataRole.EditRole)


class AgilentBatchFilesPage(QtWidgets.QWizardPage):
    datafilesChanged = QtCore.Signal()
    batchLogChanged = QtCore.Signal()
    levelsChanged = QtCore.Signal()

    def __init__(
        self, path: str | Path | None = None, parent: QtWidgets.QWidget | None = None
    ):
        super().__init__(parent=parent)
        self.setTitle("Agilent Batch Wizard")
        self.setSubTitle("Select Batch Directory")

        self.le_path = QtWidgets.QLineEdit()
        self.button_path = QtWidgets.QPushButton("Open...")
        self.button_path.pressed.connect(self.dialogOpenBatch)

        self.table = QtWidgets.QTableView()
        self.model = AgilentBatchModel([])
        self.table.setItemDelegateForColumn(2, AgilentSampleTypeDelegate())
        self.table.setItemDelegateForColumn(3, AgilentCalibrationLevelDelegate())
        self.table.setModel(self.model)

        self.model.dataChanged.connect(self.completeChanged)
        self.model.dataChanged.connect(self.updateFinalPage)
        self.model.dataChanged.connect(self.batchLogChanged)

        layout_path = QtWidgets.QHBoxLayout()
        layout_path.addWidget(QtWidgets.QLabel("Batch:"), 0)
        layout_path.addWidget(self.le_path, 1)
        layout_path.addWidget(self.button_path, 0, QtCore.Qt.AlignmentFlag.AlignRight)

        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(layout_path, 0)
        layout.addWidget(self.table, 1)
        self.setLayout(layout)

        self.registerField("batch.path", self.le_path)
        self.registerField("batch.log", self, "batchLogProp")
        self.registerField("batch.datafiles", self, "datafilesProp")
        self.registerField("batch.levels", self, "levelsProp")

        if path is not None:
            self.loadBatchDirectory(path)

    def isComplete(self) -> bool:
        if not self.le_path.hasAcceptableInput():
            return False

        root = Path(self.le_path.text())
        if not is_agilent_batch(root):
            return False

        for info in self.model.batch_log:
            path = info.batchPath(root)
            if path is not None and path.exists():
                return True
        return False

    def getBatchLog(self) -> list[BatchLogInfo]:
        return self.model.batch_log

    def setBatchLog(self, batch_log: list[BatchLogInfo]):
        self.model.beginResetModel()
        self.model.batch_log = batch_log
        self.model.endResetModel()
        self.batchLogChanged.emit()

    def dialogOpenBatch(self) -> QtWidgets.QFileDialog:
        dlg = QtWidgets.QFileDialog(self)
        dlg.setFileMode(QtWidgets.QFileDialog.FileMode.Directory)

        if Path(self.le_path.text()).exists():
            dlg.setDirectory(self.le_path.text())

        dlg.fileSelected.connect(self.loadBatchDirectory)
        dlg.open()
        return dlg

    def loadBatchDirectory(self, path: str | Path):
        path = Path(path)

        try:
            batch_log = read_xml_batch_log(path.joinpath("Method/BatchLog.xml"))
            batch_log = sorted(
                (x for x in batch_log if x.data_file_name != ""),
                key=lambda x: x.sample_log_id,
            )

            self.le_path.setText(str(path))
            self.setBatchLog(batch_log)

        except FileNotFoundError:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Batch",
                "The selected directory did not appear to be an Agilent Batch",
            )

    def updateFinalPage(self):
        self.setFinalPage(self.nextId() == -1)

    def nextId(self) -> int:
        if any(
            info.calibration_level is not None
            and info.sample_type in ["CalBlk", "CalStd"]
            for info in self.model.batch_log
        ):
            return AgilentBatchWizard.CAL_PAGE_ID
        else:
            return -1

    batchLogProp = QtCore.Property(list, getBatchLog, notify=batchLogChanged)


class AgilentBatchCalibrationPage(QtWidgets.QWizardPage):
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent=parent)
        self.setTitle("Agilent Batch Wizard")
        self.setSubTitle("Calibration")

        self.calibration = CalibrationView()
        self.levels: list[int] = []
        self.isotopes: list[SPCalIsotope] = []

        self.model_concs = ConcentrationModel()
        self.model_intensity = IntensityModel()

        sf = int(QtCore.QSettings().value("SigFigs", 4))  # type: ignore

        self.table_concs = BasicTableView()
        self.table_concs.setModel(self.model_concs)

        self.table_intensity = BasicTableView()
        self.table_intensity.setModel(self.model_intensity)

        for table in [self.table_concs, self.table_intensity]:
            table.setItemDelegate(ValueWidgetDelegate(sigfigs=sf))
            table.setSizeAdjustPolicy(
                QtWidgets.QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents
            )

        self.model_intensity.dataChanged.connect(self.updateCalibration)

        self.model_concs.dataChanged.connect(self.completeChanged)
        self.model_concs.dataChanged.connect(self.updateCalibration)

        self.combo_unit = QtWidgets.QComboBox()
        self.combo_unit.addItems(list(mass_concentration_units.keys()))
        self.combo_unit.setCurrentText("µg/L")

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self.table_concs, "Concentrations")
        tabs.addTab(self.table_intensity, "Intensities")

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.calibration, 1)
        layout.addWidget(tabs, 0)
        layout.addWidget(self.combo_unit, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        self.setLayout(layout)

    def updateCalibration(self):
        self.calibration.clear()

        palette = current_graph_palette()

        for row, isotope in enumerate(self.isotopes):
            xs, ys = [], []
            for col, _ in enumerate(self.levels):
                item = self.table_conc.item(row, col)
                if item is None:
                    xs.append(np.nan)
                else:
                    xs.append(
                        float(item.data(QtCore.Qt.ItemDataRole.EditRole) or np.nan)
                    )

                item = self.table_intensity.item(row, col)
                if item is None:
                    raise ValueError("intensity item should not be None")
                else:
                    ys.append(item.data(QtCore.Qt.ItemDataRole.EditRole) or np.nan)

            nans = np.logical_or(np.isnan(xs), np.isnan(ys))
            xs, ys = np.array(xs)[~nans], np.array(ys)[~nans]
            if xs.size == 0:
                continue
            elif xs.size == 1:
                xs = np.concatenate(([0.0], xs))
                ys = np.concatenate(([0.0], ys))

            brush = QtGui.QBrush(palette[row % len(palette)])

            self.calibration.plot.drawScatter(
                xs,
                ys,
                size=6.0 * self.devicePixelRatio(),
                brush=brush,
                name=str(isotope),
            )

            pen = QtGui.QPen(palette[row % len(palette)], 1.0 * self.devicePixelRatio())
            pen.setCosmetic(True)
            self.calibration.drawTrendline(xs, ys, pen=pen)

    def initializePage(self):
        root = Path(self.field("batch.path"))
        batch_log: list[BatchLogInfo] = self.field("batch.log")

        # self.levels = sorted(
        #     {
        #         info.calibration_level
        #         for info in batch_log
        #         if info.calibration_level is not None
        #     }
        # )

        targets, calibrations = [], []
        if root.joinpath("Method/DAMethod.batch.xml").exists():
            targets, calibrations = read_xml_data_acquisition_method(
                root.joinpath("Method/DAMethod.batch.xml")
            )

        isotopes = set()
        datafiles: list[tuple[int, SPCalAgilentDataFile]] = []

        for info in batch_log:
            path = info.batchPath(root)
            if info.calibration_level is None or path is None:
                continue
            df = SPCalAgilentDataFile.load(path)
            isotopes = isotopes.union(df.isotopes)
            datafiles.append((info.calibration_level, df))

        isotopes = sorted(isotopes)
        self.model_concs.beginResetModel()
        self.model_intensity.beginResetModel()
        self.model_concs.isotopes = isotopes
        self.model_intensity.isotopes = isotopes

        for level, df in datafiles:
            # for level, df in sorted(datafiles, key=lambda level, _: level):
            self.model_concs.concentrations[df] = {}
            self.model_intensity.intensities[df] = {}

            for cal in calibrations:
                for tc in targets:
                    if tc.compound_id == cal.compound_id == level:
                        self.model_concs.concentrations[df][
                            isotope_from_target_compound(tc)
                        ] = cal.level_concentration
                        # TODO: check unit format in agilent files and match
                        self.combo_unit.setCurrentText(tc.concentration_units)

        self.model_concs.endResetModel()
        self.model_intensity.endResetModel()
        ##
        ## self.table_conc.itemChanged.disconnect(self.updateCalibration)
        ##
        ## for table in [self.table_conc, self.table_intensity]:
        ##     table.clear()
        ##     table.setRowCount(len(self.isotopes))
        ##     table.setColumnCount(len(self.levels))
        ##
        ## for cal in calibrations:
        ##     for tc in targets:
        ##         if tc.compound_id == cal.compound_id:
        ##             isotope = isotope_from_target_compound(tc)
        ##             item = QtWidgets.QTableWidgetItem()
        ##             item.setData(
        ##                 QtCore.Qt.ItemDataRole.EditRole, float(cal.level_concentration)
        ##             )
        ##             self.table_conc.setItem(
        ##                 self.isotopes.index(isotope),
        ##                 self.levels.index(cal.level_name),
        ##                 item,
        ##             )
        #
        # for info in batch_log:
        #    path = info.batchPath(root)
        #    if info.calibration_level is None or path is None:
        #        continue
        #    # TODO: update during CPS rewrite of response
        #    signals, masses, times = read_datafile(path)
        #    for i, mass in enumerate(masses):
        #        mean = np.nanmean(signals[:, i])
        #        start_mean = np.nanmean(signals[: signals.shape[0] // 5, i])
        #        end_mean = np.nanmean(
        #            np.nanmean(signals[-(signals.shape[0] // 5) :, i])
        #        )
        #        item = QtWidgets.QTableWidgetItem()
        #        item.setData(QtCore.Qt.ItemDataRole.EditRole, float(mean))
        #        item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
        #
        #        row = self.isotopes.index(ISOTOPE_TABLE[(mass["name"], mass["mz"])])
        #        col = self.levels.index(info.calibration_level)
        #
        #        if abs(end_mean - start_mean) > mean * 0.1:
        #            item.setIcon(QtGui.QIcon.fromTheme("flag-red"))
        #            item.setToolTip("Drift detected")
        #
        #            conc_item = self.table_conc.item(row, col)
        #            if conc_item is None:
        #                conc_item = QtWidgets.QTableWidgetItem()
        #                self.table_conc.setItem(row, col, conc_item)
        #            conc_item.setIcon(QtGui.QIcon.fromTheme("flag-red"))
        #            conc_item.setToolTip("Drift detected")
        #
        #        self.table_intensity.setItem(row, col, item)

        # self.table_conc.itemChanged.connect(self.updateCalibration)

    def getResponses(self) -> dict[SPCalIsotope, float]:
        for isotope in self.isotopes:
            concs
            pass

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


class AgilentBatchWizard(QtWidgets.QWizard):
    FILES_PAGE_ID = 0
    CAL_PAGE_ID = 1

    def __init__(
        self, path: str | Path | None = None, parent: QtWidgets.QWidget | None = None
    ):
        super().__init__(parent)

        self.files_page = AgilentBatchFilesPage(path)
        self.cal_page = AgilentBatchCalibrationPage()

        self.setPage(AgilentBatchWizard.FILES_PAGE_ID, self.files_page)
        self.setPage(AgilentBatchWizard.CAL_PAGE_ID, self.cal_page)


if __name__ == "__main__":
    app = QtWidgets.QApplication()
    page = AgilentBatchWizard(Path("/home/tom/Desktop/20261217_spcal_test_no_mod.b/"))
    page.show()
    app.exec()
