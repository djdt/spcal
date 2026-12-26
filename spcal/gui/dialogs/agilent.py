import typing
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from spcal.gui.graphs.calibration import CalibrationView
from spcal.gui.objects import DoubleOrEmptyValidator, IntOrEmptyValidator
from spcal.io.agilent import (
    BatchLogInfo,
    DATargetCompound,
    datafile_mass_info,
    read_datafile,
    read_xml_batch_log,
    read_xml_data_acquisition_method,
)
from spcal.isotope import ISOTOPE_TABLE, SPCalIsotope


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


class AgilentCalibrationModel(QtCore.QAbstractTableModel):
    def __init__(
        self,
        isotopes: list[SPCalIsotope],
        levels: list[int],
        array: np.ndarray | None = None,
        editable: bool = True,
        parent: QtCore.QObject | None = None,
    ):
        super().__init__(parent)
        self.isotopes = isotopes
        self.levels = levels

        self.editable = editable

        if array is None:
            array = np.full((len(isotopes), len(levels)), np.nan)
        self.array = array

    def columnCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex | None = None,
    ) -> int:
        if parent is None:
            parent = QtCore.QModelIndex()
        if parent.isValid():
            return 0
        return len(self.levels)

    def rowCount(
        self,
        parent: QtCore.QModelIndex | QtCore.QPersistentModelIndex | None = None,
    ) -> int:
        if parent is None:
            parent = QtCore.QModelIndex()
        if parent.isValid():
            return 0
        return len(self.isotopes)

    def headerData(
        self,
        section: int,
        orientation: QtCore.Qt.Orientation,
        role: int = QtCore.Qt.ItemDataRole.DisplayRole,
    ):
        if role == QtCore.Qt.ItemDataRole.DisplayRole:
            if orientation == QtCore.Qt.Orientation.Horizontal:
                return self.levels[section]
            else:
                return str(self.isotopes[section])

    def flags(
        self, index: QtCore.QModelIndex | QtCore.QPersistentModelIndex
    ) -> QtCore.Qt.ItemFlag:
        flags = super().flags(index)
        if index.isValid() and self.editable:
            flags |= QtCore.Qt.ItemFlag.ItemIsEditable
        return flags

    def data(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        role: int = QtCore.Qt.ItemDataRole.EditRole,
    ) -> Any:
        if not index.isValid():
            return None

        if role in [
            QtCore.Qt.ItemDataRole.EditRole,
            QtCore.Qt.ItemDataRole.DisplayRole,
        ]:
            value = self.array[index.row(), index.column()]
            if role == QtCore.Qt.ItemDataRole.EditRole:
                return value
            if np.isnan(value):
                return ""
            else:
                return str(value)

    def setData(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        value: Any,
        role: int = QtCore.Qt.ItemDataRole.EditRole,
    ) -> bool:
        if not index.isValid():
            return False

        if role == QtCore.Qt.ItemDataRole.EditRole:
            if value == "":
                value = np.nan
            else:
                value = float(value)

            self.array[index.row(), index.column()] = value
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


class AgilentConcentrationDelegate(QtWidgets.QStyledItemDelegate):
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
        datafiles = self.getDataFiles()
        return any(p.exists() for p in datafiles)

    def getDataFiles(self) -> list[Path]:
        root = Path(self.le_path.text())
        return [
            root.joinpath(PureWindowsPath(x.data_file_name).name)
            for x in self.model.batch_log
            if x.acq_result == "Pass"
        ]

    def getBatchLog(self) -> list[BatchLogInfo]:
        return self.model.batch_log

    def setBatchLog(self, batch_log: list[BatchLogInfo]):
        self.model.beginResetModel()
        self.model.batch_log = batch_log
        self.model.endResetModel()
        self.batchLogChanged.emit()

    def getLevels(self) -> list[int]:
        return sorted(
            {
                x.calibration_level
                for x in self.model.batch_log
                if x.calibration_level is not None
            }
        )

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

    batchLogProp = QtCore.Property(list, getBatchLog, notify=batchLogChanged)
    datafilesProp = QtCore.Property(list, getDataFiles, notify=datafilesChanged)
    levelsProp = QtCore.Property(list, getLevels, notify=levelsChanged)


def isotope_from_target_compound(tc: DATargetCompound) -> SPCalIsotope:
    return ISOTOPE_TABLE[(tc.compound_name, tc.mz)]


class AgilentBatchCalibrationPage(QtWidgets.QWizardPage):
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent=parent)
        self.setTitle("Agilent Batch Wizard")
        self.setSubTitle("Calibration")

        self.calibration = CalibrationView()

        self.table_conc = QtWidgets.QTableView()
        self.table_intensity = QtWidgets.QTableView()
        self.table_conc.setItemDelegate(AgilentConcentrationDelegate())
        self.model_conc = AgilentCalibrationModel([], [])
        self.model_intensity = AgilentCalibrationModel([], [], editable=False)
        self.table_conc.setModel(self.model_conc)
        self.table_intensity.setModel(self.model_intensity)

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self.table_conc, "Concentrations")
        tabs.addTab(self.table_intensity, "Intensities")

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.calibration)
        layout.addWidget(tabs)
        self.setLayout(layout)

        # TODO: need to decide if we bother importing and crunching all the standards,
        # is that a user thing or something to do here?

    # def readIntensities(self):
    #     path = Path(self.field("batch.path"))
    #     batch_log: list[BatchLogInfo] = self.field("batch.log")
    #
    #     for info in batch_log:
    #         if info.calibration_level is not None:
    #             signals, _, times = read_datafile(info.batchPath(path))
    #             medians = np.median(signals, axis=0)
    #             start_median = np.median(signals[: signals.shape[0] // 4], axis=0)
    #             end_median = np.median(signals[-(signals.shape[0] // 4) :], axis=0)
    #             event_time = np.median(np.diff(times))
    #
    #             # if any(abs(start_median - end_median) > medians * 0.05):  # 5 % drift

    # def updateCalibration(self):
    #     self.calibration.clear()
    #
    #     concs = self.model.concentrations
    #     intensities = self.intensities()
    #
    #     for i, isotope in enumerate(self.model.isotopes):
    #         nans = np.logical_or(np.isnan(concs[i]), np.isnan(intensities[i]))
    #         x, y = concs[i][~nans], intensities[i][~nans]
    #         if x.size == 0:
    #             continue
    #         elif x.size == 1:
    #             x = np.concatenate(([0.0], x))
    #             y = np.concatenate(([0.0], y))
    #
    #         brush = QtGui.QBrush(palette[i % len(palette)])
    #
    #         self.calibration.plot.drawScatter(
    #             x, y, size=6.0 * self.devicePixelRatio(), brush=brush, name=str(isotope)
    #         )
    #
    #         pen = QtGui.QPen(palette[i % len(palette)], 1.0 * self.devicePixelRatio())
    #         pen.setCosmetic(True)
    #         self.calibration.drawTrendline(x, y, pen=pen)

    def initializePage(self):
        path = Path(self.field("batch.path"))
        batch_log: list[BatchLogInfo] = self.field("batch.log")

        levels = sorted(
            {
                info.calibration_level
                for info in batch_log
                if info.calibration_level is not None
            }
        )

        targets, calibrations = [], []
        if path.joinpath("Method/DAMethod.batch.xml").exists():
            targets, calibrations = read_xml_data_acquisition_method(
                path.joinpath("Method/DAMethod.batch.xml")
            )

        if len(targets) > 0:
            isotopes = {isotope_from_target_compound(tc) for tc in targets}
        else:
            isotopes = set()
            for info in batch_log:
                df = info.batchPath(path)
                if info.calibration_level is None or df is None:
                    continue
                masses = datafile_mass_info(df)
                for x in masses:
                    isotopes.add(ISOTOPE_TABLE[(x["name"], x["mz"])])

        isotopes = sorted(isotopes)
        concs = np.full((len(isotopes), len(levels)), np.nan)
        intensities = np.full((len(isotopes), len(levels)), np.nan)

        for cal in calibrations:
            for tc in targets:
                if tc.compound_id == cal.compound_id:
                    isotope = isotope_from_target_compound(tc)
                    concs[isotopes.index(isotope), levels.index(cal.level_name)] = (
                        cal.level_concentration
                    )

        for info in batch_log:
            df = info.batchPath(path)
            if info.calibration_level is None or df is None:
                continue
            signals, masses, times = read_datafile(df)
            for i, mass in enumerate(masses):
                intensities[
                    isotopes.index(ISOTOPE_TABLE[(mass["name"], mass["mz"])]),
                    levels.index(info.calibration_level),
                ] = np.nanmean(signals[:, i])

        self.model_conc.beginResetModel()
        self.model_conc.isotopes = isotopes
        self.model_conc.levels = levels
        self.model_conc.array = concs
        self.model_conc.endResetModel()

        self.model_intensity.beginResetModel()
        self.model_intensity.isotopes = isotopes
        self.model_intensity.levels = levels
        self.model_intensity.array = intensities
        self.model_intensity.endResetModel()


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
