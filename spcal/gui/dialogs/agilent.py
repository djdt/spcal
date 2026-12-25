import typing
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from spcal.gui.objects import DoubleOrEmptyValidator, IntOrEmptyValidator
from spcal.io.agilent import (
    BatchLogInfo,
    DATargetCompound,
    datafile_mass_info,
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


class AgilentConcentrationModel(QtCore.QAbstractTableModel):
    def __init__(
        self,
        isotopes: list[SPCalIsotope],
        levels: list[int],
        concentrations: np.ndarray | None = None,
        parent: QtCore.QObject | None = None,
    ):
        super().__init__(parent)
        self.isotopes = isotopes
        self.levels = levels

        if concentrations is None:
            concentrations = np.full((len(isotopes), len(levels)), np.nan)
        self.concentrations = concentrations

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
        if index.isValid():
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
            value = self.concentrations[index.row(), index.column()]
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

            self.concentrations[index.row(), index.column()] = value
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

        layout_path = QtWidgets.QHBoxLayout()
        layout_path.addWidget(QtWidgets.QLabel("Batch:"), 0)
        layout_path.addWidget(self.le_path, 1)
        layout_path.addWidget(self.button_path, 0, QtCore.Qt.AlignmentFlag.AlignRight)

        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(layout_path, 0)
        layout.addWidget(self.table, 1)
        self.setLayout(layout)

        self.registerField("batch.path", self.le_path)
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

            self.model.beginResetModel()
            self.model.batch_log = batch_log
            self.model.endResetModel()
            self.le_path.setText(str(path))

            self.datafilesChanged.emit()

        except FileNotFoundError:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Batch",
                "The selected directory did not appear to be an Agilent Batch",
            )

    datafilesProp = QtCore.Property(list, getDataFiles, notify=datafilesChanged)
    levelsProp = QtCore.Property(list, getLevels, notify=levelsChanged)


def isotope_from_target_compound(tc: DATargetCompound) -> SPCalIsotope:
    return ISOTOPE_TABLE[(tc.compound_name, tc.mz)]


class AgilentBatchCalibrationPage(QtWidgets.QWizardPage):
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent=parent)
        self.setTitle("Agilent Batch Wizard")
        self.setSubTitle("Calibration")

        self.table = QtWidgets.QTableView()
        self.table.setItemDelegate(AgilentConcentrationDelegate())
        self.model = AgilentConcentrationModel([], [])
        self.table.setModel(self.model)

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.table)
        self.setLayout(layout)

        # TODO: need to decide if we bother importing and crunching all the standards,
        # is that a user thing or something to do here?

    def initializePage(self):
        path = Path(self.field("batch.path"))
        datafiles = self.field("batch.datafiles")
        levels = self.field("batch.levels")

        targets = []
        calibrations = []
        if path.joinpath("Method/DAMethod.batch.xml").exists():
            targets, calibrations = read_xml_data_acquisition_method(
                path.joinpath("Method/DAMethod.batch.xml")
            )

        if len(targets) > 0:
            isotopes = sorted({isotope_from_target_compound(tc) for tc in targets})
        else:
            isotopes = []
            for datafile in datafiles:
                masses = datafile_mass_info(datafile)
                for x in masses:
                    isotopes.append(ISOTOPE_TABLE[(x["name"], x["mz"])])
            isotopes = sorted(set(isotopes))

        concs = np.full((len(isotopes), len(levels)), np.nan)
        for cal in calibrations:
            for tc in targets:
                if tc.compound_id == cal.compound_id:
                    isotope = isotope_from_target_compound(tc)
                    concs[isotopes.index(isotope), levels.index(cal.level_name)] = (
                        cal.level_concentration
                    )

        self.model.beginResetModel()
        self.model.isotopes = isotopes
        self.model.levels = levels
        self.model.concentrations = concs
        self.model.endResetModel()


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
