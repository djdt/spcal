import typing
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from spcal.gui.objects import IntOrEmptyValidator
from spcal.io.agilent import read_xml_batch_log, read_xml_data_acquisition_method
from spcal.isotope import SPCalIsotope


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
        self, batch_log: list[dict[str, str]], parent: QtCore.QObject | None = None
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
                return str(self.batch_log[section].get("SampleLogID", -1))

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
            return self.batch_log[index.row()].get(
                AgilentBatchModel.COLUMN_KEYS[index.column()], None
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
            self.batch_log[index.row()][
                AgilentBatchModel.COLUMN_KEYS[index.column()]
            ] = value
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
                return self.isotopes[section]
            else:
                return self.levels[section]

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
            return self.concentrations[index.row(), index.column()]

    def setData(
        self,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
        value: Any,
        role: int = QtCore.Qt.ItemDataRole.EditRole,
    ) -> bool:
        if not index.isValid():
            return False

        if role == QtCore.Qt.ItemDataRole.EditRole:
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
        editor.setText(index.data(QtCore.Qt.ItemDataRole.EditRole))
        return editor

    def setEditorData(
        self,
        editor: QtWidgets.QWidget,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        assert isinstance(editor, QtWidgets.QLineEdit)
        editor.setText(index.data(QtCore.Qt.ItemDataRole.EditRole))

    def setModelData(
        self,
        editor: QtWidgets.QWidget,
        model: QtCore.QAbstractItemModel,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        assert isinstance(editor, QtWidgets.QLineEdit)
        model.setData(index, editor.text(), QtCore.Qt.ItemDataRole.EditRole)


class AgilentBatchFilesPage(QtWidgets.QWizardPage):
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

        if path is not None:
            self.loadBatchDirectory(path)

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
                (
                    x
                    for x in batch_log
                    if "DataFileName" in x and x["AcqResult"] == "Pass"
                ),
                key=lambda x: int(x["SampleLogID"]),
            )

            self.model.beginResetModel()
            self.model.batch_log = batch_log
            self.model.endResetModel()
        except FileNotFoundError:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Batch",
                "The selected directory did not appear to be an Agilent Batch",
            )


class AgilentBatchCalibrationPage(QtWidgets.QWizardPage):
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent=parent)
        self.setTitle("Agilent Batch Wizard")
        self.setSubTitle("Calibration")

        self.table = QtWidgets.QTableView()
        self.model = AgilentConcentrationModel([], [])
        self.table.setModel(self.model)

    def initializePage(self):
        path: Path = self.field("batch.path")

        if path.joinpath("Method/DAMethod.batch.xml").exists():
            compounds, calibrations = read_xml_data_acquisition_method(
                path.joinpath("Method/DAMethod.batch.xml")
            )

        else:
            # fallback to pull isotopes from data files
            pass


class AgilentBatchWizard(QtWidgets.QWizard):
    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)


if __name__ == "__main__":
    app = QtWidgets.QApplication()
    page = AgilentBatchFilesPage(
        Path("/home/tom/Desktop/20221014_eliza_digests_hmi.b/")
    )
    page.show()
    app.exec()
