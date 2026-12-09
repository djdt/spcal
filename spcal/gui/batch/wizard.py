import datetime
import json
import logging
from pathlib import Path
from typing import ClassVar

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from spcal.datafile import (
    SPCalDataFile,
    SPCalNuDataFile,
    SPCalTextDataFile,
    SPCalTOFWERKDataFile,
)
from spcal.gui.batch import (
    FILE_PAGE_ID,
    METHOD_PAGE_ID,
    NU_PAGE_ID,
    RUN_PAGE_ID,
    TEXT_PAGE_ID,
    TOFWERK_PAGE_ID,
)
from spcal.gui.batch.formatpages import (
    BatchNuWizardPage,
    BatchTextWizardPage,
    BatchTOFWERKWizardPage,
)
from spcal.gui.batch.workers import NuBatchWorker, TextBatchWorker, TOFWERKBatchWorker
from spcal.gui.dialogs.calculator import CalculatorDialog, CalculatorExprList
from spcal.gui.dialogs.imageexport import ImageExportDialog
from spcal.gui.docks.instrumentoptions import SPCalInstrumentOptionsWidget
from spcal.gui.docks.isotopeoptions import IsotopeOptionTable
from spcal.gui.docks.limitoptions import SPCalLimitOptionsWidget
from spcal.gui.docks.processingoptions import SPCalProcessingOptionsWidget
from spcal.gui.graphs.base import create_export_view
from spcal.gui.io import (
    NU_FILE_FILTER,
    TEXT_FILE_FILTER,
    TOFWERK_FILE_FILTER,
    get_open_spcal_paths,
    most_recent_spcal_path,
)
from spcal.gui.modelviews.options import IsotopeOptionModel
from spcal.io.nu import eventtime_from_info, is_nu_directory, is_nu_run_info_file
from spcal.io.text import is_text_file
from spcal.io.tofwerk import is_tofwerk_file
from spcal.isotope import SPCalIsotope, SPCalIsotopeExpression
from spcal.processing import CALIBRATION_KEYS
from spcal.processing.method import SPCalProcessingMethod
from spcal.processing.options import SPCalIsotopeOptions
from spcal.processing.result import SPCalProcessingResult
from spcal.siunits import mass_units, size_units

logger = logging.getLogger(__name__)


class BatchFileListDelegate(QtWidgets.QStyledItemDelegate):
    def initStyleOption(
        self,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ):
        super().initStyleOption(option, index)
        option.decorationPosition = QtWidgets.QStyleOptionViewItem.Position.Right

    def editorEvent(
        self,
        event: QtCore.QEvent,
        model: QtCore.QAbstractItemModel,
        option: QtWidgets.QStyleOptionViewItem,
        index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
    ) -> bool:
        if event.type() == QtCore.QEvent.Type.MouseButtonPress:
            assert isinstance(event, QtGui.QMouseEvent)
            self.initStyleOption(option, index)
            style = (
                option.widget.style()
                if option.widget is not None
                else QtWidgets.QApplication.style()
            )

            rect = style.subElementRect(
                QtWidgets.QStyle.SubElement.SE_ItemViewItemDecoration,
                option,
                option.widget,
            )
            if rect.contains(event.position().toPoint()):
                model.removeRow(index.row())
                return True
        return super().editorEvent(event, model, option, index)


class BatchFilesWizardPage(QtWidgets.QWizardPage):
    FORMAT_FILTERS: ClassVar = {
        "Text": TEXT_FILE_FILTER,
        "Nu": NU_FILE_FILTER,
        "TOFWERK": TOFWERK_FILE_FILTER,
    }
    FORMAT_FUNCTIONS: ClassVar = {
        "Text": is_text_file,
        "Nu": is_nu_directory,
        "TOFWERK": is_tofwerk_file,
    }
    MAX_SEARCH_DEPTH = 5

    pathsChanged = QtCore.Signal()

    def __init__(
        self,
        existing_file: SPCalDataFile | None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setTitle("SPCal Batch Processing")
        self.setSubTitle("Select Data Files")

        label = QtWidgets.QLabel("Select files for batch processing.")

        self.radio_text = QtWidgets.QRadioButton("Text Exports")
        self.radio_nu = QtWidgets.QRadioButton("Nu Instruments")
        self.radio_tofwerk = QtWidgets.QRadioButton("TOFWERK HDF5")
        self.radio_text.toggled.connect(self.formatChanged)
        self.radio_nu.toggled.connect(self.formatChanged)
        self.radio_tofwerk.toggled.connect(self.formatChanged)

        self.files = QtWidgets.QListWidget()
        self.files.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.files.setTextElideMode(QtCore.Qt.TextElideMode.ElideLeft)
        self.files.setItemDelegate(BatchFileListDelegate())
        self.files.model().rowsInserted.connect(self.completeChanged)
        self.files.model().rowsRemoved.connect(self.completeChanged)
        self.files.model().rowsInserted.connect(self.pathsChanged)
        self.files.model().rowsRemoved.connect(self.pathsChanged)

        self.button_open = QtWidgets.QPushButton("Add File(s)")
        self.button_open.pressed.connect(self.dialogOpen)
        self.button_open.setToolTip("Add files of the selected format.")

        self.button_open_all = QtWidgets.QPushButton("Add Directory")
        self.button_open_all.pressed.connect(self.dialogOpenAll)
        self.button_open_all.setToolTip(
            "Recursively search directory for single particle files of the selected format."
        )

        self.button_clear = QtWidgets.QPushButton("Clear")
        self.button_clear.pressed.connect(self.files.clear)
        self.button_clear.pressed.connect(self.completeChanged)

        # init
        if isinstance(existing_file, SPCalNuDataFile):
            self.radio_nu.setChecked(True)
        elif isinstance(existing_file, SPCalTOFWERKDataFile):
            self.radio_tofwerk.setChecked(True)
        else:
            self.radio_text.setChecked(True)

        radio_box = QtWidgets.QGroupBox("Data Format")
        radio_box_layout = QtWidgets.QVBoxLayout()
        radio_box_layout.addWidget(self.radio_text)
        radio_box_layout.addWidget(self.radio_nu)
        radio_box_layout.addWidget(self.radio_tofwerk)
        radio_box.setLayout(radio_box_layout)

        file_button_layout = QtWidgets.QHBoxLayout()
        file_button_layout.addWidget(self.button_clear)
        file_button_layout.addStretch(1)
        file_button_layout.addWidget(self.button_open)
        file_button_layout.addWidget(self.button_open_all)
        file_button_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)

        files_box = QtWidgets.QGroupBox("Data Files")
        files_box_layout = QtWidgets.QVBoxLayout()
        files_box_layout.addWidget(self.files, 1)
        files_box_layout.addLayout(file_button_layout, 0)
        files_box.setLayout(files_box_layout)

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(label)
        layout.addWidget(radio_box, 0)
        layout.addWidget(files_box, 1)
        self.setLayout(layout)

        self.registerField("paths", self, "pathsProp")

    def addFile(self, path: Path):
        format = self.selectedFormat()
        if not path.exists():  # pragma: no cover, error
            raise FileNotFoundError(f"'{path}' does not exist")
        if not BatchFilesWizardPage.FORMAT_FUNCTIONS[format](
            path
        ):  # pragma: no cover, error
            raise FileNotFoundError(f"'{path.name}' is not a '{format}' file")
        item = QtWidgets.QListWidgetItem()
        item.setData(QtCore.Qt.ItemDataRole.UserRole, path)
        item.setText(str(path))
        item.setIcon(QtGui.QIcon.fromTheme("list-remove"))
        self.files.addItem(item)

    def paths(self) -> list[Path]:
        return [Path(self.files.item(i).text()) for i in range(self.files.count())]

    def setPaths(self, paths: list[Path]):
        self.files.clear()
        for path in paths:
            self.addFile(path)

    def formatChanged(self):
        format = self.selectedFormat()
        file_fn = BatchFilesWizardPage.FORMAT_FUNCTIONS[format]
        palette = self.palette()
        for i in range(self.files.count()):
            item = self.files.item(i)
            if file_fn(item.data(QtCore.Qt.ItemDataRole.UserRole)):
                item.setForeground(palette.color(QtGui.QPalette.ColorRole.Text))
            else:
                item.setForeground(QtCore.Qt.GlobalColor.red)

        self.completeChanged.emit()

    def selectedFormat(self) -> str:
        if self.radio_text.isChecked():
            return "Text"
        elif self.radio_nu.isChecked():
            return "Nu"
        elif self.radio_tofwerk.isChecked():
            return "TOFWERK"
        else:  # pragma: no cover, error
            raise ValueError("unknown format")

    def dialogOpen(self):  # pragma: no cover, blocking dialog
        paths = get_open_spcal_paths(
            self,
            selected_filter=BatchFilesWizardPage.FORMAT_FILTERS[self.selectedFormat()],
        )
        for path in paths:
            self.addFile(path)

    def dialogOpenAll(self):  # pragma: no cover, blocking dialog
        recent = most_recent_spcal_path()
        if recent is not None:
            dir = str(recent.parent)
        else:
            dir = ""

        format = self.selectedFormat()

        root = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            f"Search Directory ({format})",
            dir,
            QtWidgets.QFileDialog.Option.ReadOnly,
        )
        if root == "":
            return

        root = Path(root)

        file_fn = BatchFilesWizardPage.FORMAT_FUNCTIONS[format]

        for path, dirs, filenames in root.walk():
            depth = len(path.relative_to(root).parents)
            if depth > BatchFilesWizardPage.MAX_SEARCH_DEPTH:
                dirs.clear()
            for filename in filenames:
                filepath = path.joinpath(filename)
                if is_nu_run_info_file(filepath):
                    filepath = filepath.parent
                if file_fn(filepath):
                    self.addFile(filepath)

    def isComplete(self) -> bool:
        if self.files.count() == 0:
            return False
        format = self.selectedFormat()
        file_fn = BatchFilesWizardPage.FORMAT_FUNCTIONS[format]
        for path in self.paths():
            if not file_fn(path):
                return False
        return True

    def validatePage(self) -> bool:
        format = self.selectedFormat()

        if format == "Text":
            return True
        elif format == "Nu":
            paths = self.paths()
            with open(paths[0].joinpath("run.info"), "r") as fp:
                info = json.load(fp)
            event_time = eventtime_from_info(info)
            for path in paths[1:]:
                with open(path.joinpath("run.info"), "r") as fp:
                    info = json.load(fp)
                if not np.isclose(
                    eventtime_from_info(info), event_time
                ):  # pragma: no cover, blocking dialog
                    button = QtWidgets.QMessageBox.warning(
                        self,
                        "Different Event Times",
                        "The event time is not consistent across all selected files.",
                        QtWidgets.QMessageBox.StandardButton.Ignore
                        | QtWidgets.QMessageBox.StandardButton.Cancel,
                    )
                    return button == QtWidgets.QMessageBox.StandardButton.Ignore
        return True

    def nextId(self) -> int:
        format = self.selectedFormat()
        if format == "Text":
            return TEXT_PAGE_ID
        elif format == "Nu":
            return NU_PAGE_ID
        elif format == "TOFWERK":
            return TOFWERK_PAGE_ID
        else:
            raise ValueError("unknown format")

    pathsProp = QtCore.Property(list, paths, setPaths, notify=pathsChanged)


class BatchMethodWizardPage(QtWidgets.QWizardPage):
    def __init__(
        self,
        method: SPCalProcessingMethod,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setTitle("SPCal Batch Processing")
        self.setSubTitle("Processing Method")

        self.instrument_options = SPCalInstrumentOptionsWidget(
            method.instrument_options
        )
        self.instrument_options.button_efficiency.hide()

        self.limit_options = SPCalLimitOptionsWidget(
            method.limit_options,
        )

        self.processing_options = SPCalProcessingOptionsWidget(
            method.processing_options
        )

        self.isotope_model = IsotopeOptionModel()
        self.isotope_model.isotope_options = method.isotope_options
        self.isotope_table = IsotopeOptionTable()
        self.isotope_table.setModel(self.isotope_model)
        self.isotope_table.setColumnHidden(3, True)
        self.isotope_table.setColumnHidden(4, True)
        self.isotope_table.setColumnHidden(5, True)

        self.expr_list = CalculatorExprList()
        for expr in method.expressions:
            self.expr_list.addExpression(expr)

        self.button_expr = QtWidgets.QPushButton("Edit...")
        self.button_expr.pressed.connect(self.dialogCalculator)

        gbox_inst = QtWidgets.QGroupBox("Instrument options")
        gbox_inst_layout = QtWidgets.QVBoxLayout()
        gbox_inst_layout.addWidget(self.instrument_options)
        gbox_inst.setLayout(gbox_inst_layout)

        gbox_limit = QtWidgets.QGroupBox("Limit options")
        gbox_limit_layout = QtWidgets.QVBoxLayout()
        gbox_limit_layout.addWidget(self.limit_options)
        gbox_limit.setLayout(gbox_limit_layout)

        gbox_processing = QtWidgets.QGroupBox("Processing options")
        gbox_processing_layout = QtWidgets.QVBoxLayout()
        gbox_processing_layout.addWidget(self.processing_options)
        gbox_processing.setLayout(gbox_processing_layout)

        gbox_isotope = QtWidgets.QGroupBox("Isotope options")
        gbox_isotope_layout = QtWidgets.QVBoxLayout()
        gbox_isotope_layout.addWidget(self.isotope_table)
        gbox_isotope.setLayout(gbox_isotope_layout)

        gbox_expr = QtWidgets.QGroupBox("Expressions")
        gbox_expr_layout = QtWidgets.QVBoxLayout()
        gbox_expr_layout.addWidget(self.expr_list, 1)
        gbox_expr_layout.addWidget(
            self.button_expr, 0, QtCore.Qt.AlignmentFlag.AlignRight
        )
        gbox_expr.setLayout(gbox_expr_layout)

        layout_left = QtWidgets.QVBoxLayout()
        layout_left.addWidget(gbox_inst, 0)
        layout_left.addWidget(gbox_processing, 1)
        layout_left.addWidget(gbox_expr)

        layout_right = QtWidgets.QVBoxLayout()
        layout_right.addWidget(gbox_limit, 1)
        layout_right.addWidget(gbox_isotope, 1)

        layout = QtWidgets.QHBoxLayout()
        layout.addLayout(layout_left, 1)
        layout.addLayout(layout_right, 1)
        self.setLayout(layout)

        self.registerField("method", self, "methodProp")

    def dialogCalculator(self):
        isotopes = list(self.isotope_model.isotope_options.keys())
        dlg = CalculatorDialog(
            [iso for iso in isotopes if isinstance(iso, SPCalIsotope)],
            self.expr_list.expressions(),
            parent=self,
        )
        dlg.expressionsChanged.connect(self.setExpressions)
        dlg.open()

    def setExpressions(self, expressions: list[SPCalIsotopeExpression]):
        self.expr_list.clear()
        for expr in expressions:
            self.expr_list.addExpression(expr)

    def initializePage(self):
        if self.wizard().hasVisitedPage(TEXT_PAGE_ID):
            isotopes = self.field("text.isotopes")
        elif self.wizard().hasVisitedPage(NU_PAGE_ID):
            isotopes = self.field("nu.isotopes")
        elif self.wizard().hasVisitedPage(TOFWERK_PAGE_ID):
            isotopes = self.field("tofwerk.isotopes")
        else:
            raise ValueError("has not visited any format pages")

        current = self.isotope_model.isotope_options

        self.isotope_model.beginResetModel()
        self.isotope_model.isotope_options = {
            isotope: current.get(isotope, SPCalIsotopeOptions(None, None, None))
            for isotope in isotopes
        }
        self.isotope_model.endResetModel()

    def getMethod(self) -> SPCalProcessingMethod:
        method = SPCalProcessingMethod(
            instrument_options=self.instrument_options.instrumentOptions(),
            limit_options=self.limit_options.limitOptions(),
            isotope_options=self.isotope_model.isotope_options,
            processing_options=self.processing_options.processingOptions(),
        )
        method.expressions = self.expr_list.expressions()
        return method

    methodProp = QtCore.Property(object, getMethod)


class BatchRunWizardPage(QtWidgets.QWizardPage):
    INVALID_CHARS = '<>:"/\\|?*'

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setTitle("SPCal Batch Processing")
        self.setSubTitle("Run Batch Processing")

        filename_regexp = QtCore.QRegularExpression(
            f"(%DataFile%)?[^{BatchRunWizardPage.INVALID_CHARS}]+(%DataFile%)?"
        )

        self.output_files = QtWidgets.QListWidget()
        self.output_files.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.output_files.setTextElideMode(QtCore.Qt.TextElideMode.ElideLeft)

        self.output_name = QtWidgets.QLineEdit("%DataFile%_spcal_results.csv")
        self.output_name.setMinimumWidth(300)
        self.output_name.setValidator(
            QtGui.QRegularExpressionValidator(filename_regexp)
        )
        self.output_name.textChanged.connect(self.updateOutputNames)
        self.output_name.textChanged.connect(self.completeChanged)

        self.output_dir = QtWidgets.QLineEdit()
        self.output_dir.textChanged.connect(self.updateOutputNames)
        self.output_dir.textChanged.connect(self.completeChanged)

        self.button_dir = QtWidgets.QPushButton("Select")
        self.button_dir.pressed.connect(self.dialogOutputDirectory)

        # options

        self.check_export_options = QtWidgets.QCheckBox(
            "Instrument, limit and isotope options"
        )
        self.check_export_options.setChecked(True)
        self.check_export_clusters = QtWidgets.QCheckBox("Particle compositions")
        self.check_export_arrays = QtWidgets.QCheckBox("Particle data arrays")
        self.check_export_arrays.setChecked(True)
        self.check_export_summary = QtWidgets.QCheckBox("Batch summary")

        date = datetime.datetime.now(datetime.UTC).astimezone()
        self.summary_filename = QtWidgets.QLineEdit(
            f"{datetime.datetime.strftime(date, '%Y-%m-%dT%H_%M_%S_spcal_batch.csv')}"
        )
        self.check_export_summary.toggled.connect(self.completeChanged)
        self.check_export_summary.toggled.connect(self.summary_filename.setEnabled)
        self.summary_filename.setEnabled(False)
        self.summary_filename.textChanged.connect(self.completeChanged)

        # image options
        self.image_export_options = {
            "size": QtCore.QSize(1890, 1180),
            "dpi": 300,
            "color": QtGui.QColor(128, 128, 128),
            "font": self.font(),
            "font color": QtGui.QColor(0, 0, 0),
            "background color": QtGui.QColor(255, 255, 255),
        }

        self.check_export_images = QtWidgets.QCheckBox("Images")
        self.button_image_options = QtWidgets.QPushButton("Options...")
        self.button_image_options.pressed.connect(self.dialogImageExportOptions)

        # units

        self.mass_units = QtWidgets.QComboBox()
        self.mass_units.addItems(list(mass_units.keys()))
        self.mass_units.setCurrentText("fg")

        self.size_units = QtWidgets.QComboBox()
        self.size_units.addItems(list(size_units.keys()))
        self.size_units.setCurrentText("nm")

        self.status = QtWidgets.QLabel("")

        layout_dir = QtWidgets.QHBoxLayout()
        layout_dir.addWidget(self.output_dir, 1)
        layout_dir.addWidget(self.button_dir, 0, QtCore.Qt.AlignmentFlag.AlignRight)

        box_output = QtWidgets.QGroupBox("Export Paths")
        box_output_layout = QtWidgets.QFormLayout()
        box_output_layout.addRow("Filename:", self.output_name)
        box_output_layout.addRow("Directory:", layout_dir)
        box_output_layout.addRow(self.output_files)
        box_output.setLayout(box_output_layout)

        summary_option_layout = QtWidgets.QHBoxLayout()
        summary_option_layout.setDirection(QtWidgets.QHBoxLayout.Direction.RightToLeft)
        summary_option_layout.addWidget(
            self.summary_filename,
            1,
        )
        summary_option_layout.addWidget(self.check_export_summary, 0)

        image_option_layout = QtWidgets.QHBoxLayout()
        image_option_layout.addWidget(self.check_export_images, 1)
        image_option_layout.addWidget(
            self.button_image_options, 0, QtCore.Qt.AlignmentFlag.AlignRight
        )

        self.box_options = QtWidgets.QGroupBox("Export Options")
        box_options_layout = QtWidgets.QFormLayout()
        box_options_layout.addRow(self.check_export_options)
        box_options_layout.addRow(self.check_export_arrays)
        box_options_layout.addRow(self.check_export_clusters)
        box_options_layout.addRow(image_option_layout)
        box_options_layout.addRow(summary_option_layout)
        self.box_options.setLayout(box_options_layout)

        self.box_units = QtWidgets.QGroupBox("Export Units")
        box_units_layout = QtWidgets.QFormLayout()
        box_units_layout.addRow("Mass", self.mass_units)
        box_units_layout.addRow("Size", self.size_units)
        self.box_units.setLayout(box_units_layout)

        grid_layout = QtWidgets.QGridLayout()
        grid_layout.addWidget(box_output, 0, 0, 2, 1)
        grid_layout.addWidget(self.box_options, 0, 1)
        grid_layout.addWidget(self.box_units, 1, 1)

        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(grid_layout, 1)
        layout.addWidget(self.status, 0)
        self.setLayout(layout)

        self.registerField("export.options", self.check_export_options)
        self.registerField("export.arrays", self.check_export_arrays)
        self.registerField("export.clusters", self.check_export_clusters)
        self.registerField("export.summary", self.check_export_summary)
        self.registerField("export.summary.name", self.summary_filename)
        self.registerField("export.units", self, "unitsProp")

        self.registerField("export.image", self.check_export_images)
        self.registerField("export.image.options", self, "imageExportOptionsProp")

    def setControlsEnabled(self, enabled: bool):
        self.output_name.setEnabled(enabled)
        self.output_dir.setEnabled(enabled)
        self.button_dir.setEnabled(enabled)
        self.box_options.setEnabled(enabled)
        self.box_units.setEnabled(enabled)

    def units(self) -> dict[str, tuple[str, float]]:
        mass = self.mass_units.currentText()
        size = self.size_units.currentText()
        return {
            "signal": ("cts", 1.0),
            "mass": (mass, mass_units[mass]),
            "size": (size, size_units[size]),
        }

    def imageExportOptions(self) -> dict:
        return {
            "size": self.image_export_options["size"],
            "dpi": self.image_export_options["dpi"],
            "color": self.image_export_options["color"],
            "font": self.image_export_options["font"],
            "font color": self.image_export_options["font color"],
            "background color": self.image_export_options["background color"],
        }

    def isComplete(self) -> bool:
        if self.check_export_summary.isChecked() and (
            not self.summary_filename.hasAcceptableInput()
            or self.summary_filename.text() == ""
        ):
            return False

        outdir = self.output_dir.text()
        if outdir == "" or (Path(outdir).exists() and not Path(outdir).is_dir()):
            return False

        return self.output_name.hasAcceptableInput()

    def cleanupPage(self):
        self.output_files.clear()

    def initializePage(self):
        paths: list[Path] = self.field("paths")
        self.output_dir.setText(str(paths[0].parent))

        for path in paths:
            self.addFile(path)

        self.updateOutputNames()

    def validatePage(self) -> bool:
        existing = [path for _, path in self.pathPairs() if path.exists()]
        if len(existing) == 0:
            return True
        else:  # pragma: no cover, blocking dialog
            button = QtWidgets.QMessageBox.question(
                self,
                "Overwrite Files?",
                f"Are you sure you want to overwrite {len(existing)} files?",
            )
            if button == QtWidgets.QMessageBox.StandardButton.Yes:
                return True
        return False

    def updateOutputNames(self):
        name = self.output_name.text()

        for i in range(self.output_files.count()):
            item = self.output_files.item(i)
            path: Path = item.data(QtCore.Qt.ItemDataRole.UserRole)
            if path.is_dir():
                outname = name.replace("%DataFile%", path.name)
            else:
                outname = name.replace("%DataFile%", path.stem)

            item.setText(outname)
            outpath = Path(self.output_dir.text()).joinpath(outname)

            if outpath.exists():
                item.setIcon(QtGui.QIcon.fromTheme("data-warning"))
            else:
                item.setIcon(QtGui.QIcon.fromTheme("document-new"))

    def dialogOutputDirectory(self):  # pragma: no cover, blocking dialog
        dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Output Directory", dir=self.output_dir.text()
        )
        if dir != "":
            self.output_dir.setText(dir)

    def dialogImageExportOptions(self):
        dlg = ImageExportDialog(
            self.image_export_options["size"],  # type: ignore
            self.image_export_options["dpi"],  # type: ignore
            self.image_export_options["color"],  # type: ignore
            self.image_export_options["font"],  # type: ignore
            self.image_export_options["font color"],  # type: ignore
            self.image_export_options["background color"],  # type: ignore
            parent=self,
        )
        dlg.imageOptionsSelected.connect(self.setImageExportOptions)
        dlg.open()

    def setImageExportOptions(
        self,
        size: QtCore.QSize,
        dpi: int,
        color: QtGui.QColor,
        font: QtGui.QFont,
        font_color: QtGui.QColor,
        background_color: QtGui.QColor,
    ):
        self.image_export_options["size"] = size
        self.image_export_options["dpi"] = dpi
        self.image_export_options["color"] = color
        self.image_export_options["font"] = font
        self.image_export_options["font color"] = font_color
        self.image_export_options["background color"] = background_color

    def addFile(self, path: Path, chunk: tuple[int, int | None] | None = None):
        item = QtWidgets.QListWidgetItem()
        item.setText(str(path))
        item.setData(QtCore.Qt.ItemDataRole.UserRole, path)
        item.setData(QtCore.Qt.ItemDataRole.UserRole + 1, chunk)
        self.output_files.addItem(item)

    def pathPairs(self) -> list[tuple[Path, Path]]:
        pairs = []
        for i in range(self.output_files.count()):
            item = self.output_files.item(i)
            pairs.append(
                (
                    item.data(QtCore.Qt.ItemDataRole.UserRole),
                    Path(self.output_dir.text()).joinpath(item.text()),
                )
            )
        return pairs

    @QtCore.Slot()
    def updateProgress(self, index: int, progress: float):
        item = self.output_files.item(index)

        if progress >= 1.0:
            icon = QtGui.QIcon.fromTheme("task-process-4")
        elif progress >= 0.75:
            icon = QtGui.QIcon.fromTheme("task-process-3")
        elif progress >= 0.5:
            icon = QtGui.QIcon.fromTheme("task-process-2")
        elif progress >= 0.25:
            icon = QtGui.QIcon.fromTheme("task-process-1")
        else:
            icon = QtGui.QIcon.fromTheme("task-process-0")
        item.setIcon(icon)

    def exceptionRaised(self, index: int, exception: Exception):
        item = self.output_files.item(index)
        item.setIcon(QtGui.QIcon.fromTheme("data-error"))
        item.setData(QtCore.Qt.ItemDataRole.ToolTipRole, str(exception))
        logger.exception(f"exception raise for {item.text()}: {exception}")

    def setStatus(self, text: str):
        self.status.setText(text)

    def updateStatus(self, index: int, elapsed: float):
        nitems = self.output_files.count()
        if index == 0:
            text = "Processing..."
        else:
            time_per_task = elapsed / index
            remaining_time = time_per_task * (nitems - index)
            if remaining_time < 60.0:
                text = "Processing... < 1 minute remaining"
            else:
                text = (
                    f"Processing... {int(remaining_time / 60.0) + 1} minutes remaining"
                )
        self.status.setText(text)

    def resetProgress(self):
        self.updateOutputNames()

    unitsProp = QtCore.Property(dict, units)
    imageExportOptionsProp = QtCore.Property(dict, imageExportOptions)


class SPCalBatchProcessingWizard(QtWidgets.QWizard):
    def __init__(
        self,
        existing_file: SPCalDataFile | None,
        method: SPCalProcessingMethod,
        selected_isotopes: list[SPCalIsotope],
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("SPCal Batch Processing")
        # set the style to modern if not on MacOS, otherwise dark schemes look odd
        if self.wizardStyle() != QtWidgets.QWizard.WizardStyle.MacStyle:
            self.setWizardStyle(QtWidgets.QWizard.WizardStyle.ModernStyle)
        self.setButtonText(QtWidgets.QWizard.WizardButton.FinishButton, "Start Batch")
        self.setButtonText(QtWidgets.QWizard.WizardButton.CancelButton, "Close")
        self.resize(1024, 800)

        self.process_thread = QtCore.QThread()
        self.process_timer = QtCore.QElapsedTimer()
        self.process_exceptions: list[Exception] = []

        self.setPage(FILE_PAGE_ID, BatchFilesWizardPage(existing_file))
        delimiter, skip_rows, cps = ",", 1, False
        event_time, override_event_time = None, False
        if isinstance(existing_file, SPCalTextDataFile):
            delimiter = existing_file.delimiter
            skip_rows = existing_file.skip_row
            cps = existing_file.cps
            event_time = existing_file.override_event_time
            override_event_time = existing_file.override_event_time is not None

        self.setPage(
            TEXT_PAGE_ID,
            BatchTextWizardPage(
                selected_isotopes,
                delimiter,
                skip_rows,
                cps,
                event_time,
                override_event_time,
            ),
        )
        max_mass_diff = 0.05
        autoblanking = "regions"

        if isinstance(existing_file, SPCalNuDataFile):
            max_mass_diff = existing_file.max_mass_diff
            autoblanking = existing_file.autoblanking

        self.setPage(
            NU_PAGE_ID,
            BatchNuWizardPage(selected_isotopes, max_mass_diff, autoblanking),
        )
        self.setPage(
            TOFWERK_PAGE_ID,
            BatchTOFWERKWizardPage(selected_isotopes),
        )
        self.setPage(METHOD_PAGE_ID, BatchMethodWizardPage(method))
        self.run_page = BatchRunWizardPage()
        self.setPage(RUN_PAGE_ID, self.run_page)

    def exportImage(self, path: Path, results: list[SPCalProcessingResult]):
        if not self.field("export.image"):
            return

        image_path = path.parent.joinpath("images")
        image_path.mkdir(exist_ok=True)

        options = self.field("export.image.options")

        view = create_export_view(
            ylabel="Count",
            size=options["size"],
            dpi=options["dpi"],
            font=options["font"],
            font_color=options["font color"],
        )

        brush = QtGui.QBrush(options["color"])
        for key in CALIBRATION_KEYS:
            view.plot.xaxis.setLabel(key.title())
            for result in results:
                if not result.canCalibrate(key):
                    continue

                x = result.calibrated(key)
                if x.size == 0:
                    continue
                top = np.percentile(x, 98.0)
                counts, edges = np.histogram(x, range=(0.0, top), bins="fd")

                view.plot.clear()
                view.plot.drawHistogram(counts, edges, width=1.0, pen=None, brush=brush)

                view.exportImage(
                    image_path.joinpath(f"{path.stem}_{key}_{result.isotope}.png"),
                    background_color=options["background color"],
                )

    def accept(self):
        if not self.validateCurrentPage():
            return

        self.button(QtWidgets.QWizard.WizardButton.FinishButton).setEnabled(False)
        self.setButtonText(QtWidgets.QWizard.WizardButton.CancelButton, "Cancel")

        self.process_exceptions.clear()

        paths = self.run_page.pathPairs()
        method: SPCalProcessingMethod = self.field("method")

        if not paths[0][1].parent.is_dir():
            paths[0][1].parent.mkdir()

        if self.field("export.summary"):
            summary_path = paths[0][1].parent.joinpath(
                self.field("export.summary.name")
            )
        else:
            summary_path = None

        export_options = {
            "results": True,
            "options": self.field("export.options"),
            "arrays": self.field("export.arrays"),
            "clusters": self.field("export.clusters"),
            "summary": summary_path,
            "units": self.field("export.units"),
            "images": self.field("export.image"),
        }

        if self.hasVisitedPage(TEXT_PAGE_ID):
            isotopes: list[SPCalIsotope] = self.field("text.isotopes")
            isotope_table = self.field("text.isotopes.table")
            override = (
                self.field("text.event_time")
                if self.field("text.event_time.override")
                else None
            )
            delimiter = self.field("text.delimiter")
            if delimiter == "Space":
                delimiter = " "
            elif delimiter == "Tab":
                delimiter = "\t"

            cps = self.field("text.cps").lower() == "cps"
            self.worker = TextBatchWorker(
                paths,
                method,
                isotopes,
                export_options,
                isotope_table=isotope_table,
                delimiter=delimiter,
                skip_rows=self.field("text.first_line"),
                cps=cps,
                override_event_time=override,
            )
        elif self.hasVisitedPage(NU_PAGE_ID):
            isotopes: list[SPCalIsotope] = self.field("nu.isotopes")

            chunk_size = self.field("nu.chunk.size") if self.field("nu.chunk") else 0
            cyc_number = self.field("nu.cycle_number")
            if cyc_number == 0:
                cyc_number = None
            seg_number = self.field("nu.segment_number")
            if seg_number == 0:
                seg_number = None

            self.worker = NuBatchWorker(
                paths,
                method,
                isotopes,
                export_options,
                chunk_size=chunk_size,
                max_mass_diff=self.field("nu.max_mass_diff"),
                cyc_number=cyc_number,
                seg_number=seg_number,
                autoblank=self.field("nu.autoblank").lower(),
            )

        elif self.hasVisitedPage(TOFWERK_PAGE_ID):
            isotopes: list[SPCalIsotope] = self.field("tofwerk.isotopes")
            self.worker = TOFWERKBatchWorker(paths, method, isotopes, export_options)
        else:
            raise ValueError("no format page visited")

        self.worker.moveToThread(self.process_thread)

        self.worker.started.connect(self.startProgress)
        self.worker.progress.connect(self.updateProgress)
        self.worker.exception.connect(self.workerExceptionRaised)
        self.worker.requestImageExport.connect(self.exportImage)
        self.worker.finished.connect(self.stopProgress)

        self.process_thread.started.connect(self.worker.process)
        self.process_thread.finished.connect(self.worker.deleteLater)

        self.process_thread.start()

    def startProgress(self, number_items: int):
        self.process_timer.start()
        self.run_page.setControlsEnabled(False)
        logger.info(f"Batch processing started for {number_items} data files.")

    def updateProgress(self, index: int, partial: float):
        self.run_page.updateProgress(index, partial)
        if partial == 0.0:
            self.run_page.updateStatus(index, self.process_timer.elapsed() / 1000.0)

    def stopProgress(self):
        self.stopThread()
        self.setButtonText(QtWidgets.QWizard.WizardButton.CancelButton, "Close")

        if len(self.process_exceptions) == 0:
            self.run_page.setStatus("Processing complete!")
        else:
            self.run_page.setStatus(
                f"Processing complete, {len(self.process_exceptions)} failed!"
            )
            logger.info("Batch processing complete.")

    @QtCore.Slot()
    def workerExceptionRaised(self, index: int, exception: Exception):
        self.run_page.exceptionRaised(index, exception)
        self.process_exceptions.append(exception)

    def reject(self):
        if self.process_thread.isRunning():
            self.process_thread.requestInterruption()
            self.stopThread()
            self.button(QtWidgets.QWizard.WizardButton.FinishButton).setEnabled(True)
            self.setButtonText(QtWidgets.QWizard.WizardButton.CancelButton, "Close")
            self.run_page.resetProgress()
            self.run_page.setStatus("Processing cancelled!")
            self.run_page.setControlsEnabled(True)
            logger.warning("Batch processing cancelled.")
        else:
            self.stopThread()
            self.process_thread.deleteLater()
            super().reject()

    def stopThread(self):
        self.process_thread.quit()
        self.process_thread.wait()
