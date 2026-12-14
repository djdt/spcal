from collections.abc import Callable

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from pytestqt.modeltest import ModelTester
from pytestqt.qtbot import QtBot

from spcal.calc import mode as modefn
from spcal.datafile import SPCalDataFile
from spcal.gui.modelviews import (
    BaseValueErrorRole,
    BaseValueRole,
    CurrentUnitRole,
    IsotopeRole,
    UnitsRole,
    ValueErrorRole,
)
from spcal.gui.modelviews.basic import BasicTableView
from spcal.gui.modelviews.datafile import DataFileDelegate, DataFileModel
from spcal.gui.modelviews.headers import CheckableHeaderView, ComboHeaderView
from spcal.gui.modelviews.isotope import (
    IsotopeComboBox,
    IsotopeNameDelegate,
    IsotopeNameValidator,
)
from spcal.gui.modelviews.massfraction import (
    MassFractionDelegate,
    MassFractionValidator,
)
from spcal.gui.modelviews.models import NumpyRecArrayTableModel, SearchColumnsProxyModel
from spcal.gui.modelviews.options import IsotopeOptionModel
from spcal.gui.modelviews.response import ConcentrationModel, IntensityModel
from spcal.gui.modelviews.results import ResultOutputModel, ResultOutputView
from spcal.gui.modelviews.units import UnitsHeaderView, UnitsModel
from spcal.gui.modelviews.values import ValueWidgetDelegate
from spcal.gui.widgets.values import ValueWidget
from spcal.isotope import ISOTOPE_TABLE
from spcal.processing.method import SPCalProcessingMethod
from spcal.processing.options import SPCalIsotopeOptions
from spcal.siunits import (
    mass_concentration_units,
    mass_units,
    number_concentration_units,
    signal_units,
    size_units,
)


def test_basic_table(qtbot: QtBot):
    table = BasicTableView()

    model = QtGui.QStandardItemModel()
    table.setModel(model)

    qtbot.addWidget(table)
    with qtbot.waitExposed(table):
        table.show()

    model.setRowCount(3)
    model.setColumnCount(2)

    model.setItem(0, 0, QtGui.QStandardItem("a"))
    model.setItem(0, 1, QtGui.QStandardItem("b"))
    model.setItem(1, 0, QtGui.QStandardItem("c"))
    model.setItem(1, 1, QtGui.QStandardItem("d"))
    model.setItem(2, 0, QtGui.QStandardItem("e"))
    model.setItem(2, 1, QtGui.QStandardItem("f"))

    table.setCurrentIndex(model.index(0, 0))
    assert table.currentIndex().row() == 0
    table._advance()
    assert table.currentIndex().row() == 1

    table.clearSelection()
    with qtbot.waitSignal(table.selectionModel().selectionChanged, timeout=100):
        table.selectRow(0)
    table._copy()
    mime_data = QtWidgets.QApplication.clipboard().mimeData()
    assert mime_data.text() == "a\tb"

    # Paste is repeated
    table.selectAll()
    table._paste()
    assert model.item(0, 0).text() == "a"
    assert model.item(0, 1).text() == "b"
    assert model.item(1, 0).text() == "a"
    assert model.item(1, 1).text() == "b"
    assert model.item(2, 0).text() == "a"
    assert model.item(2, 1).text() == "b"

    table._copy()
    mime_data = QtWidgets.QApplication.clipboard().mimeData()
    assert mime_data.text() == "a\tb\na\tb\na\tb"

    table._delete()
    assert model.item(0, 0).text() == ""
    assert model.item(0, 1).text() == ""
    assert model.item(1, 0).text() == ""
    assert model.item(1, 1).text() == ""

    model.item(0, 0).setText("a")
    table._filldown()
    assert model.item(1, 0).text() == "a"
    table.clearSelection()
    table.selectRow(0)
    model.item(1, 0).setText("b")
    table._filldown()
    assert model.item(1, 0).text() == "a"
    assert model.item(2, 0).text() == "a"

    # table._cut()  # Same as _copy, _delete

    QtWidgets.QApplication.clipboard().setText("1\t2\n3\t4")
    table._paste()
    assert model.item(0, 0).text() == "1"
    assert model.item(0, 1).text() == "2"
    assert model.item(1, 0).text() == "3"
    assert model.item(1, 1).text() == "4"

    table.contextMenuEvent(
        QtGui.QContextMenuEvent(
            QtGui.QContextMenuEvent.Reason.Mouse,
            QtCore.QPoint(0, 0),
            QtCore.QPoint(0, 0),
        )
    )


def test_checkable_header_view(qtbot: QtBot):
    header = CheckableHeaderView(QtCore.Qt.Orientation.Horizontal)

    table = QtWidgets.QTableView()
    table.setHorizontalHeader(header)

    model = QtGui.QStandardItemModel()
    table.setModel(model)

    model.setRowCount(1)
    model.setColumnCount(3)
    model.setHorizontalHeaderLabels(["A", "B", "C"])

    qtbot.addWidget(table)
    with qtbot.waitExposed(table):
        table.show()

    assert header.checkState(0) == QtCore.Qt.CheckState.Unchecked
    assert header.checkState(1) == QtCore.Qt.CheckState.Unchecked
    assert header.checkState(2) == QtCore.Qt.CheckState.Unchecked

    with qtbot.waitSignal(header.checkStateChanged, timeout=100):
        header.setCheckState(0, QtCore.Qt.CheckState.Checked)
    assert header.checkState(0) == QtCore.Qt.CheckState.Checked

    with qtbot.waitSignal(header.checkStateChanged, timeout=100):
        qtbot.mouseClick(
            header.viewport(),
            QtCore.Qt.MouseButton.LeftButton,
            pos=QtCore.QPoint(header.sectionViewportPosition(1), header.height() // 2),
        )
    assert header.checkState(1) == QtCore.Qt.CheckState.Checked


def test_combo_header_view(qtbot: QtBot):
    header = ComboHeaderView(
        {1: ["B1", "B2", "B3"], 2: ["C1", "C2"]}, QtCore.Qt.Orientation.Horizontal
    )

    table = QtWidgets.QTableView()
    table.setHorizontalHeader(header)

    model = QtGui.QStandardItemModel()
    table.setModel(model)

    model.setRowCount(1)
    model.setColumnCount(3)
    model.setHorizontalHeaderLabels(["A", "B1", "C2"])

    qtbot.addWidget(table)
    with qtbot.waitExposed(table):
        table.show()

    with qtbot.waitSignal(header.sectionChanged, timeout=100):
        qtbot.mouseClick(
            header.viewport(),
            QtCore.Qt.MouseButton.LeftButton,
            pos=QtCore.QPoint(header.sectionViewportPosition(1), header.height() // 2),
            delay=10,
        )
        combo = header.findChild(QtWidgets.QComboBox)
        assert isinstance(combo, QtWidgets.QComboBox)
        assert combo.itemText(0) == "B1"
        assert combo.itemText(1) == "B2"
        assert combo.itemText(2) == "B3"
        combo.setCurrentIndex(1)

    assert model.headerData(1, QtCore.Qt.Orientation.Horizontal) == "B2"


def test_datafile_model(
    qtmodeltester: ModelTester, random_datafile_generator: Callable[..., SPCalDataFile]
):
    model = DataFileModel([random_datafile_generator() for _ in range(5)])
    qtmodeltester.check(model, force_py=True)


def test_datafile_delegate(
    qtbot: QtBot, random_datafile_generator: Callable[..., SPCalDataFile]
):
    view = QtWidgets.QListView()
    model = DataFileModel([random_datafile_generator() for _ in range(5)])
    qtbot.addWidget(view)

    view.setModel(model)
    view.setItemDelegate(DataFileDelegate())

    with qtbot.waitExposed(view):
        view.show()

    delegate = view.itemDelegateForIndex(model.index(0, 0))
    assert isinstance(delegate, DataFileDelegate)
    # Click close button
    with qtbot.waitSignal(model.rowsRemoved, timeout=100):
        pos = view.rectForIndex(model.index(0, 0)).topRight()
        pos -= QtCore.QPoint(
            DataFileDelegate.margin + 1, -(DataFileDelegate.margin + 1)
        )
        qtbot.mouseClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pos)
    # Click edit button
    with qtbot.waitSignal(model.editIsotopesRequested, timeout=100):
        pos = view.rectForIndex(model.index(0, 0)).bottomRight()
        pos -= QtCore.QPoint(DataFileDelegate.margin + 1, DataFileDelegate.margin + 1)
        qtbot.mouseClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pos)


def test_isotope_combo_box(qtbot: QtBot):
    combo = IsotopeComboBox()
    qtbot.addWidget(combo)

    with qtbot.waitExposed(combo):
        combo.show()

    combo.addIsotopes([ISOTOPE_TABLE[("Ag", 107)], ISOTOPE_TABLE[("Ag", 109)]])

    assert str(combo.currentIsotope()) == "107Ag"
    with qtbot.waitSignal(combo.isotopeChanged, timeout=100):
        combo.setCurrentIndex(1)
    assert str(combo.currentIsotope()) == "109Ag"
    with qtbot.waitSignal(combo.isotopeChanged, timeout=100):
        combo.setCurrentIsotope(ISOTOPE_TABLE[("Ag", 107)])
    assert combo.currentIndex() == 0


def test_isotope_name_validator():
    val = IsotopeNameValidator()

    assert val.validate("", 0)[0] == QtGui.QValidator.State.Intermediate
    assert val.validate("197Au", 0)[0] == QtGui.QValidator.State.Acceptable
    assert val.validate("197 Au", 0)[0] == QtGui.QValidator.State.Intermediate
    assert val.validate("Au", 0)[0] == QtGui.QValidator.State.Intermediate
    assert val.validate("197", 0)[0] == QtGui.QValidator.State.Intermediate
    assert val.validate("Au197", 0)[0] == QtGui.QValidator.State.Acceptable

    assert val.fixup("Au197") == "197Au"
    assert val.fixup("Au197->197") == "197Au"
    assert val.fixup("Au") == "197Au"


def test_isotope_name_delegate(qtbot: QtBot):
    table = QtWidgets.QTableWidget()
    qtbot.addWidget(table)

    table.setRowCount(1)
    table.setColumnCount(2)
    table.setItem(0, 0, QtWidgets.QTableWidgetItem("107Ag"))
    table.setItem(0, 1, QtWidgets.QTableWidgetItem("109Ag"))
    table.setItemDelegate(IsotopeNameDelegate())

    with qtbot.waitExposed(table):
        table.show()

    delegate = table.itemDelegateForIndex(table.model().index(0, 0))
    assert isinstance(delegate, IsotopeNameDelegate)
    editor = delegate.createEditor(
        table, QtWidgets.QStyleOptionViewItem(), table.model().index(0, 0)
    )
    assert isinstance(editor, QtWidgets.QLineEdit)
    assert editor.text() == "107Ag"
    editor.setText("Au")
    assert not editor.hasAcceptableInput()
    editor.setText("197Au")
    assert editor.hasAcceptableInput()

    with qtbot.waitSignal(table.model().dataChanged, timeout=100):
        delegate.setModelData(editor, table.model(), table.model().index(0, 0))

    assert table.model().index(0, 0).data() == "197Au"
    assert table.model().index(0, 0).data(IsotopeRole) == ISOTOPE_TABLE[("Au", 197)]


def test_isotope_options_model(qtmodeltester: ModelTester):
    model = IsotopeOptionModel()

    model.isotope_options = {
        ISOTOPE_TABLE[("Ag", 107)]: SPCalIsotopeOptions(1.0, 2.0, 0.3, 4.0, 5.0, 6.0),
        ISOTOPE_TABLE[("Au", 197)]: SPCalIsotopeOptions(19.3, None, 1.0),
    }

    assert model.rowCount() == 2
    assert model.columnCount() == 6
    assert not model.index(0, 5).flags() & QtCore.Qt.ItemFlag.ItemIsEditable
    assert np.isclose(model.index(0, 0).data(BaseValueRole), 1.0)
    assert np.isclose(model.index(0, 1).data(BaseValueRole), 2.0)
    assert np.isclose(model.index(0, 2).data(BaseValueRole), 0.3)
    assert np.isclose(model.index(0, 3).data(BaseValueRole), 5.0)  # conc
    assert np.isclose(model.index(0, 4).data(BaseValueRole), 4.0)
    assert np.isclose(model.index(0, 5).data(BaseValueRole), 6.0)

    qtmodeltester.check(model, force_py=True)


def test_massfraction_delegate(qtbot: QtBot):
    table = QtWidgets.QTableWidget(1, 1)
    qtbot.addWidget(table)

    table.setItem(0, 0, QtWidgets.QTableWidgetItem())
    table.setItemDelegate(MassFractionDelegate())

    with qtbot.waitExposed(table):
        table.show()

    delegate = table.itemDelegateForIndex(table.model().index(0, 0))
    assert isinstance(delegate, MassFractionDelegate)
    editor = delegate.createEditor(
        table, QtWidgets.QStyleOptionViewItem(), table.model().index(0, 0)
    )
    assert isinstance(editor, ValueWidget)
    assert isinstance(editor.lineEdit().validator(), MassFractionValidator)


def test_massfraction_validator():
    validator = MassFractionValidator(decimals=4)

    assert validator.bottom() == 0.0
    assert validator.top() == 1.0
    assert validator.decimals() == 4

    assert validator.validate("", 0)[0] == QtGui.QValidator.State.Acceptable
    assert validator.validate("0.5", 0)[0] == QtGui.QValidator.State.Acceptable
    assert validator.validate("1.5", 0)[0] == QtGui.QValidator.State.Intermediate
    assert validator.validate("CO2", 0)[0] == QtGui.QValidator.State.Intermediate

    assert validator.fixup("") == ""
    assert validator.fixup("0.5") == "0.5"
    assert validator.fixup("CO2") == "0.2729"


def test_numpy_recarray_table_model(qtmodeltester: ModelTester):
    array = np.empty(10, dtype=[("str", "U16"), ("int", int), ("float", float)])
    array["str"] = "A"
    array["int"] = np.arange(10)
    array["float"] = np.random.random(10)

    model = NumpyRecArrayTableModel(
        array,
        fill_values={"U": "0", "i": 0},
        name_formats={"int": "{:.1f}"},
        name_flags={"str": ~QtCore.Qt.ItemFlag.ItemIsEditable},
    )

    assert model.columnCount() == 3
    assert model.rowCount() == 10
    # Header
    assert (
        model.headerData(
            0, QtCore.Qt.Orientation.Horizontal, QtCore.Qt.ItemDataRole.DisplayRole
        )
        == "str"
    )
    assert (
        model.headerData(
            1, QtCore.Qt.Orientation.Horizontal, QtCore.Qt.ItemDataRole.DisplayRole
        )
        == "int"
    )
    assert (
        model.headerData(
            2, QtCore.Qt.Orientation.Horizontal, QtCore.Qt.ItemDataRole.DisplayRole
        )
        == "float"
    )

    for i in range(10):
        assert model.headerData(
            i, QtCore.Qt.Orientation.Vertical, QtCore.Qt.ItemDataRole.DisplayRole
        ) == str(i)

    # Col flags
    assert model.flags(model.index(1, 1)) & QtCore.Qt.ItemFlag.ItemIsEditable
    assert not model.flags(model.index(1, 0)) & QtCore.Qt.ItemFlag.ItemIsEditable

    # Insert
    model.insertRows(1, 1)
    assert model.array.shape == (11,)
    assert model.array[1]["str"] == "0"
    assert model.array[1]["int"] == 0
    assert np.isnan(model.array[1]["float"])

    # Data
    assert model.data(model.index(1, 1)) == "0.0"
    assert model.data(model.index(1, 2)) == ""  # nan

    model.setData(model.index(1, 1), 10, QtCore.Qt.ItemDataRole.EditRole)
    assert model.array["int"][1] == 10

    qtmodeltester.check(model, force_py=True)


def test_numpy_recarray_table_model_horizontal(qtmodeltester: ModelTester):
    array = np.empty(10, dtype=[("str", "U16"), ("int", int), ("float", float)])
    array["str"] = "A"
    array["int"] = np.arange(10)
    array["float"] = np.random.random(10)

    model = NumpyRecArrayTableModel(
        array,
        orientation=QtCore.Qt.Orientation.Horizontal,
        fill_values={"U": "0", "i": 0},
        name_formats={"int": "{:.1f}"},
        name_flags={"str": ~QtCore.Qt.ItemFlag.ItemIsEditable},
    )

    assert model.columnCount() == 10
    assert model.rowCount() == 3
    # Header
    assert (
        model.headerData(
            0, QtCore.Qt.Orientation.Vertical, QtCore.Qt.ItemDataRole.DisplayRole
        )
        == "str"
    )
    assert (
        model.headerData(
            1, QtCore.Qt.Orientation.Vertical, QtCore.Qt.ItemDataRole.DisplayRole
        )
        == "int"
    )
    assert (
        model.headerData(
            2, QtCore.Qt.Orientation.Vertical, QtCore.Qt.ItemDataRole.DisplayRole
        )
        == "float"
    )

    for i in range(10):
        assert model.headerData(
            i, QtCore.Qt.Orientation.Horizontal, QtCore.Qt.ItemDataRole.DisplayRole
        ) == str(i)

    # Col flags
    assert model.flags(model.index(1, 1)) & QtCore.Qt.ItemFlag.ItemIsEditable
    assert not model.flags(model.index(0, 1)) & QtCore.Qt.ItemFlag.ItemIsEditable

    # Insert
    model.insertColumns(1, 1)
    assert model.array.shape == (11,)
    assert model.array[1]["str"] == "0"
    assert model.array[1]["int"] == 0
    assert np.isnan(model.array[1]["float"])

    # Data
    assert model.data(model.index(1, 1)) == "0.0"
    assert model.data(model.index(2, 1)) == ""  # nan

    model.setData(model.index(1, 1), 10, QtCore.Qt.ItemDataRole.EditRole)
    assert model.array["int"][1] == 10

    qtmodeltester.check(model, force_py=True)


def test_search_columns_proxy_model(qtbot: QtBot):
    model = QtGui.QStandardItemModel()
    model.setColumnCount(3)
    model.setRowCount(5)

    proxy = SearchColumnsProxyModel([0, 1])
    proxy.setSourceModel(model)

    view = QtWidgets.QTableView()
    qtbot.addWidget(view)
    view.setModel(proxy)

    for i in range(model.rowCount()):
        for j in range(model.columnCount()):
            item = QtGui.QStandardItem(f"{i},{j}")
            model.setItem(i, j, item)

    assert proxy.rowCount() == 5
    assert proxy.columnCount() == 3

    proxy.setSearchString("0,0")
    assert proxy.rowCount() == 1
    assert proxy.columnCount() == 3

    proxy.setSearchString("0,2")
    assert proxy.rowCount() == 0
    assert proxy.columnCount() == 3

    proxy.setSearchString("1")
    assert proxy.rowCount() == 5
    assert proxy.columnCount() == 3

    proxy.setSearchString(",1")
    assert proxy.rowCount() == 5
    assert proxy.columnCount() == 3

    proxy.setSearchString("1,1")
    assert proxy.rowCount() == 1
    assert proxy.columnCount() == 3

    proxy.setSearchString("2")
    assert proxy.rowCount() == 1
    assert proxy.columnCount() == 3


def test_response_models(
    qtmodeltester: ModelTester, random_datafile_generator: Callable[..., SPCalDataFile]
):
    isotopes = [
        ISOTOPE_TABLE[("Fe", 56)],
        ISOTOPE_TABLE[("Cu", 63)],
        ISOTOPE_TABLE[("Zn", 66)],
    ]

    concs = {
        random_datafile_generator(isotopes=isotopes, size=10): {
            iso: 1.0 for iso in isotopes
        }
    }

    conc_model = ConcentrationModel()
    conc_model.beginResetModel()
    conc_model.isotopes = isotopes
    conc_model.concentrations = concs  # type: ignore , works
    conc_model.endResetModel()

    assert (
        conc_model.data(conc_model.index(0, 0), QtCore.Qt.ItemDataRole.EditRole) == 1.0
    )
    assert conc_model.data(conc_model.index(0, 0), IsotopeRole) == isotopes[0]

    qtmodeltester.check(conc_model)

    intensities = {random_datafile_generator(isotopes=isotopes, size=10): {}}

    intensity_model = IntensityModel()
    intensity_model.beginResetModel()
    intensity_model.isotopes = isotopes
    intensity_model.intensities = intensities
    intensity_model.endResetModel()

    assert np.isclose(
        intensity_model.data(
            intensity_model.index(0, 0), QtCore.Qt.ItemDataRole.EditRole
        ),
        np.mean(
            next(iter(intensities.keys())).signals[:, 0]
        ),  # sample as dataForIsotope(isotope[0])
    )
    assert intensity_model.data(intensity_model.index(0, 0), IsotopeRole) == isotopes[0]

    qtmodeltester.check(intensity_model)


def test_results_output_view(
    qtbot: QtBot,
    default_method: SPCalProcessingMethod,
    random_datafile_generator: Callable[..., SPCalDataFile],
):
    view = ResultOutputView()
    model = ResultOutputModel()
    qtbot.addWidget(view)

    view.setModel(model)

    default_method.instrument_options.uptake = 1.0
    default_method.instrument_options.efficiency = 0.1

    df = random_datafile_generator(
        isotopes=[
            ISOTOPE_TABLE[("Mn", 55)],
            ISOTOPE_TABLE[("Fe", 56)],
            ISOTOPE_TABLE[("Fe", 57)],
            ISOTOPE_TABLE[("Cu", 63)],
            ISOTOPE_TABLE[("Zn", 66)],
        ]
    )

    results = default_method.processDataFile(df)

    for isotope in results:
        default_method.isotope_options[isotope] = SPCalIsotopeOptions(1.0, 1.0, 1.0)

    model.beginResetModel()
    model.results = [(df, iso, result) for iso, result in results.items()]
    model.endResetModel()

    with qtbot.waitExposed(view):
        view.show()

    assert model.rowCount() == 5

    with qtbot.waitSignal(view.selectedRowsChanged, timeout=100):
        qtbot.mouseClick(
            view.verticalHeader().viewport(),
            QtCore.Qt.MouseButton.LeftButton,
            pos=QtCore.QPoint(
                view.verticalHeader().width() // 2,
                view.verticalHeader().sectionViewportPosition(1)
                + view.verticalHeader().sectionSize(1) // 2,
            ),
        )

    assert view.selectedIsotopes() == list(results.keys())[1:2]

    with qtbot.waitSignal(view.selectedRowsChanged, timeout=100):
        qtbot.mouseClick(
            view.verticalHeader().viewport(),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.ShiftModifier,
            pos=QtCore.QPoint(
                view.verticalHeader().width() // 2,
                view.verticalHeader().sectionViewportPosition(2)
                + view.verticalHeader().sectionSize(2) // 2,
            ),
        )
        qtbot.keyRelease(view.verticalHeader().viewport(), QtCore.Qt.Key.Key_Shift)

    assert view.selectedIsotopes() == list(results.keys())[1:3]

    with qtbot.waitSignal(
        view.requestAddExpression,
        check_params_cb=lambda e: len(e.tokens) == 3,
        timeout=100,
    ):
        view.sumSelectedIsotopes()

    with qtbot.assertNotEmitted(view.requestRemoveExpressions):
        view.removeSelectedExpressions()

    with qtbot.waitSignal(view.requestRemoveIsotopes, timeout=100):
        view.removeSelectedIsotopes()


def test_results_output_model(
    qtmodeltester: ModelTester,
    default_method: SPCalProcessingMethod,
    random_datafile_generator: Callable[..., SPCalDataFile],
):
    model = ResultOutputModel()

    default_method.instrument_options.uptake = 1.0
    default_method.instrument_options.efficiency = 0.1
    default_method.isotope_options[ISOTOPE_TABLE[("Fe", 56)]] = SPCalIsotopeOptions(
        1.0, 1.0, 1.0
    )

    df = random_datafile_generator(
        isotopes=[ISOTOPE_TABLE[("Fe", 56)], ISOTOPE_TABLE[("Fe", 57)]]
    )

    results = default_method.processDataFile(df)

    assert model.rowCount() == 0
    assert model.columnCount() == 8

    model.beginResetModel()
    model.results = [(df, iso, result) for iso, result in results.items()]
    model.endResetModel()

    assert model.rowCount() == 2
    assert model.columnCount() == 8

    # test headers
    for i, col in ResultOutputModel.COLUMN_LABELS.items():
        label = col
        if model.current_unit[i] != "":
            label += f" ({model.current_unit[i]})"
        assert model.headerData(i, QtCore.Qt.Orientation.Horizontal) == label

    assert model.headerData(0, QtCore.Qt.Orientation.Vertical) == "56Fe"
    assert model.headerData(1, QtCore.Qt.Orientation.Vertical) == "57Fe"

    # test units
    assert model.headerData(0, QtCore.Qt.Orientation.Horizontal, UnitsRole) == {}
    assert (
        model.headerData(1, QtCore.Qt.Orientation.Horizontal, UnitsRole)
    ) == number_concentration_units
    assert (
        model.headerData(2, QtCore.Qt.Orientation.Horizontal, UnitsRole)
    ) == mass_concentration_units

    for i in range(3, 8):
        assert (
            model.headerData(i, QtCore.Qt.Orientation.Horizontal, UnitsRole)
        ) == signal_units

    # signal results
    for row, result in enumerate(results.values()):
        assert model.data(model.index(row, 0), BaseValueRole) == result.number
        assert (
            model.data(model.index(row, 1), BaseValueRole)
            == result.number_concentration
        )
        assert model.data(model.index(row, 2), BaseValueRole) == result.ionic_background
        assert model.data(model.index(row, 3), BaseValueRole) == result.background
        assert (
            model.data(model.index(row, 4), BaseValueRole)
            == result.limit.limitOfDetection()
        )
        assert model.data(model.index(row, 5), BaseValueRole) == np.mean(
            result.detections
        )
        assert model.data(model.index(row, 6), BaseValueRole) == np.median(
            result.detections
        )
        assert model.data(model.index(row, 7), BaseValueRole) == modefn(
            result.detections
        )

        # test changing header works
        model.setData(model.index(0, 1), "#/L", CurrentUnitRole)
        assert model.data(model.index(row, 1)) == str(result.number_concentration)

        model.setData(model.index(0, 1), "#/ml", CurrentUnitRole)
        if result.number_concentration is not None:
            assert model.data(model.index(row, 1)) == str(
                result.number_concentration / 1000.0
            )
        else:
            assert model.data(model.index(row, 1)) is None

    qtmodeltester.check(model)

    # test calibration
    model.key = "mass"
    model.current_unit = ["", "µg/L", "µg/L", "fg", "fg", "fg", "fg", "fg"]
    model.units = [
        {},
        mass_concentration_units,
        mass_concentration_units,
        mass_units,
        mass_units,
        mass_units,
        mass_units,
        mass_units,
    ]

    assert (
        model.headerData(1, QtCore.Qt.Orientation.Horizontal, UnitsRole)
    ) == mass_concentration_units

    for i in range(3, 8):
        assert (
            model.headerData(i, QtCore.Qt.Orientation.Horizontal, UnitsRole)
        ) == mass_units
        assert model.data(model.index(1, i), BaseValueRole) is None

    calib = next(iter(results.values()))

    assert model.data(model.index(0, 1), BaseValueRole) == calib.mass_concentration
    assert model.data(model.index(0, 4), BaseValueRole) == calib.calibrateTo(
        calib.limit.limitOfDetection(), "mass"
    )
    assert model.data(model.index(0, 5), BaseValueRole) == np.mean(
        calib.calibrated("mass")
    )

    model.key = "size"
    model.current_unit = ["", "#/L", "µg/L", "nm", "nm", "nm", "nm", "nm"]
    model.units = [
        {},
        number_concentration_units,
        mass_concentration_units,
        size_units,
        size_units,
        size_units,
        size_units,
        size_units,
    ]

    assert (
        model.headerData(1, QtCore.Qt.Orientation.Horizontal, UnitsRole)
    ) == number_concentration_units
    assert (
        model.headerData(2, QtCore.Qt.Orientation.Horizontal, UnitsRole)
    ) == mass_concentration_units
    for i in range(3, 8):
        assert (
            model.headerData(i, QtCore.Qt.Orientation.Horizontal, UnitsRole)
        ) == size_units
        assert model.data(model.index(1, i), BaseValueRole) is None

    assert model.data(model.index(0, 4), BaseValueRole) == calib.calibrateTo(
        calib.limit.detection_threshold - calib.limit.mean_signal, "size"
    )
    assert model.data(model.index(0, 5), BaseValueRole) == np.mean(
        calib.calibrated("size")
    )


def test_units_model_and_header(qtbot: QtBot):
    class OnesUnitModel(UnitsModel):
        test_value = None

        def rowCount(self, parent=QtCore.QModelIndex()):
            return 1

        def columnCount(self, parent=QtCore.QModelIndex()):
            return 2

        def setData(
            self,
            index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
            value,
            role: int = QtCore.Qt.ItemDataRole.EditRole,
        ) -> bool:
            if role in [BaseValueRole, BaseValueErrorRole]:
                self.test_value = value
                return True
            else:
                return super().setData(index, value, role)

        def data(
            self,
            index: QtCore.QModelIndex | QtCore.QPersistentModelIndex,
            role: int = QtCore.Qt.ItemDataRole.EditRole,
        ):
            if not index.isValid():
                return
            if role == BaseValueRole:
                return 1.0
            elif role == BaseValueErrorRole:
                return 0.2
            return super().data(index, role)

    model = OnesUnitModel(
        ["A", "B"],
        ["cts", "mg"],
        [signal_units, mass_units],
        units_tooltips=["tooltip a", "tooltip b"],
    )

    assert model.data(model.index(0, 0), BaseValueRole) == 1.0
    assert model.data(model.index(0, 1), BaseValueRole) == 1.0

    assert model.data(model.index(0, 0)) == 1.0
    assert np.isclose(model.data(model.index(0, 1)), 1e6)

    assert model.data(model.index(0, 0), BaseValueErrorRole) == 0.2
    assert model.data(model.index(0, 1), BaseValueErrorRole) == 0.2

    assert model.data(model.index(0, 0), ValueErrorRole) == 0.2
    assert np.isclose(model.data(model.index(0, 1), ValueErrorRole), 0.2e6)

    assert (
        model.headerData(
            0, QtCore.Qt.Orientation.Horizontal, QtCore.Qt.ItemDataRole.ToolTipRole
        )
        == "tooltip a"
    )

    with qtbot.waitSignal(model.headerDataChanged, timeout=100):
        model.setHeaderData(1, QtCore.Qt.Orientation.Horizontal, "g", CurrentUnitRole)

    assert np.isclose(model.data(model.index(0, 1)), 1e3)

    # set data
    model.setData(model.index(0, 1), 2.0, BaseValueRole)
    assert model.test_value == 2.0
    model.setData(model.index(0, 1), 1.0)
    assert model.test_value == 1e-3
    model.setData(model.index(0, 1), 3.0, BaseValueErrorRole)
    assert model.test_value == 3.0
    model.setData(model.index(0, 1), 4.0, ValueErrorRole)
    assert model.test_value == 4e-3

    i0, i1 = model.unitStartEndIndices(0)
    assert i0.row() == 0
    assert i1.row() == 0

    # No point in running ModelTester as is an incomplete base class

    # Test header
    header = UnitsHeaderView(QtCore.Qt.Orientation.Horizontal)
    view = QtWidgets.QTableView()
    view.setHorizontalHeader(header)
    view.setModel(model)

    qtbot.addWidget(view)
    with qtbot.waitExposed(view):
        view.show()

    # events
    header.showComboBox(1)
    combo = header.findChild(QtWidgets.QComboBox)
    assert isinstance(combo, QtWidgets.QComboBox)
    assert combo.count() == len(mass_units)
    assert combo.currentText() == "g"
    combo.setCurrentText("mg")
    assert (
        model.headerData(1, QtCore.Qt.Orientation.Horizontal, CurrentUnitRole) == "mg"
    )

    header.hideSection(1)  # hide so 2 actions should show
    header.contextMenuEvent(
        QtGui.QContextMenuEvent(
            QtGui.QContextMenuEvent.Reason.Mouse,
            header.visualRect(model.index(0, 0)).center(),
            header.mapToGlobal(header.visualRect(model.index(0, 0)).center()),
        )
    )
    popup = QtWidgets.QApplication.activePopupWidget()
    assert isinstance(popup, QtWidgets.QMenu)
    assert len(popup.actions()) == 2


def test_value_widget_delegate(qtbot: QtBot):
    table = QtWidgets.QTableWidget()
    qtbot.addWidget(table)

    table.setRowCount(1)
    table.setColumnCount(2)
    table.setItem(0, 0, QtWidgets.QTableWidgetItem())
    table.setItem(0, 1, QtWidgets.QTableWidgetItem())
    table.setItemDelegate(ValueWidgetDelegate())

    with qtbot.waitExposed(table):
        table.show()

    delegate = table.itemDelegateForIndex(table.model().index(0, 0))
    assert isinstance(delegate, ValueWidgetDelegate)
    editor = delegate.createEditor(
        table, QtWidgets.QStyleOptionViewItem(), table.model().index(0, 0)
    )
    delegate.setEditorData(editor, table.model().index(0, 0))
    assert isinstance(editor, ValueWidget)
    assert editor.value() is None
    editor.setValue(10.0)
    with qtbot.waitSignal(table.model().dataChanged, timeout=100):
        delegate.setModelData(editor, table.model(), table.model().index(0, 0))

    assert table.item(0, 0).text() == "10"  # type: ignore
