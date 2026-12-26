from collections.abc import Callable

from PySide6 import QtCore, QtGui, QtWidgets


def current_color_scheme() -> QtCore.Qt.ColorScheme:
    if (
        QtWidgets.QApplication.palette().window().color().lightness()
        > QtWidgets.QApplication.palette().windowText().color().lightness()
    ):
        return QtCore.Qt.ColorScheme.Light
    else:
        return QtCore.Qt.ColorScheme.Dark


def create_action(
    icon: str,
    label: str,
    status: str,
    func: Callable | QtCore.SignalInstance | None = None,
    checkable: bool = False,
    parent: QtCore.QObject | None = None,
) -> QtGui.QAction:
    action = QtGui.QAction(QtGui.QIcon.fromTheme(icon), label, parent=parent)
    action.setStatusTip(status)
    action.setToolTip(status)
    if func is not None:
        action.triggered.connect(func)
    action.setCheckable(checkable)
    return action
