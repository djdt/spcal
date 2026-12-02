import typing
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyqtgraph
from PySide6 import QtCore, QtGui, QtWidgets

from spcal.gui.dialogs.imageexport import ImageExportDialog
from spcal.gui.graphs.legends import FontScaledItemSample
from spcal.gui.io import get_save_spcal_path, most_recent_spcal_path
from spcal.gui.util import create_action


def create_export_view(
    title: str = "",
    xlabel: str = "",
    xunits: str | None = None,
    ylabel: str = "",
    yunits: str | None = None,
    size: QtCore.QSize | None = None,
    dpi: int = 96,
    font: QtGui.QFont | None = None,
    font_color: QtGui.QColor | QtCore.Qt.GlobalColor | None = None,
) -> "SinglePlotGraphicsView":
    if font is None:  # pragma: no cover, trivial
        font = QtGui.QFont()

    if font_color is None:  # pragma: no cover, trivial
        font_color = QtWidgets.QApplication.palette().text().color()

    scaled_font = QtGui.QFont(font)
    font_scale = dpi / QtGui.QFontMetrics(font).fontDpi()
    scaled_font.setPointSizeF(font.pointSize() * font_scale)

    view = SinglePlotGraphicsView(
        title,
        xlabel=xlabel,
        ylabel=ylabel,
        xunits=xunits,
        yunits=yunits,
        font=scaled_font,
    )
    if size is not None:
        view.viewport().resize(size)
        view.plot.resize(size)

    font_pen = QtGui.QPen(font_color, 1.0)
    font_pen.setCosmetic(True)

    for axis in [view.plot.xaxis, view.plot.yaxis]:
        axis.setTextPen(font_pen)
        axis.setPen(font_pen)
        axis.setTickPen(font_pen)
        if axis.label is not None:
            axis.label.setDefaultTextColor(font_pen.color())

    return view


class AxisRangeDialog(QtWidgets.QDialog):
    rangeSelected = QtCore.Signal(float, float)

    def __init__(
        self,
        view_range: tuple[float, float],
        view_limit: tuple[float, float],
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)

        self.spinbox_lo = QtWidgets.QDoubleSpinBox()
        self.spinbox_hi = QtWidgets.QDoubleSpinBox()

        for sb in [self.spinbox_lo, self.spinbox_hi]:
            sb.setRange(*view_limit)
            sb.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)

        self.spinbox_lo.setValue(view_range[0])
        self.spinbox_hi.setValue(view_range[1])

        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)

        layout = QtWidgets.QFormLayout()
        layout.addRow("min:", self.spinbox_lo)
        layout.addRow("max:", self.spinbox_hi)
        layout.addRow(self.button_box)
        self.setLayout(layout)

    def accept(self):
        self.rangeSelected.emit(self.spinbox_lo.value(), self.spinbox_hi.value())
        super().accept()


# TODO: remove when pyqtgraph is updated
class PlotCurveItemFix(
    pyqtgraph.PlotCurveItem
):  # pragma: no cover, temporary fix to pyqtgraph
    @typing.no_type_check
    def dataBounds(self, ax, frac=1.0, orthoRange=None):
        import math
        import warnings

        ## Need this to run as fast as possible.
        ## check cache first:
        cache = self._boundsCache[ax]
        if cache is not None and cache[0] == (frac, orthoRange):
            return cache[1]

        (x, y) = self.getData()
        if x is None or len(x) == 0:
            return (None, None)

        if ax == 0:
            d = x
            d2 = y
        elif ax == 1:
            d = y
            d2 = x
        else:
            raise ValueError("Invalid axis value")

        ## If an orthogonal range is specified, mask the data now
        if orthoRange is not None:
            mask = (d2 >= orthoRange[0]) * (d2 <= orthoRange[1])
            if self.opts.get("stepMode", None) == "center":
                if ax == 1:
                    mask = mask[:-1]  # len(y) == len(x) - 1 when stepMode is center
                else:
                    mask = np.concatenate([mask, [0]])
            d = d[mask]
            # d2 = d2[mask]

        if len(d) == 0:
            return (None, None)

        ## Get min/max (or percentiles) of the requested data range
        if frac >= 1.0:
            # include complete data range
            # first try faster nanmin/max function, then cut out infs if needed.
            with warnings.catch_warnings():
                # All-NaN data is acceptable; Explicit numpy warning is not needed.
                warnings.simplefilter("ignore")
                b = (
                    float(np.nanmin(d)),
                    float(np.nanmax(d)),
                )  # enforce float format for bounds, even if data format is different
            if math.isinf(b[0]) or math.isinf(b[1]):
                mask = np.isfinite(d)
                d = d[mask]
                if len(d) == 0:
                    return (None, None)
                b = (
                    float(d.min()),
                    float(d.max()),
                )  # enforce float format for bounds, even if data format is different

        elif frac <= 0.0:
            raise Exception(
                "Value for parameter 'frac' must be > 0. (got %s)" % str(frac)
            )
        else:
            # include a percentile of data range
            mask = np.isfinite(d)
            d = d[mask]
            if len(d) == 0:
                return (None, None)
            b = np.percentile(
                d, [50 * (1 - frac), 50 * (1 + frac)]
            )  # percentile result is always float64 or larger

        ## adjust for fill level
        if ax == 1 and self.opts["fillLevel"] not in [None, "enclosed"]:
            b = (
                float(min(b[0], self.opts["fillLevel"])),
                float(max(b[1], self.opts["fillLevel"])),
            )  # enforce float format for bounds, even if data format is different

        ## Add pen width only if it is non-cosmetic.
        pen = self.opts["pen"]
        spen = self.opts["shadowPen"]
        if (
            pen is not None
            and not pen.isCosmetic()
            and pen.style() != QtCore.Qt.PenStyle.NoPen
        ):
            b = (b[0] - pen.widthF() * 0.7072, b[1] + pen.widthF() * 0.7072)
        if (
            spen is not None
            and not spen.isCosmetic()
            and spen.style() != QtCore.Qt.PenStyle.NoPen
        ):
            b = (b[0] - spen.widthF() * 0.7072, b[1] + spen.widthF() * 0.7072)

        self._boundsCache[ax] = [(frac, orthoRange), b]
        return b


class SinglePlotItem(pyqtgraph.PlotItem):
    requestContextMenu = QtCore.Signal(QtCore.QPoint)

    def __init__(
        self,
        title: str,
        xlabel: str = "",
        ylabel: str = "",
        xunits: str | None = None,
        yunits: str | None = None,
        viewbox: pyqtgraph.ViewBox | None = None,
        font: QtGui.QFont | None = None,
        pen: QtGui.QPen | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        self.xaxis = pyqtgraph.AxisItem("bottom", pen=pen, textPen=pen, tick_pen=pen)
        self.xaxis.setLabel(xlabel, units=xunits)

        self.yaxis = pyqtgraph.AxisItem("left", pen=pen, textPen=pen, tick_pen=pen)
        self.yaxis.setLabel(ylabel, units=yunits)

        super().__init__(
            title=title,
            name="SPCal_SinglePlotItem",
            axisItems={"bottom": self.xaxis, "left": self.yaxis},
            viewBox=viewbox,
            parent=parent,
        )

        self.setMenuEnabled(False)
        self.hideButtons()
        self.addLegend(
            offset=(-10, 10),
            verSpacing=0,
            colCount=1,
            labelTextColor=self.palette().text().color(),
        )

        if font is None:  # pragma: no cover, trivial
            font = QtGui.QFont()
        self.setFont(font)

    def contextMenuEvent(
        self, event: QtWidgets.QGraphicsSceneContextMenuEvent
    ):  # pragma: no cover, covered elsewhere
        self.requestContextMenu.emit(event.pos().toPoint())

    def dataBounds(self) -> tuple[float, float, float, float]:
        items = [item for item in self.listDataItems() if item.isVisible()]
        bx = np.array([item.dataBounds(0) for item in items], dtype=float)
        by = np.array([item.dataBounds(1) for item in items], dtype=float)
        bx, by = np.nan_to_num(bx), np.nan_to_num(by)
        # Just in case
        if len(bx) == 0 or len(by) == 0:
            return (0, 1, 0, 1)
        return (
            np.amin(bx[:, 0]),
            np.amax(bx[:, 1]),
            np.amin(by[:, 0]),
            np.amax(by[:, 1]),
        )

    def setFont(self, font: QtGui.QFont):  # type: ignore , pyqtgraph qt versions
        super().setFont(font)

        fm = QtGui.QFontMetrics(font)
        pen: QtGui.QPen = self.xaxis.tickPen()
        pen.setWidthF(fm.lineWidth())

        self.xaxis.setStyle(tickFont=font)
        # height calculation in pyqtgraph breaks for larger fonts
        self.xaxis.setHeight(fm.height() * 2)
        self.xaxis.setTickPen(pen)
        self.xaxis.label.setFont(font)  # type: ignore , not None

        self.yaxis.setStyle(tickFont=font)
        # estimate max width
        self.yaxis.setWidth(fm.tightBoundingRect("8888").width() * 2)
        self.yaxis.setTickPen(pen)
        self.yaxis.label.setFont(font)  # type: ignore , not None

        self.titleLabel.setText(
            self.titleLabel.text, family=font.family(), size=f"{font.pointSize()}pt"
        )

        if self.legend is not None:
            for item, _ in self.legend.items:
                item.setFont(font)
            self.legend.setLabelTextSize(f"{font.pointSize()}pt")
            self.redrawLegend()

    def redrawLegend(self):
        if self.legend is None:  # pragma: no cover, trivial
            return
        # store items
        items = []
        for item, label in self.legend.items:
            items.append((item, label.text))
        # clear
        self.legend.clear()
        # re-add
        for item, text in items:
            self.scene().addItem(item)
            item.show()
            self.legend.addItem(item, text)
        # fix label heights
        height = 0.0
        for _, label in self.legend.items:
            height = height + label.itemRect().height()

        # fix broken geometry calculations
        geometry = self.legend.geometry()
        self.legend.setGeometry(geometry.x(), geometry.y(), geometry.width(), height)

    def drawCurve(
        self,
        x: np.ndarray,
        y: np.ndarray,
        pen: QtGui.QPen | None = None,
        name: str | None = None,
        connect: str = "all",
    ) -> pyqtgraph.PlotCurveItem:
        if pen is None:
            pen = QtGui.QPen(QtCore.Qt.GlobalColor.black, 1.0)
            pen.setCosmetic(True)

        diffs = np.diff(y, n=2, append=np.inf, prepend=np.inf) != 0
        curve = pyqtgraph.PlotCurveItem(
            x=x[diffs],
            y=y[diffs],
            pen=pen,
            connect=connect,
            name=name,
            skipFiniteCheck=True,
        )
        self.addItem(curve)
        return curve

    def drawHistogram(
        self,
        counts: np.ndarray,
        edges: np.ndarray,
        width: float = 0.5,
        offset: float = 0.0,
        pen: QtGui.QPen | None = None,
        brush: QtGui.QBrush | None = None,
    ) -> PlotCurveItemFix:
        if pen is None:
            pen = QtGui.QPen(QtCore.Qt.GlobalColor.black, 1.0)
            pen.setCosmetic(True)

        if brush is None:
            brush = QtGui.QBrush(QtCore.Qt.GlobalColor.black)

        assert width > 0.0 and width <= 1.0
        assert offset >= 0.0 and offset < 1.0

        widths = np.diff(edges)

        x = np.repeat(edges, 2)

        # Calculate bar start and end points for width / offset
        x[1:-1:2] += widths * ((1.0 - width) / 2.0 + offset)
        x[2::2] -= widths * ((1.0 - width) / 2.0 - offset)

        y = np.zeros(counts.size * 2 + 1, dtype=counts.dtype)
        y[1:-1:2] = counts

        curve = PlotCurveItemFix(
            x=x,
            y=y,
            stepMode="center",
            fillLevel=0,
            fillOutline=True,
            pen=pen,
            brush=brush,
            skipFiniteCheck=True,
        )

        self.addItem(curve)
        return curve

    def drawLine(
        self,
        v: float,
        orientation: QtCore.Qt.Orientation,
        pen: QtGui.QPen | None = None,
        name: str | None = None,
        connect: str = "all",
    ) -> pyqtgraph.PlotCurveItem:
        if pen is None:
            pen = QtGui.QPen(QtCore.Qt.GlobalColor.black, 1.0)
            pen.setCosmetic(True)

        if orientation == QtCore.Qt.Orientation.Horizontal:
            x0, x1 = self.dataBounds()[:2]
            y0, y1 = v, v
        else:
            y0, y1 = self.dataBounds()[2:]
            x0, x1 = v, v

        return self.drawCurve(
            x=np.array([x0, x1]),
            y=np.array([y0, y1]),
            pen=pen,
            name=name,
            connect=connect,
        )

    def drawScatter(
        self,
        x: np.ndarray,
        y: np.ndarray,
        size: float = 6.0,
        symbol: str = "o",
        pen: QtGui.QPen | None = None,
        name: str | None = None,
        brush: QtGui.QBrush | None = None,
    ) -> pyqtgraph.ScatterPlotItem:
        if brush is None:
            brush = QtGui.QBrush(QtCore.Qt.GlobalColor.red)

        scatter = pyqtgraph.ScatterPlotItem(
            x=x,
            y=y,
            size=size,
            symbol=symbol,
            pen=pen,
            brush=brush,
            name=name,
        )
        self.addItem(scatter)
        return scatter


class SinglePlotGraphicsView(pyqtgraph.GraphicsView):
    UNIT_LABELS: ClassVar = {
        "signal": ("Signal (cts)", None, 1.0),
        "mass": ("Mass", "g", 1e3),  # kg -> g
        "size": ("Size", "m", 1.0),
    }

    def __init__(
        self,
        title: str,
        xlabel: str = "",
        ylabel: str = "",
        xunits: str | None = None,
        yunits: str | None = None,
        viewbox: pyqtgraph.ViewBox | None = None,
        font: QtGui.QFont | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent=parent)
        self.setBackground(self.palette().base().color())

        self.data_for_export: dict[str, np.ndarray] = {}

        self.action_zoom_reset = create_action(
            "zoom-original",
            "Reset zoom",
            "Show the full extent of the data.",
            self.zoomReset,
        )

        self.action_copy_image = create_action(
            "insert-image",
            "Copy Image to Clipboard",
            "Copy an image of the plot to the clipboard.",
            self.copyToClipboard,
        )

        self.action_show_legend = create_action(
            "view-visible",
            "Show Legend",
            "Toggle visibility of the legend.",
            self.setLegendVisible,
        )
        self.action_show_legend.setChecked(True)
        self.action_show_legend.setCheckable(True)

        self.action_export_data = create_action(
            "document-export",
            "Export Data",
            "Save currently loaded data to file.",
            lambda: self.exportData(None),
        )
        self.action_export_image = create_action(
            "viewimage",
            "Export Image",
            "Save the image to file, at a specified size and DPI.",
            self.dialogExportImage,
        )

        self.context_menu_actions: list[QtGui.QAction] = []

        color = self.palette().windowText().color()
        pen = QtGui.QPen(color, 1.0 * self.devicePixelRatio())
        pen.setCosmetic(True)

        self.plot = SinglePlotItem(
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
            xunits=xunits,
            yunits=yunits,
            viewbox=viewbox,
            font=font,
            pen=pen,
            parent=parent,
        )
        self.setCentralWidget(self.plot)

        self.plot.requestContextMenu.connect(self.customContextMenu)

    def font(self) -> QtGui.QFont:
        return self.plot.font()

    def setFont(self, font: QtGui.QFont):  # type: ignore
        self.plot.setFont(font)

    def axisMenu(self, axis: str = "x") -> QtWidgets.QMenu:
        assert self.plot.vb is not None

        (x1, x2), (y1, y2) = self.plot.vb.viewRange()
        (lx1, lx2), (ly1, ly2) = self.plot.vb._effectiveLimits()
        if axis == "x":
            scale = self.plot.xaxis.scale
            v1, v2 = x1, x2
            l1, l2 = lx1, lx2
        elif axis == "y":
            scale = self.plot.yaxis.scale
            v1, v2 = y1, y2
            l1, l2 = ly1, ly2
        else:  # pragma: no cover, error
            raise ValueError("axis must be 'x' or 'y'")

        def open_range_dialog():  # pragma: no cover, tested individually for dlg
            dlg = AxisRangeDialog(
                (v1 * scale, v2 * scale), (l1 * scale, l2 * scale), parent=self
            )
            dlg.rangeSelected.connect(
                lambda min, max: self.setAxisRange(axis, min, max)
            )
            dlg.open()

        menu = QtWidgets.QMenu(self)

        autoscale_action = create_action(
            f"auto-scale-{axis}",
            "Auto Scale",
            "Automatically scale the axis with visible data.",
            lambda autoscale: self.setAxisAutoScale(axis, autoscale),
            checkable=True,
            parent=self,
        )
        autorange = self.plot.vb.autoRangeEnabled()
        autoscale_action.setChecked(autorange[["x", "y"].index(axis)] is not False)
        range_action = create_action(
            f"panel-fit-{['width', 'height'][['x', 'y'].index(axis)]}",
            "Set Range...",
            "Set the view range of the axis.",
            open_range_dialog,
            parent=self,
        )

        menu.addAction(autoscale_action)
        menu.addAction(range_action)

        return menu

    def customContextMenu(self, pos: QtCore.QPoint) -> QtWidgets.QMenu:
        view_pos = self.plot.xaxis.mapFromView(pos)
        if view_pos is not None and self.plot.xaxis.contains(
            view_pos
        ):  # pragma: no cover
            menu = self.axisMenu("x")
            menu.popup(self.mapToGlobal(pos))
            return menu
        view_pos = self.plot.yaxis.mapFromView(pos)
        if view_pos is not None and self.plot.yaxis.contains(
            view_pos
        ):  # pragma: no cover
            menu = self.axisMenu("y")
            menu.popup(self.mapToGlobal(pos))
            return menu

        menu = QtWidgets.QMenu(self)
        menu.addAction(self.action_copy_image)
        menu.addSeparator()

        if self.plot.legend is not None and len(self.plot.legend.items) > 0:
            menu.addAction(self.action_show_legend)

        menu.addAction(self.action_zoom_reset)

        menu.addSeparator()
        if len(self.data_for_export) > 0:
            menu.addAction(self.action_export_data)
        menu.addAction(self.action_export_image)

        if len(self.context_menu_actions) > 0:
            menu.addSeparator()
            for action in self.context_menu_actions:
                menu.addAction(action)

        menu.popup(self.mapToGlobal(pos))
        return menu

    def setAxisRange(self, axis: str, min: float, max: float):
        if self.plot.vb is None:  # pragma: no cover, trivial
            return
        if min > max:  # pragma: no cover, trivial
            min, max = max, min
        if axis == "x":
            scale = self.plot.xaxis.scale
            self.plot.vb.setRange(xRange=(min / scale, max / scale))  # type: ignore , pyqtgraph bad names
        elif axis == "y":
            scale = self.plot.yaxis.scale
            self.plot.vb.setRange(yRange=(min / scale, max / scale))  # type: ignore , pyqtgraph bad names
        else:  # pragma: no cover
            raise ValueError(f"bad axis '{axis}', must be x or y")

    def setAxisAutoScale(self, axis: str, auto_scale: bool):
        if self.plot.vb is None:  # pragma: no cover, trivial
            return
        if axis == "x":
            self.plot.vb.setMouseEnabled(x=not auto_scale)
            self.plot.vb.setAutoVisible(x=auto_scale)
            self.plot.vb.enableAutoRange(x=auto_scale)
        else:
            self.plot.vb.setMouseEnabled(y=not auto_scale)
            self.plot.vb.setAutoVisible(y=auto_scale)
            self.plot.vb.enableAutoRange(y=auto_scale)

    def setLegendVisible(self, visible: bool):
        self.action_show_legend.setChecked(visible)
        if self.plot.legend is not None:
            self.plot.legend.setVisible(visible)

    def copyToClipboard(self):
        """Copy current view to system clipboard."""
        pixmap = QtGui.QPixmap(self.viewport().size())
        painter = QtGui.QPainter(pixmap)
        self.render(painter)
        painter.end()
        QtWidgets.QApplication.clipboard().setPixmap(pixmap)

    def clear(self):
        self.data_for_export.clear()
        if self.plot.legend is not None:
            self.plot.legend.clear()
        self.plot.clear()
        scene = self.scene()
        if scene is not None:
            scene.invalidate()

    def dataBounds(self) -> tuple[float, float, float, float]:
        return self.plot.dataBounds()

    def dataRect(self) -> QtCore.QRectF:
        x0, x1, y0, y1 = self.dataBounds()
        return QtCore.QRectF(x0, y0, x1 - x0, y1 - y0)

    def exportData(self, path: Path | None):
        if path is None:  # pragma: no cover, dialog
            path = most_recent_spcal_path()
            if path is not None:
                path = path.parent.joinpath("export.csv")
            path = get_save_spcal_path(
                self, [("CSV Documents", ".csv"), ("Numpy archives", ".npz")], path=path
            )
            if path is None:
                return

        names = list(self.data_for_export.keys())

        if path.suffix.lower() == ".csv":
            header = "\t".join(name for name in names)
            stack = np.full(
                (
                    max(d.size for d in self.data_for_export.values()),
                    len(self.data_for_export),
                ),
                np.nan,
                dtype=np.float32,
            )
            for i, x in enumerate(self.data_for_export.values()):
                stack[: x.size, i] = x
            np.savetxt(
                path, stack, delimiter="\t", comments="", header=header, fmt="%.16g"
            )
        elif path.suffix.lower() == ".npz":
            np.savez_compressed(
                path,
                **{k: v for k, v in self.data_for_export.items()},
                allow_pickle=False,
            )
        else:
            raise ValueError("file suffix must be '.npz' or '.csv'.")

    def getDefaultImageExportOptions(
        self,
    ) -> tuple[QtCore.QSize, int, QtGui.QFont, QtGui.QColor, QtGui.QColor]:
        size = self.viewport().size()
        dpi = 96
        font = self.font()
        font_color = self.palette().text().color()
        background_color = self.backgroundBrush().color()

        settings = QtCore.QSettings()
        if settings.contains("ImageExport/Size"):
            size: QtCore.QSize = settings.value("ImageExport/Size")
        if settings.contains("ImageExport/DPI"):
            dpi = int(settings.value("ImageExport/DPI"))
        if settings.contains("ImageExport/Font"):
            font: QtGui.QFont = settings.value("ImageExport/Font")
        if settings.contains("ImageExport/Font"):
            font_color: QtGui.QColor = settings.value("ImageExport/FontColor")
        if settings.contains("ImageExport/BackgroundColor"):
            background_color: QtGui.QColor = settings.value(
                "ImageExport/BackgroundColor"
            )
        if isinstance(font_color, QtCore.Qt.GlobalColor):
            font_color = QtGui.QColor(font_color)

        if isinstance(background_color, QtCore.Qt.GlobalColor):
            background_color = QtGui.QColor(background_color)

        return size, dpi, font, font_color, background_color

    def setDefaultImageExportOptions(
        self,
        size: QtCore.QSize,
        dpi: int,
        font: QtGui.QFont,
        font_color: QtGui.QColor,
        background_color: QtGui.QColor,
    ):
        settings = QtCore.QSettings()
        settings.setValue("ImageExport/Size", size)
        settings.setValue("ImageExport/DPI", dpi)
        settings.setValue("ImageExport/Font", font)
        settings.setValue("ImageExport/FontColor", font_color)
        settings.setValue("ImageExport/BackgroundColor", background_color)

    def dialogExportImage(self):  # pragma: no cover, dialog
        size, dpi, font, font_color, background_color = (
            self.getDefaultImageExportOptions()
        )

        dlg = ImageExportDialog(
            size, dpi, None, font, font_color, background_color, self
        )
        dlg.button_color.setVisible(False)
        dlg.exec()
        if dlg.result() != QtWidgets.QDialog.DialogCode.Accepted:
            return

        dir = most_recent_spcal_path()
        dir = str(Path(str(dir)).parent) if dir is not None else ""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Image", dir, "PNG Images(*.png);;All Files(*)"
        )
        if path == "":
            return

        size, dpi, _, font, font_color, background_color = dlg.imageOptions()
        self.setDefaultImageExportOptions(size, dpi, font, font_color, background_color)
        self.exportImageWithOptions(path, dpi, size, font, font_color, background_color)

    def exportImageWithOptions(
        self,
        path: Path | str,
        dpi: int,
        size: QtCore.QSize,
        font: QtGui.QFont,
        font_color: QtGui.QColor | QtCore.Qt.GlobalColor | None = None,
        background_color: QtGui.QColor | QtCore.Qt.GlobalColor | None = None,
    ):
        if font_color is None:
            font_color = self.palette().text().color()

        view = create_export_view(
            xlabel=self.plot.xaxis.labelText,
            xunits=self.plot.xaxis.labelUnits,
            ylabel=self.plot.yaxis.labelText,
            yunits=self.plot.xaxis.labelUnits,
            size=size,
            dpi=dpi,
            font=font,
            font_color=font_color,
        )
        # update some values that are used for plotting compositions
        view.plot.getViewBox().setAspectLocked(
            self.plot.getViewBox().state["aspectLocked"]
        )
        layout: QtWidgets.QGraphicsGridLayout = view.plot.layout  # type: ignore , bad pyqtgraph names

        if not self.plot.xaxis.isVisible():
            view.plot.xaxis.hide()  # cannot use setVisible as pyqtgraph does not update
            layout.invalidate()
        if not self.plot.yaxis.isVisible():
            view.plot.yaxis.hide()  # cannot use setVisible as pyqtgraph does not update
            layout.invalidate()

        layout.activate()  # update the layout if axis items were hidden

        assert self.plot.legend is not None
        assert view.plot.legend is not None

        legend_items = [item for item in self.plot.legend.items]
        move_items = [item for item in self.plot.items]

        # move items and scale to match DPI
        for item in move_items:
            self.plot.removeItem(item)
            if isinstance(item, pyqtgraph.PlotCurveItem):
                pen = item.opts["pen"]
                pen.setWidthF(pen.widthF() * dpi / 96.0)
                item.setPen(pen)
            elif isinstance(item, pyqtgraph.ScatterPlotItem):
                item_size = item.opts["size"]
                item.setSize(item_size * dpi / 96.0)
            elif isinstance(item, (pyqtgraph.LabelItem, pyqtgraph.TextItem)):
                item.setFont(view.font())

            view.plot.addItem(item)

        # set the legends to match the export font
        for item, label in legend_items:
            self.plot.legend.removeItem(item)
            if isinstance(item, FontScaledItemSample):
                item.updateFontMetrics(view.font())
            view.plot.legend.addItem(item, label.text)

        # copy the current view
        view.plot.getViewBox().setRange(self.plot.getViewBox().viewRect(), padding=0)
        view.plot.redrawLegend()
        view.exportImage(path, background_color)

        # move items and return scale to normal
        for item in move_items:
            view.plot.removeItem(item)
            if isinstance(item, pyqtgraph.PlotCurveItem):
                pen = item.opts["pen"]
                pen.setWidthF(pen.widthF() * 96.0 / dpi)
                item.setPen(pen)
            elif isinstance(item, pyqtgraph.ScatterPlotItem):
                item_size = item.opts["size"]
                item.setSize(item_size * 96.0 / dpi)
            elif isinstance(item, (pyqtgraph.LabelItem, pyqtgraph.TextItem)):
                item.setFont(self.font())
            self.plot.addItem(item)

        # restore the legend fonts
        for item, label in legend_items:
            view.plot.legend.removeItem(item)
            if isinstance(item, FontScaledItemSample):
                item.updateFontMetrics(self.font())
            self.plot.legend.addItem(item, label.text)

        self.plot.redrawLegend()

    def exportImage(
        self,
        path: Path | str,
        background_color: QtGui.QColor | QtCore.Qt.GlobalColor | None = None,
    ):
        path = Path(path)
        if len(path.suffixes) == 0 or path.suffixes[-1].lower() != ".png":
            path = path.with_name(path.name + ".png")

        if background_color is None:
            background_color = self.backgroundBrush().color()

        size = self.viewport().size()

        image = QtGui.QImage(size, QtGui.QImage.Format.Format_ARGB32)
        image.fill(background_color)

        painter = QtGui.QPainter(image)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)

        self.scene().render(
            painter,
            QtCore.QRectF(image.rect()),
            self.plot.sceneBoundingRect(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
        )
        painter.end()
        image.save(str(path.resolve()))

    def setDataLimits(
        self,
        xMin: float | None = None,
        xMax: float | None = None,
        yMin: float | None = None,
        yMax: float | None = None,
    ):
        """Set all plots limits in range 0.0 - 1.0."""
        bounds = self.dataBounds()
        dx = bounds[1] - bounds[0]
        dy = bounds[3] - bounds[2]
        limits = {}
        if xMin is not None:
            limits["xMin"] = bounds[0] + dx * xMin
        if xMax is not None:
            limits["xMax"] = bounds[0] + dx * xMax
        if yMin is not None:
            limits["yMin"] = bounds[2] + dy * yMin
        if yMax is not None:
            limits["yMax"] = bounds[2] + dy * yMax
        assert self.plot.vb is not None
        self.plot.vb.setLimits(**limits)

    def zoomReset(self):
        if self.plot.vb is not None:
            x, y = self.plot.vb.autoRangeEnabled()
            self.plot.vb.autoRange()
            self.plot.vb.enableAutoRange(x=x, y=y)

        # Reset the legend postion
        if self.plot.legend is not None:
            self.plot.legend.anchor(
                QtCore.QPointF(1, 0), QtCore.QPointF(1, 0), QtCore.QPointF(-10, 10)
            )
