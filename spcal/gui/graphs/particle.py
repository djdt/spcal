import numpy as np
import pyqtgraph
from PySide6 import QtCore, QtGui, QtWidgets

from spcal.gui.graphs.base import SinglePlotGraphicsView
from spcal.gui.graphs.legends import ParticleItemSample
from spcal.gui.util import create_action
from spcal.processing.result import SPCalProcessingResult


class ExclusionRegion(pyqtgraph.LinearRegionItem):
    requestRemoval = QtCore.Signal()

    def __init__(
        self,
        start: float,
        end: float,
        color: QtGui.QColor,
        region_type: str = "file",
        tooltip: str = "",
    ):
        if region_type == "global":
            brush = QtGui.QBrush(color, QtCore.Qt.BrushStyle.DiagCrossPattern)
        elif region_type == "file":
            brush = QtGui.QBrush(color, QtCore.Qt.BrushStyle.FDiagPattern)
        elif region_type == "fixed":
            brush = QtGui.QBrush(color, QtCore.Qt.BrushStyle.Dense7Pattern)
        else:  # pragma: no cover
            raise ValueError(f"unknown region type {region_type}")

        self.region_type = region_type

        super().__init__(
            values=(start, end),
            pen="grey",
            hoverPen="red",
            brush=brush,
            hoverBrush=brush,
            movable=self.region_type != "fixed",
            swapMode="block",
        )
        self.setToolTip(tooltip)

        if region_type != "fixed":
            self.lines[0].addMarker("|>", 0.9)
            self.lines[1].addMarker("<|", 0.9)

    @property
    def start(self) -> float:
        return float(self.lines[0].value())

    @property
    def end(self) -> float:
        return float(self.lines[1].value())

    def contextMenuEvent(self, event: QtWidgets.QGraphicsSceneContextMenuEvent):
        if self.region_type == "fixed":  # ignore as no removal
            return super().contextMenuEvent(event)

        close_action = create_action(
            "window-close",
            "Remove Exclusion",
            "Stop blocking processin in this area.",
            self.requestRemoval,
        )
        menu = QtWidgets.QMenu()
        menu.addAction(close_action)
        menu.exec_(event.screenPos())


class ParticleView(SinglePlotGraphicsView):
    fileExclusionRegionsChanged = QtCore.Signal(list)
    globalExclusionRegionsChanged = QtCore.Signal(list)
    requestPeakProperties = QtCore.Signal()

    def __init__(
        self,
        xscale: float = 1.0,
        font: QtGui.QFont | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(
            "Signal",
            xlabel="Time",
            xunits="s",
            ylabel="Intensity (counts)",
            font=font,
            parent=parent,
        )
        self.plot.xaxis.setScale(xscale)
        self.plot.xaxis.enableAutoSIPrefix(False)

        assert self.plot.vb is not None
        self.plot.vb.setLimits(xMin=0.0, xMax=1.0, yMin=0.0)
        self.setAxisAutoScale("y", True)

        self.action_peak_properties = create_action(
            "office-chart-area-focus-peak-node",
            "Peak Properties",
            "Show peak widths, heights and other properties.",
            self.requestPeakProperties,
        )
        self.context_menu_actions.append(self.action_peak_properties)

        self.action_exclusion_region = create_action(
            "removecell",
            "Add File Exclusion Region",
            "Prevent analysis in a region of the datafile.",
            self.addExclusionRegion,
        )
        self.action_exclusion_region.triggered.connect(self.onRegionsChanged)
        self.context_menu_actions.append(self.action_exclusion_region)

        self.action_exclusion_region_global = create_action(
            "removecell",
            "Add Global Exclusion Region",
            "Prevent analysis in a time region of all datafiles.",
            self.addGlobalExclusionRegion,
        )
        self.action_exclusion_region_global.triggered.connect(self.onRegionsChanged)
        self.context_menu_actions.append(self.action_exclusion_region_global)

    def onRegionsChanged(self):
        self.fileExclusionRegionsChanged.emit(self.fileExclusionRegions())
        self.globalExclusionRegionsChanged.emit(self.globalExclusionRegions())

    def fileExclusionRegions(self) -> list[tuple[float, float]]:
        regions = []
        for item in self.plot.items:
            if isinstance(item, ExclusionRegion) and item.region_type == "file":
                regions.append((item.start, item.end))
        return regions

    def globalExclusionRegions(self) -> list[tuple[float, float]]:
        regions = []
        for item in self.plot.items:
            if isinstance(item, ExclusionRegion) and item.region_type == "global":
                regions.append((item.start, item.end))
        return regions

    def addExclusionRegion(
        self,
        start: float | None = None,
        end: float | None = None,
        region_type: str = "file",
        tooltip: str = "({:.3f} - {:.3f} s)",
    ) -> ExclusionRegion | None:
        if (
            self.plot.vb is None or self.plot.vb.state["limits"] is None
        ):  # pragma: no cover
            return None
        x0, x1 = self.plot.vb.state["limits"]["xLimits"]  # type: ignore
        assert isinstance(x0, float) and isinstance(x1, float)

        if start is None or end is None:
            pos = self.plot.vb.mapSceneToView(self.mapFromGlobal(self.cursor().pos()))
            start = pos.x() - (x1 - x0) * 0.05
            end = pos.x() + (x1 - x0) * 0.05

        region = ExclusionRegion(
            start,
            end,
            self.palette().placeholderText().color(),
            region_type=region_type,
            tooltip=tooltip.format(start, end),
        )
        region.sigRegionChangeFinished.connect(self.onRegionsChanged)
        region.requestRemoval.connect(self.removeExclusionRegion)
        region.setBounds((x0, x1))
        self.plot.addItem(region)
        return region

    def addGlobalExclusionRegion(
        self, start: float | None = None, end: float | None = None
    ) -> ExclusionRegion | None:
        return self.addExclusionRegion(
            start,
            end,
            region_type="global",
            tooltip="Global Exclusion ({:.3f} - {:.3f} s)",
        )

    def removeExclusionRegion(self, region: ExclusionRegion | None = None):
        """Remove a region.

        If no region is passed then the sender is checked and removed if a region.

        """
        if region is None:
            obj = self.sender()
            if isinstance(obj, ExclusionRegion):
                region = obj
            else:  # pragma: no cover
                return
        self.plot.removeItem(region)
        self.onRegionsChanged()

    def drawResult(
        self,
        result: SPCalProcessingResult,
        pen: QtGui.QPen | None = None,
        brush: QtGui.QBrush | None = None,
        label: str | None = None,
        scatter_size: float = 6.0,
        scatter_symbol: str = "t",
    ):
        if pen is None:
            pen = QtGui.QPen(QtCore.Qt.GlobalColor.black, 1.0)
            pen.setCosmetic(True)
        if brush is None:
            brush = QtGui.QBrush(QtCore.Qt.GlobalColor.red)
        if label is None:
            label = str(result.isotope)

        curve = self.plot.drawCurve(result.times, result.signals, pen)

        scatter = self.plot.drawScatter(
            result.times[result.maxima[result.filter_indicies]],
            result.signals[result.maxima[result.filter_indicies]],
            pen=pen,
            brush=brush,
            size=scatter_size,
            symbol=scatter_symbol,
        )

        self.data_for_export["times"] = result.times
        self.data_for_export[str(result.isotope)] = result.signals

        pen.setStyle(QtCore.Qt.PenStyle.DashLine)
        if isinstance(result.limit.detection_threshold, np.ndarray):
            lod = self.plot.drawCurve(
                result.times, result.limit.detection_threshold, pen=pen
            )
        else:
            lod = self.plot.drawLine(
                float(result.limit.detection_threshold),
                QtCore.Qt.Orientation.Horizontal,
                pen=pen,
            )
        pen.setStyle(QtCore.Qt.PenStyle.DotLine)
        if isinstance(result.limit.mean_signal, np.ndarray):
            mu = self.plot.drawCurve(result.times, result.limit.mean_signal, pen=pen)
        else:
            mu = self.plot.drawLine(
                float(result.limit.mean_signal),
                QtCore.Qt.Orientation.Horizontal,
                pen=pen,
            )

        if self.plot.legend is not None:
            pen = QtGui.QPen(self.palette().text(), 1.0)
            pen.setCosmetic(True)

            legend = ParticleItemSample(self.font(), curve, scatter, [lod, mu], pen=pen)
            self.plot.legend.addItem(legend, label)

        self.setDataLimits(xMin=0.0, xMax=1.0)
