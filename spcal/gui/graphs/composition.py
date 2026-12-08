import numpy as np
import pyqtgraph
from PySide6 import QtCore, QtGui, QtWidgets

from spcal.cluster import cluster_information, prepare_results_for_clustering
from spcal.gui.graphs.base import SinglePlotGraphicsView
from spcal.gui.graphs.items import BarChart, PieChart
from spcal.gui.graphs.legends import FontScaledItemSample
from spcal.gui.modelviews.basic import BasicTableView
from spcal.gui.util import create_action
from spcal.processing.result import SPCalProcessingResult


class CompositionDetailDialog(QtWidgets.QDialog):
    def __init__(
        self,
        export_data: dict[str, np.ndarray],
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Compostion Detail")
        self.setMinimumSize(QtCore.QSize(480, 640))

        names = [k[:-5] for k in export_data if "_mean" in k]
        nrows = export_data["count"].size

        self.table = BasicTableView()
        self.model = QtGui.QStandardItemModel()
        self.table.setModel(self.model)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.model.setRowCount(nrows)
        self.model.setColumnCount(len(names) + 1)

        self.model.setHorizontalHeaderLabels(["Count"] + names)
        for i in range(nrows):
            item = QtGui.QStandardItem(f"{export_data['count'][i]}")
            self.model.setItem(i, 0, item)
            for j, name in enumerate(names):
                mean = export_data[name + "_mean"][i]
                std = export_data[name + "_std"][i]
                item = QtGui.QStandardItem(f"{mean:.2f} ± {std:.2f}")
                self.model.setItem(i, j + 1, item)

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.table)
        self.setLayout(layout)

    def showEvent(self, event: QtGui.QShowEvent):
        super().showEvent(event)


class CompositionView(SinglePlotGraphicsView):
    def __init__(
        self, font: QtGui.QFont | None = None, parent: QtWidgets.QWidget | None = None
    ):
        super().__init__("Detection Compositions", font=font, parent=parent)
        assert self.plot.vb is not None
        self.plot.vb.setMouseEnabled(x=False, y=False)
        self.plot.vb.setAspectLocked(True)
        self.plot.xaxis.hide()
        self.plot.yaxis.hide()

        # options
        self.mode = "pie"
        self.min_size: float | str = "5%"

        self.pies = []

        self.action_show_comp_dialog = create_action(
            "office-chart-pie",
            "Composition Detail",
            "Open a dialog displaying compositions in detail.",
            self.dialogDetail,
        )

        self.context_menu_actions.append(self.action_show_comp_dialog)

    def clear(self):
        super().clear()

    def dialogDetail(self) -> QtWidgets.QDialog:
        dlg = CompositionDetailDialog(self.data_for_export, parent=self)
        dlg.open()
        return dlg

    def drawResults(
        self,
        results: list[SPCalProcessingResult],
        clusters: np.ndarray,
        key: str = "signal",
        pen: QtGui.QPen | None = None,
        brushes: list[QtGui.QBrush] | None = None,
    ):
        if brushes is None:
            brushes = [QtGui.QBrush(QtCore.Qt.GlobalColor.red) for _ in results]

        X, valid = prepare_results_for_clustering(results, clusters.size, key)
        means, stds, counts = cluster_information(X[valid], clusters[valid])

        self.data_for_export["count"] = counts
        for i, result in enumerate(results):
            self.data_for_export[str(result.isotope) + "_mean"] = means[:, i]
            self.data_for_export[str(result.isotope) + "_std"] = stds[:, i]

        if isinstance(self.min_size, str) and self.min_size.endswith("%"):
            min_size = (
                np.count_nonzero(valid) * float(self.min_size.rstrip("%")) / 100.0
            )
        else:
            min_size = float(self.min_size)

        mask = counts > min_size
        compositions = means[mask]
        counts = counts[mask]

        if counts.size == 0:
            return

        size = 1.0
        spacing = size / 4.0

        self.pies.clear()
        if self.mode == "pie":
            radii = np.sqrt(counts * np.pi)
            radii = radii / np.amax(radii) * size

            steps = radii[:-1] + radii[1:] + spacing
            positions = np.concatenate([[0.0], np.cumsum(steps)])

            for xpos, count, radius, comp in zip(
                positions, counts, radii, compositions
            ):
                item = PieChart(
                    radius,
                    comp,
                    pen=pen,
                    brushes=brushes,
                    labels=[str(result.isotope) for result in results],
                    font=self.plot.font(),
                )
                item.setPos(xpos, 0)
                label = pyqtgraph.TextItem(
                    f"idx {i + 1}: {count}",
                    color=self.palette().text().color(),
                    anchor=(0.5, 0.0),
                    ensureInBounds=True,
                )
                label.setFont(self.plot.font())
                label.setPos(xpos, -size)

                self.plot.addItem(item)
                self.plot.addItem(label)
                self.pies.append(item)
        elif self.mode == "bar":
            heights = counts / np.amax(counts) * size
            width = spacing / 2.0

            positions = np.arange(len(counts)) * (width + spacing)

            for xpos, count, height, comp in zip(
                positions, counts, heights, compositions
            ):
                item = BarChart(
                    height,
                    width,
                    comp,
                    pen=pen,
                    brushes=brushes,
                    labels=[str(result.isotope) for result in results],
                    font=self.plot.font(),
                )
                item.setPos(xpos, 0)
                label = pyqtgraph.TextItem(
                    f"idx {i + 1}: {count}",
                    color=self.palette().text().color(),
                    anchor=(0.5, 0.0),
                    ensureInBounds=True,
                )
                label.setFont(self.plot.font())
                label.setPos(xpos + width / 2.0, 0.0)
                self.plot.addItem(item)
                self.plot.addItem(label)
                self.pies.append(item)
        else:
            raise ValueError("Composition mode must be 'pie' or 'bar'.")

        # link all hovers
        for i in range(len(self.pies)):
            for j in range(len(self.pies)):
                if i == j:
                    continue
                self.pies[i].hovered.connect(self.pies[j].setHoveredIdx)

        # Add legend for each pie
        if self.plot.legend is not None:
            for result, brush in zip(results, brushes):
                # a dirty hack because it crashes otherwise
                item = FontScaledItemSample(self.font(), None, pen=pen, brush=brush)  # type: ignore
                item.item = item
                self.plot.legend.addItem(item, str(result.isotope))

    def zoomReset(self):  # No plotdata
        if self.plot.vb is not None:
            self.plot.vb.autoRange()
