"""Numbered thermal vertices and a segmented temperature profile."""
import numpy as np

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QGraphicsEllipseItem, QGraphicsItem, QGraphicsPathItem,
    QGraphicsScene, QHeaderView, QLabel, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from gui.dialogs import MeasLineDialog
from utils.ui import AnnotationLabel, ImageGraphicsView, make_cosmetic_pen


class PolylineMeasurementDialog(MeasLineDialog):
    def __init__(self, measurement, image_path, thermal_shape, temp_unit='C', parent=None):
        super().__init__(measurement.data_roi, temp_unit, polyline=measurement, parent=parent)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        screen = self.screen().availableGeometry()
        self.resize(min(1320, int(screen.width() * .94)), min(820, int(screen.height() * .9)))
        self.horizontalLayout.removeWidget(self.tableView)
        self.tableView.setMaximumWidth(16777215)
        self.tableView.setMinimumWidth(0)
        self.details = QTabWidget()
        self.details.setMaximumHeight(210)
        self.vertices_table = QTableWidget(len(measurement.vertices), 5)
        self.vertices_table.setHorizontalHeaderLabels(['Point', 'IR X', 'IR Y', 'Distance [IR px]', f'Temp. [{self._unit_suffix()}]'])
        self.vertices_table.verticalHeader().hide()
        self.vertices_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.vertices_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.vertices_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.vertices_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.vertices_table.setToolTip('Select a vertex to highlight its image location and profile boundary')
        for row, (point, distance, index) in enumerate(zip(measurement.raw_vertices, measurement.vertex_distances,
                                                         measurement.vertex_indices)):
            temp = measurement.data_roi[index]
            values = [f'P{row + 1}', f'{point[0]:.1f}', f'{point[1]:.1f}', f'{distance:.1f}',
                      f'{self._display_temp(temp, temp_unit):.2f}' if np.isfinite(temp) else '—']
            for column, value in enumerate(values):
                self.vertices_table.setItem(row, column, QTableWidgetItem(value))
        self.details.addTab(self.vertices_table, 'Vertices')
        self.details.addTab(self.tableView, 'Temperature statistics')
        self.verticalLayout_2.addWidget(self.details)
        hint = QLabel('P1…Pn = clicked vertices · Dashed lines = segment boundaries · S1…Sn = segments\n'
                      'The profile follows the full path; it stays continuous through bends. Select a vertex below to highlight it.')
        hint.setWordWrap(True)
        self.verticalLayout_2.insertWidget(0, hint)
        self.verticalLayout_2.setStretch(self.verticalLayout_2.indexOf(self.canvas), 1)

        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.addWidget(QLabel('Polyline on thermal image'))
        self.viewer = ImageGraphicsView(preview, pan_buttons=(Qt.MouseButton.LeftButton,
                                       Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton))
        self.viewer.setMinimumWidth(200)
        self.scene = QGraphicsScene(self.viewer)
        self.viewer.setScene(self.scene)
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            # The numerical profile remains usable if a cached preview was removed.
            pixmap = QPixmap(thermal_shape[1], thermal_shape[0])
            pixmap.fill(QColor('#e2e8f0'))
        self.scene.addPixmap(pixmap)
        self.scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
        scale = np.array([pixmap.width() / thermal_shape[1], pixmap.height() / thermal_shape[0]])
        self.preview_vertices = measurement.raw_vertices * scale
        path = QPainterPath(QPointF(*self.preview_vertices[0]))
        for point in self.preview_vertices[1:]:
            path.lineTo(QPointF(*point))
        outline = QGraphicsPathItem(path)
        outline.setPen(make_cosmetic_pen(QPen(QColor('white'), 4)))
        self.scene.addItem(outline)
        path_item = QGraphicsPathItem(path)
        path_item.setPen(make_cosmetic_pen(measurement.main_item.pen()))
        self.scene.addItem(path_item)
        self.vertex_labels = []
        for number, point in enumerate(self.preview_vertices, 1):
            circle = QGraphicsEllipseItem(-4, -4, 8, 8)
            circle.setPos(QPointF(*point))
            circle.setPen(QPen(QColor('#5a4316'), 1))
            circle.setBrush(QColor('#ffbf47'))
            circle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            self.scene.addItem(circle)
            label = AnnotationLabel(f'P{number}', QPointF(*point), vertex=True)
            self.scene.addItem(label)
            self.vertex_labels.append(label)
        self.selected_vertex = QGraphicsEllipseItem(-9, -9, 18, 18)
        self.selected_vertex.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.selected_vertex.setPen(QPen(QColor('#ffbf47'), 3))
        self.selected_vertex.setZValue(30)
        self.selected_vertex.hide()
        self.scene.addItem(self.selected_vertex)
        preview_layout.addWidget(self.viewer, 1)
        self.horizontalLayout.insertWidget(0, preview, 1)
        self.horizontalLayout.setStretch(1, 2)
        self.profile_selection = self.axes.axvline(0, color='#e99c15', linewidth=2.5, visible=False)
        self.vertices_table.currentCellChanged.connect(self._select_vertex)
        self.viewer.mark_content_changed()

    def _select_vertex(self, row, *_):
        if not 0 <= row < len(self.preview_vertices):
            return
        self.selected_vertex.setPos(QPointF(*self.preview_vertices[row]))
        self.selected_vertex.show()
        if self.viewer._user_zoomed:
            self.viewer.centerOn(self.selected_vertex.pos())
        distance = self.polyline.vertex_distances[row]
        self.profile_selection.set_xdata([distance, distance])
        self.profile_selection.set_visible(True)
        self.canvas.draw_idle()
