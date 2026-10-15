"""Fast visual-only snapshots; no SDK calls, derived files or project mutation."""
from pathlib import Path

from PyQt6.QtCore import QIODevice, QObject, QRunnable, QSaveFile, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPainter
from utils.temperature_legend import horizontal_legend_width


def compose_view(thermal, annotation_overlay=None, legend=None):
    """Compose detached QImages on the GUI thread, outside the live scene.

    Save the complete thermal image, not UI chrome, magnifier, selection halo,
    or a transient drawing. Preserve transparent NoData pixels for PNG output.
    """
    if thermal.isNull():
        raise ValueError('No thermal visualization is available to save')
    content = thermal.copy().convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    content.setDevicePixelRatio(1.0)
    if annotation_overlay is not None:
        if annotation_overlay.size != (content.width(), content.height()):
            raise ValueError('Annotations and thermal visualization dimensions differ')
        rgba = annotation_overlay.convert('RGBA')
        overlay = QImage(rgba.tobytes(), rgba.width, rgba.height, rgba.width * 4,
                         QImage.Format.Format_RGBA8888).copy()
        painter = QPainter(content)
        try:
            painter.drawImage(0, 0, overlay)
        finally:
            painter.end()
    if legend is None or legend.isNull():
        return content

    legend = legend.copy()
    legend.setDevicePixelRatio(1.0)
    horizontal = legend.width() >= legend.height() * 2
    if horizontal:
        legend = legend.scaledToWidth(horizontal_legend_width(content.width()),
                                      Qt.TransformationMode.SmoothTransformation)
        gap = max(8, content.height() // 100)
        width, height = content.width(), content.height() + gap + legend.height()
        content_x, content_y = 0, 0
        legend_x, legend_y = (width - legend.width()) // 2, content.height() + gap
    else:
        legend = legend.scaledToHeight(max(1, round(content.height() * .72)),
                                       Qt.TransformationMode.SmoothTransformation)
        gap = max(8, content.width() // 100)
        width, height = content.width() + gap + legend.width(), content.height()
        content_x, content_y = legend.width() + gap, 0
        legend_x, legend_y = 0, (height - legend.height()) // 2
    canvas = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    if canvas.isNull():
        raise MemoryError('Could not allocate the view export image')
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    try:
        painter.drawImage(content_x, content_y, content)
        painter.drawImage(legend_x, legend_y, legend)
    finally:
        painter.end()
    return canvas


def save_view_image(image, path):
    """Encode off-thread and replace atomically, preserving an existing file on failure."""
    suffix = Path(path).suffix.casefold()
    if suffix not in ('.png', '.jpg', '.jpeg'):
        raise ValueError('Choose a PNG or JPEG filename')
    if image.isNull():
        raise ValueError('Cannot save an empty visualization')
    file_format = 'PNG' if suffix == '.png' else 'JPEG'
    if file_format == 'JPEG':
        opaque = QImage(image.size(), QImage.Format.Format_RGB32)
        opaque.fill(Qt.GlobalColor.white)
        painter = QPainter(opaque)
        try:
            painter.drawImage(0, 0, image)
        finally:
            painter.end()
        image = opaque
    output = QSaveFile(str(path))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    try:
        if not image.save(output, file_format, 95 if file_format == 'JPEG' else -1):
            raise OSError(output.errorString() or 'Could not encode the visualization')
        if not output.commit():
            raise OSError(output.errorString())
    except Exception:
        output.cancelWriting()
        if output.isOpen():
            output.commit()  # Close and remove the cancelled staging file.
        raise
    return str(path)


class _SaveSignals(QObject):
    finished = pyqtSignal(str, str)


class ViewExportWorker(QRunnable):
    def __init__(self, image, path):
        super().__init__()
        self.image, self.path = image.copy(), str(path)
        self.signals = _SaveSignals()

    def run(self):
        message = ''
        try:
            save_view_image(self.image, self.path)
        except Exception as exc:
            message = str(exc)
        try:
            self.signals.finished.emit(self.path, message)
        except RuntimeError:
            from PyQt6 import sip
            if not sip.isdeleted(self.signals):
                raise
