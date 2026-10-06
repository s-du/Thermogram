"""Latest-request-only background jobs, with no QWidget/QPixmap work off-thread."""
import logging

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal


class _Signals(QObject):
    done = pyqtSignal(object, object)


class _Job(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = _Signals()

    def run(self):
        try:
            result, error = self.function(), None
        except Exception as exc:
            result, error = None, exc
        try:
            self.signals.done.emit(result, error)
        except RuntimeError:
            # Qt may already have destroyed signal objects during application
            # shutdown. A late result is disposable, not an uncaught UI error.
            from PyQt6 import sip
            if not sip.isdeleted(self.signals):
                raise


class LatestJobRunner(QObject):
    """At most one active and one pending job, discarding stale results."""
    idle = pyqtSignal()

    def __init__(self, parent=None, pool=None):
        super().__init__(parent)
        self.pool = pool or QThreadPool(self)
        if pool is None:
            self.pool.setMaxThreadCount(1)
        self.generation = 0
        self.active = None
        self.pending = None

    def invalidate(self):
        self.generation += 1
        self.pending = None

    def submit(self, function, accepted, failed=None):
        self.generation += 1
        self.pending = self.generation, function, accepted, failed
        self._start()

    def _start(self):
        if self.active is not None or self.pending is None:
            return
        generation, function, accepted, failed = self.pending
        self.pending = None
        self.active = _Job(function)
        self.active.signals.done.connect(
            lambda value, error: self._done(generation, accepted, failed, value, error))
        self.pool.start(self.active)

    def _done(self, generation, accepted, failed, value, error):
        self.active = None
        try:
            if generation == self.generation:
                if error is None:
                    try:
                        accepted(value)
                    except Exception as exc:
                        if failed is not None:
                            failed(exc)
                        else:
                            logging.getLogger(__name__).exception('Could not apply background result')
                elif failed is not None:
                    failed(error)
        finally:
            self._start()
            if self.active is None:
                self.idle.emit()
