from weakref import WeakSet

from . import processing_py as _native
from ._osc import Osc as _Osc, OscMessage

__all__ = ["Osc", "OscMessage"]


class Osc(_Osc):
    """A UDP endpoint. Pass 0 to choose a free port."""

    def __new__(cls, port: int = 0):
        endpoint = super().__new__(cls, port)
        if getattr(_native, "_osc_ports", None) is None:
            _native._osc_ports = WeakSet()
        _native._osc_ports.add(endpoint)
        return endpoint

    def __iter__(self):
        for _ in range(self.available()):
            message = self._pop()
            if message is None:
                break
            yield message
