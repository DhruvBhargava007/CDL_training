"""Checkpoint reset strategies. Implement ResetStrategy to plug in another method."""
from typing import Protocol


class ResetStrategy(Protocol):
    def begin(self, save_name: str) -> None:
        """Start reloading a save. Must not block: telemetry has to keep being read or the plugin drops us."""

    def poll(self) -> bool:
        """True once the save is loaded and the driver is ready."""


class ManualReset:
    """Asks a person to load the save and press Enter. Performs no menu automation."""

    def __init__(self, console, show=print):
        self.console, self.show = console, show

    def begin(self, save_name):
        self.console.clear()
        self.show(f'\n>>> Load save "{save_name}" in ATS, unpause, then press Enter here.')

    def poll(self):
        return self.console.poll() is not None
