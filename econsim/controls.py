from __future__ import annotations

from dataclasses import dataclass

KEY_HELP = (
    ("Space", "pause"),
    ("V / B", "graphs on / off"),
    ("S / A", "slow / full speed"),
    ("T", "light / dark"),
    ("E", "export PNG + CSV"),
    ("Q", "save & quit"),
)
HELP = "   ".join(f"{key}: {action}" for key, action in KEY_HELP)


@dataclass
class RunControls:
    """Runtime switches flipped by key presses in the dashboard."""

    visualize: bool = True
    slow: bool = False
    paused: bool = False
    quit: bool = False

    def handle_key(self, key: str) -> bool:
        """Apply a key press. Returns True if the key was recognised."""
        key = key.lower()
        if key == "v":
            self.visualize = True
        elif key == "b":
            self.visualize = False
        elif key == "s":
            self.slow = True
        elif key == "a":
            self.slow = False
        elif key in ("p", "space"):
            self.paused = not self.paused
        elif key == "q":
            self.quit = True
        else:
            return False
        return True

    @property
    def status(self) -> str:
        if self.quit:
            return "■  Stopping…"
        if self.paused:
            return "❚❚  Paused — hover the charts to inspect"
        parts = ["▶  Running"]
        if self.slow:
            parts.append("slow mode (1 day/s)")
        if not self.visualize:
            parts.append("graphs off — press V to resume")
        return " · ".join(parts)
