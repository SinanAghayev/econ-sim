from __future__ import annotations

from dataclasses import dataclass

HELP = "V: graphs on   B: graphs off   S: slow (1 day/s)   A: full speed   Q: quit"


@dataclass
class RunControls:
    """Runtime switches that can be flipped by key presses in the dashboard."""

    visualize: bool = True
    slow: bool = False
    quit: bool = False

    def handle_key(self, key: str) -> None:
        key = key.lower()
        if key == "v":
            self.visualize = True
        elif key == "b":
            self.visualize = False
        elif key == "s":
            self.slow = True
        elif key == "a":
            self.slow = False
        elif key == "q":
            self.quit = True
