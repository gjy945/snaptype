"""Screen region model shared by the selector, OCR worker and preview UI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Region:
    """A rectangle in physical screen pixels."""

    left: int
    top: int
    width: int
    height: int
    screen: str = ""

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def as_mss(self) -> dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
            "screen": self.screen,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Region | None":
        try:
            region = cls(
                left=int(data["left"]),
                top=int(data["top"]),
                width=int(data["width"]),
                height=int(data["height"]),
                screen=str(data.get("screen", "")),
            )
        except (KeyError, TypeError, ValueError):
            return None
        return region if region.is_valid else None

    @property
    def is_valid(self) -> bool:
        return self.width > 0 and self.height > 0

    def fits_inside(self, monitors: list[Any]) -> bool:
        """True when this region lies completely inside one physical monitor."""
        for monitor in monitors:
            if (
                self.left >= monitor.left
                and self.top >= monitor.top
                and self.right <= monitor.left + monitor.width
                and self.bottom <= monitor.top + monitor.height
            ):
                return True
        return False
