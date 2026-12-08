"""Small XY G-code reader; coordinates in mm and feed in mm/s."""
from dataclasses import dataclass
from pathlib import Path
import re
import math


@dataclass(frozen=True)
class Segment:
    start: tuple[float, float]
    end: tuple[float, float]
    feed: float
    extrude: bool
    sequence: int = -1

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)


_WORD = re.compile(r"([A-Z])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")


def parse_gcode(source: str, default_feed: float = 60.0) -> list[Segment]:
    """Parse G0/G1, G90/G91 and M3/M5, including modal feed and motion."""
    position = (0.0, 0.0)
    feed = default_feed
    absolute = True
    enabled = False
    motion = 1
    sequence = -1
    last_print = False
    result = []
    for line in source.splitlines():
        words = [(k, float(v)) for k, v in _WORD.findall(line.split(";")[0].upper())]
        coordinates = {}
        for letter, value in words:
            if letter == "G":
                if value in (0, 1):
                    motion = int(value)
                elif value in (90, 91):
                    absolute = value == 90
                else:
                    raise ValueError(f"Unsupported G-code: G{value:g}")
            elif letter == "M":
                if value in (3, 5):
                    enabled = value == 3
                    if not enabled:
                        last_print = False
            elif letter in "XY":
                coordinates[letter] = value
            elif letter == "F":
                feed = value / 60
                if feed <= 0:
                    raise ValueError("Feed must be positive")
        if not coordinates:
            continue
        end = tuple(coordinates.get(axis, p) if absolute else p + coordinates.get(axis, 0)
                    for axis, p in zip("XY", position))
        if end == position:
            continue
        printing = motion == 1 and enabled
        if printing and not last_print:
            sequence += 1
        result.append(Segment(position, end, feed, printing, sequence if printing else -1))
        last_print = printing
        position = end
    return result


def load_gcode(path: str | Path, default_feed: float = 60.0) -> list[Segment]:
    return parse_gcode(Path(path).read_text(), default_feed)
