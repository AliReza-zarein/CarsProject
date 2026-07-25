from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class CarInfo:
    brand: str
    model: str
    year: int
    image_id: int


def parse_filename(path: Path) -> CarInfo:

    parts = path.stem.split("_")

    return CarInfo(
        brand=parts[0],
        model="_".join(parts[1:-2]),
        year=int(parts[-2]),
        image_id=int(parts[-1]),
    )