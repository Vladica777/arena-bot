from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from .lab import PALETTE

@dataclass
class Profile:
    name: str = "Custom board"
    cols: int = 20
    rows: int = 20
    wrap: bool = False
    roi: list[int] = field(default_factory=lambda:[0,0,480,480])
    palette: dict = field(default_factory=lambda:{**{k:list(v) for k,v in PALETTE.items()},"enemy":[222,70,90]})
    tolerance: float = 65
    calibrated: bool = False
    engine: str = "colors"
    input_delay_ms: float = 0
    game: str = "flow"

    def validate(self):
        if self.game not in ("flow","maze"):
            raise ValueError("Game must be flow or maze")
        if self.engine not in ("colors","iqos-flow","iqos-maze"):
            raise ValueError("Unknown vision engine")
        if not 0 <= self.input_delay_ms <= 2000:
            raise ValueError("Input delay must be between 0 and 2000 ms")
        if type(self.cols) is not int or type(self.rows) is not int or not 4 <= self.cols <= 80 or not 4 <= self.rows <= 80:
            raise ValueError("Grid dimensions must be between 4 and 80")
        if len(self.roi)!=4 or any(type(v) is not int for v in self.roi) or min(self.roi[2:]) < 40:
            raise ValueError("Select a board rectangle at least 40 × 40 pixels")
        if not 1 <= self.tolerance <= 150:
            raise ValueError("Color tolerance must be between 1 and 150")
        for k in (*PALETTE,"enemy"):
            if k not in self.palette or len(self.palette[k])!=3 or any(type(x) is not int or not 0<=x<=255 for x in self.palette[k]):
                raise ValueError(f"Palette requires valid RGB values for {k}")
        if len({tuple(v) for v in self.palette.values()}) != len(self.palette):
            raise ValueError("Every entity must have a distinct color")

    def save(self,path):
        self.validate()
        data=asdict(self)
        data['calibrated']=False
        Path(path).write_text(json.dumps(data,indent=2)+"\n")

    @classmethod
    def load(cls,path):
        result=cls(**json.loads(Path(path).read_text()))
        result.validate()
        return result
