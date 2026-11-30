from pydantic import BaseModel, Field

class Point(BaseModel):
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0

class Frame(BaseModel):
    timestamp: int
    left_hand: list[Point] = Field(default_factory=list)
    right_hand: list[Point] = Field(default_factory=list)
    pose: list[Point] = Field(default_factory=list)

class SamplePayload(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    frames: list[Frame] = Field(min_length=8, max_length=500)
    consent: bool

class SampleResponse(BaseModel):
    saved: bool
    frames: int
    total_samples: int
