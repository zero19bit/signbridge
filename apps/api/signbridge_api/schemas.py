from pydantic import BaseModel, Field, field_validator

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
    signer_id: str = Field(default="signer_01", min_length=1, max_length=64)
    frames: list[Frame] = Field(min_length=8, max_length=400)
    consent: bool

    @field_validator("label", "signer_id")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("این فیلد نمی‌تواند خالی باشد.")
        return value

class SampleResponse(BaseModel):
    saved: bool
    frames: int
    hand_frames: int
    total_samples: int
    label: str
    signer_id: str


class ClipPredictionPayload(BaseModel):
    # A complete isolated sign clip, captured from the live camera.
    frames: list[Frame] = Field(min_length=12, max_length=400)
