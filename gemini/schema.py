"""Structured Gemini observations, converted to the existing pixel/mm contract."""

import json
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from common.base import DetectedObject
from common.dimension_bounds import severe_dimension_outlier
from common.distinct_cargo import distinct_cargo

_VOCABULARY = Path(__file__).resolve().parents[1] / "common" / "lvisplus_classes.csv"
# Two names for one object would count it twice, so the model may only use the
# canonical one. Answers saved before this rule still parse.
_ALIASES = {"tv": "television_set"}
_LABELS = [label for label in _VOCABULARY.read_text(encoding="utf-8").splitlines() if label not in _ALIASES]
# Every other reason besides STOP is treated as a refusal, including new ones.
_UNFINISHED = {"MAX_TOKENS", "MALFORMED_RESPONSE"}
_Coord = Annotated[int, Field(ge=0, le=1000)]
_Cm = Annotated[float, Field(ge=0.1, le=1000)]


class InvalidResponse(ValueError):
    """The model answered, but not with a usable list. Another model may do better."""


class BlockedResponse(ValueError):
    """The provider refused this photo. Don't send it anywhere else."""


class _Detection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    label: str = Field(json_schema_extra={"enum": _LABELS})
    box_2d: list[_Coord] = Field(min_length=4, max_length=4)
    confidence: float = Field(ge=0, le=1)
    width_cm: _Cm | None
    depth_cm: _Cm | None
    height_cm: _Cm | None

    @field_validator("label")
    @classmethod
    def supported_label(cls, label: str) -> str:
        label = _ALIASES.get(label, label)
        if label not in _LABELS:
            raise ValueError("Unsupported furniture label")
        return label

    def to_object(self, size: tuple[int, int], image_id: int | None) -> DetectedObject:
        width, height = size
        top, left, bottom, right = self.box_2d
        x1, x2 = left * width / 1000, right * width / 1000
        y1, y2 = top * height / 1000, bottom * height / 1000
        if round(x1, 2) >= round(x2, 2) or round(y1, 2) >= round(y2, 2):
            raise ValueError("Invalid bounding box")
        obj = DetectedObject(
            image_id=image_id, label=self.label.replace("_", " "), confidence=self.confidence,
            bbox_xyxy=[x1, y1, x2, y2], center_xy=((x1 + x2) / 2, (y1 + y2) / 2),
        )
        # A missing axis must never become a zero-volume measured object.
        if self.width_cm is not None and self.depth_cm is not None and self.height_cm is not None:
            dims = tuple(round(cm * 10, 1) for cm in (self.width_cm, self.depth_cm, self.height_cm))
            if severe_dimension_outlier(obj.label, *dims):
                return obj
            obj.width_mm, obj.depth_mm, obj.height_mm = dims
            obj.volume_m3 = round(obj.width_mm * obj.depth_mm * obj.height_mm / 1e9, 6)
        return obj


class _Room(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    objects: list[_Detection] = Field(max_length=500)


ROOM_SCHEMA = _Room.model_json_schema()
# The callback limit is checked locally to keep the provider grammar small.
ROOM_SCHEMA["properties"]["objects"].pop("maxItems", None)


def unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON member")
    return result


def parse_response(data: dict, size: tuple[int, int], image_id: int | None) -> list[DetectedObject]:
    """Only an explicit, complete objects array can describe an empty room."""
    try:
        if data.get("promptFeedback", {}).get("blockReason"):
            raise BlockedResponse("Blocked generation")
        candidate, = data["candidates"]
        if candidate["finishReason"] in _UNFINISHED:
            raise ValueError("Incomplete generation")
        if candidate["finishReason"] != "STOP":
            raise BlockedResponse("Stopped generation")
        parts = candidate["content"]["parts"]
        if any(not isinstance(part.get("thought", False), bool) for part in parts):
            raise ValueError("Malformed response part")
        answer = "".join(part["text"] for part in parts if not part.get("thought"))
        room = _Room.model_validate(json.loads(answer, object_pairs_hook=unique_keys))
        detections = {}
        for item in room.objects:
            key = (item.label, tuple(item.box_2d))
            seen = detections.setdefault(key, item)
            if seen.model_copy(update={"confidence": item.confidence}) != item:
                raise ValueError("Conflicting observations for the same box")
            if item.confidence > seen.confidence:
                detections[key] = item
        return distinct_cargo([item.to_object(size, image_id) for item in detections.values()])
    except BlockedResponse:
        raise
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        # Validation errors may contain model output. Don't let them reach callback logs.
        raise InvalidResponse("Invalid Gemini furniture response") from None
