"""Stage 2: OWLv2 open-vocabulary 2D detection.

Class vocabulary is loaded from `common/lvisplus_classes.csv` (curated
LVIS+ subset). OWLv2 attends to all text prompts at once; for large
vocabularies we chunk the queries and merge with class-agnostic NMS.
"""

import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from boxer.config import BoxerConfig
from common.config import Config

logger = logging.getLogger(__name__)

_DEFAULT_CSV = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "common", "lvisplus_classes.csv"
)


def _load_lvis_classes(csv_path: str) -> List[str]:
    """Read one class name per row from the LVIS+ CSV (drop blanks)."""
    with open(csv_path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def empty_detections() -> Dict[str, np.ndarray]:
    return {
        "boxes": np.zeros((0, 4), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "labels": [],
    }


def merge_chunks_nms(
    all_boxes: List[np.ndarray],
    all_scores: List[np.ndarray],
    all_label_ids: List[np.ndarray],
    names: List[str],
    iou: float,
) -> Dict[str, np.ndarray]:
    """Merge per-chunk detections: concat -> class-agnostic NMS -> name lookup.

    Different prompt chunks may detect the same object, hence class-agnostic
    suppression across the whole set.
    """
    from torchvision.ops import nms

    boxes = np.concatenate(all_boxes, axis=0).astype(np.float32)
    scores = np.concatenate(all_scores, axis=0).astype(np.float32)
    label_ids = np.concatenate(all_label_ids, axis=0).astype(int)

    keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores), iou).tolist()
    boxes, scores, label_ids = boxes[keep], scores[keep], label_ids[keep]
    return {
        "boxes": boxes,
        "scores": scores,
        "labels": [names[i] for i in label_ids],
    }


class Owlv2Detector:
    """OWLv2 open-vocabulary detector (replaces YOLOE)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        classes_csv: Optional[str] = None,
        confidence: Optional[float] = None,
        device: Optional[str] = None,
        chunk_size: Optional[int] = None,
        nms_iou: float = 0.5,
    ):
        self.model_name = model_name or BoxerConfig.OWLV2_MODEL
        self.confidence = confidence if confidence is not None else BoxerConfig.OWLV2_CONFIDENCE
        self.device = device or Config.get_default_device()
        self.chunk_size = chunk_size or BoxerConfig.OWLV2_CHUNK_SIZE
        self.nms_iou = nms_iou
        self.classes_csv = classes_csv or BoxerConfig.OWLV2_CLASSES_CSV or _DEFAULT_CSV

        self.classes: List[str] = _load_lvis_classes(self.classes_csv)
        # CSV stores LVIS-style names with underscores; surface to callers as
        # space-separated for readability.
        self.display_labels: List[str] = [c.replace("_", " ") for c in self.classes]
        # Text prompt fed to OWLv2 — natural-language template helps recall.
        self.prompts: List[str] = [f"a photo of a {lbl}" for lbl in self.display_labels]

        self.processor = None
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        logger.info(
            f"Loading OWLv2 on {self.device}: {self.model_name} ({len(self.classes)} classes)"
        )
        self.processor = Owlv2Processor.from_pretrained(self.model_name)
        self.model = (
            Owlv2ForObjectDetection.from_pretrained(self.model_name).to(self.device).eval()
        )

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def detect(
        self,
        image: Image.Image,
        *,
        clothing_prompts: Optional[List[str]] = None,
        probe_missing: bool = False,
    ) -> Dict[str, Any]:
        """Run OWLv2 with chunked text queries, NMS-merge across chunks."""
        extra = {"clothing": empty_detections()} if clothing_prompts else {}
        if self.model is None:
            return {**empty_detections(), **extra}

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_label_ids: List[np.ndarray] = []  # global LVIS class id

        target = torch.tensor([(image.height, image.width)], device=self.device)
        for start in range(0, len(self.prompts), self.chunk_size):
            stop = start + self.chunk_size
            prompts_chunk = self.prompts[start:stop]
            # Share the scene pass. A clothing region inside a wardrobe must not
            # compete against its furniture in the per-patch argmax or in NMS.
            clothes = clothing_prompts if start == 0 and clothing_prompts else []
            inputs = self.processor(
                text=[prompts_chunk + clothes], images=image, return_tensors="pt"
            ).to(self.device)
            outputs = self.model(**inputs)
            if clothes:
                split = len(prompts_chunk)
                regions = SimpleNamespace(logits=outputs.logits[..., split:], pred_boxes=outputs.pred_boxes)
                found = self.processor.post_process_grounded_object_detection(
                    outputs=regions, target_sizes=target, threshold=0.12 if probe_missing else 0.25
                )[0]
                if len(found["boxes"]):
                    # The inventory threshold stays at 0.25. Keep a separate
                    # shortlist only on frames where no clothing cleared it.
                    scores = found["scores"].cpu().numpy()
                    keep = scores > 0.25
                    key = "clothing"
                    if probe_missing and not keep.any():
                        key = "clothing_probe"
                        keep = scores > 0.12
                    extra[key] = merge_chunks_nms(
                        [found["boxes"].cpu().numpy()[keep]], [scores[keep]],
                        [found["labels"].cpu().numpy()[keep]], clothes, 0.5,
                    )
                outputs = SimpleNamespace(logits=outputs.logits[..., :split], pred_boxes=outputs.pred_boxes)
            post = self.processor.post_process_grounded_object_detection(
                outputs=outputs, target_sizes=target, threshold=self.confidence
            )[0]
            if len(post["boxes"]) == 0:
                continue
            all_boxes.append(post["boxes"].detach().cpu().numpy())
            all_scores.append(post["scores"].detach().cpu().numpy())
            # `labels` are indices into the chunk; shift to global id.
            local_ids = post["labels"].detach().cpu().numpy()
            all_label_ids.append(local_ids + start)

        if not all_boxes:
            return {**empty_detections(), **extra}
        furniture = merge_chunks_nms(
            all_boxes, all_scores, all_label_ids, self.display_labels, self.nms_iou
        )
        return {**furniture, **extra}

