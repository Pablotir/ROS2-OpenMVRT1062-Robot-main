"""Single-winner binary mask handoff into visual servoing and Stage 1.3 / AnyGrasp."""

from typing import Optional, Tuple
import numpy as np

from .schemas import Candidate


def build_target_mask(
    winner: Optional[Candidate],
    image_shape: Tuple[int, ...],
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Emit ONLY the isolated binary mask and bbox for the single winning candidate."""
    if winner is None:
        return None, None

    H, W = int(image_shape[0]), int(image_shape[1])
    x1, y1, x2, y2 = winner.bbox
    x1 = max(0, min(W - 1, int(x1)))
    y1 = max(0, min(H - 1, int(y1)))
    x2 = max(x1 + 1, min(W, int(x2)))
    y2 = max(y1 + 1, min(H, int(y2)))

    out_mask = np.zeros((H, W), dtype=np.uint8)
    if winner.mask is not None and winner.mask.shape[:2] == (H, W) and np.any(winner.mask[y1:y2, x1:x2] > 0):
        out_mask[y1:y2, x1:x2] = np.where(winner.mask[y1:y2, x1:x2] > 0, 255, 0).astype(np.uint8)
    else:
        out_mask[y1:y2, x1:x2] = 255

    return out_mask, (x1, y1, x2, y2)
