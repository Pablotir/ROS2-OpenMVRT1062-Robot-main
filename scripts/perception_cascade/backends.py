"""Reusable edge inference adapters for Tier 2 (CLIP) and Tier 3 (SmolVLM2) filtering."""

from typing import Any, List, Optional, Sequence, Tuple
import cv2
import numpy as np


_GAMMA_LUT_VLM = np.array([min(255, int(((i / 255.0) ** (1.0 / 1.45)) * 255.0)) for i in range(256)], dtype=np.uint8)


def _enhance_low_light_crop(bgr_img: np.ndarray) -> np.ndarray:
    """Brighten dim D405 crops via gamma lift + LAB CLAHE so dark textures remain visible."""
    if bgr_img is None or bgr_img.size == 0:
        return bgr_img
    if float(np.percentile(bgr_img, 35)) >= 115.0:
        return bgr_img
    lifted = cv2.LUT(bgr_img, _GAMMA_LUT_VLM)
    lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class SmolVLM2CascadeBackend:
    """Adapter exposing micro-batched counterbalanced A/B logit scoring for SmolVLM2."""

    def __init__(self, model: Any, processor: Any, torch_mod: Any, device: str, dtype: Any):
        self.model = model
        self.processor = processor
        self.torch = torch_mod
        self.device = device
        self.dtype = dtype
        self._a_ids = self._collect_token_ids(["A", "a"])
        self._b_ids = self._collect_token_ids(["B", "b"])
        self._yes_ids = self._collect_token_ids(["Yes", "yes", "YES"])
        self._no_ids = self._collect_token_ids(["No", "no", "NO"])

    def _collect_token_ids(self, words: Sequence[str]) -> List[int]:
        ids: List[int] = []
        tok = self.processor.tokenizer
        for w in words:
            for variant in (w, " " + w):
                enc = tok.encode(variant, add_special_tokens=False)
                if len(enc) == 1 and enc[0] not in ids:
                    ids.append(enc[0])
        return ids

    @staticmethod
    def _to_pil(bgr_img: np.ndarray):
        from PIL import Image as PILImage
        bgr_img = _enhance_low_light_crop(bgr_img)
        ch, cw = bgr_img.shape[:2]
        if max(ch, cw) > 512:
            scale = 512.0 / float(max(ch, cw))
            bgr_img = cv2.resize(
                bgr_img,
                (max(32, int(cw * scale)), max(32, int(ch * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return PILImage.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))

    def score_ab_batch(self, items: Sequence[Tuple[np.ndarray, str]]) -> List[Tuple[float, float]]:
        if not items:
            return []
        torch = self.torch
        prompts: List[str] = []
        images: List[List[Any]] = []
        for view_bgr, prompt_text in items:
            pil = self._to_pil(view_bgr)
            messages = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
            }]
            prompts.append(self.processor.apply_chat_template(messages, add_generation_prompt=True))
            images.append([pil])

        raw_inputs = self.processor(text=prompts, images=images, padding=True, return_tensors="pt")
        inputs = {
            k: (v.to(self.device, dtype=self.dtype) if torch.is_floating_point(v) else v.to(self.device))
            for k, v in raw_inputs.items()
        }
        with torch.inference_mode():
            outputs = self.model(**inputs)
        last_logits = outputs.logits[:, -1, :].float()

        out_scores: List[Tuple[float, float]] = []
        for r in range(last_logits.shape[0]):
            la = float(torch.max(last_logits[r, self._a_ids]).item())
            lb = float(torch.max(last_logits[r, self._b_ids]).item())
            out_scores.append((la, lb))
        return out_scores

    def score_yes_no_batch(self, items: Sequence[Tuple[np.ndarray, str]]) -> List[Tuple[float, float]]:
        if not items:
            return []
        torch = self.torch
        prompts: List[str] = []
        images: List[List[Any]] = []
        for view_bgr, prompt_text in items:
            pil = self._to_pil(view_bgr)
            messages = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
            }]
            prompts.append(self.processor.apply_chat_template(messages, add_generation_prompt=True))
            images.append([pil])

        raw_inputs = self.processor(text=prompts, images=images, padding=True, return_tensors="pt")
        inputs = {
            k: (v.to(self.device, dtype=self.dtype) if torch.is_floating_point(v) else v.to(self.device))
            for k, v in raw_inputs.items()
        }
        with torch.inference_mode():
            outputs = self.model(**inputs)
        last_logits = outputs.logits[:, -1, :].float()

        out_scores: List[Tuple[float, float]] = []
        for r in range(last_logits.shape[0]):
            ly = float(torch.max(last_logits[r, self._yes_ids]).item())
            ln = float(torch.max(last_logits[r, self._no_ids]).item())
            out_scores.append((ly, ln))
        return out_scores

    def describe_crop(self, view_bgr: np.ndarray, prompt_text: str, max_new_tokens: int = 128) -> str:
        torch = self.torch
        pil = self._to_pil(view_bgr)
        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
        }]
        chat_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        raw_in = self.processor(text=chat_prompt, images=[pil], return_tensors="pt")
        inputs = {
            k: (v.to(self.device, dtype=self.dtype) if torch.is_floating_point(v) else v.to(self.device))
            for k, v in raw_in.items()
        }
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out_ids[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


class CLIPTier2Backend:
    """Optional Tier 2 text-image contrastive scorer using installed ultralytics/CLIP."""

    def __init__(self, model_name: str = "ViT-B/32", device: Optional[str] = None):
        import torch
        import clip
        from PIL import Image as PILImage

        self.torch = torch
        self.clip = clip
        self.PILImage = PILImage
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()

    def score_text_pair(self, views_bgr: Sequence[np.ndarray], pos_text: str, neg_text: str) -> List[float]:
        if not views_bgr:
            return []
        torch = self.torch
        imgs = [self.preprocess(self.PILImage.fromarray(cv2.cvtColor(v, cv2.COLOR_BGR2RGB))) for v in views_bgr]
        img_tensor = torch.stack(imgs, dim=0).to(self.device)
        txt_tokens = self.clip.tokenize([pos_text, neg_text], truncate=True).to(self.device)
        with torch.inference_mode():
            img_feat = self.model.encode_image(img_tensor)
            txt_feat = self.model.encode_text(txt_tokens)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            logits = (img_feat @ txt_feat.t()) * 100.0
        return [float((logits[i, 0] - logits[i, 1]).item()) for i in range(logits.shape[0])]
