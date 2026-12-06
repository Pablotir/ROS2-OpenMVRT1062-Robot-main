"""Domain-agnostic natural-language target parser for the Recall-First Cascading Sieve.

Strictly zero physical object-noun dictionaries or hardcoded product synonyms.
All segmentation of a raw prompt into `base_noun`, `distractors`, and typed `filters`
relies solely on generic perceptual primitives (colors, sizes, spatial extrema,
surface materials, physical states, and relational prepositions).
"""

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .schemas import AttributeFilter, TargetSpec


# Tier 1: Domain-agnostic perceptual primitives
_COLOR_WORDS = {
    "red", "crimson", "maroon", "scarlet", "orange", "amber", "yellow", "gold",
    "green", "lime", "olive", "emerald", "cyan", "teal", "turquoise", "blue",
    "navy", "indigo", "purple", "violet", "magenta", "pink", "brown", "tan",
    "beige", "white", "black", "gray", "grey", "silver", "dark", "bright",
}

_SIZE_MODIFIERS: Dict[str, Dict[str, Any]] = {
    "largest": {"metric": "size", "op": "max"},
    "biggest": {"metric": "size", "op": "max"},
    "widest": {"metric": "width", "op": "max"},
    "tallest": {"metric": "height", "op": "max"},
    "longest": {"metric": "length", "op": "max"},
    "smallest": {"metric": "size", "op": "min"},
    "tiniest": {"metric": "size", "op": "min"},
    "shortest": {"metric": "height", "op": "min"},
    "thinnest": {"metric": "width", "op": "min"},
    "narrowest": {"metric": "width", "op": "min"},
}

_SPATIAL_MODIFIERS: Dict[str, Dict[str, Any]] = {
    "leftmost": {"axis": "x", "op": "min"},
    "left": {"axis": "x", "op": "min"},
    "rightmost": {"axis": "x", "op": "max"},
    "right": {"axis": "x", "op": "max"},
    "closest": {"axis": "z", "op": "min"},
    "nearest": {"axis": "z", "op": "min"},
    "frontmost": {"axis": "z", "op": "min"},
    "farthest": {"axis": "z", "op": "max"},
    "furthest": {"axis": "z", "op": "max"},
    "backmost": {"axis": "z", "op": "max"},
    "highest": {"axis": "y", "op": "min"},
    "topmost": {"axis": "y", "op": "min"},
    "lowest": {"axis": "y", "op": "max"},
    "bottommost": {"axis": "y", "op": "max"},
}

# Tier 2: Generic material / surface finish primitives (evaluated via optional CLIP)
_MATERIAL_WORDS: Dict[str, str] = {
    "cardboard": "non-cardboard",
    "plastic": "non-plastic",
    "metal": "non-metal",
    "metallic": "matte non-metallic",
    "wooden": "non-wooden",
    "wood": "non-wooden",
    "glass": "opaque non-glass",
    "ceramic": "non-ceramic",
    "rubber": "non-rubber",
    "silicone": "rigid non-silicone",
    "fabric": "non-fabric",
    "cloth": "non-cloth",
    "cotton": "non-cotton",
    "denim": "non-denim",
    "leather": "non-leather",
    "paper": "non-paper",
    "foam": "rigid non-foam",
    "translucent": "solid opaque",
    "transparent": "solid opaque",
    "opaque": "clear or translucent",
    "matte": "glossy or shiny",
    "glossy": "matte non-glossy",
    "shiny": "matte non-shiny",
    "striped": "plain solid-colored",
    "spotted": "plain unspotted",
    "plaid": "plain solid-colored",
}

# Tier 3: Generic physical states (object_crop) & relational states (scene_context)
_INTRINSIC_STATES: Dict[str, Tuple[str, str]] = {
    "deformed": ("the object is deformed, crushed, dented, or bent", "the object is smooth, intact, and evenly shaped"),
    "crushed": ("the object is crushed, dented, or compressed", "the object is smooth, intact, and uncrushed"),
    "squished": ("the object is squished or flattened", "the object is intact and unflattened"),
    "squashed": ("the object is squashed or flattened", "the object is intact and unflattened"),
    "dented": ("the object has visible dents or cave-ins", "the object is smooth and undented"),
    "crumpled": ("the object is crumpled, wrinkled, or bunched up", "the object is smooth and flattened out"),
    "bent": ("the object is visibly bent or warped", "the object is straight and unbent"),
    "warped": ("the object is warped or distorted", "the object is straight and uniform"),
    "flattened": ("the object is flattened out", "the object is thick and unflattened"),
    "folded": ("the object is folded or creased over itself", "the object is unfolded and spread flat"),
    "creased": ("the object is folded or creased", "the object is flat and uncreased"),
    "rolled": ("the object is rolled or coiled into a bundle", "the object is unrolled and spread out"),
    "coiled": ("the object is coiled or rolled up", "the object is uncoiled and laid out"),
    "unrolled": ("the object is unrolled and laid out", "the object is rolled or coiled up"),
    "open": ("the object is open rather than sealed shut", "the object is closed and sealed shut"),
    "opened": ("the object is opened rather than closed", "the object is closed shut"),
    "uncapped": ("the object is open with no top closure present", "the object has a closure attached on top"),
    "closed": ("the object is closed or sealed shut", "the object is open"),
    "sealed": ("the object is closed and sealed", "the object is open or unsealed"),
    "capped": ("the object has a closure attached on top", "the object is open with no top closure"),
    "tipped": ("the object is tipped over or lying sideways", "the object is standing upright"),
    "tilted": ("the object is tilted or lying at an angle", "the object is sitting level and upright"),
    "standing": ("the object is standing upright", "the object is lying down or tipped over"),
    "upright": ("the object is standing upright", "the object is lying down or tipped over"),
    "lying": ("the object is lying flat or sideways", "the object is standing upright"),
    "broken": ("the object is broken or damaged", "the object is whole and undamaged"),
    "torn": ("the object is torn or ripped", "the object is intact and untorn"),
    "cracked": ("the object is cracked or split", "the object is smooth and uncracked"),
    "empty": ("the object appears empty inside", "the object appears full inside"),
    "full": ("the object appears filled or full", "the object appears empty"),
    "clean": ("the object is clean and unmarked", "the object is stained or dirty"),
    "dirty": ("the object is dirty or stained", "the object is clean and unmarked"),
    "wet": ("the object appears wet or damp", "the object appears dry"),
    "intact": ("the object is smooth, whole, and intact", "the object is damaged, crushed, or deformed"),
}

_RELATIONAL_STATES: Dict[str, Tuple[str, str]] = {
    "unplugged": ("the highlighted object is unplugged and disconnected from any socket", "the highlighted object is plugged into a port or socket"),
    "disconnected": ("the highlighted object is disconnected and loose", "the highlighted object is connected or plugged into another object"),
    "detached": ("the highlighted object is detached from surrounding objects", "the highlighted object is attached to another object"),
    "plugged": ("the highlighted object is plugged into a port or socket", "the highlighted object is unplugged and loose"),
    "connected": ("the highlighted object is connected to another object", "the highlighted object is disconnected and loose"),
    "attached": ("the highlighted object is attached to another object", "the highlighted object is separate and unattached"),
    "inserted": ("the highlighted object is inserted into a holder or slot", "the highlighted object is outside and loose"),
    "hanging": ("the highlighted object is hanging from a support", "the highlighted object is resting on the surface"),
}

_FUNCTION_WORDS = {
    "the", "a", "an", "this", "that", "these", "those", "my", "our", "any",
    "grab", "pick", "get", "take", "find", "select", "up", "please", "one",
    "very", "really", "quite", "its", "their", "which", "is", "are", "looks",
    "that", "with", "of",
}

_SCENE_CONTEXT_PREPS = (
    "inside", "on top of", "onto", "on", "under", "underneath", "behind",
    "beside", "next to", "near", "between", "plugged into", "connected to",
    "attached to", "in",
)

_INTRINSIC_CLAUSE_PREPS = ("without", "missing", "lacking", "with")


def _clean_tokens(text: str) -> List[str]:
    raw = re.findall(r"[a-zA-Z0-9'-]+", text.strip().lower())
    return [t.strip("'-") for t in raw if t.strip("'-")]


def _split_relational_tail(raw_lower: str) -> Tuple[str, Optional[Tuple[str, str, str]]]:
    """Split trailing relational/prepositional clause if present."""
    candidates: List[Tuple[int, str, str, str]] = []
    for prep in _SCENE_CONTEXT_PREPS:
        m = re.search(rf"\b{re.escape(prep)}\s+(.+)$", raw_lower)
        if m:
            candidates.append((m.start(), "scene_context", prep, m.group(1).strip()))
    for prep in _INTRINSIC_CLAUSE_PREPS:
        m = re.search(rf"\b{re.escape(prep)}\s+(.+)$", raw_lower)
        if m:
            candidates.append((m.start(), "object_crop", prep, m.group(1).strip()))
    if not candidates:
        return raw_lower.strip(), None
    candidates.sort(key=lambda x: x[0])
    idx, scope, prep, tail = candidates[0]
    head = raw_lower[:idx].strip()
    return head, (scope, prep, tail)


def _merge_color_phrases(tokens: List[str]) -> Tuple[List[str], List[str]]:
    """Combine intensity words like 'dark'/'bright' with following color when paired."""
    colors: List[str] = []
    consumed = set()
    i = 0
    while i < len(tokens):
        w = tokens[i]
        if w in ("dark", "bright", "light") and (i + 1) < len(tokens) and tokens[i + 1] in _COLOR_WORDS:
            colors.append(tokens[i + 1])
            consumed.add(i)
            consumed.add(i + 1)
            i += 2
            continue
        if w in _COLOR_WORDS and w not in ("dark", "bright", "light"):
            colors.append(w)
            consumed.add(i)
        i += 1
    rem = [t for idx, t in enumerate(tokens) if idx not in consumed]
    return colors, rem


def _parse_query_rule(raw_prompt: str, distractors: Sequence[str]) -> TargetSpec:
    cleaned = re.sub(r"\s+", " ", raw_prompt.strip())
    if not cleaned:
        return TargetSpec(raw_query=raw_prompt, base_noun="object", distractors=list(distractors), filters=[], parser_mode="rule")

    low = cleaned.lower()
    head_str, tail_info = _split_relational_tail(low)
    head_tokens = [t for t in _clean_tokens(head_str) if t not in _FUNCTION_WORDS]

    filters: List[AttributeFilter] = []
    colors, after_colors = _merge_color_phrases(head_tokens)

    # Emit Tier 1 spatial/size/color filters first
    remaining_tokens: List[str] = []
    for tok in after_colors:
        if tok in _SIZE_MODIFIERS:
            filters.append(AttributeFilter(
                name=tok, tier=1, kind="size", scope="object_crop",
                params=dict(_SIZE_MODIFIERS[tok]),
            ))
        elif tok in _SPATIAL_MODIFIERS:
            filters.append(AttributeFilter(
                name=tok, tier=1, kind="spatial", scope="object_crop",
                params=dict(_SPATIAL_MODIFIERS[tok]),
            ))
        elif tok in _MATERIAL_WORDS:
            filters.append(AttributeFilter(
                name=tok, tier=2, kind="material_embedding", scope="object_crop",
                pos_claim=f"made of {tok}", neg_claim=_MATERIAL_WORDS[tok],
            ))
        elif tok in _RELATIONAL_STATES:
            pos_c, neg_c = _RELATIONAL_STATES[tok]
            filters.append(AttributeFilter(
                name=tok, tier=3, kind="state", scope="scene_context",
                pos_claim=pos_c, neg_claim=neg_c,
            ))
        elif tok in _INTRINSIC_STATES:
            pos_c, neg_c = _INTRINSIC_STATES[tok]
            filters.append(AttributeFilter(
                name=tok, tier=3, kind="state", scope="object_crop",
                pos_claim=pos_c, neg_claim=neg_c,
            ))
        else:
            remaining_tokens.append(tok)

    for col in colors:
        filters.append(AttributeFilter(
            name=col, tier=1, kind="color", scope="object_crop",
            params={"color": col},
        ))

    # Trailing leftover tokens form grammatical base_noun (up to last 2 content tokens;
    # any leading unknown modifier tokens beyond 2 become generic Tier 3 state checks).
    if not remaining_tokens:
        # Fallback if prompt contained only adjectives (rare): recover last non-function head token
        raw_head_toks = [t for t in _clean_tokens(head_str) if t not in _FUNCTION_WORDS]
        base_noun = raw_head_toks[-1] if raw_head_toks else "object"
    elif len(remaining_tokens) <= 2:
        base_noun = " ".join(remaining_tokens)
    else:
        for extra in remaining_tokens[:-2]:
            filters.append(AttributeFilter(
                name=extra, tier=3, kind="state", scope="object_crop",
                pos_claim=f"the object has property '{extra}'",
                neg_claim=f"the object lacks property '{extra}'",
            ))
        base_noun = " ".join(remaining_tokens[-2:])

    if tail_info is not None:
        scope, prep, tail = tail_info
        tail_clean = re.sub(r"^(its|their|a|an|the)\s+", "", tail).strip()
        if prep in ("without", "missing", "lacking"):
            # Explicit absence check: check whether the named feature is absent vs attached.
            feat = tail_clean or "top closure"
            filters.append(AttributeFilter(
                name=f"{prep}_{feat}", tier=3, kind="state", scope=scope,
                pos_claim=f"the target {base_noun} is missing {feat}",
                neg_claim=f"the target {base_noun} clearly has {feat} attached",
            ))
        elif prep == "with":
            feat = tail_clean
            filters.append(AttributeFilter(
                name=f"with_{feat}", tier=3, kind="state", scope=scope,
                pos_claim=f"the target {base_noun} has {feat}",
                neg_claim=f"the target {base_noun} is an ordinary example without {feat}",
            ))
        else:
            rel_phrase = f"{prep} {tail}".strip()
            filters.append(AttributeFilter(
                name=rel_phrase, tier=3, kind="state", scope="scene_context",
                pos_claim=f"the highlighted {base_noun} is located {rel_phrase}",
                neg_claim=f"the highlighted {base_noun} is not located {rel_phrase}",
            ))

    # Enforce deterministic ascending tier order (1 -> 2 -> 3)
    filters.sort(key=lambda f: f.tier)
    clean_distractors = [d.strip().lower() for d in distractors if d and d.strip() and d.strip().lower() != base_noun]
    return TargetSpec(
        raw_query=raw_prompt.strip(),
        base_noun=base_noun,
        distractors=clean_distractors,
        filters=filters,
        parser_mode="rule",
    )


def _load_parser_cache(cache_path: Optional[str]) -> Dict[str, Any]:
    if not cache_path or not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_parser_cache(cache_path: Optional[str], cache_data: Dict[str, Any]) -> None:
    if not cache_path:
        return
    try:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2)
    except Exception:
        pass


def _parse_query_llm_startup(
    raw_prompt: str,
    distractors: Sequence[str],
    llm_fn: Optional[Callable[[str], str]] = None,
    cache_path: Optional[str] = None,
) -> TargetSpec:
    """Startup-only optional local LLM compiler with disk JSON cache; falls back to rule parser."""
    key = re.sub(r"\s+", " ", raw_prompt.strip().lower())
    cache = _load_parser_cache(cache_path)
    if key in cache:
        spec = TargetSpec.from_dict(cache[key])
        if distractors:
            merged = list(dict.fromkeys(list(spec.distractors) + [d.strip().lower() for d in distractors if d.strip()]))
            spec.distractors = [d for d in merged if d != spec.base_noun]
        return spec

    if llm_fn is None:
        return _parse_query_rule(raw_prompt, distractors)

    prompt = (
        "Extract structured JSON from this target description with keys: "
        "base_noun (string), distractors (list of visually confusable class nouns), "
        "filters (list of objects with name, tier [1=color/size/spatial, 2=material, 3=physical state], "
        "kind, scope [object_crop or scene_context], pos_claim, neg_claim).\n"
        f"Target: {raw_prompt}\nJSON only:"
    )
    try:
        raw_out = llm_fn(prompt)
        m = re.search(r"\{.*\}", raw_out, flags=re.DOTALL)
        if not m:
            return _parse_query_rule(raw_prompt, distractors)
        parsed = json.loads(m.group(0))
        parsed["raw_query"] = raw_prompt.strip()
        parsed["parser_mode"] = "llm"
        spec = TargetSpec.from_dict(parsed)
        spec.filters.sort(key=lambda f: f.tier)
        if distractors:
            merged = list(dict.fromkeys(list(spec.distractors) + [d.strip().lower() for d in distractors if d.strip()]))
            spec.distractors = [d for d in merged if d != spec.base_noun]
        cache[key] = spec.to_dict()
        _save_parser_cache(cache_path, cache)
        return spec
    except Exception:
        return _parse_query_rule(raw_prompt, distractors)


def parse_query(
    raw_prompt: str,
    distractors: Optional[Sequence[str]] = None,
    parser_mode: str = "rule",
    llm_fn: Optional[Callable[[str], str]] = None,
    cache_path: Optional[str] = None,
) -> TargetSpec:
    """Compile any natural target description into a domain-agnostic TargetSpec."""
    dist_list = list(distractors) if distractors else []
    if parser_mode == "llm":
        return _parse_query_llm_startup(raw_prompt, dist_list, llm_fn=llm_fn, cache_path=cache_path)
    return _parse_query_rule(raw_prompt, dist_list)
