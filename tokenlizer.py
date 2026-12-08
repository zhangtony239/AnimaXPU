import re
from pathlib import Path

import torch
from transformers import Qwen2Tokenizer, T5Tokenizer

_RE_ATTENTION = re.compile(
    r"""
    \\\(|
    \\\)|
    \\\[|
    \\\]|
    \\\\|
    \\|
    \(|
    \[|
    :\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)|
    \)|
    \]|
    [^\\()\[\]:]+|
    :
    """,
    re.VERBOSE,
)


def parse_prompt_weights(
    text: str,
    round_multiplier: float = 1.1,
    square_multiplier: float = 1.0 / 1.1,
) -> list[tuple[str, float]]:
    """Parse SD-style `(...)`, `[...]`, `(text:weight)`, and escaped brackets into `(text, weight)` segments."""
    res_texts: list[str] = []
    res_weights: list[float] = []
    stack: list[tuple[int, str]] = []

    def multiply_range(start_position: int, multiplier: float) -> None:
        for i in range(start_position, len(res_weights)):
            res_weights[i] *= multiplier

    for m in _RE_ATTENTION.finditer(text):
        token = m.group(0)
        explicit_weight = m.group(1)

        if token.startswith("\\"):
            res_texts.append(token[1:] if len(token) > 1 else token)
            res_weights.append(1.0)
        elif token == "(":
            stack.append((len(res_texts), "("))
        elif token == "[":
            stack.append((len(res_texts), "["))
        elif explicit_weight is not None:
            if stack and stack[-1][1] == "(":
                start_pos, _ = stack.pop()
                multiply_range(start_pos, float(explicit_weight))
            else:
                res_texts.append(token)
                res_weights.append(1.0)
        elif token == ")":
            if stack and stack[-1][1] == "(":
                start_pos, _ = stack.pop()
                multiply_range(start_pos, round_multiplier)
            else:
                res_texts.append(token)
                res_weights.append(1.0)
        elif token == "]":
            if stack and stack[-1][1] == "[":
                start_pos, _ = stack.pop()
                multiply_range(start_pos, square_multiplier)
            else:
                res_texts.append(token)
                res_weights.append(1.0)
        else:
            res_texts.append(token)
            res_weights.append(1.0)

    while stack:
        start_pos, bracket = stack.pop()
        multiply_range(
            start_pos, round_multiplier if bracket == "(" else square_multiplier
        )

    merged: list[tuple[str, float]] = []
    for seg_text, seg_weight in zip(res_texts, res_weights):
        if not seg_text:
            continue
        if merged and abs(merged[-1][1] - seg_weight) < 1e-6:
            merged[-1] = (merged[-1][0] + seg_text, merged[-1][1])
        else:
            merged.append((seg_text, seg_weight))

    return merged or [("", 1.0)]


def tokenize_weighted(
    tokenizer,
    segments: list[tuple[str, float]],
    max_length: int,
    append_eos: bool = False,
) -> tuple[list[int], list[float]]:
    """Tokenize weighted text segments without leaking weights across bracket boundaries."""
    ids_list: list[int] = []
    weights_list: list[float] = []
    for seg_text, weight in segments:
        if not seg_text:
            continue
        seg_ids = tokenizer(seg_text, add_special_tokens=False).input_ids
        ids_list.extend(seg_ids)
        weights_list.extend([weight] * len(seg_ids))

    eos_id = getattr(tokenizer, "eos_token_id", None) if append_eos else None
    if eos_id is not None:
        ids_list = ids_list[: max_length - 1]
        weights_list = weights_list[: max_length - 1]
        ids_list.append(eos_id)
        weights_list.append(1.0)
    else:
        ids_list = ids_list[:max_length]
        weights_list = weights_list[:max_length]

    return ids_list, weights_list


def apply_hotwords(prompts: str, hotwords: dict[str, str]) -> str:
    """Expand configured hotword tags in a comma-separated prompt string."""
    prompt_tags = [t.strip() for t in prompts.split(",")]
    processed_tags = [hotwords.get(t.lower(), t) for t in prompt_tags]
    return ",".join(processed_tags)


def load_tokenizers(
    cache_dir: Path | str = Path("models/.cache/tokenizers"),
    repo_id: str = "circlestone-labs/Anima-Base-v1.0-Diffusers",
) -> tuple[Qwen2Tokenizer, T5Tokenizer]:
    """Load Qwen and T5 tokenizers from local cache or download from Hugging Face."""
    cache_root = Path(cache_dir)
    qwen_cache = cache_root / "qwen"
    t5_cache = cache_root / "t5"

    if not qwen_cache.exists():
        qwen_tokenizer = Qwen2Tokenizer.from_pretrained(repo_id, subfolder="tokenizer")
        qwen_tokenizer.save_pretrained(qwen_cache)
    else:
        qwen_tokenizer = Qwen2Tokenizer.from_pretrained(qwen_cache)

    if not t5_cache.exists():
        t5_tokenizer = T5Tokenizer.from_pretrained(repo_id, subfolder="t5_tokenizer")
        t5_tokenizer.save_pretrained(t5_cache)
    else:
        t5_tokenizer = T5Tokenizer.from_pretrained(t5_cache)

    return qwen_tokenizer, t5_tokenizer


class AnimaPromptEncoder:
    """Encode weighted prompts through Qwen3, T5 tokenization, and AnimaTextConditioner."""

    def __init__(
        self,
        qwen_tokenizer: Qwen2Tokenizer,
        t5_tokenizer: T5Tokenizer,
        text_encoder,
        text_conditioner,
        device: str | torch.device = "xpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.qwen_tokenizer = qwen_tokenizer
        self.t5_tokenizer = t5_tokenizer
        self.text_encoder = text_encoder
        self.text_conditioner = text_conditioner
        self.device = device
        self.dtype = dtype

    def encode(self, prompt_text: str, max_sequence_length: int = 512) -> torch.Tensor:
        """Encode prompt text with `()` / `[]` weighting into conditioned embeddings."""
        segments = parse_prompt_weights(prompt_text)

        qwen_ids_list, qwen_weights_list = tokenize_weighted(
            self.qwen_tokenizer, segments, max_sequence_length, append_eos=False
        )
        if not qwen_ids_list:
            pad_id = self.qwen_tokenizer.pad_token_id
            if pad_id is None:
                pad_id = self.qwen_tokenizer.eos_token_id or 0
            qwen_ids = torch.tensor([[pad_id]], dtype=torch.long, device=self.device)
            qwen_attn_mask = torch.ones_like(qwen_ids)
            source_attn_mask = torch.zeros_like(qwen_ids)
            qwen_embeds = self.text_encoder(
                input_ids=qwen_ids,
                attention_mask=qwen_attn_mask,
                output_hidden_states=False,
            ).last_hidden_state.to(dtype=self.dtype)
            qwen_embeds = qwen_embeds * source_attn_mask.to(qwen_embeds).unsqueeze(-1)
        else:
            qwen_ids = torch.tensor(
                [qwen_ids_list], dtype=torch.long, device=self.device
            )
            qwen_attn_mask = torch.ones_like(qwen_ids)
            source_attn_mask = qwen_attn_mask
            has_qwen_weights = any(abs(w - 1.0) >= 1e-6 for w in qwen_weights_list)

            if has_qwen_weights:
                pad_id = self.qwen_tokenizer.pad_token_id
                if pad_id is None:
                    pad_id = self.qwen_tokenizer.eos_token_id or 0
                empty_qwen_ids = torch.full_like(qwen_ids, pad_id)
                batch_ids = torch.cat([qwen_ids, empty_qwen_ids], dim=0)
                batch_mask = torch.cat([qwen_attn_mask, qwen_attn_mask], dim=0)
                batch_embeds = self.text_encoder(
                    input_ids=batch_ids,
                    attention_mask=batch_mask,
                    output_hidden_states=False,
                ).last_hidden_state.to(dtype=self.dtype)
                qwen_embeds, z_empty = batch_embeds.chunk(2, dim=0)
                qwen_weights = torch.tensor(
                    qwen_weights_list,
                    dtype=qwen_embeds.dtype,
                    device=qwen_embeds.device,
                ).view(1, -1, 1)
                qwen_embeds = (qwen_embeds - z_empty) * qwen_weights + z_empty
            else:
                qwen_embeds = self.text_encoder(
                    input_ids=qwen_ids,
                    attention_mask=qwen_attn_mask,
                    output_hidden_states=False,
                ).last_hidden_state.to(dtype=self.dtype)

            qwen_embeds = qwen_embeds * source_attn_mask.to(qwen_embeds).unsqueeze(-1)

        t5_ids_list, t5_weights_list = tokenize_weighted(
            self.t5_tokenizer, segments, max_sequence_length, append_eos=True
        )
        t5_ids = torch.tensor([t5_ids_list], dtype=torch.long, device=self.device)
        t5_mask = torch.ones_like(t5_ids)

        cond = self.text_conditioner(
            source_hidden_states=qwen_embeds,
            target_input_ids=t5_ids,
            target_attention_mask=t5_mask,
            source_attention_mask=source_attn_mask,
        ).to(dtype=self.dtype)

        if any(abs(w - 1.0) >= 1e-6 for w in t5_weights_list):
            t5_weights = torch.tensor(
                t5_weights_list, dtype=cond.dtype, device=cond.device
            ).view(1, -1, 1)
            cond = cond.clone()
            cond[:, : len(t5_weights_list), :] = (
                cond[:, : len(t5_weights_list), :] * t5_weights
            )

        return cond
