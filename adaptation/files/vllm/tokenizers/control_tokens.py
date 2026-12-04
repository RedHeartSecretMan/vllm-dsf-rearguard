# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Preserve ordinary message text while retaining trusted control tokens.

DeepSeek prompt renderers build a single string containing both message text
and renderer-generated control tokens. The checkpoint tokenizer matches
added-token spellings in either source. This module marks control-token
spellings that came from input messages before rendering, then encodes those
marked spans with a tokenizer that has no added-token table.
"""

from __future__ import annotations

import json
import re
from typing import Any

_MARK_START = "\ue000"
_MARK_END = "\ue001"


def _control_tokens(tokenizer: Any) -> tuple[str, ...]:
    """Return non-whitespace added-token spellings, longest first."""
    return tuple(
        sorted(
            (token for token in tokenizer.get_added_vocab() if token and not token.isspace()),
            key=len,
            reverse=True,
        )
    )


def _mark_string(value: str, pattern: re.Pattern[str] | None) -> str:
    if pattern is None:
        return value.replace(_MARK_START, "").replace(_MARK_END, "")
    value = value.replace(_MARK_START, "").replace(_MARK_END, "")
    return pattern.sub(lambda match: _MARK_START + match.group(0) + _MARK_END, value)


def _mark_value(value: Any, pattern: re.Pattern[str] | None) -> Any:
    if isinstance(value, str):
        return _mark_string(value, pattern)
    if isinstance(value, list):
        return [_mark_value(item, pattern) for item in value]
    if isinstance(value, tuple):
        return tuple(_mark_value(item, pattern) for item in value)
    if isinstance(value, dict):
        return {key: _mark_value(item, pattern) for key, item in value.items()}
    return value


def mark_chat_control_tokens(tokenizer: Any, value: Any) -> Any:
    """Mark control-token spellings that came from message or tool text."""
    tokens = _control_tokens(tokenizer)
    pattern = (
        re.compile("|".join(re.escape(token) for token in tokens))
        if tokens
        else None
    )
    return _mark_value(value, pattern)


def build_ordinary_tokenizer(tokenizer: Any) -> Any:
    """Clone a tokenizer backend after removing its added-token table.

    The pinned DSF base image predates Transformers' public
    ``encode_marked_chat`` helpers. Removing ``added_tokens`` from a clone of
    the serialized backend gives us ordinary-token encoding without changing
    the serving tokenizer used for trusted prompt markers.
    """
    from tokenizers import Tokenizer

    data = json.loads(tokenizer.backend_tokenizer.to_str())
    data["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(data, ensure_ascii=False))


def _ids(encoded: Any) -> list[int]:
    return list(encoded.ids) if hasattr(encoded, "ids") else list(encoded)


def _encode(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    return _ids(tokenizer.encode(text, add_special_tokens=False))


def encode_marked_prompt(
    tokenizer: Any,
    ordinary_tokenizer: Any,
    prompt: str,
    *,
    truncation: bool = False,
    max_length: int | None = None,
) -> list[int]:
    """Encode a rendered prompt while keeping marked spans ordinary text."""
    tokens = _control_tokens(tokenizer)
    control_pattern = "|".join(re.escape(token) for token in tokens) or "(?!)"
    markers_pattern = re.compile(
        f"{_MARK_START}({control_pattern}){_MARK_END}|[{_MARK_START}{_MARK_END}]"
    )
    pieces = markers_pattern.split(prompt)
    newline_ids = _encode(tokenizer, "\n")
    encoded = _encode(tokenizer, pieces[0])
    for index, piece in enumerate(pieces[1:], start=1):
        if not piece:
            continue
        ordinary = index % 2 == 1
        encoder = ordinary_tokenizer if ordinary else tokenizer
        piece_ids = _encode(encoder, "\n" + piece)
        if piece_ids[: len(newline_ids)] == newline_ids:
            piece_ids = piece_ids[len(newline_ids) :]
        else:
            piece_ids = _encode(encoder, piece)
        encoded.extend(piece_ids)
    if truncation and max_length is not None:
        encoded = encoded[:max_length]
    return encoded


def unmark_prompt(prompt: str) -> str:
    """Remove internal provenance markers for ``tokenize=False`` callers."""
    return prompt.replace(_MARK_START, "").replace(_MARK_END, "")
