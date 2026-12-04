from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTATION = ROOT / "adaptation"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


control_tokens = load(
    "control_tokens", ADAPTATION / "files/vllm/tokenizers/control_tokens.py"
)
encoder = load(
    "deepseek_v41_encoding",
    ADAPTATION / "files/vllm/tokenizers/deepseek_v41_encoding.py",
)
video_prompt = load(
    "video_prompt", ADAPTATION / "files/vllm/tokenizers/video_prompt.py"
)


def load_normalizer():
    from scripts.source_extract import load_function

    return load_function(
        ADAPTATION / "files/vllm/tokenizers/deepseek_v41.py",
        "_normalize_messages",
        {
            "copy": copy,
            "Any": object,
            "ChatCompletionMessageParam": dict,
            "IMAGE_PLACEHOLDER": encoder.IMAGE_PLACEHOLDER,
            "render_video_prompt": video_prompt.render_video_prompt,
        },
        annotations=False,
        filename="tokenizer_wrapper.py",
    )


class FakeTokenizer:
    def __init__(self):
        self.vocab = {
            encoder.IMAGE_PLACEHOLDER: 10,
            "<｜User｜>": 11,
            "<think>": 12,
        }

    def get_added_vocab(self):
        return self.vocab.copy()

    def encode(self, text, add_special_tokens=False):
        ids = []
        index = 0
        tokens = sorted(self.vocab, key=len, reverse=True)
        while index < len(text):
            token = next((token for token in tokens if text.startswith(token, index)), None)
            if token is not None:
                ids.append(self.vocab[token])
                index += len(token)
            else:
                ids.append(ord(text[index]))
                index += 1
        return ids


class FakeOrdinaryTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [1000 + ord(char) for char in text]


class ControlTokenTests(unittest.TestCase):
    def test_literal_control_tokens_are_marked_and_encoded_as_ordinary_text(self):
        tokenizer = FakeTokenizer()
        ordinary = FakeOrdinaryTokenizer()
        value = {
            "role": "user",
            "content": "quote <｜deepseek_image｜> and <｜User｜>",
        }

        marked = control_tokens.mark_chat_control_tokens(tokenizer, value)
        self.assertIn("\ue000<｜deepseek_image｜>\ue001", marked["content"])
        self.assertIn("\ue000<｜User｜>\ue001", marked["content"])
        self.assertEqual(value["content"], "quote <｜deepseek_image｜> and <｜User｜>")

        prompt = "<｜User｜>" + marked["content"]
        encoded = control_tokens.encode_marked_prompt(tokenizer, ordinary, prompt)

        self.assertEqual(encoded[0], tokenizer.vocab["<｜User｜>"])
        self.assertNotIn(tokenizer.vocab[encoder.IMAGE_PLACEHOLDER], encoded)
        self.assertEqual(encoded.count(tokenizer.vocab["<｜User｜>"]), 1)
        self.assertTrue(any(token >= 1000 for token in encoded))
        self.assertEqual(
            control_tokens.unmark_prompt(prompt),
            "<｜User｜>" + value["content"],
        )

    def test_structured_image_remains_a_trusted_placeholder(self):
        tokenizer = FakeTokenizer()
        normalize = load_normalizer()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Discuss <｜deepseek_image｜>."},
                    {"type": "input_image", "image_url": "data:image/png;base64,abc"},
                ],
            }
        ]

        marked = control_tokens.mark_chat_control_tokens(tokenizer, messages)
        normalized = normalize(marked)
        content = normalized[0]["content"]

        self.assertIn("\ue000<｜deepseek_image｜>\ue001", content)
        self.assertTrue(content.endswith("\n\n<｜deepseek_image｜>"))


if __name__ == "__main__":
    unittest.main()
