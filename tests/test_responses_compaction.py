from __future__ import annotations

import unittest
from pathlib import Path

from scripts.source_extract import load_functions

SOURCE = Path(__file__).resolve().parents[1] / (
    "adaptation/files/vllm/entrypoints/openai/responses/utils.py"
)


class InputValidationError(ValueError):
    def __init__(self, message, *, parameter=None):
        super().__init__(message)
        self.parameter = parameter


class ResponsesCompactionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the converter on Responses dictionaries without importing
        # the model runtime. The other item types are irrelevant to this path.
        typed_items = (
            "ResponseVideoInputMessage",
            "ResponseFunctionToolCall",
            "ResponseReasoningItem",
            "ResponseOutputMessage",
            "ResponseFunctionToolCallOutputItem",
        )
        functions = load_functions(
            SOURCE,
            (
                "_item_type",
                "_construct_message_from_response_item",
                "construct_chat_messages_with_tool_call",
                "construct_input_messages",
            ),
            dict.fromkeys(typed_items, type("UnusedItem", (), {}))
            | {"VLLMValidationError": InputValidationError},
        )
        cls.convert = staticmethod(functions["construct_input_messages"])

    def test_opaque_compaction_requests_plain_text_retry(self):
        checkpoint = {
            "type": "compaction",
            "id": "cmp_test",
            "encrypted_content": "opaque-checkpoint-fixture",
        }
        message = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Continue from the summary."}],
        }
        with self.assertRaises(InputValidationError) as caught:
            self.convert(request_input=[checkpoint, message])
        self.assertEqual(caught.exception.parameter, "input")
        self.assertIn("unsupported_input_item", str(caught.exception))
        self.assertNotIn(checkpoint["encrypted_content"], str(caught.exception))
        self.assertEqual(self.convert(request_input=[message]), [message])
