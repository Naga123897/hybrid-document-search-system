"""Unit tests for Gemini retry handling and embedding validation.

These tests use mocks. They do not send requests to the live Gemini API.
Run from the project folder with:
    python -m unittest -v test_gemini_errors.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from google.genai import errors

import gemini_embeddings as gemini


def valid_response():
    return SimpleNamespace(
        embeddings=[
            SimpleNamespace(values=[0.125] * gemini.EMBEDDING_DIMENSIONS)
        ]
    )


def api_error(code):
    return errors.APIError(
        code,
        {"error": {"message": f"Simulated API error {code}"}},
    )


class GeminiEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.embed_mock = Mock(return_value=valid_response())
        self.fake_client = SimpleNamespace(
            models=SimpleNamespace(embed_content=self.embed_mock)
        )
        self.client_patch = patch.object(gemini, "gemini_client", self.fake_client)
        self.client_patch.start()
        self.sleep_patch = patch.object(gemini.time, "sleep")
        self.sleep_mock = self.sleep_patch.start()

    def tearDown(self):
        self.sleep_patch.stop()
        self.client_patch.stop()

    def test_valid_embedding_returns_768_floats(self):
        result = gemini.generate_embedding("test")
        self.assertEqual(len(result), 768)
        self.assertTrue(all(isinstance(value, float) for value in result))
        self.embed_mock.assert_called_once()

    def test_empty_response_is_rejected(self):
        self.embed_mock.return_value = SimpleNamespace(embeddings=[])
        with self.assertRaisesRegex(ValueError, "empty embedding response"):
            gemini.generate_embedding("test")

    def test_missing_embeddings_is_rejected(self):
        self.embed_mock.return_value = SimpleNamespace(embeddings=None)
        with self.assertRaisesRegex(ValueError, "empty embedding response"):
            gemini.generate_embedding("test")

    def test_missing_values_field_is_rejected(self):
        self.embed_mock.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace()]
        )
        with self.assertRaisesRegex(ValueError, "empty embedding vector"):
            gemini.generate_embedding("test")

    def test_malformed_vector_type_is_rejected(self):
        self.embed_mock.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=123)]
        )
        with self.assertRaisesRegex(ValueError, "malformed embedding vector"):
            gemini.generate_embedding("test")

    def test_empty_vector_is_rejected(self):
        self.embed_mock.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[])]
        )
        with self.assertRaisesRegex(ValueError, "empty embedding vector"):
            gemini.generate_embedding("test")

    def test_wrong_dimensions_are_rejected(self):
        self.embed_mock.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1] * 767)]
        )
        with self.assertRaisesRegex(ValueError, "Expected 768"):
            gemini.generate_embedding("test")

    def test_nan_and_infinity_are_rejected(self):
        for invalid_value in (float("nan"), float("inf"), float("-inf")):
            values = [0.1] * 768
            values[0] = invalid_value
            self.embed_mock.return_value = SimpleNamespace(
                embeddings=[SimpleNamespace(values=values)]
            )
            with self.subTest(value=invalid_value):
                with self.assertRaisesRegex(ValueError, "invalid numerical"):
                    gemini.generate_embedding("test")

    def test_non_numeric_value_is_rejected(self):
        values = [0.1] * 768
        values[0] = "not-a-number"
        self.embed_mock.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=values)]
        )
        with self.assertRaisesRegex(ValueError, "non-numeric"):
            gemini.generate_embedding("test")

    def test_401_is_not_retried(self):
        self.embed_mock.side_effect = api_error(401)
        with self.assertRaisesRegex(RuntimeError, "authentication failed"):
            gemini.generate_embedding("test")
        self.assertEqual(self.embed_mock.call_count, 1)
        self.sleep_mock.assert_not_called()

    def test_403_is_not_retried(self):
        self.embed_mock.side_effect = api_error(403)
        with self.assertRaisesRegex(RuntimeError, "permission denied"):
            gemini.generate_embedding("test")
        self.assertEqual(self.embed_mock.call_count, 1)
        self.sleep_mock.assert_not_called()

    def test_429_then_success_retries_once(self):
        self.embed_mock.side_effect = [api_error(429), valid_response()]
        result = gemini.generate_embedding("test")
        self.assertEqual(len(result), 768)
        self.assertEqual(self.embed_mock.call_count, 2)
        self.sleep_mock.assert_called_once_with(1.0)

    def test_server_error_retries_and_stops_after_three_attempts(self):
        self.embed_mock.side_effect = [api_error(503), api_error(503), api_error(503)]
        with self.assertRaisesRegex(RuntimeError, "server error"):
            gemini.generate_embedding("test")
        self.assertEqual(self.embed_mock.call_count, 3)
        self.assertEqual(self.sleep_mock.call_count, 2)

    def test_timeout_then_success_retries_once(self):
        self.embed_mock.side_effect = [
            httpx.ReadTimeout("simulated timeout"),
            valid_response(),
        ]
        result = gemini.generate_embedding("test")
        self.assertEqual(len(result), 768)
        self.assertEqual(self.embed_mock.call_count, 2)
        self.sleep_mock.assert_called_once_with(1.0)

    def test_connection_error_retries_and_stops_after_three_attempts(self):
        self.embed_mock.side_effect = httpx.ConnectError("simulated connection failure")
        with self.assertRaisesRegex(RuntimeError, "connection error"):
            gemini.generate_embedding("test")
        self.assertEqual(self.embed_mock.call_count, 3)
        self.assertEqual(self.sleep_mock.call_count, 2)

    def test_408_is_retried(self):
        self.embed_mock.side_effect = [api_error(408), valid_response()]
        gemini.generate_embedding("test")
        self.assertEqual(self.embed_mock.call_count, 2)

    def test_retry_delays_are_bounded(self):
        self.assertEqual(gemini._retry_delay(1), 1.0)
        self.assertEqual(gemini._retry_delay(2), 2.0)
        self.assertEqual(gemini._retry_delay(3), 4.0)
        self.assertEqual(gemini._retry_delay(10), 4.0)


if __name__ == "__main__":
    unittest.main()
