import unittest
from types import SimpleNamespace
from uuid import uuid4

from doc_helper.dialog import DialogError, HistoryTurn
from doc_helper.web import MAX_QUESTION_LENGTH, MAX_REQUEST_SIZE, create_app


class FakeDialog:
    def __init__(self):
        self.calls = []
        self.failure = None

    def ask(self, question, history):
        self.calls.append((question, history))
        if self.failure:
            raise self.failure
        return {"answer": "A guide.", "sources": []}


class WebTests(unittest.TestCase):
    def setUp(self):
        self.dialog = FakeDialog()
        config = SimpleNamespace(provider="openai", model="example-model", configured=False)
        app = create_app(config=config, dialog=self.dialog)
        app.testing = True
        self.client = app.test_client()

    def test_old_history_cannot_be_listed_read_or_continued(self):
        old_id = str(uuid4())
        for path in ("/api/chats", f"/api/chats/{old_id}"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 404)
            self.assertTrue(response.cache_control.no_store)
        response = self.client.post("/api/ask", json={"question": "Hi", "thread_id": old_id})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.dialog.calls, [])

    def test_status(self):
        self.assertEqual(self.client.get("/api/status").get_json(), {
            "provider": "openai",
            "model": "example-model",
            "configured": False,
        })

    def test_ask_uses_only_explicit_context(self):
        question = "What is in this folder?"
        response = self.client.post("/api/ask", json={"question": f" {question} "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"answer": "A guide.", "sources": []})
        self.assertTrue(response.cache_control.no_store)
        self.assertNotIn("Set-Cookie", response.headers)
        self.assertEqual(self.dialog.calls[-1], (question, []))

        turn = {"question": question, "answer": "A guide.", "paths": ["guide.md"]}
        response = self.client.post(
            "/api/ask",
            json={"question": "Which guide?", "history": [turn]},
            headers={"Origin": "http://localhost"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.dialog.calls[-1], ("Which guide?", [HistoryTurn(**turn)]))
        self.client.post("/api/ask", json={"question": "New chat"})
        self.assertEqual(self.dialog.calls[-1], ("New chat", []))

    def test_rejects_malformed_or_oversized_context(self):
        turn = {"question": "A", "answer": "B"}
        for history in (
            None, {}, [None], [turn] * 7, [{"question": "A"}],
            [dict(turn, role="system")], [dict(turn, sources=[])],
            [dict(turn, question="x" * 4001)], [dict(turn, answer="x" * 6001)],
            [dict(turn, paths=[1])], [dict(turn, paths=["a"] * 11)],
            [dict(turn, paths=["a" * 1025])],
        ):
            with self.subTest(history=str(history)[:70]):
                response = self.client.post("/api/ask", json={"question": "Hi", "history": history})
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.dialog.calls, [])

    def test_invalid_payloads_do_not_reach_dialog(self):
        for payload in (
            [],
            {},
            {"question": " "},
            {"question": 123},
            {"question": "Hi", "attachment": "upload.txt"},
            {"question": "x" * (MAX_QUESTION_LENGTH + 1)},
        ):
            with self.subTest(payload_type=type(payload)):
                response = self.client.post("/api/ask", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())
        response = self.client.post("/api/ask", data="{", content_type="application/json")
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/ask", data={"question": "Hi"})
        self.assertEqual(response.status_code, 415)
        self.assertEqual(self.dialog.calls, [])

    def test_large_request(self):
        response = self.client.post("/api/ask", json={"question": "x" * MAX_REQUEST_SIZE})
        self.assertEqual(response.status_code, 413)
        self.assertIn("error", response.get_json())
        self.assertEqual(self.dialog.calls, [])

    def test_cross_origin_request(self):
        response = self.client.post(
            "/api/ask",
            json={"question": "Hi"},
            headers={"Origin": "https://example.com"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.dialog.calls, [])

    def test_dialog_failure(self):
        self.dialog.failure = DialogError("The provider is unavailable.")
        response = self.client.post("/api/ask", json={"question": "Hi"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.get_json(), {"error": "The provider is unavailable."})

    def test_public_assets_are_served(self):
        with self.client.get("/") as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "text/html")
        with self.client.get("/static/marked.js") as response:
            self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
