import unittest
from types import SimpleNamespace
from uuid import uuid4

from doc_helper.dialog import DialogError, ThreadNotFound
from doc_helper.web import MAX_QUESTION_LENGTH, MAX_REQUEST_SIZE, create_app


class FakeDialog:
    def __init__(self):
        self.thread_id = str(uuid4())
        self.calls = []
        self.failure = None

    def chats(self):
        return [{"thread_id": self.thread_id}]

    def history(self, thread_id):
        self.calls.append(("history", thread_id))
        if thread_id != self.thread_id:
            return []
        return [{"role": "user", "content": "What is in this folder?"}]

    def ask(self, question, thread_id):
        self.calls.append(("ask", question, thread_id))
        if self.failure:
            raise self.failure
        if thread_id is not None and thread_id != self.thread_id:
            raise ThreadNotFound(thread_id)
        return {"thread_id": thread_id or self.thread_id, "answer": "A guide.", "sources": []}


class WebTests(unittest.TestCase):
    def setUp(self):
        self.dialog = FakeDialog()
        config = SimpleNamespace(provider="openai", model="example-model", configured=False)
        app = create_app(config=config, dialog=self.dialog)
        app.testing = True
        self.client = app.test_client()

    def test_chats_and_history(self):
        response = self.client.get("/api/chats")
        self.assertEqual(response.get_json(), {"chats": [{"thread_id": self.dialog.thread_id}]})
        self.assertTrue(response.cache_control.no_store)

        response = self.client.get(f"/api/chats/{self.dialog.thread_id.upper()}")
        self.assertEqual(response.get_json(), {
            "turns": [{"role": "user", "content": "What is in this folder?"}],
        })
        self.assertEqual(self.dialog.calls, [("history", self.dialog.thread_id)])

    def test_missing_thread(self):
        missing_id = str(uuid4())
        response = self.client.get(f"/api/chats/{missing_id}")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json(), {"error": "Чат не найден."})

        response = self.client.post("/api/ask", json={"question": "Hi", "thread_id": missing_id})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json(), {"error": "Чат не найден."})

    def test_status(self):
        self.assertEqual(self.client.get("/api/status").get_json(), {
            "provider": "openai",
            "model": "example-model",
            "configured": False,
        })

    def test_ask_creates_and_continues_thread(self):
        response = self.client.post("/api/ask", json={"question": " What is in this folder? "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {
            "thread_id": self.dialog.thread_id,
            "answer": "A guide.",
            "sources": [],
        })
        self.assertEqual(self.dialog.calls[-1], ("ask", "What is in this folder?", None))

        response = self.client.post(
            "/api/ask",
            json={"question": "Which guide?", "thread_id": self.dialog.thread_id},
            headers={"Origin": "http://localhost"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.dialog.calls[-1], ("ask", "Which guide?", self.dialog.thread_id))

    def test_invalid_thread_ids_do_not_reach_dialog(self):
        response = self.client.get("/api/chats/not-a-uuid")
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/ask", json={"question": "Hi", "thread_id": 1})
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
