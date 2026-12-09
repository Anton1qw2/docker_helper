from collections import deque
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from doc_helper.config import Config
from doc_helper.dialog import Dialog
from doc_helper.documents import Documents
from doc_helper.web import create_app


class ScriptedModel:
    def __init__(self, *steps):
        self.steps = deque(steps)
        self.tool_names = set()

    def bind_tools(self, tools):
        self.tool_names = {tool.name for tool in tools}
        return self

    def invoke(self, messages):
        return self.steps.popleft()(messages)


def tool_call(name, call_id, **args):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "id": call_id, "args": args}],
    )


class DialogIntegrationTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        docs_dir = root / "docs"
        (docs_dir / "guides").mkdir(parents=True)
        (docs_dir / "guides" / "support.md").write_text(
            "# Support\n\nThe support desk closes at 17:00 UTC.\n",
            encoding="utf-8",
        )
        self.config = Config(docs_dir=docs_dir, data_dir=root / "data")

    @contextmanager
    def client_for(self, model):
        with closing(Dialog(self.config, Documents(self.config.docs_dir), model=model)) as dialog:
            app = create_app(config=self.config, dialog=dialog)
            app.config["TESTING"] = True
            yield app.test_client()

    def assert_tool_result(self, messages, call_id, expected):
        result = messages[-1]
        self.assertIsInstance(result, ToolMessage)
        self.assertEqual(result.tool_call_id, call_id)
        self.assertIn(expected, result.content)

    def test_document_answer_and_follow_up_survive_restart(self):
        question = "When does the support desk close?"
        answer = "The support desk closes at 17:00 UTC [1]."
        path = "guides/support.md"

        def list_documents(messages):
            self.assertIsInstance(messages[-1], HumanMessage)
            self.assertEqual(messages[-1].content, question)
            return tool_call("list_docs", "list", directory="guides")

        def search_documents(messages):
            self.assert_tool_result(messages, "list", path)
            return tool_call("search_docs", "search", query="support desk")

        def read_document(messages):
            self.assert_tool_result(messages, "search", path)
            return tool_call("read_doc", "read", path=path, start_line=3, line_count=1)

        def answer_question(messages):
            self.assert_tool_result(messages, "read", "The support desk closes at 17:00 UTC.")
            return AIMessage(content=answer)

        model = ScriptedModel(list_documents, search_documents, read_document, answer_question)
        with self.client_for(model) as client:
            response = client.post("/api/ask", json={"question": question})
            self.assertEqual(response.status_code, 200, response.get_json())
            turn = response.get_json()
            thread_id = turn["thread_id"]
            self.assertEqual(turn["answer"], answer)
            sources = turn["sources"]
            self.assertEqual(
                [(source["path"], source["start_line"], source["end_line"]) for source in sources],
                [(path, 3, 3)],
            )
            self.assertEqual(model.tool_names, {"list_docs", "list_sections", "search_docs", "read_doc"})
            self.assertFalse(model.steps)

        follow_up = "What is that in 12-hour time?"
        follow_up_answer = "5:00 PM UTC [1]."

        def find_evidence_for_follow_up(messages):
            human_messages = [message.content for message in messages if isinstance(message, HumanMessage)]
            ai_messages = [message.content for message in messages if isinstance(message, AIMessage)]
            self.assertEqual(human_messages, [question, follow_up])
            self.assertIn(answer, ai_messages)
            return tool_call("read_doc", "follow-up-read", path=path, start_line=3, line_count=1)

        def answer_follow_up(messages):
            self.assert_tool_result(messages, "follow-up-read", "17:00 UTC")
            return AIMessage(content=follow_up_answer)

        restarted_model = ScriptedModel(find_evidence_for_follow_up, answer_follow_up)
        restarted_client = self.enterContext(self.client_for(restarted_model))

        chats = restarted_client.get("/api/chats")
        self.assertEqual(chats.status_code, 200)
        self.assertEqual([chat["thread_id"] for chat in chats.get_json()["chats"]], [thread_id])

        history_url = f"/api/chats/{thread_id}"
        history = restarted_client.get(history_url)
        self.assertEqual(history.status_code, 200)
        first_turn = {"question": question, "answer": answer, "sources": sources}
        self.assertEqual(history.get_json()["turns"], [first_turn])

        response = restarted_client.post("/api/ask", json={"thread_id": thread_id, "question": follow_up})
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["thread_id"], thread_id)
        self.assertEqual(response.get_json()["answer"], follow_up_answer)
        self.assertEqual(response.get_json()["sources"], sources)
        self.assertFalse(restarted_model.steps)

        history = restarted_client.get(history_url)
        self.assertEqual(history.status_code, 200)
        first, second = history.get_json()["turns"]
        self.assertEqual(first, first_turn)
        self.assertEqual(second["question"], follow_up)
        self.assertEqual(second["answer"], follow_up_answer)

    def test_uses_external_reference_to_find_and_cite_local_passage(self):
        path = "proxy.md"
        url = "https://example.invalid/certificates"
        (self.config.docs_dir / path).write_text(
            "# Proxy setup\n"
            f"For HTTPS prerequisites, see [certificate policy]({url}).\n"
            "## Trust policy\n"
            f"Reference: {url}\n"
            "Install the local CA before enabling HTTPS.\n",
            encoding="utf-8",
        )

        def find_url(messages):
            self.assert_tool_result(messages, "find", url)
            return tool_call("search_docs", "references", query=url, mode="sections", path=path)

        def read_policy(messages):
            self.assert_tool_result(messages, "references", "Trust policy")
            return tool_call("read_doc", "policy", path=path, start_line=3, line_count=3)

        def answer(messages):
            self.assert_tool_result(messages, "policy", "Install the local CA")
            return AIMessage(content="Install the local CA before enabling HTTPS [1].")

        model = ScriptedModel(
            lambda messages: tool_call("search_docs", "find", query="proxy setup", mode="sections"),
            find_url, read_policy, answer,
        )
        client = self.enterContext(self.client_for(model))
        response = client.post("/api/ask", json={"question": "What do I need for HTTPS on the proxy?"})
        self.assertEqual(response.status_code, 200, response.get_json())
        data = response.get_json()
        self.assertEqual(data["answer"], "Install the local CA before enabling HTTPS [1].")
        self.assertEqual([(source["path"], source["start_line"]) for source in data["sources"]], [(path, 3)])
        self.assertFalse(model.steps)

    def test_provider_failure_does_not_duplicate_a_retried_turn(self):
        initial_question = "When does support close?"
        retry_question = "Where is the closing time documented?"
        path = "guides/support.md"

        def read_for_initial_question(messages):
            self.assertEqual(messages[-1].content, initial_question)
            return tool_call("read_doc", "initial-read", path=path, start_line=3, line_count=1)

        def answer_initial_question(messages):
            self.assert_tool_result(messages, "initial-read", "17:00 UTC")
            return AIMessage(content="Support closes at 17:00 UTC [1].")

        def fail_after_reading(messages):
            self.assert_tool_result(messages, "failed-read", "17:00 UTC")
            raise ConnectionError("Provider unavailable")

        def read_for_retry(messages):
            human_messages = [message.content for message in messages if isinstance(message, HumanMessage)]
            self.assertEqual(human_messages, [initial_question, retry_question])
            self.assertFalse(any(isinstance(message, ToolMessage) for message in messages))
            return tool_call("read_doc", "retry-read", path=path, start_line=3, line_count=1)

        def answer_retry(messages):
            self.assert_tool_result(messages, "retry-read", "17:00 UTC")
            return AIMessage(content="The support guide records the closing time [1].")

        model = ScriptedModel(
            read_for_initial_question,
            answer_initial_question,
            lambda messages: tool_call("read_doc", "failed-read", path=path),
            fail_after_reading,
            read_for_retry,
            answer_retry,
        )
        client = self.enterContext(self.client_for(model))

        response = client.post("/api/ask", json={"question": initial_question})
        self.assertEqual(response.status_code, 200, response.get_json())
        thread_id = response.get_json()["thread_id"]
        retry_request = {"thread_id": thread_id, "question": retry_question}
        history_url = f"/api/chats/{thread_id}"

        failed = client.post("/api/ask", json=retry_request)
        self.assertEqual(failed.status_code, 502, failed.get_json())
        self.assertTrue(failed.get_json()["error"])
        self.assertEqual(
            [turn["question"] for turn in client.get(history_url).get_json()["turns"]],
            [initial_question],
        )

        retried = client.post("/api/ask", json=retry_request)
        self.assertEqual(retried.status_code, 200, retried.get_json())
        self.assertEqual(retried.get_json()["thread_id"], thread_id)
        self.assertEqual(retried.get_json()["sources"], response.get_json()["sources"])
        self.assertEqual(
            [turn["question"] for turn in client.get(history_url).get_json()["turns"]],
            [initial_question, retry_question],
        )
        self.assertFalse(model.steps)

    def test_search_result_without_a_read_cannot_support_an_answer(self):
        question = "Когда закрывается служба поддержки?"
        invented_answer = "Служба поддержки закрывается в 22:00 UTC [1]."

        def search_on_evidence_retry(messages):
            self.assertIsInstance(messages[-1], HumanMessage)
            self.assertIn("read_doc", messages[-1].content)
            return tool_call("search_docs", "search-without-read", query="support desk")

        def answer_without_reading(messages):
            self.assert_tool_result(messages, "search-without-read", "guides/support.md")
            return AIMessage(content=invented_answer)

        model = ScriptedModel(
            lambda messages: AIMessage(content=invented_answer),
            search_on_evidence_retry,
            answer_without_reading,
        )
        client = self.enterContext(self.client_for(model))

        response = client.post("/api/ask", json={"question": question})
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertIn("недостаточно сведений", result["answer"])
        self.assertNotIn("22:00 UTC", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertFalse(model.steps)


if __name__ == "__main__":
    unittest.main()
