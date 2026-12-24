from collections import deque
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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
        self.config = Config(docs_dir=docs_dir)

    def client_for(self, model):
        dialog = Dialog(self.config, Documents(self.config.docs_dir), model=model)
        app = create_app(config=self.config, dialog=dialog)
        app.config["TESTING"] = True
        return app.test_client()

    def assert_tool_result(self, messages, call_id, expected):
        result = messages[-1]
        self.assertIsInstance(result, ToolMessage)
        self.assertEqual(result.tool_call_id, call_id)
        self.assertIn(expected, result.content)

    def test_assistant_name_from_env_for_page_and_model(self):
        root = self.config.docs_dir.parent
        (root / ".env").write_text(
            'ASSISTANT_NAME="Справочник & <Тест>"\nAPI_KEY=private-key\n', encoding="utf-8-sig"
        )
        with patch("doc_helper.config.PROJECT_ROOT", root), patch.dict(os.environ, clear=True):
            self.config = replace(Config.from_env(), docs_dir=self.config.docs_dir)

        def read_document(messages):
            self.assertIn('You are "Справочник & <Тест>"', messages[0].content)
            self.assertNotIn("private-key", messages[0].content)
            return tool_call("read_doc", "read", path="guides/support.md", start_line=3, line_count=1)

        model = ScriptedModel(read_document, lambda messages: AIMessage(content="17:00 UTC"))
        with self.client_for(model) as client:
            page = client.get("/").get_data(as_text=True)
            escaped = "Справочник &amp; &lt;Тест&gt;"
            self.assertIn(f"<title>{escaped}</title>", page)
            self.assertIn(f'<span id="assistant-name">{escaped}</span>', page)
            self.assertIn(f"<p>{escaped} найдёт", page)
            self.assertNotIn("private-key", page)
            response = client.post("/api/ask", json={"question": "When does support close?"})
            self.assertEqual(response.status_code, 200, response.get_json())
            self.assertFalse(model.steps)

    def test_assistant_name_default_and_environment_override(self):
        root = self.config.docs_dir.parent
        with patch("doc_helper.config.PROJECT_ROOT", root), patch.dict(os.environ, clear=True):
            self.assertEqual(Config.from_env().assistant_name, "Doc_helper")
            (root / ".env").write_text('ASSISTANT_NAME="  "\n', encoding="utf-8")
            self.assertEqual(Config.from_env().assistant_name, "Doc_helper")
            (root / ".env").write_text("ASSISTANT_NAME=Local\n", encoding="utf-8")
            os.environ["ASSISTANT_NAME"] = " Server "
            self.assertEqual(Config.from_env().assistant_name, "Server")

    def test_follow_up_uses_context_from_client(self):
        question = "When does the support desk close?"
        answer = "The support desk closes at 17:00 UTC."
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
            self.assertNotIn("source_number", messages[-1].content)
            return AIMessage(content=answer)

        model = ScriptedModel(list_documents, search_documents, read_document, answer_question)
        with self.client_for(model) as client:
            response = client.post("/api/ask", json={"question": question})
            self.assertEqual(response.status_code, 200, response.get_json())
            turn = response.get_json()
            self.assertEqual(turn, {"answer": answer, "sources": []})
            self.assertEqual(model.tool_names, {"list_docs", "list_sections", "search_docs", "read_doc"})
            self.assertFalse(model.steps)

        follow_up = "What is that in 12-hour time?"
        follow_up_answer = "5:00 PM UTC."

        def find_evidence_for_follow_up(messages):
            human_messages = [message.content for message in messages if isinstance(message, HumanMessage)]
            ai_messages = [message.content for message in messages if isinstance(message, AIMessage)]
            self.assertEqual(human_messages, [question, follow_up])
            self.assertEqual(ai_messages, [answer])
            self.assertNotIn(path, messages[0].content)
            return tool_call("read_doc", "follow-up-read", path=path, start_line=3, line_count=1)

        def answer_follow_up(messages):
            self.assert_tool_result(messages, "follow-up-read", "17:00 UTC")
            return AIMessage(content=follow_up_answer)

        next_model = ScriptedModel(find_evidence_for_follow_up, answer_follow_up)
        client = self.client_for(next_model)
        history = [{"question": question, "answer": answer}]
        response = client.post("/api/ask", json={"history": history, "question": follow_up})
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json(), {"answer": follow_up_answer, "sources": []})
        self.assertFalse(next_model.steps)

    def test_strips_source_block_and_citations_but_preserves_markdown(self):
        path = "guides/support.md"
        answer = "До 17:00 [1]. Используйте `items[1]` и [ссылку](https://example.org)."
        model = ScriptedModel(
            lambda messages: tool_call("read_doc", "read", path=path),
            lambda messages: AIMessage(content=answer + "\n\n**Источники:**\n- [1] `guides/support.md`, строка 3"),
        )
        response = self.client_for(model).post("/api/ask", json={"question": "Когда?"})
        self.assertEqual(response.get_json(), {
            "answer": "До 17:00. Используйте `items[1]` и [ссылку](https://example.org).",
            "sources": [],
        })

    def test_removes_inline_source_without_changing_example_code(self):
        path = "guides/support.md"
        code = "\n\n```python\nitems = [1]\n```"
        model = ScriptedModel(
            lambda messages: tool_call("read_doc", "read", path=path),
            lambda messages: AIMessage(content="До 17:00 (`guides/support.md`, строка 3)." + code),
        )
        response = self.client_for(model).post("/api/ask", json={"question": "Когда?"})
        self.assertEqual(response.get_json(), {"answer": "До 17:00." + code, "sources": []})

    def test_clients_and_new_chats_do_not_share_context(self):
        def read_document(messages):
            return tool_call("read_doc", "read", path="guides/support.md")

        def check_fresh_chat(messages):
            self.assertEqual(len(messages), 2)
            self.assertNotIn("private", messages[0].content)
            self.assertEqual(messages[1].content, "Fresh question")
            return read_document(messages)

        def answer(messages):
            return AIMessage(content="Support closes at 17:00 UTC [1].")

        model = ScriptedModel(read_document, answer, check_fresh_chat, answer, check_fresh_chat, answer)
        first = self.client_for(model)
        other = first.application.test_client()
        previous = {"question": "private", "answer": "private", "paths": ["private.md"]}
        response = first.post("/api/ask", json={"question": "private question", "history": [previous]})
        self.assertEqual(response.status_code, 200)
        for client in (other, first):
            response = client.post("/api/ask", json={"question": "Fresh question"})
            self.assertEqual(response.status_code, 200, response.get_json())
            self.assertEqual(client.get("/api/chats").status_code, 404)
        self.assertFalse(model.steps)

    def test_uses_external_reference_without_exposing_local_passage(self):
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
        client = self.client_for(model)
        response = client.post("/api/ask", json={"question": "What do I need for HTTPS on the proxy?"})
        self.assertEqual(response.status_code, 200, response.get_json())
        data = response.get_json()
        self.assertEqual(data, {"answer": "Install the local CA before enabling HTTPS.", "sources": []})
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
        client = self.client_for(model)

        response = client.post("/api/ask", json={"question": initial_question})
        self.assertEqual(response.status_code, 200, response.get_json())
        retry_request = {
            "history": [{"question": initial_question, "answer": response.get_json()["answer"]}],
            "question": retry_question,
        }
        failed = client.post("/api/ask", json=retry_request)
        self.assertEqual(failed.status_code, 502, failed.get_json())
        self.assertTrue(failed.get_json()["error"])

        retried = client.post("/api/ask", json=retry_request)
        self.assertEqual(retried.status_code, 200, retried.get_json())
        self.assertEqual(retried.get_json(), {"answer": "The support guide records the closing time.", "sources": []})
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
        client = self.client_for(model)

        response = client.post("/api/ask", json={"question": question})
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertIn("недостаточно сведений", result["answer"])
        self.assertNotIn("22:00 UTC", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertFalse(model.steps)


if __name__ == "__main__":
    unittest.main()
