import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Lock
from typing import TypedDict
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from .config import Config


_MAX_QUESTION_LENGTH = 16_000
_MAX_TOOL_ROUNDS = 4
_MAX_TOOL_CALLS = 10
_HISTORY_TURNS = 6
_THREAD_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_CITATION = re.compile(r"\[([1-9][0-9]{0,2})\](?!\()")
_INSUFFICIENT_EVIDENCE = "В документации недостаточно сведений, чтобы ответить на этот вопрос."

_SYSTEM_PROMPT = json.loads(
    Path(__file__).with_name("system_prompt.json").read_text(encoding="utf-8")
)["system_prompt"]


class DialogError(RuntimeError):
    """The current turn could not produce an answer."""


class ThreadNotFound(KeyError):
    """The requested chat has no completed turns."""


class Source(TypedDict):
    path: str
    start_line: int
    end_line: int
    excerpt: str


class Turn(TypedDict):
    question: str
    answer: str
    sources: list[Source]


class _State(TypedDict, total=False):
    question: str
    turns: list[Turn]
    messages: list[BaseMessage]
    sources: list[Source]
    tool_rounds: int
    tool_calls: int
    evidence_retry: bool


class Dialog:
    """Answer documentation questions and persist each chat in LangGraph's SQLite saver."""

    def __init__(self, config: Config, documents, model=None):
        self.config = config
        self._model = model
        self._model_with_tools = None
        self._model_lock = Lock()
        self._thread_locks = [Lock() for _ in range(64)]
        tools = [
            StructuredTool.from_function(
                func=documents.list_docs,
                name="list_docs",
                description="List folders and documentation files in a relative directory.",
            ),
            StructuredTool.from_function(
                func=documents.search_docs,
                name="search_docs",
                description=(
                    "Find ranked local Markdown sections or exact substrings. Use mode='sections' for "
                    "keywords or a full HTTP(S) URL, mode='exact' for commands or identifiers. "
                    "Use path to restrict search to one document. Section results may include external references."
                ),
            ),
            StructuredTool.from_function(
                func=documents.list_sections,
                name="list_sections",
                description="List the headings and line ranges of a Markdown file, with pagination.",
            ),
            StructuredTool.from_function(
                func=documents.read_doc,
                name="read_doc",
                description="Read numbered lines from a project-relative documentation file.",
            ),
        ]
        self._tools = {tool.name: tool for tool in tools}

        config.data_dir.mkdir(parents=True, exist_ok=True)
        self._database_path = config.data_dir / "chats.sqlite3"
        self._connection = sqlite3.connect(
            self._database_path, timeout=10, check_same_thread=False
        )
        self._saver = SqliteSaver(self._connection)
        self._saver.setup()

        graph = StateGraph(_State)
        graph.add_node("prepare", self._prepare)
        graph.add_node("respond", self._respond)
        graph.add_node("read_documents", self._read_documents)
        graph.add_node("request_evidence", self._request_evidence)
        graph.add_node("complete_turn", self._complete_turn)
        graph.add_edge(START, "prepare")
        graph.add_edge("prepare", "respond")
        graph.add_conditional_edges(
            "respond", self._next_node,
            {
                "read_documents": "read_documents",
                "request_evidence": "request_evidence",
                "complete_turn": "complete_turn",
            },
        )
        graph.add_edge("read_documents", "respond")
        graph.add_edge("request_evidence", "respond")
        graph.add_edge("complete_turn", END)
        self._graph = graph.compile(checkpointer=self._saver)

    def close(self) -> None:
        self._connection.close()

    @staticmethod
    def _thread_config(thread_id: str) -> dict:
        if not isinstance(thread_id, str) or not _THREAD_ID.fullmatch(thread_id):
            raise ValueError("Недопустимый идентификатор чата.")
        return {"configurable": {"thread_id": thread_id}}

    def ask(self, question: str, thread_id: str | None = None) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Введите вопрос.")
        question = question.strip()
        if len(question) > _MAX_QUESTION_LENGTH:
            raise ValueError(f"Длина вопроса не должна превышать {_MAX_QUESTION_LENGTH} символов.")
        new_thread = thread_id is None
        if new_thread:
            thread_id = str(uuid4())
        config = self._thread_config(thread_id)
        lock = self._thread_locks[hash(thread_id) % len(self._thread_locks)]
        with lock:
            if not new_thread and not self.history(thread_id):
                raise ThreadNotFound(thread_id)
            state = self._graph.invoke({"question": question}, config)
        turn = state["turns"][-1]
        return {"thread_id": thread_id, "answer": turn["answer"], "sources": turn["sources"]}

    def history(self, thread_id: str) -> list[Turn]:
        state = self._graph.get_state(self._thread_config(thread_id))
        return state.values.get("turns", [])

    def chats(self) -> list[dict]:
        chats = []
        # Select one ID per thread from the SQLite saver's index, without reading checkpoint blobs.
        with closing(sqlite3.connect(self._database_path, timeout=10)) as connection:
            thread_ids = connection.execute(
                "SELECT thread_id FROM checkpoints WHERE checkpoint_ns = '' "
                "GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
            ).fetchall()
        for (thread_id,) in thread_ids:
            turns = self.history(thread_id)
            if turns:
                title = " ".join(turns[0]["question"].split())
                if len(title) > 80:
                    title = title[:79].rstrip() + "…"
                chats.append({"thread_id": thread_id, "title": title})
        return chats

    def _get_model(self, allow_tools: bool):
        with self._model_lock:
            if self._model is None:
                if not self.config.configured:
                    raise DialogError("Настройте поставщика модели и ключ API, прежде чем задавать вопросы.")
                from langchain_openai import ChatOpenAI

                self._model = ChatOpenAI(
                    model=self.config.model,
                    base_url=self.config.base_url,
                    api_key=self.config.api_key or "local",
                    timeout=30,
                    max_retries=0,
                    max_tokens=2500,
                    use_responses_api=False,
                )
            if not allow_tools:
                return self._model
            if self._model_with_tools is None:
                self._model_with_tools = self._model.bind_tools(list(self._tools.values()))
            return self._model_with_tools

    @staticmethod
    def _prepare(state: _State) -> _State:
        return {"messages": [], "sources": [], "tool_rounds": 0, "tool_calls": 0, "evidence_retry": False}

    @staticmethod
    def _can_use_tools(state: _State) -> bool:
        return state["tool_rounds"] < _MAX_TOOL_ROUNDS and state["tool_calls"] < _MAX_TOOL_CALLS

    def _respond(self, state: _State) -> _State:
        allow_tools = self._can_use_tools(state)
        recent_turns = state.get("turns", [])[-_HISTORY_TURNS:]
        recent_paths = dict.fromkeys(source["path"] for turn in recent_turns for source in turn["sources"])
        instructions = _SYSTEM_PROMPT
        if recent_paths:
            instructions += "\nPreviously consulted paths for follow-up questions: " + json.dumps(
                list(recent_paths)[-12:], ensure_ascii=False
            )
        messages = [SystemMessage(content=instructions)]
        for turn in recent_turns:
            messages.extend(
                [HumanMessage(content=turn["question"][:4000]), AIMessage(content=turn["answer"][:6000])]
            )
        messages.append(HumanMessage(content=state["question"]))
        messages.extend(state["messages"])
        if not allow_tools:
            messages.append(HumanMessage(content="Use the passages already retrieved to give your final answer."))
        reply = self._invoke_model(messages, allow_tools)

        remaining_calls = _MAX_TOOL_CALLS - state["tool_calls"]
        if allow_tools and len(reply.tool_calls) > remaining_calls:
            messages.append(HumanMessage(content=(
                f"The previous tool request exceeded the remaining budget of {remaining_calls} calls. "
                "Use the passages already retrieved to give your final answer."
            )))
            reply = self._invoke_model(messages, allow_tools=False)
            return {"messages": [*state["messages"], reply], "tool_calls": _MAX_TOOL_CALLS}
        return {"messages": [*state["messages"], reply]}

    def _invoke_model(self, messages: list[BaseMessage], allow_tools: bool) -> AIMessage:
        try:
            reply = self._get_model(allow_tools).invoke(messages)
        except DialogError:
            raise
        except Exception as error:
            raise DialogError("Не удалось получить ответ от модели. Проверьте настройки или повторите запрос.") from error

        if not isinstance(reply, AIMessage):
            raise DialogError("Модель вернула ответ в неподдерживаемом формате.")
        if reply.tool_calls and not allow_tools:
            raise DialogError("Модель не сформировала ответ в пределах лимита обращений к документам.")
        if reply.invalid_tool_calls and (reply.tool_calls or not self._answer_text(reply)):
            raise DialogError("Модель сформировала некорректный запрос к документам.")
        return reply

    def _next_node(self, state: _State) -> str:
        if state["messages"][-1].tool_calls:
            return "read_documents"
        if not state["sources"] and not state["evidence_retry"] and self._can_use_tools(state):
            return "request_evidence"
        return "complete_turn"

    @staticmethod
    def _request_evidence(state: _State) -> _State:
        request = HumanMessage(content=(
            "No document passage has been read for the current question. Search the documentation "
            "and read the relevant lines with read_doc before giving a final answer."
        ))
        return {"messages": [*state["messages"], request], "evidence_retry": True}

    def _read_documents(self, state: _State) -> _State:
        messages = list(state["messages"])
        sources = list(state["sources"])
        calls = messages[-1].tool_calls
        for call in calls:
            name = call["name"]
            tool = self._tools.get(name)
            try:
                if tool is None:
                    raise ValueError("Unknown document tool.")
                result = tool.invoke(call["args"])
            except ValidationError:
                result = {"error": "Invalid document tool arguments."}
            except (OSError, ValueError) as error:
                result = {"error": str(error) if isinstance(error, ValueError) else "Document unavailable."}

            if name == "read_doc" and result.get("text", "").strip():
                source: Source = {
                    "path": result["path"],
                    "start_line": result["start_line"],
                    "end_line": result["end_line"],
                    "excerpt": result["text"][:700],
                }
                if source not in sources:
                    sources.append(source)
                result = {**result, "source_number": sources.index(source) + 1}
            if not call.get("id"):
                raise DialogError("Модель сформировала запрос к документам без идентификатора.")
            messages.append(
                ToolMessage(content=json.dumps(result, ensure_ascii=False), name=name, tool_call_id=call["id"])
            )

        return {
            "messages": messages,
            "sources": sources,
            "tool_rounds": state["tool_rounds"] + 1,
            "tool_calls": state["tool_calls"] + len(calls),
        }

    @staticmethod
    def _answer_text(reply: AIMessage) -> str:
        if isinstance(reply.content, str):
            return reply.content.strip()
        return "\n".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in reply.content
            if isinstance(block, str) or block.get("type") == "text"
        ).strip()

    def _complete_turn(self, state: _State) -> _State:
        answer = self._answer_text(state["messages"][-1])
        sources = state["sources"]
        if not sources:
            answer = _INSUFFICIENT_EVIDENCE
        citations = [int(match) for match in _CITATION.findall(answer)]
        if citations:
            cited_sources = [number for number in range(1, len(sources) + 1) if number in citations]
            renumbered = {number: position for position, number in enumerate(cited_sources, 1)}

            def replace_citation(match: re.Match) -> str:
                position = renumbered.get(int(match.group(1)))
                return f"[{position}]" if position else ""

            answer = _CITATION.sub(replace_citation, answer).strip()
            sources = [sources[number - 1] for number in cited_sources]
            if not sources:
                answer = _INSUFFICIENT_EVIDENCE
        if not answer:
            raise DialogError("Модель вернула пустой ответ. Попробуйте задать вопрос ещё раз.")
        turn: Turn = {"question": state["question"], "answer": answer, "sources": sources}
        return {"turns": [*state.get("turns", []), turn], "messages": [], "sources": []}
