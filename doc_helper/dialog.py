import json
import re
from pathlib import Path
from threading import Lock
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import Config


MAX_QUESTION_LENGTH = 16_000
MAX_HISTORY_TURNS = 6
_MAX_TOOL_ROUNDS = 4
_MAX_TOOL_CALLS = 10
_CITATION = re.compile(r"(?:[ \t]+|(?<=[.,!?]))(?:\[[1-9]\d{0,2}\])+(?=[.,!?;:\s]|$)")
_SOURCE_HEADING = re.compile(r"^[ \t#*_]*(?:источники?|sources?)[ *_]*(?::|$)", re.I | re.M)
_CODE = re.compile(r"(```.*?```|~~~.*?~~~|`[^`\n]*`)", re.S)
_INSUFFICIENT_EVIDENCE = "В документации недостаточно сведений, чтобы ответить на этот вопрос."

_SYSTEM_PROMPT = json.loads(
    Path(__file__).with_name("system_prompt.json").read_text(encoding="utf-8")
)["system_prompt"]


class DialogError(RuntimeError):
    """The current turn could not produce an answer."""


class HistoryTurn(BaseModel):
    """Client-supplied context, never evidence for a new answer."""

    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=6000)
    paths: list[Annotated[str, Field(min_length=1, max_length=1024)]] = Field(
        default_factory=list, max_length=_MAX_TOOL_CALLS
    )


class _State(TypedDict, total=False):
    question: str
    history: list[HistoryTurn]
    answer: str
    messages: list[BaseMessage]
    read_paths: set[str]
    tool_rounds: int
    tool_calls: int
    evidence_retry: bool


class Dialog:
    """Run a fresh graph for each question without storing the conversation."""

    def __init__(self, config: Config, documents, model=None):
        self.config = config
        name = json.dumps(config.assistant_name, ensure_ascii=False)
        self._system_prompt = _SYSTEM_PROMPT.replace("{assistant_name}", name)
        self._model = model
        self._model_with_tools = None
        self._model_lock = Lock()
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
        self._graph = graph.compile(checkpointer=False)

    def ask(self, question: str, history: list[HistoryTurn] | None = None) -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Введите вопрос.")
        question = question.strip()
        if len(question) > MAX_QUESTION_LENGTH:
            raise ValueError(f"Длина вопроса не должна превышать {MAX_QUESTION_LENGTH} символов.")
        state = self._graph.invoke({"question": question, "history": (history or [])[-MAX_HISTORY_TURNS:]})
        # Older clients expect an array, even when source details are not public.
        return {"answer": state["answer"], "sources": []}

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
        return {"messages": [], "read_paths": set(), "tool_rounds": 0, "tool_calls": 0, "evidence_retry": False}

    @staticmethod
    def _can_use_tools(state: _State) -> bool:
        return state["tool_rounds"] < _MAX_TOOL_ROUNDS and state["tool_calls"] < _MAX_TOOL_CALLS

    def _respond(self, state: _State) -> _State:
        allow_tools = self._can_use_tools(state)
        messages = [SystemMessage(content=self._system_prompt)]
        for turn in state["history"]:
            answer = turn.answer
            if turn.paths:
                # Keep client-provided path hints out of the system prompt.
                answer += "\nPreviously consulted paths: " + json.dumps(turn.paths, ensure_ascii=False)
            messages.extend([HumanMessage(content=turn.question), AIMessage(content=answer)])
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
        if not state["read_paths"] and not state["evidence_retry"] and self._can_use_tools(state):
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
        read_paths = set(state["read_paths"])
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
                read_paths.add(result["path"])
            if not call.get("id"):
                raise DialogError("Модель сформировала запрос к документам без идентификатора.")
            messages.append(
                ToolMessage(content=json.dumps(result, ensure_ascii=False), name=name, tool_call_id=call["id"])
            )

        return {
            "messages": messages,
            "read_paths": read_paths,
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
        if not state["read_paths"]:
            return {"answer": _INSUFFICIENT_EVIDENCE, "messages": []}
        answer = self._answer_text(state["messages"][-1])
        if not answer:
            raise DialogError("Модель вернула пустой ответ. Попробуйте задать вопрос ещё раз.")
        answer = _without_sources(answer, state["read_paths"])
        return {"answer": answer or _INSUFFICIENT_EVIDENCE, "messages": []}


def _without_sources(answer: str, paths: set[str]) -> str:
    """Handle stray citations from models that still use the old answer format."""
    names = paths | {Path(path).name for path in paths}
    alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    local_file = re.compile(r"(?<![\w./-])(?:\./|/)?(?:docs/)?(?:" + alternatives + r")(?![\w-])", re.I)

    # A model may repeat the old source footer or put a file reference in parentheses.
    for heading in _SOURCE_HEADING.finditer(answer):
        if local_file.search(answer, heading.end()):
            answer = answer[:heading.start()]
            break
    answer = re.sub(
        r"[ \t]*\((?:источник: *|source: *)?`?" + local_file.pattern
        + r"`?(?:[:,# ]+(?:(?:строк[аи]|lines?|L)\s*)?\d+(?:[-–]L?\d+)?)?\)",
        "", answer, flags=re.I,
    )
    answer = local_file.sub("…", answer)
    parts = _CODE.split(answer)
    for i in range(0, len(parts), 2):
        parts[i] = _CITATION.sub("", parts[i])
    return "".join(parts).strip()
