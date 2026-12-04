import { marked } from "./marked.js";

const sidebar = document.querySelector("#sidebar");
const menuButton = document.querySelector("#menu-button");
const closeMenuButton = document.querySelector("#close-menu");
const overlay = document.querySelector("#overlay");
const main = document.querySelector("#main");
const newChat = document.querySelector("#new-chat");
const chatList = document.querySelector("#chat-list");
const historyNote = document.querySelector("#history-note");
const chatTitle = document.querySelector("#chat-title");
const modelStatus = document.querySelector("#model-status");
const welcome = document.querySelector("#welcome");
const loadingChat = document.querySelector("#loading-chat");
const messages = document.querySelector("#messages");
const scrollArea = document.querySelector("#scroll-area");
const form = document.querySelector("#question-form");
const questionInput = document.querySelector("#question");
const send = document.querySelector("#send");
const errorNote = document.querySelector("#error");
const mobileScreen = window.matchMedia("(max-width: 46rem)");
const lightScheme = window.matchMedia("(prefers-color-scheme: light)");
const themeToggle = document.querySelector("#theme-toggle");
const themeColor = document.querySelector('meta[name="theme-color"]');
const root = document.documentElement;

let activeThread = null;
let chatRequest = null;
let submitting = false;

const markdownTags = new Set([
  "a", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "li",
  "ol", "p", "pre", "s", "strong", "table", "tbody", "td", "th", "thead", "tr", "ul",
]);

function safeHref(value) {
  if (!value) return null;
  try {
    const url = new URL(value);
    if (url.protocol === "http:" || url.protocol === "https:") return url.href;
  } catch {
    return null;
  }
  return null;
}

function appendMarkdownNode(node, target) {
  if (node.nodeType === Node.TEXT_NODE) {
    target.append(document.createTextNode(node.textContent));
    return;
  }
  if (node.nodeType !== Node.ELEMENT_NODE || node.namespaceURI !== "http://www.w3.org/1999/xhtml") return;

  const tag = node.localName;
  if (tag === "img") {
    target.append(document.createTextNode(node.getAttribute("alt") || ""));
    return;
  }
  if (tag === "input" && node.getAttribute("type") === "checkbox") {
    target.append(document.createTextNode(node.hasAttribute("checked") ? "☑ " : "☐ "));
    return;
  }
  if (!markdownTags.has(tag)) return;

  const element = document.createElement(tag);
  if (tag === "a") {
    const href = safeHref(node.getAttribute("href"));
    if (href) {
      element.href = href;
      element.target = "_blank";
      element.rel = "noopener noreferrer";
    }
  }
  if (tag === "ol" && /^-?\d+$/.test(node.getAttribute("start") || "")) {
    element.setAttribute("start", node.getAttribute("start"));
  }
  for (const child of node.childNodes) appendMarkdownNode(child, element);
  if (tag === "table") {
    const wrapper = document.createElement("div");
    wrapper.className = "table-scroll";
    wrapper.tabIndex = 0;
    wrapper.append(element);
    target.append(wrapper);
  } else {
    target.append(element);
  }
}

function renderMarkdown(value, target) {
  try {
    const parsed = document.createElement("template");
    parsed.innerHTML = marked.parse(value, { async: false });
    const cleaned = document.createDocumentFragment();
    for (const child of parsed.content.childNodes) appendMarkdownNode(child, cleaned);
    target.replaceChildren(cleaned);
  } catch {
    target.textContent = value;
    target.style.whiteSpace = "pre-wrap";
  }
}

function elementWithText(tag, className, value) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = value;
  return element;
}

function renderSources(sources) {
  const list = document.createElement("ul");
  if (!Array.isArray(sources)) return null;
  for (const [index, source] of sources.entries()) {
    if (!source || typeof source.path !== "string") continue;
    const start = source.start_line;
    const end = source.end_line;
    const item = document.createElement("li");
    const path = elementWithText("span", "source-path", source.path);
    const number = elementWithText("span", "source-number", `[${index + 1}] `);
    const lines = Number.isInteger(start) && start > 0
      ? elementWithText("span", "source-lines", Number.isInteger(end) && end > start ? `строки ${start}–${end}` : `строка ${start}`)
      : null;

    if (typeof source.excerpt === "string" && source.excerpt.trim()) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.append(number, path);
      if (lines) summary.append(lines);
      details.append(summary, elementWithText("pre", "source-excerpt", source.excerpt));
      item.append(details);
    } else {
      item.append(number, path);
      if (lines) item.append(lines);
    }
    list.append(item);
  }
  if (!list.hasChildNodes()) return null;

  const section = document.createElement("section");
  section.className = "sources";
  section.append(elementWithText("h3", "", "Источники"), list);
  return section;
}

function makeMessage(author, text, { sources, pending = false } = {}) {
  const article = document.createElement("article");
  article.className = `message message-${author}`;
  const isUser = author === "user";
  article.append(elementWithText("h2", "message-author", isUser ? "Вы" : "Doc_helper"));
  if (isUser || pending) {
    article.append(elementWithText(isUser ? "div" : "p", isUser ? "user-text" : "pending-text", text));
    return article;
  }

  const answer = document.createElement("div");
  answer.className = "answer";
  renderMarkdown(text, answer);
  article.append(answer);
  const sourceList = renderSources(sources);
  if (sourceList) article.append(sourceList);
  return article;
}

async function requestJson(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Не удалось связаться с сервером.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(typeof data?.error === "string" ? data.error : `Ошибка сервера (${response.status}).`);
  }
  return data;
}

function showError(message = "") {
  errorNote.textContent = message;
  errorNote.hidden = !message;
}

function updateInput() {
  questionInput.style.height = "auto";
  questionInput.style.height = `${questionInput.scrollHeight}px`;
  questionInput.disabled = submitting || Boolean(chatRequest);
  send.disabled = questionInput.disabled || !questionInput.value.trim();
}

function updateNavigation() {
  newChat.disabled = submitting;
  for (const button of chatList.querySelectorAll("button")) {
    button.disabled = submitting;
    if (button.dataset.threadId === activeThread?.id) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
  chatTitle.textContent = activeThread?.title || "Новый чат";
}

async function refreshHistory() {
  try {
    const { chats } = await requestJson("/api/chats");
    const rows = document.createDocumentFragment();
    for (const { thread_id: id, title } of chats) {
      const button = elementWithText("button", "", title || "Чат без названия");
      button.type = "button";
      button.title = button.textContent;
      button.dataset.threadId = id;
      button.addEventListener("click", () => openChat(id, button.textContent));
      const item = document.createElement("li");
      item.append(button);
      rows.append(item);
    }
    chatList.replaceChildren(rows);
    historyNote.textContent = chats.length ? "" : "Пока нет чатов";
    historyNote.hidden = Boolean(chats.length);
    const activeChat = chats.find((chat) => chat.thread_id === activeThread?.id);
    if (activeChat?.title) activeThread.title = activeChat.title;
    updateNavigation();
  } catch {
    historyNote.textContent = "Не удалось загрузить историю.";
    historyNote.hidden = false;
  }
}

async function refreshStatus() {
  try {
    const { model, provider, configured } = await requestJson("/api/status");
    modelStatus.dataset.ready = String(Boolean(configured));
    modelStatus.textContent = configured ? model || provider : "Укажите ключ API в .env";
  } catch {
    modelStatus.textContent = "Статус модели недоступен";
  }
}

function setMenu(open, restoreFocus = false) {
  sidebar.classList.toggle("is-open", open);
  overlay.hidden = !open;
  menuButton.setAttribute("aria-expanded", String(open));
  main.inert = open;
  if (open) closeMenuButton.focus();
  else if (restoreFocus && mobileScreen.matches) menuButton.focus();
}

function abortChatRequest() {
  chatRequest?.abort();
  chatRequest = null;
}

function setChatLoading(loading) {
  loadingChat.hidden = !loading;
  messages.hidden = loading;
  welcome.hidden = loading || messages.hasChildNodes();
  updateInput();
}

function startChat() {
  if (submitting) return;
  abortChatRequest();
  activeThread = null;
  messages.replaceChildren();
  questionInput.value = "";
  setChatLoading(false);
  showError();
  updateNavigation();
  setMenu(false);
  questionInput.focus();
}

async function openChat(id, title) {
  if (submitting) return;
  setMenu(false, true);
  abortChatRequest();
  const controller = new AbortController();
  chatRequest = controller;
  setChatLoading(true);
  showError();

  try {
    const { turns } = await requestJson(`/api/chats/${encodeURIComponent(id)}`, { signal: controller.signal });
    if (chatRequest !== controller) return;
    const entries = document.createDocumentFragment();
    for (const { question, answer, sources } of turns) {
      entries.append(makeMessage("user", question), makeMessage("assistant", answer, { sources }));
    }
    activeThread = { id, title };
    messages.replaceChildren(entries);
    questionInput.value = "";
    updateNavigation();
  } catch (error) {
    if (chatRequest === controller) showError(error.message);
  } finally {
    if (chatRequest === controller) {
      chatRequest = null;
      setChatLoading(false);
      scrollArea.scrollTop = scrollArea.scrollHeight;
    }
  }
}

async function submitQuestion(event) {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question || submitting || chatRequest) return;

  showError();
  submitting = true;
  const body = activeThread ? { question, thread_id: activeThread.id } : { question };
  const userMessage = makeMessage("user", question);
  const pendingMessage = makeMessage("assistant", "Готовлю ответ…", { pending: true });
  messages.append(userMessage, pendingMessage);
  welcome.hidden = true;
  questionInput.value = "";
  updateInput();
  updateNavigation();
  scrollArea.scrollTop = scrollArea.scrollHeight;

  try {
    const { thread_id: id, answer, sources } = await requestJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!activeThread) activeThread = { id, title: question };
    const article = makeMessage("assistant", answer, { sources });
    pendingMessage.replaceWith(article);
    article.scrollIntoView({ block: "nearest" });
    void refreshHistory();
  } catch (error) {
    userMessage.remove();
    pendingMessage.remove();
    welcome.hidden = messages.hasChildNodes();
    questionInput.value = question;
    showError(error.message);
  } finally {
    submitting = false;
    updateNavigation();
    updateInput();
    if (!mobileScreen.matches && !main.inert) questionInput.focus({ preventScroll: true });
  }
}

function updateThemeControl() {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : !lightScheme.matches;
  themeToggle.setAttribute("aria-pressed", String(dark));
  themeToggle.title = dark ? "Включить светлую тему" : "Включить тёмную тему";
  themeColor.content = getComputedStyle(root).backgroundColor;
}

themeToggle.addEventListener("click", () => {
  const theme = themeToggle.getAttribute("aria-pressed") === "true" ? "light" : "dark";
  root.dataset.theme = theme;
  updateThemeControl();
  try {
    localStorage.setItem("doc-helper-theme", theme);
  } catch {
    // Keep the new theme for the current page when storage is unavailable.
  }
});
lightScheme.addEventListener("change", updateThemeControl);
updateThemeControl();
themeToggle.hidden = false;

menuButton.addEventListener("click", () => setMenu(true));
closeMenuButton.addEventListener("click", () => setMenu(false, true));
overlay.addEventListener("click", () => setMenu(false, true));
sidebar.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && sidebar.classList.contains("is-open")) setMenu(false, true);
});
mobileScreen.addEventListener("change", (event) => {
  if (!event.matches) setMenu(false);
});
newChat.addEventListener("click", startChat);
form.addEventListener("submit", submitQuestion);
questionInput.addEventListener("input", updateInput);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !mobileScreen.matches) {
    event.preventDefault();
    if (!send.disabled) form.requestSubmit();
  }
});

void refreshHistory();
void refreshStatus();
