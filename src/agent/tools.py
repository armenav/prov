"""Simulated retrieval tools.

Neither tool performs any real I/O. They return canned, deterministic
results based on simple keyword overlap so the rest of the system (routing,
synthesis, citations, error handling) can be exercised end to end.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_RESULTS = 3


class ToolError(RuntimeError):
    """Transient tool failure. Used to signal retryable errors."""


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    content: str
    keywords: tuple[str, ...] = ()
    source: str = "internal"


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    snippet: str
    keywords: tuple[str, ...] = ()


_INTERNAL_DOCS: tuple[Document, ...] = (
    Document(
        id="doc-pto-policy",
        title="PTO & Vacation Policy",
        content=(
            "Full-time employees accrue 20 days of paid time off per year. "
            "Submit vacation requests at least two weeks in advance via the HR "
            "portal. Unused PTO rolls over up to a maximum of 5 days."
        ),
        keywords=("pto", "vacation", "time", "off", "leave", "holiday",
                   "policy", "paid"),
    ),
    Document(
        id="doc-password-reset",
        title="Password Reset Guide",
        content=(
            "To reset your password, visit the SSO portal and choose 'Forgot "
            "password'. A reset link is emailed to your work address and "
            "expires after 30 minutes."
        ),
        keywords=("password", "reset", "login", "account", "credentials",
                   "sso", "forgot"),
    ),
    Document(
        id="doc-expense-policy",
        title="Expense Reimbursement Policy",
        content=(
            "Business travel expenses are reimbursed within 14 days. Itemized "
            "receipts are required for any expense over $25. Submit claims "
            "through the finance portal."
        ),
        keywords=("expense", "reimbursement", "travel", "receipt", "finance",
                   "policy", "claim"),
    ),
    Document(
        id="doc-onboarding",
        title="New Hire Onboarding Checklist",
        content=(
            "New hires receive a laptop on day one, complete IT setup, and are "
            "assigned an onboarding buddy. Benefits enrollment closes after 30 "
            "days."
        ),
        keywords=("onboarding", "new", "hire", "setup", "equipment", "laptop",
                   "benefits"),
    ),
    Document(
        id="doc-security-guidelines",
        title="Security Guidelines",
        content=(
            "Always connect through the corporate VPN on untrusted networks, "
            "enable multi-factor authentication, and report phishing attempts "
            "to the security team."
        ),
        keywords=("security", "vpn", "phishing", "data", "mfa", "policy",
                   "authentication"),
    ),
)


_WEB_PAGES: tuple[WebResult, ...] = (
    WebResult(
        title="Python 3.13 Release Highlights",
        url="https://www.python.org/downloads/release/python-3130/",
        snippet=(
            "Python 3.13 introduces an experimental free-threaded build and a "
            "revamped interactive interpreter."
        ),
        keywords=("python", "release", "version", "news", "download"),
    ),
    WebResult(
        title="LangGraph Documentation",
        url="https://docs.langchain.com/oss/python/langgraph",
        snippet=(
            "LangGraph is a low-level orchestration framework for building "
            "stateful, multi-step agents."
        ),
        keywords=("langgraph", "agent", "graph", "langchain", "framework",
                   "state"),
    ),
    WebResult(
        title="National Weather Service Forecast",
        url="https://www.weather.gov/forecast",
        snippet=(
            "Local weather forecasts including temperature, precipitation, and "
            "severe weather alerts."
        ),
        keywords=("weather", "forecast", "temperature", "rain", "tomorrow",
                   "climate"),
    ),
    WebResult(
        title="Latest Technology News",
        url="https://news.example.com/technology",
        snippet="Breaking technology and software industry headlines.",
        keywords=("news", "technology", "headlines", "latest", "software"),
    ),
)


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1}


def _score(tokens: set[str], keywords: tuple[str, ...]) -> int:
    return len(tokens & set(keywords))


def rag_search(query: str) -> list[Document]:
    """Search internal docs. Returns an empty list when nothing matches."""
    tokens = _tokenize(query)
    scored = [
        (_score(tokens, doc.keywords), doc) for doc in _INTERNAL_DOCS
    ]
    matches = sorted(
        (item for item in scored if item[0] > 0),
        key=lambda item: (-item[0], item[1].id),
    )
    return [doc for _, doc in matches[:MAX_RESULTS]]


def web_search(query: str) -> list[WebResult]:
    """Search the web. Always returns at least one (relevant or generic) hit."""
    tokens = _tokenize(query)
    scored = [
        (_score(tokens, page.keywords), page) for page in _WEB_PAGES
    ]
    matches = sorted(
        (item for item in scored if item[0] > 0),
        key=lambda item: (-item[0], item[1].url),
    )
    if matches:
        return [page for _, page in matches[:MAX_RESULTS]]

    # The open web "always finds something" -- return a deterministic,
    # query-derived generic result so downstream synthesis has a source.
    slug = "+".join(sorted(tokens)) or "search"
    return [
        WebResult(
            title=f"Search results for: {query.strip() or 'your query'}",
            url=f"https://search.example.com/?q={slug}",
            snippet="General web results related to your query.",
        )
    ]
