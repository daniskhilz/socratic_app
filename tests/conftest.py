"""Shared fixtures. No test may hit a real API or need a real key."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm  # noqa: E402


@pytest.fixture(autouse=True)
def _no_cooldown(monkeypatch):
    """Keep tests fast; the cooldown itself is tested with a fake clock."""
    monkeypatch.setattr(llm, "COOLDOWN_SECONDS", 0.0)


@pytest.fixture
def meter():
    return llm.new_meter()


@pytest.fixture
def default_creds():
    return llm.Credentials(default_groq="gsk_DEFAULTGROQKEY123456", default_gemini="AIzaDEFAULTGEMINIKEY12345")


@pytest.fixture
def user_creds():
    return llm.Credentials(
        user_key="gsk_USERKEY_abcdefghijkl",
        user_provider="groq",
        default_groq="gsk_DEFAULTGROQKEY123456",
        default_gemini="AIzaDEFAULTGEMINIKEY12345",
    )


class FakeProvider:
    """Replacement for llm._call_provider that records calls and plays back a script."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, provider, key, system, user, temperature):
        self.calls.append({"provider": provider, "key": key, "system": system, "user": user, "temp": temperature})
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception) or (isinstance(item, type) and issubclass(item, Exception)):
            raise item
        return item if isinstance(item, str) else json.dumps(item)


@pytest.fixture
def fake(monkeypatch):
    def install(script):
        provider = FakeProvider(script)
        monkeypatch.setattr(llm, "_call_provider", provider)
        return provider

    return install


GOOD_QUESTION = {
    "question": "Why does a stack return the most recently added item first?",
    "bloom_level": "analyze",
    "reference_answer": "A stack only exposes its top so the last pushed element is the first popped.",
    "key_points": ["Only the top is accessible", "Last pushed is first popped", "Push and pop act on one end"],
    "hints": ["Think about which end you can reach.", "Which element sits on top after a push?"],
    "source_quote": "A stack is a LIFO structure",
}

GOOD_GRADE = {
    "score": 55,
    "verdict": "correct",  # deliberately wrong: the app must derive it
    "points_hit": ["Mentioned the top element"],
    "points_missed": ["Did not explain push and pop ends"],
    "misconceptions": [],
    "feedback": "You noticed the top matters. Think about what happens at the other end when you add items.",
    "next_hint": "Which end do push and pop use?",
}
