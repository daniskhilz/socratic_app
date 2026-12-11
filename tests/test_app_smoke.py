"""End-to-end UI tests with Streamlit's AppTest. The provider is mocked: no network, no real key."""

import json
import os

import pytest
from streamlit.testing.v1 import AppTest

import llm
from tests.conftest import GOOD_GRADE, GOOD_QUESTION

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
MATERIAL = ("A stack is a LIFO structure. Only the top element can be accessed. " * 12).strip()
DEFAULT_KEY = "gsk_DEFAULTKEY_000000000000"
USER_KEY = "gsk_USERKEY_1111111111111111"
CLAUDE_KEY = "sk-ant-api03-USERCLAUDEKEY1234567890"


def _provider_factory(grade_score=80, record=None, prompts=None):
    def provider(prov, key, system, user, temperature):
        if record is not None:
            record.append((prov, key))
        if prompts is not None:
            prompts.append((system, user))
        if key == USER_KEY and os.environ.get("REJECT_USER_KEY"):
            raise llm.ProviderAuthError()
        if "practice questions" in system:
            qs = [{**GOOD_QUESTION, "question": f"Why question {i}?", "source_quote": "Only the top element can be accessed"} for i in range(3)]
            return json.dumps({"questions": qs})
        if "grades a student" in system:
            return json.dumps({**GOOD_GRADE, "score": grade_score})
        return json.dumps({**GOOD_QUESTION, "context_note": "Step 1", "question": "Guiding question?"})

    return provider


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", DEFAULT_KEY)
    monkeypatch.delenv("REJECT_USER_KEY", raising=False)
    monkeypatch.setattr(llm, "COOLDOWN_SECONDS", 0.0)
    calls, prompts = [], []
    monkeypatch.setattr(llm, "_call_provider", _provider_factory(80, calls, prompts))
    at = AppTest.from_file(APP, default_timeout=30)
    at.calls = calls
    at.prompts = prompts
    at.run()
    assert not at.exception
    return at


def _all_text(at):
    parts = []
    for kind in ("markdown", "info", "success", "warning", "error", "caption", "text"):
        parts += [str(getattr(el, "value", "")) for el in getattr(at, kind)]
    return "\n".join(parts)


def _click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def _paste(at, text):
    """Type notes and press 'Use this text' in the same step (the box is inside a form)."""
    at.text_area(key="paste_box").input(text)
    _click(at, "Use this text")


def _generate(at, text=MATERIAL):
    _paste(at, text)
    _click(at, "Generate questions")
    assert not at.exception


def _difficulty(at):
    return next(sb for sb in at.selectbox if sb.label == "Difficulty")


def test_loads_with_tabs_and_no_error(app):
    assert [t.label for t in app.tabs] == ["Study from Material", "Ask / Assignment Help", "My Progress"]
    assert app.title[0].value.endswith("Socratic AI Tutor")


def test_feature1_full_loop_and_hidden_fields(app):
    _generate(app)
    assert "Why question 0?" in _all_text(app)
    # hidden fields must not be rendered before reveal
    shown = _all_text(app)
    assert GOOD_QUESTION["reference_answer"] not in shown
    assert GOOD_QUESTION["key_points"][0] not in shown

    app.text_area[0].input("The top is the only reachable element so the newest comes out first.").run()
    next(b for b in app.button if b.label == "Submit answer").click().run()
    assert not app.exception
    text = _all_text(app)
    assert "Verdict: Correct" in text  # score 80 -> derived verdict
    assert GOOD_QUESTION["reference_answer"] not in text
    assert any(b.label == "Next question" for b in app.button)

    next(b for b in app.button if b.label == "Next question").click().run()
    assert "Question 2 of 3" in _all_text(app) or any("Question 2 of 3" in str(p.text) for p in app.get("progress"))


def test_short_answer_is_rejected_before_any_ai_call(app):
    _generate(app)
    n_before = len(app.calls)
    app.text_area[0].input("hi").run()
    next(b for b in app.button if b.label == "Submit answer").click().run()
    assert "too short" in _all_text(app)
    assert len(app.calls) == n_before


def test_empty_paste_and_short_text_messages(app):
    assert "Upload a PDF/TXT file" in _all_text(app)
    _paste(app, "too short")
    assert "at least a few sentences" in _all_text(app)


def test_feature2_assignment_mode_starts_ladder(app):
    app.radio[0].set_value("Assignment help").run()
    app.text_area(key="subject_assign").input("Write a function that sorts a list of students by grade.").run()
    next(b for b in app.button if b.label == "Start").click().run()
    assert not app.exception
    text = _all_text(app)
    assert "Guiding question?" in text and "will not write the solution" in text
    assert "Level reached: Remember (1/6)" in text


def test_progress_tab_updates_after_attempt(app):
    _generate(app)
    app.text_area[0].input("The top is the only reachable element so the newest comes out first.").run()
    next(b for b in app.button if b.label == "Submit answer").click().run()
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Attempts"] == "1" and metrics["Average score"].startswith("80")


def test_custom_key_is_used_hidden_and_never_echoed(app):
    sb = app.sidebar
    sb.text_input[0].input(USER_KEY)
    next(b for b in sb.button if b.label == "Use this key").click().run()
    assert any("Custom key active" in s.value for s in app.sidebar.success)
    # the key is not displayed anywhere and the widget copy was wiped
    assert USER_KEY not in _all_text(app) + _all_text(app.sidebar)
    assert app.sidebar.text_input[0].value == ""
    # used for calls instead of the default
    _generate(app)
    assert app.calls and all(k == USER_KEY for _, k in app.calls)
    # clearing returns to the shared key
    next(b for b in app.sidebar.button if b.label == "Clear key").click().run()
    assert any("shared key" in i.value for i in app.sidebar.info)


def test_rejected_user_key_shows_message_without_falling_back(app, monkeypatch):
    monkeypatch.setenv("REJECT_USER_KEY", "1")
    sb = app.sidebar
    sb.text_input[0].input(USER_KEY)
    next(b for b in sb.button if b.label == "Use this key").click().run()
    _paste(app, MATERIAL)
    _click(app, "Generate questions")
    assert not app.exception
    assert any("rejected" in e.value for e in app.error)
    assert all(k == USER_KEY for _, k in app.calls)  # default key never touched
    assert USER_KEY not in _all_text(app)


def test_all_providers_failing_shows_busy_message(app, monkeypatch):
    def boom(*a, **k):
        raise llm.ProviderFailure()

    monkeypatch.setattr(llm, "_call_provider", boom)
    _paste(app, MATERIAL)
    _click(app, "Generate questions")
    assert not app.exception
    assert any("busy" in e.value for e in app.error)
    assert not any("Traceback" in e.value for e in app.error)


# ---------------- changes requested after the first build ----------------
def test_research_tab_is_gone(app):
    assert "Research" not in [t.label for t in app.tabs]
    assert "Run evaluation" not in [b.label for b in app.button]


def test_sidebar_has_no_shared_call_meter(app):
    assert not app.sidebar.get("progress")
    assert "shared AI calls" not in _all_text(app.sidebar) + _all_text(app)
    _generate(app)
    assert not app.sidebar.get("progress")
    assert any("shared key" in i.value for i in app.sidebar.info)


def test_pasted_text_is_only_used_after_pressing_submit(app):
    app.text_area(key="paste_box").input(MATERIAL).run()  # typing alone does nothing
    assert "Upload a PDF/TXT file" in _all_text(app)
    assert not [b for b in app.button if b.label == "Generate questions"]
    _paste(app, MATERIAL)  # typing + pressing the button loads it
    assert any(b.label == "Generate questions" for b in app.button)
    assert "Characters" in [m.label for m in app.metric]


def test_study_tab_accepts_an_uploaded_txt_file(app):
    app.file_uploader[0].set_value(("notes.txt", MATERIAL.encode(), "text/plain")).run()
    assert not app.exception and not app.error
    _click(app, "Generate questions")
    assert "Why question 0?" in _all_text(app)


def test_difficulty_has_recall_first_and_recall_gives_plain_remember_questions(app):
    _paste(app, MATERIAL)
    assert list(_difficulty(app).options) == ["Recall", "Beginner", "Intermediate", "Advanced"]
    assert _difficulty(app).value == "Recall"
    _click(app, "Generate questions")
    system = app.prompts[-1][0]
    assert "RECALL level" in system and "NOT Socratic" in system
    shown = _all_text(app)
    assert "Remember" in shown and "Analyze" not in shown  # Recall sets are always Remember-level


def test_beginner_is_socratic_and_keeps_the_models_bloom_level(app):
    _paste(app, MATERIAL)
    _difficulty(app).set_value("Beginner")
    _click(app, "Generate questions")
    assert "BEGINNER level" in app.prompts[-1][0]
    assert "Analyze" in _all_text(app)


def test_a_second_set_never_repeats_the_first(app):
    _generate(app)
    assert "Why question 0?" in _all_text(app)
    _click(app, "Finish early and see summary")
    _click(app, "Generate a new set of questions")
    assert any(b.label == "Generate questions" for b in app.button)
    assert "already asked" in _all_text(app)
    _click(app, "Generate questions")
    user = app.prompts[-1][1]
    block = user.split("<previous_questions>")[1].split("</previous_questions>")[0]
    assert all(f"Why question {i}?" in block for i in range(3))  # the old set is passed as 'do not repeat'


def test_forget_button_clears_the_no_repeat_list(app):
    _generate(app)
    _click(app, "Finish early and see summary")
    _click(app, "Generate a new set of questions")
    _click(app, "Forget them")
    _click(app, "Generate questions")
    assert "(none)" in app.prompts[-1][1].split("<previous_questions>")[1]


def test_claude_key_is_accepted_and_only_used_with_claude(app):
    sb = app.sidebar
    assert "Claude" in sb.selectbox[0].options
    sb.selectbox[0].set_value("Claude")
    sb.text_input[0].input(CLAUDE_KEY)
    next(b for b in sb.button if b.label == "Use this key").click().run()
    assert any("Custom key active (Claude)" in s.value for s in app.sidebar.success)
    assert CLAUDE_KEY not in _all_text(app) + _all_text(app.sidebar)
    _generate(app)
    assert app.calls and set(app.calls) == {("claude", CLAUDE_KEY)}  # never Groq, never the shared keys


def test_key_chosen_for_the_wrong_provider_is_refused_and_not_sent(app):
    sb = app.sidebar  # provider stays on Groq but the key is a Claude key
    sb.text_input[0].input(CLAUDE_KEY)
    next(b for b in sb.button if b.label == "Use this key").click().run()
    assert any("looks like a Claude key" in w.value for w in app.sidebar.warning)
    assert not any("Custom key active" in s.value for s in app.sidebar.success)
    assert any("shared key" in i.value for i in app.sidebar.info)
    assert all(CLAUDE_KEY != k for _, k in app.calls)


def _start_assignment(at, file=None):
    at.radio[0].set_value("Assignment help").run()
    if file:
        at.file_uploader(key="assign_upload").set_value(file).run()
    at.text_area(key="subject_assign").input("Write a function that sorts a list of students by grade.").run()
    _click(at, "Start")
    assert not at.exception


FILE_TEXT = ("UNIQUE_ASSIGNMENT_FILE_TEXT: a hash table maps keys to buckets using a hash function. " * 6).strip()


def test_assignment_can_be_based_on_an_uploaded_file(app):
    _start_assignment(app, ("brief.txt", FILE_TEXT.encode(), "text/plain"))
    system, user = app.prompts[-1]
    assert "UNIQUE_ASSIGNMENT_FILE_TEXT" in user.rsplit("<source_material>", 1)[1]
    assert "Grounded in your file 'brief.txt'" in _all_text(app)
    assert "will not write the solution" in _all_text(app)


def test_assignment_file_is_also_used_when_grading(app):
    _start_assignment(app, ("brief.txt", FILE_TEXT.encode(), "text/plain"))
    app.text_area(key="f2_1_answer").input("A hash function decides which bucket each key goes into.").run()
    _click(app, "Submit answer")
    grading_user = app.prompts[-1][1]
    assert "<student_answer>" in grading_user and "UNIQUE_ASSIGNMENT_FILE_TEXT" in grading_user


def test_assignment_without_a_file_still_works_and_is_not_grounded(app):
    _start_assignment(app)
    assert "UNIQUE_ASSIGNMENT_FILE_TEXT" not in app.prompts[-1][1]
    assert "Grounded in" not in _all_text(app)


def test_unreadable_assignment_file_shows_an_error_but_does_not_crash(app):
    app.radio[0].set_value("Assignment help").run()
    app.file_uploader(key="assign_upload").set_value(("bad.pdf", b"this is not a pdf", "application/pdf")).run()
    assert not app.exception
    assert any("Could not read this PDF" in e.value for e in app.error)
    app.text_area(key="subject_assign").input("Write a function that sorts a list of students by grade.").run()
    _click(app, "Start")  # the assignment can still be started without the file
    assert not app.exception and "Guiding question?" in _all_text(app)
