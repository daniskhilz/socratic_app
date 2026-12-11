#Socratic AI Tutor: Streamlit UI only.

from __future__ import annotations

import hashlib
import logging
import os
import secrets
from typing import Any, Callable, Optional

import pandas as pd
import streamlit as st

import llm
import tutor
import utils

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

PURPLE = "#6C4DF6"
PRIVACY_NOTE = (
    ":material/lock: Privacy: text you upload or paste is sent to a third-party AI provider (Groq, Google "
    "Gemini or Claude, depending on the key in use) to write and grade questions. Do not upload "
    "confidential or personal content."
)
CSS = f"""
<style>
.chip {{display:inline-block;padding:2px 12px;border-radius:999px;font-size:.8rem;font-weight:600;
  margin:0 6px 6px 0;background:#EFEBFF;color:#5B3FD6;border:1px solid #D9D0FF;}}
.chip.done {{background:{PURPLE};color:#fff;border-color:{PURPLE};}}
.chip.now {{background:#fff;color:{PURPLE};border:2px solid {PURPLE};}}
.chip.todo {{opacity:.55;}}
.block-container {{padding-top: 2rem; max-width: 1100px;}}
</style>
"""

# State and credentials


def new_qstate() -> dict[str, Any]:
    """Per-question attempt state."""
    return {"attempts": 0, "best": 0, "revealed": False, "hints": 0, "grade": None, "last_answer": ""}


def new_f1(questions: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """Feature 1 (Study from Material) state."""
    return {"questions": questions or [], "idx": 0, "qstate": {}, "finished": False}


def new_f2() -> dict[str, Any]:
    """Feature 2 (Ask / Assignment Help) state."""
    return {
        "active": False,
        "mode": "learn",
        "subject": "",
        "grounded": False,
        "level": "Remember",
        "max_passed": None,
        "question": None,
        "qstate": None,
        "turns": [],
        "qcount": 1,
        "mastered": False,
        "source": "",  
        "source_label": "",
    }


def init_state() -> None:
    ss = st.session_state
    if "meter" in ss:
        return
    ss.meter = llm.new_meter()
    ss.kb_name = "kb_" + secrets.token_hex(6)  
    ss[ss.kb_name] = llm.KeyBox()
    ss.kb_widget = "kw_" + secrets.token_hex(6)
    ss.kb_provider_widget = "kp_" + secrets.token_hex(6)
    ss.key_msg = None
    ss.log = []
    ss.material = None
    ss.mat_sig = None
    ss.mat_error = None
    ss.pasted = ""  
    ss.asked = {}  
    ss.rounds = {}  
    ss.assign_file = None  
    ss.f1 = new_f1()
    ss.f2 = new_f2()


def keybox() -> llm.KeyBox:
    return st.session_state[st.session_state.kb_name]


def secret(name: str) -> str:
    try:
        value = st.secrets.get(name, "")
    except Exception:  
        value = ""
    return str(value or os.environ.get(name, "")).strip()


def get_creds() -> llm.Credentials:
    kb = keybox()
    return llm.Credentials(
        user_key=kb.get(),
        user_provider=kb.provider,
        default_groq=secret("GROQ_API_KEY"),
        default_gemini=secret("GEMINI_API_KEY"),
    )


def show_error(exc: Exception, creds: llm.Credentials) -> None:
    if isinstance(exc, llm.LLMError):
        st.error(exc.user_message)
    elif isinstance(exc, ValueError):
        st.warning(llm.safe_err(str(exc), *creds.active_keys))
    else:
        logger.warning("unexpected error: %s", type(exc).__name__)
        st.error(llm.BUSY_MESSAGE)
        with st.expander("Technical detail"):
            st.code(llm.safe_err(exc, *creds.active_keys))


def ai_call(label: str, fn: Callable[[llm.Credentials, dict[str, Any]], Any]) -> tuple[bool, Any]:
    creds = get_creds()
    try:
        with st.spinner(label):
            return True, fn(creds, st.session_state.meter)
    except Exception as exc:  
        show_error(exc, creds)
        return False, None


# Sidebar: key box


def _save_key() -> None:
    ss = st.session_state
    raw = (ss.get(ss.kb_widget) or "").strip()
    ss[ss.kb_widget] = ""  
    if len(raw) < 10 or any(ch.isspace() for ch in raw):
        ss.key_msg = ("warning", "That does not look like an API key. Please paste it again.")
        return
    label = ss.get(ss.kb_provider_widget)
    provider = next((p for p, name in llm.PROVIDER_LABELS.items() if name == label), "groq")
    other = llm.key_provider_mismatch(raw, provider)
    if other:  
        name = llm.PROVIDER_LABELS[other]
        ss.key_msg = ("warning", f"That looks like a {name} key. Choose {name} as the provider and paste it again.")
        return
    keybox().set(raw, provider)
    ss.key_msg = ("success", "Custom key saved for this session.")


def _clear_key() -> None:
    keybox().clear()
    st.session_state.key_msg = ("info", "Key cleared. The shared key will be used.")


def render_sidebar() -> None:
    ss = st.session_state
    kb = keybox()
    with st.sidebar:
        st.header(":material/settings: AI settings")
        if kb.active:
            st.success(f"Custom key active ({llm.PROVIDER_LABELS[kb.provider]})")
        else:
            st.info("Using the shared key")
        with st.expander("Use your own API key (optional)"):
            st.caption(
                "Optional. Use your own key if the shared one is busy. Groq and Gemini offer free "
                "keys; a Claude key is billed to your own Anthropic account. "
                "Your key is used only for this session and is never saved."
            )
            with st.form("key_form", clear_on_submit=True, border=False):
                st.selectbox("Provider", [llm.PROVIDER_LABELS[p] for p in llm.PROVIDERS], key=ss.kb_provider_widget)
                st.text_input("API key", type="password", key=ss.kb_widget, autocomplete="off")
                st.form_submit_button("Use this key", on_click=_save_key)
            st.button("Clear key", on_click=_clear_key, disabled=not kb.active)
            if ss.key_msg:
                getattr(st, ss.key_msg[0])(ss.key_msg[1])
        st.divider()
        st.caption("Built as a 300-level project. AI grading can be wrong; use feedback as guidance.")


# Shared widgets


def bloom_badge(level: str) -> str:
    return f'<span class="chip now">{tutor.normalize_bloom(level)}</span>'


def render_grade(grade: dict[str, Any], show_nudge: bool) -> None:
    st.progress(grade["score"] / 100, text=f"Score: {grade['score']}/100")
    label = f"Verdict: {grade['verdict'].title()}"
    {"correct": st.success, "partial": st.warning, "incorrect": st.error}[grade["verdict"]](label)
    sections = (
        ("What you got right", grade["points_hit"], "Nothing yet. Keep going, you can do this."),
        ("What you missed", grade["points_missed"], "Nothing: you covered the key ideas."),
        ("Misconceptions", grade["misconceptions"], "None spotted."),
    )
    for title, items, empty in sections:
        with st.expander(title, expanded=title != "Misconceptions"):
            st.markdown("\n".join(f"- {i}" for i in items) if items else empty)
    st.markdown("**Feedback**")
    st.write(grade["feedback"])
    if show_nudge and grade.get("next_hint"):
        st.caption(f"Nudge for your next try: {grade['next_hint']}")


def render_reveal(q: dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown("**Reference answer**")
        st.write(q["reference_answer"])
        st.markdown("**Key points**")
        st.markdown("\n".join(f"- {p}" for p in q["key_points"]))
        if q.get("source_quote"):
            st.markdown("**Supporting excerpt from your material**")
            st.markdown(f"> {q['source_quote']}")


def attempt_panel(
    feature: str, q: dict[str, Any], qs: dict[str, Any], source: str, ns: str
) -> dict[str, bool]:
    status = tutor.question_status(qs["best"], qs["attempts"], qs["revealed"])
    st.markdown(
        bloom_badge(q["bloom_level"])
        + f'<span class="chip">Attempts used: {qs["attempts"]}/{tutor.MAX_ATTEMPTS}</span>',
        unsafe_allow_html=True,
    )
    if q.get("context_note"):
        st.info(q["context_note"])
    st.markdown(f"### {q['question']}")
    for i in range(qs["hints"]):
        st.info(f"Hint {i + 1}: {q['hints'][i]}")

    if qs["grade"]:
        render_grade(qs["grade"], show_nudge=status["can_retry"])
    if status["passed"]:
        st.success("Great work! You have shown a solid understanding of this question.")
    elif status["finished"] and not qs["revealed"]:
        st.warning("You have used all your attempts. You can reveal the answer to learn from it.")

    if not status["finished"]:
        answer = st.text_area(
            "Your answer",
            key=f"{ns}_answer",
            height=150,
            max_chars=tutor.MAX_ANSWER_CHARS,
            placeholder="Explain in your own words...",
        )
        c1, c2 = st.columns(2)
        submit = c1.button("Submit answer", type="primary", key=f"{ns}_submit")
        hints_total = len(q["hints"])
        hint_click = c2.button(
            f"Show hint ({qs['hints']}/{hints_total})",
            key=f"{ns}_hint",
            disabled=qs["hints"] >= hints_total,
        )
        if hint_click:
            qs["hints"] += 1
            st.rerun()
        if submit:
            problem = tutor.validate_answer(answer)
            if problem:
                st.warning(problem)
            else:
                attempt_no = qs["attempts"] + 1
                ok, grade = ai_call(
                    "Grading your answer...",
                    lambda c, m: tutor.grade_answer(q, answer, attempt_no, source, c, m),
                )
                if ok:
                    qs["attempts"] = attempt_no
                    qs["best"] = max(qs["best"], grade["score"])
                    qs["grade"] = grade
                    qs["last_answer"] = answer.strip()
                    tutor.log_attempt(st.session_state.log, feature, q, attempt_no, grade)
                    st.rerun()

    if status["can_reveal"] and st.button("Reveal answer", key=f"{ns}_reveal"):
        qs["revealed"] = True
        st.rerun()
    if qs["revealed"]:
        render_reveal(q)
    return tutor.question_status(qs["best"], qs["attempts"], qs["revealed"])


# Feature 1: Study from Material


def _extractor_for(upload: Any) -> tuple[str, Callable[[], utils.Extracted]]:
    data = upload.getvalue()
    sig = "file:" + hashlib.sha256(data).hexdigest()
    if upload.name.lower().endswith(".pdf"):
        return sig, lambda: utils.extract_pdf(data)
    return sig, lambda: utils.extract_txt(data)


def _load_material_inputs() -> None:
    ss = st.session_state
    st.caption(PRIVACY_NOTE)
    upload = st.file_uploader(
        f"Upload a PDF or TXT file (up to {utils.MAX_UPLOAD_MB} MB)", type=["pdf", "txt"]
    )
    with st.form("paste_form", border=False):
        draft = st.text_area("...or paste your notes here", height=140, key="paste_box")
        use_text = st.form_submit_button("Use this text")
    if use_text:
        ss.pasted = draft
    st.caption("If you provide both, the uploaded file is used.")
    pasted = ss.pasted

    sig: Optional[str] = None
    extract: Optional[Callable[[], utils.Extracted]] = None
    if upload is not None:
        sig, extract = _extractor_for(upload)
    elif pasted.strip():
        sig = "text:" + utils.text_hash(pasted)
        extract = lambda: utils.extract_pasted(pasted)  # noqa: E731
    if sig is None or sig == ss.mat_sig:
        return
    ss.mat_sig = sig
    ss.f1 = new_f1()
    try:
        with st.spinner("Reading your material..."):
            ss.material = _as_dict(extract())  
        ss.mat_error = None
    except utils.ExtractionError as exc:
        ss.material = None
        ss.mat_error = str(exc)


def _as_dict(ex: utils.Extracted) -> dict[str, Any]:
    return {"text": ex.text, "pages": ex.pages, "truncated": ex.truncated}


def render_study_tab() -> None:
    ss = st.session_state
    f1 = ss.f1
    if f1["questions"]:
        render_practice()
        return

    _load_material_inputs()
    if ss.mat_error:
        st.error(ss.mat_error)
    material = ss.material
    if not material:
        st.info("Upload a PDF/TXT file, or paste some notes and click 'Use this text', to begin.")
        return

    c1, c2 = st.columns(2)
    c1.metric("Pages", material["pages"])
    c2.metric("Characters", f"{len(material['text']):,}")
    if material["truncated"]:
        st.warning("Your file was very long, so only the first part was read.")
    if len(material["text"]) > llm.MAX_SOURCE_CHARS:
        st.caption(
            f"Long material: only the most relevant ~{llm.MAX_SOURCE_CHARS:,} characters are sent "
            "to the AI each time. Add a topic keyword to focus on one part."
        )

    text = material["text"]
    digest = utils.text_hash(text)
    asked = ss.asked.get(digest, [])
    if asked:
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        c1.caption(f"{len(asked)} question(s) from this material were already asked. New sets will not repeat them.")
        if c2.button("Forget them", help="Allow earlier questions to be asked again"):
            ss.asked.pop(digest, None)
            st.rerun()

    with st.form("generate_form"):
        n = st.slider("Number of questions", 3, 10, 5)
        difficulty = st.selectbox(
            "Difficulty",
            tutor.DIFFICULTIES,
            index=0,
            help=(
                "Recall: plain fact questions. Beginner, Intermediate and Advanced: Socratic "
                "'why / how' questions that get harder."
            ),
        )
        topic = st.text_input("Topic keyword (optional)", max_chars=100)
        go = st.form_submit_button("Generate questions", type="primary")
    if go:
        round_no = ss.rounds.get(digest, 0)
        ok, questions = ai_call(
            "Writing your questions...",
            lambda c, m: tutor.generate_questions(
                text, n, difficulty, topic.strip(), c, m, avoid=asked, round_no=round_no
            ),
        )
        if ok:
            ss.asked[digest] = (asked + [q["question"] for q in questions])[-60:]
            ss.rounds[digest] = round_no + 1
            ss.f1 = new_f1(questions)
            st.rerun()


def render_practice() -> None:
    ss = st.session_state
    f1 = ss.f1
    questions = f1["questions"]
    if f1["finished"] or f1["idx"] >= len(questions):
        render_summary()
        return
    idx = f1["idx"]
    q = questions[idx]
    qs = f1["qstate"].setdefault(q["id"], new_qstate())
    st.progress(idx / len(questions), text=f"Question {idx + 1} of {len(questions)}")
    source = ss.material["text"] if ss.material else ""
    status = attempt_panel("study", q, qs, source, ns=f"f1_{q['id']}")
    st.divider()
    c1, c2 = st.columns(2)
    if status["finished"]:
        last = idx + 1 >= len(questions)
        if c1.button("See summary" if last else "Next question", type="primary", key=f"f1_next_{q['id']}"):
            f1["idx"] += 1
            st.rerun()
    if c2.button("Finish early and see summary", key=f"f1_finish_{q['id']}"):
        f1["finished"] = True
        st.rerun()


def render_summary() -> None:
    f1 = st.session_state.f1
    summary = tutor.session_summary(f1["questions"], f1["qstate"])
    st.subheader("Your summary")
    st.metric("Total score", f"{summary['total']}/100")
    frame: pd.DataFrame = summary["frame"]
    st.dataframe(
        frame[["question_no", "bloom_level", "best_score", "attempts", "revealed"]],
        hide_index=True,
        width="stretch",
    )
    if len(summary["by_bloom"]):
        st.markdown("**Average score by Bloom level**")
        st.bar_chart(summary["by_bloom"], color=PURPLE)
    if summary["weakest"]:
        st.warning("Areas to revise: " + ", ".join(summary["weakest"]) + " level questions.")
    else:
        st.success("No weak areas found. Great job!")
    st.download_button(
        "Download results (CSV)",
        tutor.frame_to_csv(frame),
        "study_results.csv",
        "text/csv",
    )
    c1, c2 = st.columns(2)
    if c1.button("Practise the same questions again"):
        st.session_state.f1 = new_f1(f1["questions"])
        st.rerun()
    if c2.button("Generate a new set of questions"):
        st.session_state.f1 = new_f1()
        st.rerun()


# Feature 2: Ask / Assignment Help

def level_chips(level: str, max_passed: Optional[str]) -> str:
    passed_idx = tutor.BLOOM_LEVELS.index(max_passed) if max_passed else -1
    cur = tutor.BLOOM_LEVELS.index(level)
    parts = []
    for i, name in enumerate(tutor.BLOOM_LEVELS):
        cls = "done" if i <= passed_idx else "now" if i == cur else "todo"
        parts.append(f'<span class="chip {cls}">{name}</span>')
    return "".join(parts)


def start_ladder(mode: str, subject: str, source: str, source_label: str) -> None:
    ss = st.session_state
    ok, q = ai_call(
        "Preparing your first question...",
        lambda c, m: tutor.generate_ladder_question(mode, subject, "Remember", "start", "", [], source, c, m, 1),
    )
    if ok:
        f2 = new_f2()
        f2.update(
            active=True, mode=mode, subject=subject, grounded=bool(source), question=q,
            qstate=new_qstate(), source=source, source_label=source_label,
        )
        ss.f2 = f2
        st.rerun()


def next_ladder_question() -> None:
    ss = st.session_state
    f2 = ss.f2
    qs = f2["qstate"]
    new_level, action = tutor.ladder_step(f2["level"], qs["best"])
    turn = {
        "bloom_level": f2["level"],
        "question": f2["question"]["question"],
        "answer": qs["last_answer"],
        "score": qs["best"],
        "misconceptions": (qs["grade"] or {}).get("misconceptions", []),
    }
    history = f2["turns"] + [turn]
    if action == "mastered":
        f2.update(turns=history, mastered=True, max_passed="Create")
        st.rerun()
    source = f2["source"]
    qid = f2["qcount"] + 1
    ok, q = ai_call(
        "Thinking about your next question...",
        lambda c, m: tutor.generate_ladder_question(
            f2["mode"], f2["subject"], new_level, action, f2["question"]["question"], history, source, c, m, qid
        ),
    )
    if ok:
        if action == "advance":
            f2["max_passed"] = f2["level"]
        f2.update(level=new_level, question=q, qstate=new_qstate(), turns=history, qcount=qid)
        st.rerun()


def render_ask_tab() -> None:
    ss = st.session_state
    f2 = ss.f2
    labels = {"Learn a topic": "learn", "Assignment help": "assign"}
    current_label = "Assignment help" if f2["mode"] == "assign" else "Learn a topic"
    choice = st.radio(
        "Mode", list(labels), horizontal=True, index=list(labels).index(current_label), disabled=f2["active"]
    )
    mode = labels[choice]

    if not f2["active"]:
        render_ladder_setup(mode)
        return

    st.markdown(level_chips(f2["level"], f2["max_passed"]), unsafe_allow_html=True)
    level_no = tutor.BLOOM_LEVELS.index(f2["level"]) + 1
    st.caption(f"Level reached: {f2['level']} ({level_no}/{len(tutor.BLOOM_LEVELS)})")
    if f2["source"]:
        st.caption(f"Grounded in {f2['source_label']}.")
    elif f2["mode"] == "learn":
        st.caption("Not grounded in course material: this uses general knowledge. Check important facts.")
    if f2["mode"] == "assign":
        st.caption("Guided mode: I ask questions and check your thinking, I will not write the solution.")

    if f2["mastered"]:
        st.balloons()
        st.success(
            "Mastery! You climbed the whole ladder up to Create. You can now explain, apply, "
            "analyse, evaluate and build with this topic."
        )
        if st.button("Start a new topic"):
            ss.f2 = new_f2()
            st.rerun()
        return

    status = attempt_panel(f2["mode"], f2["question"], f2["qstate"], f2["source"], ns=f"f2_{f2['qcount']}")
    st.divider()
    c1, c2 = st.columns(2)
    if status["finished"] and c1.button("Continue", type="primary", key=f"f2_next_{f2['qcount']}"):
        next_ladder_question()
    if c2.button("End session", key=f"f2_end_{f2['qcount']}"):
        ss.f2 = new_f2()
        st.rerun()


def render_ladder_setup(mode: str) -> None:
    ss = st.session_state
    if mode == "learn":
        label, minimum = "What topic or question do you want to learn?", 5
        placeholder = "e.g. How does a hash table handle collisions?"
    else:
        label, minimum = "Paste your assignment question", 20
        placeholder = "Paste the assignment question here. I will guide you, not solve it."
    subject = st.text_area(label, height=130, max_chars=3000, placeholder=placeholder, key=f"subject_{mode}")
    if mode == "assign":
        _assignment_file_input()
    grounded = st.checkbox(
        "Ground this in the material I uploaded in 'Study from Material'",
        value=False,
        disabled=ss.material is None,
        help="Upload material in the first tab to enable this.",
    )
    file_item = ss.assign_file if mode == "assign" and ss.assign_file and ss.assign_file["material"] else None
    if file_item and grounded:
        st.caption("Your assignment file is used. The study material is ignored.")
    if mode == "learn" and not grounded:
        st.caption("Without material, answers use general knowledge and are not grounded in your course notes.")
    if st.button("Start", type="primary", key=f"start_{mode}"):
        if len(subject.strip()) < minimum:
            st.warning(f"Please write a bit more (at least {minimum} characters).")
            return
        if file_item:
            source, source_label = file_item["material"]["text"], f"your file '{file_item['name']}'"
        elif grounded and ss.material:
            source, source_label = ss.material["text"], "your uploaded study material"
        else:
            source, source_label = "", ""
        start_ladder(mode, subject.strip(), source, source_label)


def _assignment_file_input() -> None:
    ss = st.session_state
    upload = st.file_uploader(
        f"Optional: upload a file this assignment is based on (PDF or TXT, up to {utils.MAX_UPLOAD_MB} MB)",
        type=["pdf", "txt"],
        key="assign_upload",
    )
    if upload is None:
        ss.assign_file = None
        return
    sig, extract = _extractor_for(upload)
    if not ss.assign_file or ss.assign_file["sig"] != sig:
        item: dict[str, Any] = {"sig": sig, "name": upload.name, "material": None, "error": None}
        try:
            with st.spinner("Reading your file..."):
                item["material"] = _as_dict(extract())
        except utils.ExtractionError as exc:
            item["error"] = str(exc)
        ss.assign_file = item
    item = ss.assign_file
    if item["error"]:
        st.error(item["error"])
    else:
        m = item["material"]
        st.caption(f"📎 {item['name']}: {m['pages']} page(s), {len(m['text']):,} characters. Questions will be based on this file.")
        if m["truncated"]:
            st.warning("Your file was very long, so only the first part was read.")


# My Progress

def render_progress_tab() -> None:
    log = st.session_state.log
    stats = tutor.progress_stats(log)
    if stats["attempts"] == 0:
        st.info("No attempts yet. Answer a question in another tab and your progress will appear here.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Attempts", stats["attempts"])
    c2.metric("Average score", f"{stats['average']}/100")
    c3.metric("Highest level passed", stats["highest_level"] or "None yet")
    df = tutor.log_frame(log)
    st.markdown("**Score over time**")
    st.line_chart(df.assign(attempt_no=range(1, len(df) + 1)).set_index("attempt_no")["score"], color=PURPLE)
    st.markdown("**Average score per Bloom level**")
    st.bar_chart(stats["per_level"], color=PURPLE)
    st.download_button("Download progress report (CSV)", tutor.frame_to_csv(df), "my_progress.csv", "text/csv")

# Main

def main() -> None:
    """Page layout."""
    st.set_page_config(page_title=":material/school: Socratic AI Tutor",page_icon=":material/school:", layout="wide")
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    render_sidebar()
    st.title(":material/school: Socratic AI Tutor")
    st.caption("Answer questions in your own words. The AI grades you, explains what to fix, and never just hands over the answer.")
    tabs = st.tabs(["Study from Material", "Ask / Assignment Help", "My Progress"])
    with tabs[0]:
        render_study_tab()
    with tabs[1]:
        render_ask_tab()
    with tabs[2]:
        render_progress_tab()


main()
