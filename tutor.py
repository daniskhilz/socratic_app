from __future__ import annotations

from typing import Any, Optional

import pandas as pd

import llm
import prompts
import utils

# Constants

BLOOM_LEVELS = ("Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create")
DIFFICULTIES = ("Recall", "Beginner", "Intermediate", "Advanced")
MAX_AVOID_QUESTIONS = 40 

PASS_SCORE = 70
PARTIAL_SCORE = 40
MAX_ATTEMPTS = 3
REVEAL_AFTER_ATTEMPTS = 2
MIN_ANSWER_CHARS = 10
MAX_ANSWER_CHARS = 4000
HISTORY_TURNS = 4
GRADING_SOURCE_CHARS = 6000
LADDER_SOURCE_CHARS = 8000
LEAK_NGRAM = 8  

_BLOOM_LOOKUP = {b.lower(): b for b in BLOOM_LEVELS}

# Small helpers

def normalize_bloom(value: Any, default: str = "Understand") -> str:
    return _BLOOM_LOOKUP.get(str(value or "").strip().lower(), default)


def verdict_for(score: int) -> str:
    if score >= PASS_SCORE:
        return "correct"
    if score >= PARTIAL_SCORE:
        return "partial"
    return "incorrect"


def _str_list(value: Any, limit: int = 8) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()][:limit]


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = utils.normalize_for_match(text).split()
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def leaks_reference(feedback: str, reference: str, n: int = LEAK_NGRAM) -> bool:
    if not feedback or not reference:
        return False
    return bool(_word_ngrams(feedback, n) & _word_ngrams(reference, n))


# Question objects


def clean_question(raw: Any, qid: int, source: str = "") -> dict[str, Any]:

    if not isinstance(raw, dict):
        raise ValueError("question is not an object")
    question = str(raw.get("question", "")).strip()
    reference = str(raw.get("reference_answer", "")).strip()
    key_points = _str_list(raw.get("key_points"), 5)
    hints = _str_list(raw.get("hints"), 3)
    if not question or not reference or len(key_points) < 2:
        raise ValueError("question missing required fields")
    if not hints:
        hints = ["Re-read the relevant part of your material and think about why it works that way."]
    quote = str(raw.get("source_quote", "") or "").strip()
    if quote and source and not utils.quote_in_source(quote, source):
        quote = ""  
    return {
        "id": qid,
        "question": question,
        "bloom_level": normalize_bloom(raw.get("bloom_level")),
        "reference_answer": reference,
        "key_points": key_points,
        "hints": hints,
        "source_quote": quote[:400],
    }


def _validate_question_set(
    parsed: Any, source: str, n: int, force_bloom: Optional[str] = None
) -> list[dict[str, Any]]:
    items = parsed.get("questions") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise ValueError("no question list")
    out: list[dict[str, Any]] = []
    for raw in items:
        try:
            q = clean_question(raw, len(out) + 1, source)
        except ValueError:
            continue
        if force_bloom:
            q["bloom_level"] = force_bloom  
        out.append(q)
        if len(out) == n:
            break
    if not out:
        raise ValueError("no valid questions")
    return out


def generate_questions(
    text: str,
    n: int,
    difficulty: str,
    topic: str,
    creds: llm.Credentials,
    meter: dict[str, Any],
    avoid: Optional[list[str]] = None,
    round_no: int = 0,
) -> list[dict[str, Any]]:

    if not 3 <= n <= 10:
        raise ValueError("number of questions must be between 3 and 10")
    if difficulty not in DIFFICULTIES:
        raise ValueError("unknown difficulty")
    topic = utils.neutralize_delimiters((topic or "").strip()[:100])
    source = utils.select_relevant(text, topic, llm.MAX_SOURCE_CHARS, offset=round_no)
    previous = [str(q).strip()[:160] for q in (avoid or []) if str(q).strip()][-MAX_AVOID_QUESTIONS:]
    system = prompts.render(
        prompts.QUESTION_GEN_SYSTEM, difficulty_guide=prompts.DIFFICULTY_GUIDE[difficulty]
    )
    user = prompts.render(
        prompts.QUESTION_GEN_USER,
        n=n,
        difficulty=difficulty,
        topic=topic or "(none)",
        previous=utils.neutralize_delimiters("\n".join(f"- {q}" for q in previous)) or "(none)",
        source=utils.neutralize_delimiters(source),
    )
    force_bloom = "Remember" if difficulty == "Recall" else None
    return llm.call_json(
        system,
        user,
        llm.TEMP_GENERATION,
        creds,
        meter,
        lambda parsed: _validate_question_set(parsed, source, n, force_bloom),
    )


# Grading


def validate_answer(answer: str) -> Optional[str]:
    stripped = (answer or "").strip()
    if len(stripped) < MIN_ANSWER_CHARS:
        return f"Your answer is too short. Please write at least {MIN_ANSWER_CHARS} characters."
    if len(stripped) > MAX_ANSWER_CHARS:
        return f"Your answer is too long. Please keep it under {MAX_ANSWER_CHARS} characters."
    return None


def clean_grade(parsed: Any, reference: str = "") -> dict[str, Any]:

    if not isinstance(parsed, dict):
        raise ValueError("grade is not an object")
    for key in ("score", "feedback"):
        if key not in parsed:
            raise ValueError(f"missing {key}")
    try:
        score = int(round(float(parsed["score"])))
    except (TypeError, ValueError):
        raise ValueError("score is not numeric") from None
    score = max(0, min(100, score))
    feedback = str(parsed.get("feedback", "")).strip()
    if not feedback:
        raise ValueError("empty feedback")

    missed = _str_list(parsed.get("points_missed"))
    hit = _str_list(parsed.get("points_hit"))
    misconceptions = _str_list(parsed.get("misconceptions"))
    next_hint = str(parsed.get("next_hint", "") or "").strip()

    if leaks_reference(feedback, reference):
        feedback = (
            "Your answer is not complete yet. Compare it with the points listed under "
            "'What you missed', then re-read the relevant part of your material and try again."
        )
    if leaks_reference(next_hint, reference):
        next_hint = ""
    missed = [m for m in missed if not leaks_reference(m, reference)]

    return {
        "score": score,
        "verdict": verdict_for(score),  
        "points_hit": hit,
        "points_missed": missed,
        "misconceptions": misconceptions,
        "feedback": feedback,
        "next_hint": next_hint,
    }


def grade_answer(
    question: dict[str, Any],
    answer: str,
    attempt: int,
    source: str,
    creds: llm.Credentials,
    meter: dict[str, Any],
) -> dict[str, Any]:

    problem = validate_answer(answer)
    if problem:
        raise ValueError(problem)
    reference = question.get("reference_answer", "")
    focus = f"{question['question']} {answer}"
    excerpt = utils.select_relevant(source or "", focus, GRADING_SOURCE_CHARS)
    system = prompts.render(prompts.GRADER_SYSTEM)
    user = prompts.render(
        prompts.GRADER_USER,
        attempt=attempt,
        question=utils.neutralize_delimiters(question["question"]),
        bloom_level=question.get("bloom_level", "Understand"),
        key_points="\n".join(f"- {p}" for p in question.get("key_points", [])),
        reference=reference or "(not provided)",
        source=utils.neutralize_delimiters(excerpt) or "(none)",
        answer=utils.neutralize_delimiters(answer.strip()),
    )
    return llm.call_json(
        system,
        user,
        llm.TEMP_GRADING,
        creds,
        meter,
        lambda parsed: clean_grade(parsed, reference),
    )


# Attempt policy


def question_status(best_score: int, attempts_used: int, revealed: bool) -> dict[str, bool]:

    passed = best_score >= PASS_SCORE
    finished = passed or revealed or attempts_used >= MAX_ATTEMPTS
    return {
        "passed": passed,
        "finished": finished,
        "can_retry": not finished,
        "can_reveal": (not passed) and (not revealed) and attempts_used >= REVEAL_AFTER_ATTEMPTS,
    }


def hint_for(question: dict[str, Any], hints_used: int) -> Optional[str]:
    hints = question.get("hints", [])
    return hints[hints_used] if 0 <= hints_used < len(hints) else None


# Bloom ladder (Feature 2)

def ladder_step(level: str, score: int) -> tuple[str, str]:

    idx = BLOOM_LEVELS.index(normalize_bloom(level))
    if score >= PASS_SCORE:
        if idx == len(BLOOM_LEVELS) - 1:
            return BLOOM_LEVELS[idx], "mastered"
        return BLOOM_LEVELS[idx + 1], "advance"
    if score >= PARTIAL_SCORE:
        return BLOOM_LEVELS[idx], "stay"
    if idx == 0:
        return BLOOM_LEVELS[0], "stay"
    return BLOOM_LEVELS[idx - 1], "drop"


def compact_history(turns: list[dict[str, Any]], limit: int = HISTORY_TURNS) -> str:
    lines: list[str] = []
    for t in turns[-limit:]:
        lines.append(
            f"- [{t.get('bloom_level', '?')}] Q: {str(t.get('question', ''))[:160]} | "
            f"Student answer: {str(t.get('answer', ''))[:240]} | score {t.get('score', 0)} | "
            f"misconceptions: {'; '.join(t.get('misconceptions', []))[:200] or 'none'}"
        )
    return utils.neutralize_delimiters("\n".join(lines)) or "(no history yet)"


def generate_ladder_question(
    mode: str,
    subject: str,
    level: str,
    action: str,
    previous_question: str,
    history: list[dict[str, Any]],
    source: str,
    creds: llm.Credentials,
    meter: dict[str, Any],
    qid: int,
) -> dict[str, Any]:

    if mode not in ("learn", "assign"):
        raise ValueError("unknown mode")
    level = normalize_bloom(level)
    excerpt = utils.select_relevant(source or "", subject, LADDER_SOURCE_CHARS)
    system_tpl = prompts.LADDER_SYSTEM_LEARN if mode == "learn" else prompts.LADDER_SYSTEM_ASSIGN
    system = prompts.render(system_tpl, bloom_level=level)
    if excerpt:
        grounding = "Grounded in the student's course material (see <source_material>)."
    else:
        grounding = "NOT grounded in course material: use general knowledge only."
    user = prompts.render(
        prompts.LADDER_USER,
        action=action,
        bloom_level=level,
        grounding=grounding,
        subject_tag="topic" if mode == "learn" else "assignment",
        subject=utils.neutralize_delimiters(subject.strip()[:3000]),
        previous_question=utils.neutralize_delimiters(previous_question) or "(none)",
        history=compact_history(history),
        source=utils.neutralize_delimiters(excerpt) or "",
    )

    def validate(parsed: Any) -> dict[str, Any]:
        q = clean_question(parsed, qid, excerpt)
        q["bloom_level"] = level 
        q["context_note"] = str(parsed.get("context_note", "") or "").strip()[:600]
        return q

    return llm.call_json(system, user, llm.TEMP_GENERATION, creds, meter, validate)


# Analytics

LOG_COLUMNS = ["time", "feature", "qid", "bloom_level", "attempt", "score", "verdict"]


def log_attempt(
    log: list[dict[str, Any]], feature: str, question: dict[str, Any], attempt: int, grade: dict[str, Any]
) -> None:
    log.append(
        {
            "time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "feature": feature,
            "qid": question["id"],
            "bloom_level": question["bloom_level"],
            "attempt": attempt,
            "score": grade["score"],
            "verdict": grade["verdict"],
        }
    )


def log_frame(log: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(log, columns=LOG_COLUMNS)


def progress_stats(log: list[dict[str, Any]]) -> dict[str, Any]:
    df = log_frame(log)
    if df.empty:
        return {"attempts": 0, "average": 0.0, "highest_level": None, "per_level": pd.Series(dtype=float)}
    passed = df[df["score"] >= PASS_SCORE]["bloom_level"]
    highest = None
    if not passed.empty:
        highest = max(passed, key=lambda b: BLOOM_LEVELS.index(b))
    per_level = (
        df.groupby("bloom_level")["score"].mean().reindex(list(BLOOM_LEVELS)).dropna().round(1)
    )
    return {
        "attempts": int(len(df)),
        "average": round(float(df["score"].mean()), 1),
        "highest_level": highest,
        "per_level": per_level,
    }


def session_summary(questions: list[dict[str, Any]], results: dict[int, dict[str, Any]]) -> dict[str, Any]:

    rows = []
    for q in questions:
        r = results.get(q["id"], {"best": 0, "attempts": 0, "revealed": False})
        rows.append(
            {
                "question_no": q["id"],
                "bloom_level": q["bloom_level"],
                "question": q["question"],
                "best_score": int(r["best"]),
                "attempts": int(r["attempts"]),
                "revealed": bool(r["revealed"]),
                "reference_answer": q["reference_answer"] if r["revealed"] else "",
            }
        )
    df = pd.DataFrame(rows)
    total = round(float(df["best_score"].mean()), 1) if not df.empty else 0.0
    by_bloom = df.groupby("bloom_level")["best_score"].mean().reindex(list(BLOOM_LEVELS)).dropna().round(1)
    weakest = list(by_bloom.sort_values().index[:2]) if len(by_bloom) else []
    weakest = [b for b in weakest if by_bloom[b] < PASS_SCORE]
    return {"frame": df, "total": total, "by_bloom": by_bloom, "weakest": weakest}


def frame_to_csv(df: pd.DataFrame) -> bytes:
    safe = df.copy()
    for col in safe.columns:
        if not pd.api.types.is_numeric_dtype(safe[col]) and not pd.api.types.is_bool_dtype(safe[col]):
            safe[col] = safe[col].astype(object).map(utils.csv_safe)
    return safe.to_csv(index=False).encode("utf-8-sig")
