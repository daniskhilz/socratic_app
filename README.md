# 🎓 Socratic AI Tutor

A Streamlit app that **never hands over the answer**. Students answer questions in their own words; an AI grades them against a *hidden* rubric, explains where and why they went wrong, and lets them retry. Two features:

1. **Study from Material**: upload a PDF/TXT (up to 50 MB) or paste notes and press *Use this text* → questions at four levels (**Recall**, then Socratic **Beginner / Intermediate / Advanced**) → graded practice → summary. A new set never repeats earlier questions from the same material.
2. **Ask / Assignment Help**: a progressive Bloom ladder (Remember → Create). *Assignment help* guides, never solves, and can be based on an uploaded file.

Plus **My Progress** (charts, CSV).

Grading checks that the answer is *correct and answers the question*. The hidden rubric is only a guide, so a correct answer that is not in the rubric still earns credit.

More detail (architecture, limitations and ethics, manual test checklist): [`docs/PROJECT_NOTES.md`](docs/PROJECT_NOTES.md).

## Install and run

```bash
# Windows
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then edit it
py -m streamlit run app.py
```
```bash
# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml     # then edit it
python -m streamlit run app.py
```

## Secrets (the shared default keys)

Edit `.streamlit/secrets.toml` (never commit it; it is in `.gitignore`):

```toml
GROQ_API_KEY = "your-groq-key"      # primary, free at console.groq.com/keys
GEMINI_API_KEY = "your-gemini-key"  # fallback, free at aistudio.google.com/apikey
```
Environment variables with the same names also work. Students can optionally paste **their own** key (Groq, Gemini or Claude) in the sidebar; it lives in session memory only. **Claude is user-supplied only**: there is no shared Claude key, because the Claude API is billed per token.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 150 tests, all LLM calls mocked, no key needed
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI only |
| `llm.py` | Key selection, Groq/Gemini/Claude calls, fallback, JSON parsing/repair, rate limiting, `safe_err` |
| `tutor.py` | Question generation, grading, attempt policy, Bloom ladder, analytics |
| `prompts.py` | All prompt templates |
| `utils.py` | PDF/TXT extraction, chunking, relevance selection |
| `tests/` | pytest suite (unit + UI smoke tests) |

## Configuration

Model names, temperatures, the 3 s cooldown between a session's AI calls and the 15,000-character limit are constants at the top of `llm.py`. Gemini model: `GEMINI_MODEL` (default `gemini-2.5-flash`). Claude model: `CLAUDE_MODEL` (default `claude-haiku-5-5`; use `claude-sonnet-5-5` for stronger grading). The upload limit is `maxUploadSize = 50` (MB) in `.streamlit/config.toml`, mirrored by `MAX_UPLOAD_MB` in `utils.py`.
