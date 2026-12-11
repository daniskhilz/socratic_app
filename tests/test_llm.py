import pickle

import pytest

import llm
from tests.conftest import GOOD_GRADE


# ---------------- JSON extraction / repair ----------------
@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('```\n{"a": [1, 2]}\n```', {"a": [1, 2]}),
        ('Sure! Here you go:\n{"a": 1}\nHope that helps', {"a": 1}),
        ('{"a": 1, "b": [1, 2,],}', {"a": 1, "b": [1, 2]}),
        ("[1, 2, 3]", [1, 2, 3]),
    ],
)
def test_extract_json_variants(text, expected):
    assert llm.extract_json(text) == expected


@pytest.mark.parametrize("bad", ["", "   ", "no json here", "{broken", None])
def test_extract_json_failures(bad):
    with pytest.raises(ValueError):
        llm.extract_json(bad)


def _validator(obj):
    if not isinstance(obj, dict) or "score" not in obj:
        raise ValueError("bad")
    return obj


def test_call_json_repairs_once(fake, default_creds, meter):
    provider = fake(["not json at all", GOOD_GRADE])
    out = llm.call_json("sys", "user", 0.2, default_creds, meter, _validator)
    assert out["score"] == 55
    assert len(provider.calls) == 2
    assert "could not be parsed" in provider.calls[1]["user"]
    assert provider.calls[1]["temp"] == 0.0


def test_call_json_fails_gracefully_after_repair(fake, default_creds, meter):
    provider = fake(["garbage", "still garbage"])
    with pytest.raises(llm.BadOutputError):
        llm.call_json("sys", "user", 0.2, default_creds, meter, _validator)
    assert len(provider.calls) == 2  # exactly one repair, no loops


def test_call_json_validates_required_keys(fake, default_creds, meter):
    fake([{"nope": 1}, GOOD_GRADE])
    assert llm.call_json("s", "u", 0.2, default_creds, meter, _validator)["score"] == 55


# ---------------- safe_err ----------------
def test_safe_err_removes_full_keys():
    key_a, key_b = "gsk_SECRETDEFAULT0000", "AIzaUSERSECRET99999"
    msg = f"401 for key {key_a} and {key_b}"
    out = llm.safe_err(RuntimeError(msg), key_a, key_b)
    assert key_a not in out and key_b not in out
    assert "[hidden]" in out


def test_safe_err_removes_partial_fragments():
    key = "my-custom-key-ABCDEFGHIJ"
    out = llm.safe_err(ValueError("bad token ending ...ABCDEFGHIJ was used"), key)
    assert "ABCDEFGHIJ" not in out


def test_safe_err_pattern_scrub_without_known_key():
    out = llm.safe_err("Incorrect API key provided: gsk_abcdefghijklmnop12345 and Bearer abcdef123456789")
    assert "gsk_abcdefghij" not in out and "abcdef123456789" not in out


def test_safe_err_ignores_empty_and_truncates():
    out = llm.safe_err(RuntimeError("x" * 1000), None, "")
    assert len(out) <= 300


# ---------------- key selection ----------------
def test_user_key_overrides_default(user_creds):
    routes = llm.plan_routes(user_creds)
    assert len(routes) == 1 and routes[0].is_user and routes[0].key == user_creds.user_key


def test_default_order_groq_then_gemini(default_creds):
    assert [r.provider for r in llm.plan_routes(default_creds)] == ["groq", "gemini"]


def test_no_key_raises():
    with pytest.raises(llm.NoKeyError):
        llm.plan_routes(llm.Credentials())


def test_force_provider_with_default(default_creds):
    assert [r.provider for r in llm.plan_routes(default_creds, "gemini")] == ["gemini"]


def test_user_auth_error_does_not_fall_back(fake, user_creds, meter):
    provider = fake([llm.ProviderAuthError()])
    with pytest.raises(llm.AuthError) as info:
        llm.call_llm("s", "u", 0.2, user_creds, meter)
    assert info.value.is_user_key
    assert "check it" in info.value.user_message.lower()
    assert len(provider.calls) == 1  # no retry, no fallback
    assert all(c["key"] == user_creds.user_key for c in provider.calls)
    assert user_creds.default_groq not in {c["key"] for c in provider.calls}


def test_user_key_busy_does_not_use_default(fake, user_creds, meter):
    provider = fake([llm.ProviderFailure()])
    with pytest.raises(llm.BusyError):
        llm.call_llm("s", "u", 0.2, user_creds, meter)
    assert len(provider.calls) == 1


def test_default_falls_back_to_gemini_once(fake, default_creds, meter):
    provider = fake([llm.ProviderFailure(), "from gemini"])
    assert llm.call_llm("s", "u", 0.2, default_creds, meter) == "from gemini"
    assert [c["provider"] for c in provider.calls] == ["groq", "gemini"]
    assert meter["total_calls"] == 1  # a fallback is still one logical call


def test_all_failures_show_busy_message(fake, default_creds, meter):
    fake([llm.ProviderFailure()])
    with pytest.raises(llm.BusyError) as info:
        llm.call_llm("s", "u", 0.2, default_creds, meter)
    assert str(info.value) == llm.BUSY_MESSAGE
    assert "busy" in llm.BUSY_MESSAGE


def test_default_auth_errors_are_not_retried(fake, default_creds, meter):
    provider = fake([llm.ProviderAuthError()])
    with pytest.raises(llm.AuthError) as info:
        llm.call_llm("s", "u", 0.2, default_creds, meter)
    assert not info.value.is_user_key
    assert len(provider.calls) == 2  # one per distinct default key, none repeated


def test_temperatures_constants():
    assert llm.TEMP_GRADING == 0.2 and llm.TEMP_GENERATION == 0.5
    assert llm.GROQ_MODEL == "openai/gpt-oss-120b"
    assert llm.GROQ_BASE_URL == "https://api.groq.com/openai/v1"


# ---------------- rate limiter (cooldown only, no call cap) ----------------
def test_there_is_no_per_session_call_cap(meter):
    assert not hasattr(llm, "MAX_CALLS_PER_SESSION") and not hasattr(llm, "CapReachedError")
    for _ in range(500):
        llm.reserve_call(meter)  # never raises, however many calls
    assert meter["total_calls"] == 500


def test_cooldown_waits_for_remaining_time(monkeypatch, meter):
    monkeypatch.setattr(llm, "COOLDOWN_SECONDS", 3.0)
    now = [100.0]
    slept = []
    clock = lambda: now[0]
    sleep = lambda s: (slept.append(s), now.__setitem__(0, now[0] + s))
    llm.reserve_call(meter, clock=clock, sleep=sleep)
    assert slept == []  # first call never waits
    now[0] += 1.0
    llm.reserve_call(meter, clock=clock, sleep=sleep)
    assert slept == [pytest.approx(2.0)]
    now[0] += 5.0
    llm.reserve_call(meter, clock=clock, sleep=sleep)
    assert len(slept) == 1  # enough time already passed


def test_cooldown_waits_between_two_quick_calls(monkeypatch, meter):
    monkeypatch.setattr(llm, "COOLDOWN_SECONDS", 3.0)
    slept = []
    llm.reserve_call(meter, clock=lambda: 0.0, sleep=slept.append)
    llm.reserve_call(meter, clock=lambda: 0.5, sleep=slept.append)
    assert slept and slept[0] == pytest.approx(2.5)


# ---------------- key secrecy ----------------
def test_keybox_never_reveals_or_pickles():
    kb = llm.KeyBox()
    kb.set("  gsk_supersecretvalue  ", "groq")
    assert kb.active and kb.get() == "gsk_supersecretvalue"
    assert "supersecret" not in repr(kb)
    with pytest.raises(TypeError):
        pickle.dumps(kb)
    kb.clear()
    assert not kb.active


def test_credentials_and_route_repr_hide_keys(user_creds):
    assert "gsk_" not in repr(user_creds)
    assert "gsk_" not in repr(llm.plan_routes(user_creds)[0])


def test_errors_never_contain_keys(fake, user_creds, meter):
    fake([llm.ProviderAuthError()])
    with pytest.raises(llm.AuthError) as info:
        llm.call_llm("s", "u", 0.2, user_creds, meter)
    for key in user_creds.active_keys:
        assert key not in str(info.value)


# ---------------- Claude (user-supplied only) ----------------
@pytest.fixture
def claude_creds():
    return llm.Credentials(
        user_key="sk-ant-api03-USERCLAUDEKEY1234567890",
        user_provider="claude",
        default_groq="gsk_DEFAULTGROQKEY123456",
        default_gemini="AIzaDEFAULTGEMINIKEY12345",
    )


def test_claude_is_a_known_provider():
    assert "claude" in llm.PROVIDERS and llm.PROVIDER_LABELS["claude"] == "Claude"


def test_claude_key_routes_only_to_claude(claude_creds):
    routes = llm.plan_routes(claude_creds)
    assert [(r.provider, r.key, r.is_user) for r in routes] == [("claude", claude_creds.user_key, True)]


def test_claude_is_never_a_default_route(default_creds):
    assert "claude" not in [r.provider for r in llm.plan_routes(default_creds)]
    with pytest.raises(llm.NoKeyError):
        llm.plan_routes(default_creds, "claude")  # no shared Claude key exists


def test_claude_user_key_never_sent_to_other_providers(fake, claude_creds, meter):
    provider = fake([llm.ProviderFailure()])
    with pytest.raises(llm.BusyError):
        llm.call_llm("s", "u", 0.2, claude_creds, meter)
    assert [c["provider"] for c in provider.calls] == ["claude"]
    assert {c["key"] for c in provider.calls} == {claude_creds.user_key}


def test_claude_auth_error_does_not_fall_back(fake, claude_creds, meter):
    provider = fake([llm.ProviderAuthError()])
    with pytest.raises(llm.AuthError) as info:
        llm.call_llm("s", "u", 0.2, claude_creds, meter)
    assert info.value.is_user_key and len(provider.calls) == 1


def test_billing_error_is_clear_and_does_not_fall_back(fake, claude_creds, meter):
    provider = fake([llm.ProviderBillingError()])
    with pytest.raises(llm.BillingError) as info:
        llm.call_llm("s", "u", 0.2, claude_creds, meter)
    assert "no credit" in info.value.user_message
    assert len(provider.calls) == 1


def test_claude_key_is_scrubbed_from_errors(claude_creds):
    msg = llm.safe_err(RuntimeError(f"bad key {claude_creds.user_key}"), *claude_creds.active_keys)
    assert claude_creds.user_key not in msg and "sk-ant-api03" not in msg


@pytest.mark.parametrize(
    "key,provider,owner",
    [
        ("sk-ant-api03-abcdefghij", "groq", "claude"),
        ("gsk_abcdefghijklmnop", "claude", "groq"),
        ("AIzaSyabcdefghijklmnop", "groq", "gemini"),
        ("sk-ant-api03-abcdefghij", "claude", None),
        ("gsk_abcdefghijklmnop", "groq", None),
        ("some-unknown-format-key", "groq", None),
    ],
)
def test_key_provider_mismatch(key, provider, owner):
    assert llm.key_provider_mismatch(key, provider) == owner


def test_dispatch_reaches_claude(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm, "_call_claude", lambda key, system, user, temp: seen.update(key=key, temp=temp) or "ok")
    assert llm._call_provider("claude", "sk-ant-x", "s", "u", 0.2) == "ok"
    assert seen == {"key": "sk-ant-x", "temp": 0.2}


def _fake_anthropic(monkeypatch, behaviours):
    """Replace anthropic.Anthropic with a client whose messages.create plays ``behaviours``."""
    import anthropic

    calls = []

    class _Messages:
        def create(self, **kwargs):
            calls.append(kwargs)
            item = behaviours.pop(0) if len(behaviours) > 1 else behaviours[0]
            if isinstance(item, Exception):
                raise item
            return item

    class _Client:
        def __init__(self, **kwargs):
            self.messages = _Messages()

    monkeypatch.setattr(anthropic, "Anthropic", _Client)
    return calls


def _api_error(cls, status, text):
    """Build an SDK error without depending on the SDK's HTTP library."""
    err = cls.__new__(cls)
    Exception.__init__(err, text)
    err.status_code = status
    err.message = text
    return err


def _reply(text):
    from types import SimpleNamespace

    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


def test_call_claude_returns_text_and_uses_configured_model(monkeypatch):
    calls = _fake_anthropic(monkeypatch, [_reply('{"a": 1}')])
    assert llm._call_claude("sk-ant-x", "sys", "usr", 0.2) == '{"a": 1}'
    assert calls[0]["model"] == llm.CLAUDE_MODEL and calls[0]["system"] == "sys"
    assert calls[0]["temperature"] == 0.2


def test_call_claude_maps_errors(monkeypatch):
    import anthropic

    _fake_anthropic(monkeypatch, [_api_error(anthropic.AuthenticationError, 401, "invalid x-api-key")])
    with pytest.raises(llm.ProviderAuthError):
        llm._call_claude("sk-ant-x", "s", "u", 0.2)
    _fake_anthropic(monkeypatch, [_api_error(anthropic.BadRequestError, 400, "Your credit balance is too low")])
    with pytest.raises(llm.ProviderBillingError):
        llm._call_claude("sk-ant-x", "s", "u", 0.2)
    _fake_anthropic(monkeypatch, [_api_error(anthropic.RateLimitError, 429, "slow down")])
    with pytest.raises(llm.ProviderFailure):
        llm._call_claude("sk-ant-x", "s", "u", 0.2)


def test_call_claude_retries_without_temperature_when_model_rejects_it(monkeypatch):
    import anthropic

    bad = _api_error(anthropic.BadRequestError, 400, "temperature is not supported for this model")
    calls = _fake_anthropic(monkeypatch, [bad, _reply("fine")])
    assert llm._call_claude("sk-ant-x", "s", "u", 0.2) == "fine"
    assert "temperature" in calls[0] and "temperature" not in calls[1]
