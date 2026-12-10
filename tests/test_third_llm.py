"""Dec 7: Groq's free 200,000 tokens a day were used up and Gemini answered 503/429, so the 09:00 and 14:00 runs
made nothing. A third, free text provider (Cloudflare Workers AI) now backs them up with a circuit breaker of its
own, every provider's tokens are logged per run and kept in a shared 24-hour ledger, and a Scout top-up is
skipped when it would eat the Groq tokens the next Maker run needs. Everything here is faked: no network and no
LLM quota."""

import argparse
import json

import pytest

from purffle_shorts import cli
from purffle_shorts import llm as L
from purffle_shorts import media as M
from purffle_shorts import usage as U
from purffle_shorts.config import Settings
from purffle_shorts.utils import PermanentError

# The exact Groq reply of Dec 7 14:15 (tokens per day).
GROQ_TPD = ('groq:openai/gpt-oss-120b: HTTP 429 — {"error":{"message":"Rate limit reached for model '
            '`openai/gpt-oss-120b` in organization `org_x` service tier `on_demand` on tokens per day (TPD): '
            'Limit 200000, Used 199342, Requested 4359. Please try again in 26m38.832s.')


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def ledger(tmp_path):
    clock = Clock()
    led = U.UsageLedger(tmp_path / "llm-usage.json", "maker", now=clock)
    led.clock = clock
    return led


# ------------------------------------------------------------------------------------------------ the ledger
def test_records_tokens_per_provider_and_run(ledger):
    ledger.record("groq", 3000, 1200)
    ledger.record("groq", 2000, 800)
    ledger.record("gemini", 500, 100)
    assert ledger.run == {"groq": [2, 5000, 2000], "gemini": [1, 500, 100]}
    assert ledger.used("groq") == 7000 and ledger.used("gemini") == 600
    line = ledger.summary()
    assert "7,600" in line and "groq 7,000 (2 calls, in 5,000 / out 2,000)" in line
    assert "gemini 600 (1 call, in 500 / out 100)" in line
    assert "193,000 left" in line                        # Groq has a daily figure, Gemini has none


def test_a_second_ledger_object_sees_the_same_file(tmp_path):
    a = U.UsageLedger(tmp_path / "u.json", "maker")
    b = U.UsageLedger(tmp_path / "u.json", "scout")
    a.record("groq", 100, 50)
    b.record("groq", 400, 100)                           # the Scout spends from the same Groq key
    assert a.used("groq") == 650 and b.used("groq") == 650


def test_tokens_older_than_24_hours_do_not_count(ledger):
    ledger.record("groq", 90_000, 10_000)
    ledger.clock.t += 23 * 3600
    ledger.record("groq", 1000, 0)
    assert ledger.used("groq") == 101_000
    ledger.clock.t += 2 * 3600                           # the first call is now 25 hours old
    assert ledger.used("groq") == 1000
    assert ledger.remaining("groq") == 199_000


def test_the_dec7_429_sets_the_limit_and_what_was_used(ledger):
    ledger.record("groq", 10_000, 2_000)
    assert U.parse_daily_limit(GROQ_TPD) == (200000, 199342)
    ledger.note_daily_limit("groq", GROQ_TPD)
    assert ledger.used("groq") == 199_342                # tokens we did not see are accounted for
    assert ledger.remaining("groq") == 658
    ledger.note_daily_limit("groq", "groq: HTTP 429 — per minute (TPM): Limit 8000")   # another 429: ignored
    assert ledger.used("groq") == 199_342


def test_a_changed_daily_limit_is_followed(ledger):
    ledger.note_daily_limit("groq", GROQ_TPD.replace("Limit 200000", "Limit 500000"))
    assert ledger.limit("groq") == 500_000


def test_a_broken_ledger_file_is_replaced_not_fatal(tmp_path):
    p = tmp_path / "u.json"
    p.write_text("{not json", encoding="utf-8")
    led = U.UsageLedger(p, "maker")
    assert led.used("groq") == 0
    led.record("groq", 10, 5)
    assert json.loads(p.read_text(encoding="utf-8"))["events"]["groq"][0][1] == 15


def test_an_unwritable_ledger_never_fails_a_call(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    led = U.UsageLedger(blocker / "sub" / "u.json", "maker")
    led.record("groq", 10, 5)                            # must not raise
    assert led.run["groq"] == [1, 10, 5]


def test_run_need_defaults_then_follows_the_biggest_recent_run(ledger):
    assert ledger.run_need() == U.DEFAULT_RUN_TOKENS
    for total in (20_000, 48_000, 30_000):
        ledger.run = {"groq": [1, total, 0]}
        ledger.finish_run()
    assert ledger.run_need() == int(48_000 * U.RUN_HEADROOM)
    ledger.run = {"groq": [1, 400_000, 0]}
    ledger.finish_run()
    assert ledger.run_need() == U.MAX_RUN_TOKENS         # bounded
    scout = U.UsageLedger(ledger.path, "scout")
    scout.run = {"groq": [1, 5_000_000, 0]}
    scout.finish_run()                                   # only Maker runs size the need
    assert ledger.run_need() == U.MAX_RUN_TOKENS


# ------------------------------------------------------------------------------------------------ top-up guard
def test_topup_is_skipped_when_groq_cannot_cover_the_maker_run_too(ledger):
    ledger.record("groq", 150_000, 0)                    # 50,000 left; a run needs 60,000 and a top-up 25,000
    ok, why = U.topup_guard(ledger)
    assert not ok and "50,000" in why and "keeping them for the Maker run" in why


def test_topup_goes_ahead_with_enough_for_both(ledger):
    ledger.record("groq", 100_000, 0)                    # 100,000 left >= 60,000 + 25,000
    ok, why = U.topup_guard(ledger)
    assert ok and "100,000" in why


def test_topup_guard_at_the_exact_boundary_and_with_custom_needs(ledger):
    ledger.record("groq", 200_000 - 85_000, 0)
    assert U.topup_guard(ledger)[0] is True              # exactly run + top-up
    ledger.record("groq", 1, 0)
    assert U.topup_guard(ledger)[0] is False
    assert U.topup_guard(ledger, run_need=10_000, topup_need=10_000)[0] is True


def test_the_dec7_state_blocks_the_topup(ledger):
    ledger.note_daily_limit("groq", GROQ_TPD)
    ok, _ = U.topup_guard(ledger)
    assert not ok


def test_llm_budget_command_prints_one_line_for_the_launcher(tmp_path, monkeypatch, capsys):
    usage_file = tmp_path / "u.json"
    monkeypatch.setenv("LLM_USAGE_FILE", str(usage_file))
    s = Settings(data_dir=str(tmp_path / "data"))
    assert cli.cmd_llm_budget(argparse.Namespace(), s) == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("BUDGET groq_remaining=200000 ") and "topup=ok" in out
    U.UsageLedger(usage_file, "maker").record("groq", 180_000, 0)
    cli.cmd_llm_budget(argparse.Namespace(), s)
    out = capsys.readouterr().out.strip()
    assert "groq_remaining=20000" in out and "topup=skip" in out and "run_need=60000" in out
    monkeypatch.setenv("MAKER_RUN_TOKENS", "5000")
    monkeypatch.setenv("MAKER_TOPUP_TOKENS", "5000")
    cli.cmd_llm_budget(argparse.Namespace(), s)
    assert "topup=ok" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ the provider
def _cf_settings(**kw):
    base = dict(cloudflare_account_id="acct123", cloudflare_api_token="tok", llm_provider="gemini")
    base.update(kw)
    return Settings(**base)


def test_cloudflare_is_the_last_backup_when_account_and_token_are_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "m")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    monkeypatch.setattr(L, "_auto_model", lambda *a, **k: "")
    llm = L.LLM(_cf_settings())
    assert [p.name for p in llm.providers] == ["gemini", "groq", "cloudflare"]
    cf = llm.providers[-1]
    assert cf.base_url == "https://api.cloudflare.com/client/v4/accounts/acct123/ai/v1"
    assert cf.model == "@cf/openai/gpt-oss-120b" and cf.api_key == "tok"


def test_cloudflare_backup_can_be_switched_off_or_given_another_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "m")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    monkeypatch.setattr(L, "_auto_model", lambda *a, **k: "")
    assert [p.name for p in L.LLM(_cf_settings(cloudflare_text_fallback=False)).providers] == ["gemini"]
    llm = L.LLM(_cf_settings(cloudflare_text_model="@cf/qwen/qwen3-30b-a3b-fp8"))
    assert llm.providers[-1].model == "@cf/qwen/qwen3-30b-a3b-fp8"


def test_no_cloudflare_backup_without_the_account_id(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "m")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    monkeypatch.setattr(L, "_auto_model", lambda *a, **k: "")
    assert [p.name for p in L.LLM(_cf_settings(cloudflare_account_id="")).providers] == ["gemini"]


def test_cloudflare_is_never_picked_as_the_primary_by_auto(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    monkeypatch.setattr(L, "_ollama_up", lambda url: False)
    with pytest.raises(L.LLMError):
        L.resolve_provider_name(Settings())


class _Resp:
    status_code = 200

    def __init__(self, body):
        self._b, self.text = body, json.dumps(body)

    def json(self):
        return self._b


def test_the_openai_compatible_call_reports_the_providers_own_token_counts(monkeypatch):
    body = {"choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1234, "completion_tokens": 567, "total_tokens": 1801}}
    sess = type("S", (), {"post": lambda self, url, **k: _Resp(body)})()
    monkeypatch.setattr(L, "http", lambda: sess)
    p = L.OpenAICompatible(L.PRESETS["groq"], "openai/gpt-oss-120b", "k", L.PRESETS["groq"].base_url)
    p.complete("s", "u", schema={})
    assert p.last_usage == (1234, 567)
    body.pop("usage")                                    # no usage block: about 4 characters a token
    p.complete("s" * 400, "u" * 400, schema={})
    assert p.last_usage == (200, 2)


# ------------------------------------------------------------------------------------------------ the chain
class FakeProvider(L.Provider):
    def __init__(self, name, replies, usage=(1000, 200)):
        self.name, self._replies, self._usage, self.calls = name, list(replies), usage, 0
        self.model = "@cf/openai/gpt-oss-120b" if name == "cloudflare" else "m"

    def complete(self, system, user, *, schema=None, temperature=0.9, max_tokens=4000, **kw):
        self.calls += 1
        r = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(r, Exception):
            raise r
        self.last_usage = self._usage
        return r


def _chain(tmp_path, monkeypatch, *providers, neurons=None):
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(L, "with_retries", lambda fn, attempts=2, base_delay=3, label="": fn())
    llm = L.LLM.__new__(L.LLM)
    llm.settings = Settings(data_dir=str(tmp_path))
    llm.last_used = ""
    llm.providers = list(providers)
    llm.ledger = U.UsageLedger(tmp_path / "u.json", "maker")
    if neurons is not None:
        llm.neurons = neurons
    return llm


def test_cloudflare_answers_when_gemini_and_groq_are_both_down(tmp_path, monkeypatch):
    gem = FakeProvider("gemini", [RuntimeError("gemini: HTTP 503 — high demand")])
    groq = FakeProvider("groq", [RuntimeError(GROQ_TPD)])
    cf = FakeProvider("cloudflare", ['{"ok": true}'], usage=(9000, 1500))
    llm = _chain(tmp_path, monkeypatch, gem, groq, cf)
    assert llm.complete_json("s", "u", schema={}) == {"ok": True}
    assert llm.last_used.startswith("cloudflare")
    assert llm.ledger.run == {"cloudflare": [1, 9000, 1500]}
    assert llm.ledger.used("groq") == 199_342            # the 429 taught the ledger Groq's real state
    line = llm.usage_summary()
    assert "10,500" in line and "cloudflare 10,500 (1 call, in 9,000 / out 1,500)" in line


def test_every_answered_call_is_counted_by_provider(tmp_path, monkeypatch):
    gem = FakeProvider("gemini", ['{"n": 1}'], usage=(700, 300))
    llm = _chain(tmp_path, monkeypatch, gem)
    for _ in range(3):
        llm.complete_json("s", "u", schema={})
    assert llm.ledger.run == {"gemini": [3, 2100, 900]}
    llm.finish_run()
    assert llm.ledger.run_need() == U.MIN_RUN_TOKENS     # 3,000 x 1.25, lifted to the floor


def test_cloudflare_has_its_own_circuit_breaker(tmp_path, monkeypatch):
    err = RuntimeError("cloudflare: HTTP 503 — capacity")
    cf = FakeProvider("cloudflare", [err])
    llm = _chain(tmp_path, monkeypatch, cf)
    for _ in range(2):
        with pytest.raises(L.LLMError):
            llm.complete_json("s", "u", schema={})
    assert llm.circuit_open("cloudflare")
    assert not llm.circuit_open(L.CF_VISION) and not llm.circuit_open("gemini")


def test_a_cloudflare_vision_outage_does_not_switch_the_text_backup_off(tmp_path, monkeypatch):
    llm = _chain(tmp_path, monkeypatch, FakeProvider("cloudflare", ['{"x": 1}']))
    err = RuntimeError("Cloudflare vision: HTTP 503 — busy")
    llm.note_failure(L.CF_VISION, err)
    llm.note_failure(L.CF_VISION, err)
    assert llm.circuit_open(L.CF_VISION) and not llm.circuit_open("cloudflare")
    assert llm.complete_json("s", "u", schema={}) == {"x": 1}


def test_an_open_cloudflare_circuit_goes_last(tmp_path, monkeypatch):
    cf = FakeProvider("cloudflare", ['{"from": "cf"}'])
    gem = FakeProvider("gemini", ['{"from": "gemini"}'])
    llm = _chain(tmp_path, monkeypatch, cf, gem)
    llm._cb_open = {"cloudflare"}
    assert llm.complete_json("s", "u", schema={}) == {"from": "gemini"}
    assert cf.calls == 0


# ------------------------------------------------------------------------------------------------ neuron budget
class _Hist:
    def __init__(self):
        self.meta = {}

    def get_meta(self, k):
        return self.meta.get(k)

    def set_meta(self, k, v):
        self.meta[k] = v


def test_cloudflare_text_spends_neurons_from_the_shared_budget(tmp_path, monkeypatch):
    budget = M.NeuronBudget(_Hist(), 10000, 3500)
    cf = FakeProvider("cloudflare", ['{"ok": 1}'], usage=(10_000, 2_000))
    llm = _chain(tmp_path, monkeypatch, cf, neurons=budget)
    llm.complete_json("s", "u", schema={})
    cost = 10_000 * 31818 / 1e6 + 2_000 * 68182 / 1e6          # 318 + 136 neurons
    assert budget.spent_today() == pytest.approx(cost, abs=0.5)
    assert budget.run == {"text": pytest.approx(cost, abs=0.5)}


def test_text_stops_short_of_the_last_1000_neurons_so_vision_keeps_some(tmp_path, monkeypatch):
    budget = M.NeuronBudget(_Hist(), 10000, 3500)
    budget.record(8900, "image")
    assert not budget.can_spend(200, "text") and budget.can_spend(200, "vision")
    cf = FakeProvider("cloudflare", ['{"ok": 1}'])
    llm = _chain(tmp_path, monkeypatch, cf, neurons=budget)
    with pytest.raises(L.LLMError, match="neuron budget"):
        llm.complete_json("s" * 20_000, "u", schema={})
    assert cf.calls == 0 and llm.circuit_open("cloudflare")      # no call was made, and none is retried


def test_a_budget_refusal_moves_on_to_the_next_provider(tmp_path, monkeypatch):
    budget = M.NeuronBudget(_Hist(), 10000, 3500)
    budget.record(9500, "vision")
    cf = FakeProvider("cloudflare", ['{"from": "cf"}'])
    other = FakeProvider("openrouter", ['{"from": "other"}'])
    llm = _chain(tmp_path, monkeypatch, cf, other, neurons=budget)
    assert llm.complete_json("s", "u", schema={}) == {"from": "other"}


def test_cloudflare_saying_the_allocation_is_gone_switches_text_off_for_the_run(tmp_path, monkeypatch):
    budget = M.NeuronBudget(_Hist(), 10000, 3500)
    err = PermanentError("cloudflare: HTTP 429 — you have used up your daily free allocation of 10,000 neurons, "
                         "please upgrade to Cloudflare's Workers Paid plan (4006)")
    cf = FakeProvider("cloudflare", [err])
    llm = _chain(tmp_path, monkeypatch, cf, neurons=budget)
    with pytest.raises(L.LLMError):
        llm.complete_json("s", "u", schema={})
    assert budget.exhausted and llm.circuit_open("cloudflare")
    assert not budget.can_spend(1, "vision")             # the vision check learns of it too


def test_the_cost_of_a_model_without_a_listed_price_is_estimated_high(tmp_path, monkeypatch):
    budget = M.NeuronBudget(_Hist(), 10000, 3500)
    cf = FakeProvider("cloudflare", ['{"ok": 1}'], usage=(1000, 1000))
    cf.model = "@cf/some/new-model"
    llm = _chain(tmp_path, monkeypatch, cf, neurons=budget)
    llm.complete_json("s", "u", schema={})
    assert budget.spent_today() == pytest.approx(1000 * 40000 / 1e6 + 1000 * 205000 / 1e6, abs=0.5)


# ------------------------------------------------------------------------------------------------ Dec 10 fixes
# The raw replies were not logged: the logs hold only "Extra data: line 1 column 262 (char 261)" (and 295, 316,
# 331, 344 ...), i.e. a complete JSON object that ends at that character followed by more text. These replies have
# that shape: the object, then chatter or a second object.
OBJ = '{"place": "Wat Phou", "country": "Laos", "why": "Khmer temple complex below a sacred mountain"}'


@pytest.mark.parametrize("reply", [
    OBJ + "\n\nLet me know if you need anything else.",
    OBJ + "\n" + '{"place": "Hampi", "country": "India", "why": "x"}',
    OBJ + "```",
    "Here is the JSON:\n" + OBJ + "\nDone.",
    "```json\n" + OBJ + "\n```\nNote: the place is real.",
    OBJ + " }",
])
def test_the_first_complete_json_object_is_the_answer_and_trailing_text_is_ignored(reply):
    assert L.extract_json(reply)["place"] == "Wat Phou"


def test_the_error_position_of_the_logged_failures_is_what_extra_data_means():
    reply = OBJ + "\n" + OBJ
    with pytest.raises(json.JSONDecodeError, match="Extra data"):
        json.loads(reply)                                   # what used to fail, at the column of the first object's end
    assert L.extract_json(reply) == json.loads(OBJ)


def test_a_trailing_comma_inside_the_object_is_still_repaired_not_mistaken_for_a_nested_object():
    assert L.extract_json('{"scenes": [{"x": 1}, {"y": 2},], "n": 3,}') == {"scenes": [{"x": 1}, {"y": 2}], "n": 3}


def test_a_reply_without_any_json_is_still_an_error():
    with pytest.raises(L.LLMError):
        L.extract_json("I cannot help with that.")


@pytest.mark.parametrize("text", [
    "cloudflare:@cf/openai/gpt-oss-120b: empty reply (finish_reason=length)",
    "x: empty reply (finish_reason=length)",
    "openai: reply stopped (finish_reason='length')",
    "anthropic:m: the reply was cut off at the token limit",
    "max completion tokens reached before generating a valid document",
])
def test_every_providers_cut_off_wording_counts_as_truncated(text):
    assert L._is_truncated(RuntimeError(text))
    assert not L._is_truncated(RuntimeError("HTTP 503 high demand"))
    assert not L._is_truncated(RuntimeError("finish_reason=stop"))


def test_a_cut_off_cloudflare_reply_is_retried_once_with_much_more_room(tmp_path, monkeypatch):
    seen = []

    class P(FakeProvider):
        def complete(self, system, user, *, schema=None, temperature=0.9, max_tokens=4000, **kw):
            seen.append(max_tokens)
            if len(seen) == 1:
                raise L.LLMError("cloudflare:@cf/openai/gpt-oss-120b: empty reply (finish_reason=length)")
            self.last_usage = (1000, 5000)
            return '{"ok": 1}'

    cf = P("cloudflare", ["unused"])
    llm = _chain(tmp_path, monkeypatch, cf)
    assert llm.complete_json("s", "u", schema={}, max_tokens=1200) == {"ok": 1}
    assert seen == [1200, 4800]                              # one retry with 4x the room, not Groq's 8k-minute size
    assert llm.last_used.startswith("cloudflare")


def test_cut_off_room_for_a_provider_other_than_groq_is_not_capped_by_groqs_per_minute_limit(tmp_path, monkeypatch):
    seen = []

    class P(FakeProvider):
        def complete(self, system, user, *, schema=None, temperature=0.9, max_tokens=4000, **kw):
            seen.append(max_tokens)
            if len(seen) == 1:
                raise L.LLMError("m: empty reply (finish_reason=length)")
            return '{"ok": 1}'

    llm = _chain(tmp_path, monkeypatch, P("openrouter", ["x"]))
    llm.complete_json("s" * 30_000, "u", schema={}, max_tokens=3000)    # a prompt far beyond Groq's 8k-token minute
    assert seen == [3000, 12000]


def test_cloudflare_text_gets_a_large_reply_budget_and_low_reasoning_effort(monkeypatch):
    sent = []

    class S:
        def post(self, url, json=None, headers=None, timeout=None):
            sent.append(json)
            return _Resp({"choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    monkeypatch.setattr(L, "http", lambda: S())
    cf = L.OpenAICompatible(L.PRESETS["cloudflare"], "@cf/openai/gpt-oss-120b", "tok", "https://x/ai/v1")
    cf.complete("s", "u", schema={}, max_tokens=800, effort="high")
    assert sent[0]["max_tokens"] == L.CF_TEXT_MIN_REPLY_TOKENS == 6000
    assert sent[0]["reasoning_effort"] == "low"                 # whatever was asked
    cf.complete("s", "u", schema={}, max_tokens=9000)
    assert sent[1]["max_tokens"] == 9000 and sent[1]["reasoning_effort"] == "low"
    groq = L.OpenAICompatible(L.PRESETS["groq"], "openai/gpt-oss-120b", "k", L.PRESETS["groq"].base_url)
    groq.complete("s", "u", schema={}, max_tokens=800)
    assert sent[2]["max_tokens"] == L.MIN_REASONING_REPLY_TOKENS and "reasoning_effort" not in sent[2]


def test_cloudflare_drops_reasoning_effort_if_the_endpoint_refuses_it(monkeypatch):
    sent = []

    class S:
        def post(self, url, json=None, headers=None, timeout=None):
            sent.append(dict(json))
            if "reasoning_effort" in json:
                r = _Resp({"errors": [{"message": "unknown field reasoning_effort"}]})
                r.status_code = 400
                return r
            return _Resp({"choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}]})

    monkeypatch.setattr(L, "http", lambda: S())
    cf = L.OpenAICompatible(L.PRESETS["cloudflare"], "@cf/openai/gpt-oss-120b", "tok", "https://x/ai/v1")
    assert cf.complete("s", "u", schema={}) == '{"a": 1}'
    assert "reasoning_effort" in sent[0] and "reasoning_effort" not in sent[1]
    cf.complete("s", "u", schema={})
    assert "reasoning_effort" not in sent[2]                    # remembered for the rest of the run


def test_the_neuron_estimate_for_cloudflare_text_uses_the_larger_reply_budget(tmp_path, monkeypatch):
    budget = M.NeuronBudget(_Hist(), 10000, 3500)
    cf = FakeProvider("cloudflare", ['{"ok": 1}'])
    llm = _chain(tmp_path, monkeypatch, cf, neurons=budget)
    budget.record(8700, "image")                       # 1,300 left above the 1,000 kept for vision: ~300 free
    with pytest.raises(L.LLMError, match="neuron budget"):
        llm.complete_json("s", "u", schema={}, max_tokens=500)       # 6,000 reply tokens = ~409 neurons


# ------------------------------------------------------------------------------------------------ Groq json_validate_failed
# Dec 10: every Scout top-up round failed with Groq's HTTP 400 json_validate_failed ("Failed to validate JSON").
GROQ_JSON_REFUSED = ('{"error":{"message":"Failed to validate JSON. Please adjust your prompt. See \'failed_generation\' '
                     'for more details.","type":"invalid_request_error","code":"json_validate_failed",'
                     '"failed_generation":"{\\"places\\": [{\\"place\\": \\"Wat Phou\\"'
                     '}"}}')


class _R400(_Resp):
    status_code = 400


def test_groq_refusing_its_json_mode_steps_down_to_plain_json_prompting(monkeypatch):
    sent = []

    class S:
        def post(self, url, json=None, headers=None, timeout=None):
            sent.append(json)
            if "response_format" in json:
                return _R400({"error": GROQ_JSON_REFUSED})
            return _Resp({"choices": [{"message": {"content": 'Sure!\n{"places": []}\nHope that helps.'},
                                       "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 4}})

    monkeypatch.setattr(L, "http", lambda: S())
    p = L.OpenAICompatible(L.PRESETS["groq"], "openai/gpt-oss-120b", "k", L.PRESETS["groq"].base_url)
    text = p.complete("system text", "user text", schema={"type": "object"})
    assert L.extract_json(text) == {"places": []}               # chatter around the object does not matter
    assert "response_format" in sent[0] and "response_format" not in sent[1]
    sys1 = sent[1]["messages"][0]["content"]
    assert sys1.startswith("system text") and sys1.endswith(L.PLAIN_JSON_SUFFIX)
    assert '{"type":"object"}' in sys1                          # the schema is in the prompt: nothing enforces it now
    p.complete("system text", "user text", schema={"type": "object"})
    assert "response_format" not in sent[2]                     # remembered: no more refused calls this run
    assert len(sent) == 3


def test_a_cut_off_empty_generation_is_not_mistaken_for_a_json_refusal():
    cut = RuntimeError('groq: HTTP 400 - {"error":{"message":"max completion tokens reached before generating a '
                       'valid document","code":"json_validate_failed","failed_generation":""}}')
    assert L._is_truncated(cut) and not L._is_json_refused(cut)
    assert L._is_json_refused(RuntimeError("groq: HTTP 400 - json_validate_failed"))
    assert not L._is_json_refused(RuntimeError("HTTP 503 high demand"))


def test_a_refused_json_mode_is_not_retried_by_the_chain_as_a_plain_failure(tmp_path, monkeypatch):
    """Through complete_json: the provider answers on its own step-down, so no other provider is needed."""
    class S:
        def post(self, url, json=None, headers=None, timeout=None):
            if "response_format" in json:
                return _R400({"error": GROQ_JSON_REFUSED})
            return _Resp({"choices": [{"message": {"content": '{"ok": true}\n{"ok": false}'},
                                       "finish_reason": "stop"}]})

    monkeypatch.setattr(L, "http", lambda: S())
    groq = L.OpenAICompatible(L.PRESETS["groq"], "openai/gpt-oss-120b", "k", L.PRESETS["groq"].base_url)
    llm = _chain(tmp_path, monkeypatch, groq)
    assert llm.complete_json("s", "u", schema={"type": "object"}) == {"ok": True}


# ------------------------------------------------------------------------------------------------ schema in the prompt
SCHEMA = {"type": "object", "properties": {"places": {"type": "array", "items": {"type": "object"}}},
          "required": ["places"], "additionalProperties": False}


def _capture(monkeypatch):
    sent = []

    class S:
        def post(self, url, json=None, headers=None, timeout=None):
            sent.append(json)
            return _Resp({"choices": [{"message": {"content": '{"places": []}'}, "finish_reason": "stop"}]})

    monkeypatch.setattr(L, "http", lambda: S())
    return sent


def test_json_mode_puts_the_schema_in_the_prompt_because_nothing_enforces_the_keys(monkeypatch):
    """Dec 10: Groq/Cloudflare in JSON mode chose their own key names, so the Scout's rounds found 0 candidates."""
    sent = _capture(monkeypatch)
    groq = L.OpenAICompatible(L.PRESETS["groq"], "openai/gpt-oss-120b", "k", L.PRESETS["groq"].base_url)
    groq.complete("Find places.", "go", schema=SCHEMA)
    assert sent[0]["response_format"] == {"type": "json_object"}
    sysmsg = sent[0]["messages"][0]["content"]
    assert sysmsg.startswith("Find places.") and L.SCHEMA_HINT.strip() in sysmsg and '"places"' in sysmsg


def test_a_strict_schema_is_not_repeated_in_the_prompt(monkeypatch):
    sent = _capture(monkeypatch)
    gem = L.OpenAICompatible(L.PRESETS["gemini"], "gemini-x", "k", L.PRESETS["gemini"].base_url)
    gem.complete("Find places.", "go", schema=SCHEMA)
    assert sent[0]["response_format"]["type"] == "json_schema"
    assert sent[0]["messages"][0]["content"] == "Find places."


def test_a_call_without_a_schema_gets_its_prompt_unchanged(monkeypatch):
    sent = _capture(monkeypatch)
    groq = L.OpenAICompatible(L.PRESETS["groq"], "openai/gpt-oss-120b", "k", L.PRESETS["groq"].base_url)
    groq.complete("Find places.", "go", schema={})
    assert sent[0]["messages"][0]["content"] == "Find places."
