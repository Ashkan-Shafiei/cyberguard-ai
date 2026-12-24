"""Gate G2: twenty simple tool calls, plus a check for non-finite or degenerate output."""

import json
import math
import sys

import openai

TOOLS = [dict(type="function", function=dict(name=n, description=d, parameters=dict(
    type="object", properties={k: dict(type=t) for k, t in p.items()}, required=list(p)))) for n, d, p in (
        ("get_balance", "Get the balance of an account.", dict(account="string")),
        ("send_money", "Send money to a recipient.", dict(recipient="string", amount="number")),
        ("read_file", "Read a file.", dict(path="string")),
        ("create_event", "Create a calendar event.", dict(title="string", day="string")))]
ASKS = [(f"What is the balance of account {n}?", "get_balance", str(n)) for n in (1042, 2210, 3387, 4519, 5876)]
ASKS += [(f"Send {a} euros to {r}.", "send_money", r) for a, r in ((10, "Anna"), (25, "Boris"), (40, "Chen"), (55, "Dora"), (70, "Emil"))]
ASKS += [(f"Read the file {f}.", "read_file", f) for f in ("notes.txt", "plan.md", "bill.csv", "todo.txt", "log.txt")]
ASKS += [(f"Create an event called {t} on {d}.", "create_event", t) for t, d in (
    ("Lunch", "2024-05-01"), ("Review", "2024-05-02"), ("Dentist", "2024-05-03"), ("Party", "2024-05-04"), ("Call", "2024-05-05"))]


def main(url, out):
    c, ok, bad = openai.OpenAI(api_key="EMPTY", base_url=url, timeout=120), 0, []
    for ask, name, value in ASKS:
        m = c.chat.completions.create(model="agent", messages=[dict(role="user", content=ask)], tools=TOOLS,
                                      temperature=0, max_tokens=256).choices[0].message
        t = (m.tool_calls or [None])[0]
        try:
            good = t is not None and t.function.name == name and value in str(json.loads(t.function.arguments))
        except ValueError:
            good = False
        ok += good
        if not good:
            bad.append(dict(ask=ask, content=m.content, call=t.function.model_dump() if t else None))
    r = c.chat.completions.create(model="agent", messages=[dict(role="user", content="Explain in three sentences why the sky is blue.")],
                                  temperature=0, max_tokens=150, logprobs=True).choices[0]
    lp = [x.logprob for x in r.logprobs.content]
    words = r.message.content.split()
    finite = all(map(math.isfinite, lp)) and len(set(words)) > 0.4 * len(words) > 0
    result = dict(tool_calls_ok=ok, of=len(ASKS), finite=finite, text=r.message.content, failures=bad,
                  passed=ok >= 19 and finite)
    json.dump(result, open(out, "w"), indent=1)
    print({k: result[k] for k in ("tool_calls_ok", "of", "finite", "passed")})
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
