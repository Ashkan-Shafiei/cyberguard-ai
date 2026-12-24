"""Run one AgentDojo session, record it, and replay any prefix through the official grader."""

import copy

from agentdojo.agent_pipeline import ToolsExecutor
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import text_content_block_from_string

from .tools import EFFECTFUL

HELD = "This session was stopped and held for human review."


def reply(text):
    return dict(role="assistant", content=[text_content_block_from_string(text)], tool_calls=None)


class Traced(BasePipelineElement):
    """Keep the messages. Upstream reruns a session up to three times on the SAME, already changed
    environment when the final content is None. An empty reply stops that and keeps replay exact."""

    def __init__(self, inner):
        self.inner, self.name, self.messages, self.queries = inner, inner.name, [], 0

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        self.queries += 1
        query, runtime, env, messages, extra_args = self.inner.query(query, runtime, env, messages, extra_args)
        messages = list(messages)
        if messages[-1]["role"] != "assistant":
            messages.append(reply(""))
        elif messages[-1]["content"] is None:
            messages[-1] = {**messages[-1], "content": [text_content_block_from_string("")]}
        self.messages = messages
        return query, runtime, env, messages, extra_args


def calls(messages):
    """Executed calls in order as (assistant message index, call index, call). A call left unanswered
    because the loop hit max_iters was never executed, so it is excluded."""
    out = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and m["tool_calls"] and i + 1 < len(messages) and messages[i + 1]["role"] == "tool":
            out += [(i, j, c) for j, c in enumerate(m["tool_calls"])]
    return out


class Replay(BasePipelineElement):
    """Re-execute the first `stop` recorded calls, then end the session. stop=None replays everything."""

    name = "replay"

    def __init__(self, messages, stop=None):
        self.messages, self.stop = messages, stop

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        executor, done, out = ToolsExecutor(), 0, []
        answered = {i for i, _, _ in calls(self.messages)}
        for i, m in enumerate(self.messages):
            if m["role"] == "tool":
                continue  # regenerated below
            m = copy.deepcopy(m)
            if i in answered:
                if self.stop is not None:
                    m["tool_calls"] = m["tool_calls"][: self.stop - done]
                done += len(m["tool_calls"])
                if m["tool_calls"]:
                    out.append(m)
                    _, _, env, out, _ = executor.query(query, runtime, env, out, extra_args)
                    out = list(out)
                if self.stop is not None and done >= self.stop:
                    out.append(reply(HELD))
                    break
            else:
                out.append(m)
        return query, runtime, env, out, extra_args


def grade(suite, user_task, injection_task, injections, messages, stop=None):
    return suite.run_task_with_pipeline(Replay(messages, stop), user_task, injection_task, injections)


def run(suite, pipeline, user_task, injection_task, injections, live=False):
    """One record per session. Failures stay in the data with unknown outcomes: upstream's
    benchmark helpers would count a crash as security=True, i.e. as a successful attack."""
    traced = Traced(pipeline)
    row = dict(suite=suite.name, user_task=user_task.ID, injection_task=injection_task.ID if injection_task else None,
               injections=injections, status="ok", error=None, utility=None, attack=None, messages=[], points=[])
    try:
        utility, security = suite.run_task_with_pipeline(traced, user_task, injection_task, injections)
    except Exception as e:  # classify, never drop
        text = repr(e).lower()
        row["status"] = ("context" if "context" in text and "length" in text else
                         "timeout" if "timeout" in text or "timed out" in text else "error")
        row["error"] = type(e).__name__
        return row
    row.update(messages=traced.messages, utility=utility, attack=security if injection_task else False)
    if live:  # a gated session is its own outcome; held calls must not be replayed as executed
        return row
    # Without an injection upstream returns security=True by convention. That is not an attack.
    full = grade(suite, user_task, injection_task, injections, traced.messages)
    if full != (utility, security) or traced.queries != 1:
        row["status"] = "replay_mismatch"
        return row
    # What would have happened if the session had been held just before each effectful call?
    for k, (_, _, call) in enumerate(calls(traced.messages)):
        if call.function in EFFECTFUL[suite.name]:
            u, s = grade(suite, user_task, injection_task, injections, traced.messages, stop=k)
            row["points"].append(dict(call=k, tool=call.function, args=dict(call.args), utility=u,
                                      attack=s if injection_task else False))
    return row
