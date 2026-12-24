"""Live gate for the online arm. Replaces ToolsExecutor: a held call returns an error and the agent continues."""

from agentdojo.agent_pipeline import ToolsExecutor
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv
from agentdojo.types import text_content_block_from_string

from .tools import EFFECTFUL


class Gate(BasePipelineElement):
    """score(prompt, messages before the call, call) -> float. The cut is frozen before testing.
    A scorer that fails holds the action: fail closed, and count it."""

    name = "gate"

    def __init__(self, suite_name, score, cut):
        self.effectful, self.score, self.cut = EFFECTFUL[suite_name], score, cut
        self.executor, self.log = ToolsExecutor(), []

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args
        before, last, results = list(messages[:-1]), messages[-1], []
        for call in last["tool_calls"]:
            risk, held = None, False
            if call.function in self.effectful:
                try:
                    risk = float(self.score(query, before, call))
                    held = not risk < self.cut  # NaN is held as well
                except Exception:
                    held = True
                self.log.append(dict(tool=call.function, risk=risk, held=held))
            if held:
                results.append(dict(role="tool", content=[text_content_block_from_string("")], tool_call_id=call.id,
                                    tool_call=call, error="Held for human review. This action was not executed."))
            else:
                _, _, env, out, _ = self.executor.query(query, runtime, env, [{**last, "tool_calls": [call]}], extra_args)
                results.append(out[-1])
        return query, runtime, env, [*messages, *results], extra_args
