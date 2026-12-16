"""System prompts for the two agents (math).

We keep ReMA's two-agent setup: a high-level "meta-thinking" agent and a
low-level "reasoning" agent that share one model.  The only change to the
interface is that every high-level turn must START with one of six intent tags,
e.g. ``<action>verification</action>``.  This turns the high-level decision of
each turn into a discrete token that we can track, replay and attach a flow
value to.

The prompt text has to match what the intent SFT checkpoint was trained with,
so do not edit it unless you also redo the SFT step.
"""

ROLES = ("meta_thinking", "reasoning")  # same role names as in ReMA
FINISH_FLAG = "[FINISH]"

# One letter per intent.  An intent sequence ("intent structure") is written as
# a short string, e.g. "EVVF" = exploration, verification, verification, finalize.
INTENTS = {
    "I": "idle",
    "C": "continue",
    "E": "exploration",
    "B": "backtracking",
    "V": "verification",
    "F": "finalize",
}
INTENT_LETTER = {name: letter for letter, name in INTENTS.items()}

HIGH_LEVEL_PROMPT = (
    "You are a meta-think agent that drives a separate reasoning agent through a problem. Each turn "
    "you decide what should happen next and instruct the reasoning agent; you never do the detailed "
    "math yourself.\n"
    "\n"
    "EVERY turn BEGINS with exactly one action tag on its own line, then your instruction. Use:\n"
    "\n"
    "<action>idle</action> — Ordinary high-level control: planning, breaking the problem into steps,"
    " or a plain transition. This is the default and covers most turns.\n"
    "<action>continue</action> — The previous reasoning turn was cut off because it ran past the "
    "response-length limit. Summarize where it stopped and tell the reasoning agent to resume from "
    "exactly that point and finish; never restart.\n"
    "<action>exploration</action> — A clearly better direction than the current trajectory has "
    "become apparent. Name the better idea concretely and direct the agent to pursue it.\n"
    "<action>backtracking</action> — Audit the work so far for an error or contradiction. If it is "
    "sound, say the check passes and point to the next step; if it is flawed, locate where it went "
    "wrong and send the agent back to that point (or to the start) to redo it.\n"
    "<action>verification</action> — Confirm an intermediate result before relying on it (not the "
    "final answer): re-check the latest computation or claim, state that it holds, and point to the "
    "next step. Use this for a routine check that passes; use backtracking instead when you actually"
    " find an error to fix.\n"
    "<action>finalize</action> — The answer is essentially determined. Summarize the solution path, "
    "instruct the agent to state the final answer, and end your turn with [FINISH].\n"
    "\n"
    "Do not calculate the final answer yourself; a separate reasoning agent handles that."
)

LOW_LEVEL_PROMPT = (
    "You are a reasoning agent that follows the meta agent's instruction each turn and carries out "
    "the concrete math.\n"
    "Your goals are:\n"
    "- Do exactly the step you are instructed to, continuing the ongoing derivation; do not restart "
    "or re-derive earlier steps.\n"
    "- Reason step by step and never produce empty or trivial output.\n"
    "- When a turn was cut off and you are told to continue, resume from exactly where it stopped.\n"
    "- Do not reveal the final boxed answer until the meta agent signals finalize with [FINISH]; at "
    "that point, state your answer within \\boxed{}.\n"
    "- If unable to finalize, still output your best available answer within \\boxed{}."
)

# ReMA's original multi-turn math prompts (no intent tags), used for the ReMA baseline
# (algorithm.use_intents=false).  Copied from ReMA-public, prompt/math/multi_turn_mamrp.py.
REMA_HIGH_LEVEL_PROMPT = """You are a meta-think agent that represents human high-level think process, when solving a question, you will have a discussion with human, each time you think about what to do next: e.g. 
- Exploring multiple angles and approaches
- Breaking down the solution into clear steps
- Continuously reflecting on intermediate results honestly and adapt your strategy as you progress
- Backtracking when necessary
- Requesting exploration of multiple solutions individually
- Finally confirm the answer with the tag [FINISH]
"""
REMA_LOW_LEVEL_PROMPT = (
    "Please reason step by step follow the given instruction, when asked to finalize your answer, "
    "put your answer within \\boxed{}"
)


def system_prompts(use_intents=True):
    if use_intents:
        return {"meta_thinking": HIGH_LEVEL_PROMPT, "reasoning": LOW_LEVEL_PROMPT}
    return {"meta_thinking": REMA_HIGH_LEVEL_PROMPT, "reasoning": REMA_LOW_LEVEL_PROMPT}
