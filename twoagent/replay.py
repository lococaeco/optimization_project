"""Intent Structure Replay (ISR).

Idea: once the model solved a question with some sequence of intents (for
example "EVVF"), we remember that sequence.  Later, a fraction ``epsilon`` of the
rollouts for the same question are forced to follow one of the remembered
sequences.  Only the intent tags are fixed - the instruction text and the
reasoning are generated again by the current policy, so we replay the
*structure*, not the old text.

Each stored structure keeps (trials, successes) and is sampled proportionally
to the smoothed success rate (successes + 1) / (trials + 2).

TODO: the buffer is not saved in checkpoints yet, so resuming a run starts
from an empty buffer.
"""

import random
import re

from .prompts import INTENT_LETTER, ROLES

_INTENT_RE = re.compile(r"^\s*<action>(idle|continue|exploration|backtracking|verification|finalize)</action>")


def is_valid_structure(structure, max_turns):
    """A structure is a string of intent letters that ends with exactly one F (finalize)."""
    return (
        isinstance(structure, str)
        and 1 <= len(structure) <= max_turns
        and structure[-1] == "F"
        and all(letter in "ICEBV" for letter in structure[:-1])
    )


def structure_from_history(history, max_turns):
    """Read the intent letters of all high-level turns of one trajectory."""
    letters = []
    for message in history:
        if message.get("role") != ROLES[0]:
            continue
        match = _INTENT_RE.match(message.get("content", ""))
        if match is None:
            return None
        letters.append(INTENT_LETTER[match.group(1)])
    structure = "".join(letters)
    return structure if is_valid_structure(structure, max_turns) else None


class IntentReplay:
    def __init__(self, max_turns=30, seed=1):
        self.max_turns = max_turns
        self.buffer = {}  # question -> {structure: [trials, successes]}
        self.rng = random.Random(seed)

    def observe(self, question, structure, reward):
        """Update the counts with one finished trajectory. Returns True if a new structure was added."""
        if structure is None:
            return False
        stats = self.buffer.get(question, {})
        if structure in stats:
            stats[structure][0] += 1
            stats[structure][1] += int(reward)
            return False
        if reward == 1:  # a structure enters the buffer on its first success
            self.buffer.setdefault(question, {})[structure] = [1, 1]
            return True
        return False

    def sample(self, question, k):
        stats = self.buffer.get(question)
        if not stats or k <= 0:
            return []
        structures = list(stats)
        weights = [(succ + 1) / (trials + 2) for trials, succ in stats.values()]
        return self.rng.choices(structures, weights=weights, k=k)

    def schedules(self, question, n, epsilon):
        """Return n strings: a replayed structure, or "" for a free rollout."""
        guided = self.sample(question, int(n * epsilon))
        out = guided + [""] * (n - len(guided))
        self.rng.shuffle(out)
        return out

    def num_structures(self):
        return sum(len(v) for v in self.buffer.values())
