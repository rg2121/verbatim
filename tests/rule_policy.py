"""The RulePolicy test fixture: v1's plain ask as Lead decisions, under v2's contract.

Write from the opening passages; return the first legal attempt by I10's rank;
with nothing found, abstain. It calls no model, so a run under it makes v1's
calls alone (the subject check, the draft, and the Verifier and repair where v1
would have repaired). The plan grows it into a full policy only in its
contingency (M9).
"""

from __future__ import annotations

from verbatim.agents.contract import first_by_rank
from verbatim.agents.state import Abstain, Final, Next


class RulePolicy:
    def decide(self, view, facts, refuse, ask):
        if facts.attempts:
            return Final(first_by_rank(facts.attempts))
        if not facts.board:
            return Abstain("the opening search found no passages")
        return Next(("writer",))
