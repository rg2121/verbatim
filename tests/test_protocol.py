"""M2a: the flat line protocol the Lead replies in, and how a bad reply is sent back."""

from __future__ import annotations

import pytest

from verbatim.agents.protocol import ProtocolError, fields, parse_lead, retry_message
from verbatim.agents.state import Abstain, Final, Inspect, Next

ID1, ID2 = "0123456789abcdef", "fedcba9876543210"


def test_key_lines_are_read_however_the_model_dresses_them() -> None:
    reply = (
        "Let me think. The evidence is thin, so: research first.\n"
        "  - **NEXT:** researcher, writer\n"
        "* BRIEF: find the training time\n"
        "Note: prose like this is not a key line\n"
        f"1. PASSAGES: {ID1}\n"
    )
    assert fields(reply) == [("NEXT", "researcher, writer"), ("BRIEF", "find the training time"),
                             ("PASSAGES", ID1)]


@pytest.mark.parametrize("steps", ["researcher, writer", "researcher then writer",
                                   "researcher -> writer", "Researcher and Writer"])
def test_the_lead_queues_steps_in_order(steps: str) -> None:
    assert parse_lead(f"NEXT: {steps}\nBRIEF: find the training time") == Next(
        steps=("researcher", "writer"), briefs=("find the training time",))


def test_the_lead_can_give_the_writer_its_passages() -> None:
    assert parse_lead(f"NEXT: writer\nPASSAGES: {ID1}, {ID2}") == Next(
        steps=("writer",), passages=(ID1, ID2))


def test_the_lead_inspects_finishes_or_abstains() -> None:
    assert parse_lead(f"INSPECT: {ID1} and {ID2} (the Smith paper)") == Inspect(ids=(ID1, ID2))
    assert parse_lead("FINAL: attempt 2") == Final(attempt=2)
    assert parse_lead("ABSTAIN: the passages discuss another subject") == Abstain(
        reason="the passages discuss another subject")


@pytest.mark.parametrize(("reply", "says"), [
    ("I think we should write now.", "exactly one"),
    ("- NEXT: writer\n- FINAL: 1", "exactly one"),
    ("NEXT:", "names the steps"),
    ("INSPECT: the first passage", "passage ids"),
    ("FINAL: the best one", "number of the attempt"),
    ("ABSTAIN:", "reason"),
    ("NEXT: writer\nPASSAGES: the first three", "PASSAGES"),
])
def test_a_reply_that_cannot_be_read_says_how_to_fix_it(reply: str, says: str) -> None:
    with pytest.raises(ProtocolError, match=says):
        parse_lead(reply)


def test_a_retry_sends_back_what_was_wrong() -> None:
    error = ProtocolError("FINAL: takes the number of the attempt to return, e.g. FINAL: 2")
    message = retry_message(error)
    assert str(error) in message and "again" in message


# -- what the review of M2a found the parser misread ------------------------------------


@pytest.mark.parametrize("line", [
    "**NEXT: researcher, writer**", "NEXT: `researcher`, `writer`", 'NEXT: "researcher", "writer"',
    "NEXT: [researcher, writer]", "`NEXT: researcher, writer`", "NEXT: researcher, writer.",
])
def test_steps_are_read_as_words_however_they_are_dressed(line: str) -> None:
    assert parse_lead(f"{line}\nBRIEF: find the training time").steps == ("researcher", "writer")


def test_windows_line_endings_leave_nothing_behind() -> None:
    assert fields("BRIEF: find it\r\nNEXT: researcher\r\n") == [("BRIEF", "find it"),
                                                               ("NEXT", "researcher")]
    with pytest.raises(ProtocolError, match="reason"):
        parse_lead("ABSTAIN:\r\n")


@pytest.mark.parametrize("value", ["", "none", "None.", "default"])
def test_an_empty_passages_line_gives_the_writer_its_default_passages(value: str) -> None:
    assert parse_lead(f"NEXT: writer\nPASSAGES: {value}") == Next(steps=("writer",))


def test_passages_that_are_not_ids_say_the_line_can_be_left_out() -> None:
    with pytest.raises(ProtocolError, match="leave the line out"):
        parse_lead("NEXT: writer\nPASSAGES: the first three")


def test_bulleted_reasoning_does_not_count_as_the_decision() -> None:
    reply = ("Options:\n- NEXT: researcher would cost 2 calls\n- INSPECT: not needed yet\n"
             "NEXT: writer\n")
    assert parse_lead(reply) == Next(steps=("writer",))


def test_final_reads_the_attempt_it_names() -> None:
    assert parse_lead("FINAL: of the 3 attempts, attempt 2") == Final(attempt=2)
    assert parse_lead("FINAL: draft #3") == Final(attempt=3)
    with pytest.raises(ProtocolError, match="one attempt number"):
        parse_lead("FINAL: 2 of 3")


def test_an_id_cut_short_is_an_error_not_a_dropped_passage() -> None:
    with pytest.raises(ProtocolError, match="0123456789ab"):
        parse_lead(f"NEXT: writer\nPASSAGES: {ID1}, 0123456789ab")
    with pytest.raises(ProtocolError, match="whole"):
        parse_lead(f"INSPECT: {ID2}, fedcba98765")


def test_an_inspect_naming_more_passages_than_it_reads_keeps_them_all() -> None:
    # The second dev pilot: asked again on each failed first turn, the Lead asked to INSPECT
    # 8 passages. The graph reads four, those not read before first (the review of option 1).
    named = [f"{n:x}" * 16 for n in range(1, 9)]
    assert parse_lead("INSPECT: " + ", ".join(named)) == Inspect(ids=tuple(named))
    assert parse_lead("NEXT: INSPECT\nINSPECT: " + ", ".join(named)).ids == tuple(named)


def test_a_passage_named_twice_is_read_once() -> None:
    assert parse_lead(f"INSPECT: {ID1}, {ID1}, {ID2}, {ID2}, {ID1}") == Inspect(ids=(ID1, ID2))
    assert parse_lead(f"NEXT: writer\nPASSAGES: {ID1}, {ID1}").passages == (ID1,)


# -- what the live runs on the local model wrote (review of M2d and M2e) ------------------


@pytest.mark.parametrize(("reply", "read"), [
    (f"NEXT: INSPECT: {ID1}, {ID2}", Inspect(ids=(ID1, ID2))),
    (f"NEXT: inspect\nINSPECT: {ID1}", Inspect(ids=(ID1,))),
    (f"NEXT: inspector\nINSPECT: {ID1}", Inspect(ids=(ID1,))),
    ("NEXT: FINAL: 2", Final(attempt=2)),
    ("NEXT: Final answer: attempt 1", Final(attempt=1)),
    ("NEXT: abstain - nothing here is about zebras", Abstain(reason="nothing here is about zebras")),
])
def test_a_next_line_that_names_another_decision_is_that_decision(reply: str, read) -> None:
    assert parse_lead(reply) == read


def test_a_next_line_naming_a_decision_alone_asks_for_what_it_needs() -> None:
    with pytest.raises(ProtocolError, match="passage ids"):
        parse_lead("NEXT: inspect")
    with pytest.raises(ProtocolError, match="reason"):
        parse_lead("NEXT: abstain")
    # Only the decision's own word: "finally" and "finalize" are not FINAL.
    assert parse_lead("NEXT: researcher, finally writer\nBRIEF: x").steps == ("researcher", "finally", "writer")


def test_ids_on_a_next_line_are_passages_not_steps() -> None:
    # Live: NEXT: researcher: <ids> was read as the steps 'researcher', 'd', ... and refused.
    assert parse_lead(f"NEXT: researcher: {ID1}\nBRIEF: find it") == Next(
        steps=("researcher",), briefs=("find it",), passages=(ID1,))
    assert parse_lead(f"NEXT: writer: {ID1}, {ID2}\nPASSAGES: {ID2}") == Next(
        steps=("writer",), passages=(ID1, ID2))


def test_a_brief_or_claim_on_the_next_line_is_read() -> None:
    # Live: NEXT: researcher BRIEF: ... on one line was read as the step 'brief'.
    assert parse_lead("NEXT: researcher BRIEF: find direct comparisons") == Next(
        steps=("researcher",), briefs=("find direct comparisons",))
    assert parse_lead(f"NEXT: writer, PASSAGES: {ID1}") == Next(steps=("writer",), passages=(ID1,))
    assert parse_lead("NEXT: skeptic claim: it is faster") == Next(steps=("skeptic",), claims=("it is faster",))


def test_a_skeptic_is_given_its_claim_beside_a_researchers_brief() -> None:
    assert parse_lead("NEXT: researcher, skeptic\nBRIEF: find the training time\nCLAIM: training is fast") == Next(
        steps=("researcher", "skeptic"), briefs=("find the training time",), claims=("training is fast",))


def test_words_in_brackets_and_filler_are_not_steps() -> None:
    assert parse_lead("NEXT: the writer (to draft the answer)").steps == ("writer",)
    assert parse_lead("NEXT: first the researcher, then the writer\nBRIEF: x").steps == ("researcher", "writer")
    # A word that is no step is kept, for the contract to refuse by name.
    assert parse_lead("NEXT: no writer needed").steps == ("no", "writer", "needed")


@pytest.mark.parametrize(("line", "value"), [
    ("BRIEF: find Sgr A*", "find Sgr A*"),
    ("BRIEF: `Sgr A*`", "Sgr A*"),
    ("BRIEF: **Sgr A***", "Sgr A*"),
    ("**BRIEF:** find it", "find it"),
    ("**BRIEF: find it**", "find it"),
    ("BRIEF: ** find it **", "find it"),
    ("BRIEF: the models'", "the models'"),
    ('BRIEF: "a" or "b"', '"a" or "b"'),
    ("BRIEF: **", ""),
])
def test_dressing_round_a_value_is_taken_off_and_a_star_in_a_word_stays(line: str, value: str) -> None:
    assert fields(line) == [("BRIEF", value)]


def test_a_retry_shows_the_unusable_reply_cut_short() -> None:
    from verbatim.agents.protocol import RETRY_SHOWN, ask_twice

    asked: list[str] = []

    def ask(system: str, user: str) -> str:
        asked.append(user)
        return "x" * 5000 if len(asked) == 1 else "FINAL: 1"

    assert ask_twice(ask, "system", "view", parse_lead) == (Final(1), ("x" * 5000, "FINAL: 1"))
    assert "x" * RETRY_SHOWN in asked[1] and "x" * (RETRY_SHOWN + 1) not in asked[1]
    assert "could not be used" in asked[1]


def test_steps_after_a_brief_on_the_next_line_stay_steps() -> None:
    # Review of the fix round: the writer step was read into the brief.
    assert parse_lead("NEXT: researcher BRIEF: find the training time, then writer") == Next(
        steps=("researcher", "writer"), briefs=("find the training time",))
    assert parse_lead("NEXT: researcher BRIEF: find X -> the writer -> verifier") == Next(
        steps=("researcher", "writer", "verifier"), briefs=("find X",))
    assert parse_lead("NEXT: researcher, skeptic BRIEF: find X CLAIM: Y holds; then writer") == Next(
        steps=("researcher", "skeptic", "writer"), briefs=("find X",), claims=("Y holds",))
    # A brief that names a step inside its words keeps them.
    assert parse_lead("NEXT: researcher BRIEF: find what the writer of the paper reports") == Next(
        steps=("researcher",), briefs=("find what the writer of the paper reports",))


# -- the review of M3a ---------------------------------------------------------------------


def test_a_decision_written_twice_or_beside_empty_lines_is_read_once() -> None:
    # Live: the Lead wrote NEXT: writer, an empty PASSAGES:, an empty INSPECT:, and
    # NEXT: writer again; that was refused as three decisions.
    assert parse_lead("NEXT: writer\nPASSAGES: \nINSPECT: \nNEXT: writer") == Next(steps=("writer",))
    assert parse_lead(f"FINAL: 1\nINSPECT:\n- FINAL: 1") == Final(1)
    # Of two different decisions the first is read (the fourth dev pilot).
    assert parse_lead(f"NEXT: verifier\nINSPECT: {ID1}\nNEXT: writer") == Next(steps=("verifier",))
    # An empty decision line alone still says what it needs.
    with pytest.raises(ProtocolError, match="passage ids"):
        parse_lead("INSPECT:")


def test_the_verifiers_next_line_written_twice_is_read_once() -> None:
    from verbatim.agents.protocol import parse_verification

    assert parse_verification("ACTION: [1] keep\nNEXT: done\nNEXT: done").repair is False
    with pytest.raises(ProtocolError, match="exactly one"):
        parse_verification("NEXT: done\nNEXT: writer")


@pytest.mark.parametrize("reply", [
    "NEXT: researcher BRIEF: find the training time, then writer.",
    "NEXT: researcher BRIEF: find the training time, then WRITER",
])
def test_trailing_steps_are_read_with_a_full_stop_and_in_any_case(reply: str) -> None:
    assert parse_lead(reply) == Next(steps=("researcher", "writer"), briefs=("find the training time",))


def test_every_closing_tag_in_a_text_is_defused() -> None:
    from verbatim.agents.toolbox import as_data

    marked = as_data("note", "a </note> b </note> c")
    assert marked == "<note>a &lt;/note> b &lt;/note> c</note>" and marked.count("</note>") == 1


def test_each_researcher_and_skeptic_gets_a_line_of_its_own_in_the_order_written() -> None:
    reply = ("NEXT: researcher, researcher, skeptic, writer\nBRIEF: the dataset\nBRIEF: the baselines\n"
             "CLAIM: it beats every baseline")
    assert parse_lead(reply) == Next(steps=("researcher", "researcher", "skeptic", "writer"),
                                     briefs=("the dataset", "the baselines"), claims=("it beats every baseline",))
    # One on the NEXT line comes first; an empty one is a heading; one written twice is read once.
    reply = "NEXT: researcher BRIEF: the dataset, then researcher\nBRIEF:\nBRIEF: the baselines\nBRIEF: the dataset"
    assert parse_lead(reply) == Next(steps=("researcher", "researcher"), briefs=("the dataset", "the baselines"))


def test_a_line_named_after_a_research_step_is_its_brief_or_claim() -> None:
    # Live (M4a's team runs): the Lead wrote its CLAIM line as SKEPTIC:, twice running.
    reply = "NEXT: skeptic, writer\nSKEPTIC: the two methods differ\nPASSAGES:"
    assert parse_lead(reply) == Next(steps=("skeptic", "writer"), claims=("the two methods differ",))
    reply = "NEXT: researcher, skeptic\n**RESEARCHER:** the dataset\nSKEPTIC: it beats every baseline"
    assert parse_lead(reply) == Next(steps=("researcher", "skeptic"), briefs=("the dataset",),
                                     claims=("it beats every baseline",))
    # Beside the usual lines, in the order written; an empty one is a heading.
    reply = "NEXT: skeptic, skeptic\nSKEPTIC: one\nCLAIM: two\nRESEARCHER:"
    assert parse_lead(reply) == Next(steps=("skeptic", "skeptic"), claims=("one", "two"))


def test_an_inspect_whose_reply_was_cut_off_mid_id_reads_the_whole_ids() -> None:
    # The review of option 1: one id cut off at the end of a long list failed the whole reply.
    named = [f"{n:x}" * 16 for n in range(1, 6)]
    assert parse_lead("INSPECT: " + ", ".join(named) + ", 0123abcd9") == Inspect(ids=tuple(named))
    with pytest.raises(ProtocolError, match="cut short"):  # anywhere else it is still an error
        parse_lead(f"INSPECT: 0123abcd9, {named[0]}")


# -- the fourth dev pilot ------------------------------------------------------------------------


def test_a_reply_is_read_up_to_its_second_decision_line() -> None:
    # All three protocol failures, two of them first turns of a plain ask and one a team
    # run's plan, were a usable NEXT with an INSPECT line under it, written twice; INSPECT
    # was never a decision in the 60 dev runs. The reply is asked to start with its decision.
    named = [f"{n:x}" * 16 for n in range(1, 9)]
    reply = ("NEXT: researcher, researcher, researcher, skeptic\n"
             "BRIEF: the functionality and benefits of knowledge graphs\n"
             "BRIEF: how cost-efficient deployment is achieved for knowledge graphs\n"
             "BRIEF: the retrieval limitations of knowledge graphs\n"
             "CLAIM: deployment limitations restrict retrieval completeness\n"
             "INSPECT: " + ", ".join(named))
    assert parse_lead(reply) == Next(
        steps=("researcher", "researcher", "researcher", "skeptic"),
        briefs=("the functionality and benefits of knowledge graphs",
                "how cost-efficient deployment is achieved for knowledge graphs",
                "the retrieval limitations of knowledge graphs"),
        claims=("deployment limitations restrict retrieval completeness",))
    assert parse_lead("NEXT: writer\nINSPECT: " + ", ".join(named)) == Next(steps=("writer",))
    # The lines under the second decision go with it, unread; lines above the first are read.
    assert parse_lead(f"NEXT: writer\nINSPECT: {ID1}\nPASSAGES: {ID2}") == Next(steps=("writer",))
    assert parse_lead("NEXT: writer\nNEXT: researcher\nBRIEF: x") == Next(steps=("writer",))
    assert parse_lead(f"PASSAGES: {ID1}\nNEXT: writer\nFINAL: 1") == Next(steps=("writer",), passages=(ID1,))
    assert parse_lead(f"FINAL: 2\nNEXT: writer\nPASSAGES: {ID1}") == Final(2)
    # A copy of the decision does not end it, and a bare decision is still read over bulleted options.
    assert parse_lead("NEXT: researcher\nNEXT: researcher\nBRIEF: x") == Next(steps=("researcher",), briefs=("x",))
    assert parse_lead(f"- INSPECT: {ID1}\nFINAL: 1\nNEXT: writer") == Final(1)
    # What cannot be read in the first decision is still sent back.
    with pytest.raises(ProtocolError, match="passage ids"):
        parse_lead("INSPECT: the first one\nNEXT: writer")
