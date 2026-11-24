from notecheck import train_sources as ts


def test_labelled_turns_reads_every_dialogue_format():
    mts = "Doctor: Any fever?\nPatient: No.\nGuest_clinican: Noted.\ncontinued here."
    assert [(t["speaker"], t["text"]) for t in ts.labelled_turns(mts)] == [
        ("doctor", "Any fever?"), ("patient", "No."), ("guest_clinician", "Noted. continued here.")]
    medsynth = "```plaintext\n[doctor]: Hi.\n\n[patient] Hello.\n**Doctor:** How long?\n```"
    assert [(t["n"], t["speaker"], t["text"]) for t in ts.labelled_turns(medsynth)] == [
        (1, "doctor", "Hi."), (2, "patient", "Hello."), (3, "doctor", "How long?")]


def test_note_text_drops_markdown_and_header_lines():
    note = "**1. Subjective:**\n   **History of Present Illness (HPI):**\n   - The patient has knee pain for 3 weeks."
    assert ts.note_text(note).split("\n")[-1] == "The patient has knee pain for 3 weeks."
    assert "Subjective" not in ts.note_text(note) and "History" not in ts.note_text(note)


def test_near_duplicates_of_protected_transcripts_are_dropped():
    test_turns = [{"n": 1, "speaker": "doctor", "text": "one two three four five six seven eight nine ten eleven"}]
    protected = ts._shingles(test_turns)
    copy = {"id": "copy", "turns": test_turns}
    other = {"id": "other", "turns": [{"n": 1, "speaker": "doctor",
                                       "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa"}]}
    assert ts.near_duplicates([copy, other], protected) == {"copy"}
