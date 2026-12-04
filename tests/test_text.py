from textsleuth.text import count_syllables, profile, split_sentences, words


def test_sentences_keep_offsets():
    text = "First one here.  Second one? Third!\n\nNew paragraph without a stop"
    sents = split_sentences(text)
    assert [s.text for s in sents] == [
        "First one here.",
        "Second one?",
        "Third!",
        "New paragraph without a stop",
    ]
    for s in sents:
        assert text[s.start : s.end] == s.text


def test_abbreviations_do_not_split():
    sents = split_sentences("Dr. Smith met Mr. Jones at 5 p.m. on Friday. They talked.")
    assert len(sents) == 2


def test_words_and_contractions():
    assert words("It's 3.5 times, isn't it?") == ["It's", "3.5", "times", "isn't", "it"]


def test_syllables_rough():
    assert count_syllables("cat") == 1
    assert count_syllables("banana") == 3
    assert count_syllables("make") == 1


def test_profile():
    p = profile("One two three. Four five six.\n\nSeven.")
    assert p["words"] == 7 and p["sentences"] == 3 and p["paragraphs"] == 2
    assert p["ascii_ratio"] == 1.0
