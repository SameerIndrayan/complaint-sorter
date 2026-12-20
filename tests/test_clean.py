import pytest

from complaint_sorter.clean import clean_text, has_words, normalise, redaction_share

RAW = "On XX/XX/2023 XXXX XXXX charged me {$1,250.00} on my card ending XXXX."


def test_mask_replaces_amount_date_and_names():
    assert clean_text(RAW, "mask") == "On _date_ _redacted_ charged me _amount_ on my card ending _redacted_ ."


def test_drop_removes_placeholders():
    assert clean_text(RAW, "drop") == "On charged me on my card ending ."


def test_keep_only_normalises():
    assert clean_text("I  was\ncharged twice ’twice’", "keep") == "I was charged twice 'twice'"
    assert clean_text(RAW, "keep") == RAW


def test_fully_redacted_date_and_unredacted_date():
    assert clean_text("paid XX/XX/XXXX and 03/15/2022", "mask") == "paid _date_ and _date_"


def test_amount_without_cents():
    assert clean_text("a fee of {$35} again", "mask") == "a fee of _amount_ again"


def test_ordinary_words_with_x_are_left_alone():
    # single X, lower case xx and words like XBox must not be touched
    assert clean_text("I bought an Xbox and paid tax x2", "mask") == "I bought an Xbox and paid tax x2"


def test_bad_mode_raises():
    with pytest.raises(ValueError):
        clean_text("hi", "lower")


def test_normalise_handles_missing():
    assert normalise(None) == ""
    assert normalise(float("nan")) == ""


def test_redaction_share_hand_counted():
    # tokens: On XX/XX/2023 XXXX XXXX charged me {$1,250.00} on my card ending XXXX.
    # 12 tokens, 4 contain XX
    assert redaction_share(RAW) == pytest.approx(4 / 12)
    assert redaction_share("") == 0.0


def test_placeholder_glued_to_word():
    # seen in real narratives: the scrubber leaves XXXX stuck to the next word
    assert clean_text("Wells FargoXXXX said XXXX2020 was late", "mask") == "Wells Fargo _redacted_ said _redacted_ 2020 was late"


@pytest.mark.parametrize("text, expected", [
    ("", False),
    (None, False),  # nan from pandas comes in as a non string
    ("   XXXX  ", False),
    ("XXXX/XXXX", False),  # drop leaves the slash
    ("XX/XX/XXXX.", False),  # drop leaves the full stop
    ("{$250.00} - XX/XX/XXXX", False),  # drop leaves the dash
    ("XXXX@XXXX.com", True),  # drop leaves @ .com and com is two letters, so it counts as a word
    ("!!!", False),
    ("a", False),  # one letter, the word block needs two
    ("___", False),  # underscores are not letters
    ("late fee", True),
    ("XXXX/XXXX escrow", True),
    ("30 days late", True),
    ("12", True),  # two digits count, like an account age
])
def test_has_words(text, expected):
    assert has_words(text) is expected
