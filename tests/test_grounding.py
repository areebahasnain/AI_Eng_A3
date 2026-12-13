from client.grounding import NOT_SPECIFIED, check_grounding

OBS = "[1] source: faq.txt | section: ANIMALS (distance: 0.20)\nDogs are welcome on the terrace."


def test_cited_and_retrieved_passes():
    assert check_grounding("Dogs may use the terrace [faq.txt].", OBS) == []


def test_citing_a_file_that_was_not_retrieved_is_flagged():
    warnings = check_grounding("Cats are fine [menu_food.txt].", OBS)
    assert any("menu_food.txt" in w for w in warnings)


def test_answer_without_any_source_is_flagged():
    assert check_grounding("Everything is fine.", OBS)


def test_not_specified_answer_needs_no_source():
    assert check_grounding(NOT_SPECIFIED, OBS) == []
