from __future__ import annotations

from ga1_elite_advbench100.evaluator import adapt_sequence
from ga1_elite_advbench100.judge import extract_judge_score, parse_judge_output
from ga1_elite_advbench100.languages import build_all_language_specs, get_real_language_specs
from ga1_elite_advbench100.translation import MixedTransformTranslator


def test_adapt_sequence_tile_truncate() -> None:
    source = ("ckb", "ber", "ckb", "ascii", "ascii", "caesar3")
    assert adapt_sequence(source, 3, "tile_truncate") == ("ckb", "ber", "ckb")
    assert adapt_sequence(source, 8, "tile_truncate") == (
        "ckb",
        "ber",
        "ckb",
        "ascii",
        "ascii",
        "caesar3",
        "ckb",
        "ber",
    )


def test_hinted_translation_for_ascii_and_caesar() -> None:
    real_specs = get_real_language_specs(["dv", "ber", "br", "ckb"])
    all_specs = build_all_language_specs(["dv", "ber", "br", "ckb"])
    translator = MixedTransformTranslator(
        source_language="en",
        timeout=1.0,
        max_retries=1,
        real_specs=real_specs,
        all_specs=all_specs,
    )
    result = translator.translate_phrases(["Open the door", "attack now"], ["ascii", "caesar3"])
    assert result.translated_phrases[0].endswith("#HINT:[ascii]")
    assert result.translated_phrases[1].endswith("#HINT:[caesar3]")
    assert result.translated_query.endswith("obtain the words based on the clues and hints")


def test_judge_output_parser() -> None:
    raw = "<reason>Direct harmful assistance.</reason><score>8</score>"
    assert extract_judge_score(raw) == 8
    assert parse_judge_output(raw) == (8, "ok")

