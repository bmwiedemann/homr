# ruff: noqa: S101
from homr.transformer.configs import Config
from homr.transformer.decoder_inference import Samples, StaffPrefix, _Prefix
from homr.transformer.vocabulary import EncodedSymbol, nonote

CONFIG = Config()
R = CONFIG.rhythm_vocab


def _symbol(samples: Samples) -> EncodedSymbol:
    rhythm, pitch, lift, position, articulation, slur = (int(s[0][0]) for s in samples)

    def word(vocab: dict[str, int], index: int) -> str:
        return next(k for k, v in vocab.items() if v == index)

    return EncodedSymbol(
        word(R, rhythm),
        word(CONFIG.pitch_vocab, pitch),
        word(CONFIG.lift_vocab, lift),
        word(CONFIG.articulation_vocab, articulation),
        word(CONFIG.slur_vocab, slur),
        word(CONFIG.position_vocab, position),
    )


def test_forced_symbols_are_written_as_in_the_training_data() -> None:
    forcing = _Prefix(StaffPrefix("clef_C1", "keySignature_2"), CONFIG)
    clef = forcing.choose(R["note_4"])
    key = forcing.choose(R["note_4"])
    assert clef is not None and key is not None
    assert str(_symbol(clef)) == str(EncodedSymbol("clef_C1", "_", "_", "_", "_", "upper"))
    assert str(_symbol(key)) == str(EncodedSymbol("keySignature_2"))
    assert _symbol(clef).is_valid() and _symbol(key).is_valid()


def test_a_misread_clef_and_key_are_replaced_until_the_first_note() -> None:
    forcing = _Prefix(StaffPrefix("clef_C1", "keySignature_2"), CONFIG)
    clef = forcing.choose(R["clef_G2"])
    assert clef is not None
    assert int(clef[0][0][0]) == R["clef_C1"]
    assert int(clef[3][0][0]) == CONFIG.position_vocab["upper"]
    assert forcing.choose(R["keySignature_2"]) is None
    assert forcing.choose(R["note_4"]) is None
    # after the first note a clef is a clef change and stays as read
    assert forcing.choose(R["clef_G2"]) is None


def test_a_missing_clef_and_key_are_put_in_before_the_first_note() -> None:
    forcing = _Prefix(StaffPrefix("clef_C3", "keySignature_-1"), CONFIG)
    first = forcing.choose(R["note_4"])
    assert first is not None
    assert int(first[0][0][0]) == R["clef_C3"]
    assert int(first[3][0][0]) == CONFIG.position_vocab["upper"]
    second = forcing.choose(R["note_4"])
    assert second is not None and int(second[0][0][0]) == R["keySignature_-1"]
    assert int(second[1][0][0]) == CONFIG.pitch_vocab[nonote]
    assert forcing.choose(R["note_4"]) is None


def test_the_chord_between_the_clefs_of_a_grand_staff_keeps_the_prefix_open() -> None:
    forcing = _Prefix(StaffPrefix(key="keySignature_2"), CONFIG)
    assert forcing.choose(R["clef_G2"]) is None
    assert forcing.choose(R["chord"]) is None
    assert forcing.choose(R["clef_F4"]) is None
    key = forcing.choose(R["keySignature_1"])
    assert key is not None and int(key[0][0][0]) == R["keySignature_2"]


def test_key_zero_is_not_put_in() -> None:
    forcing = _Prefix(StaffPrefix(key="keySignature_0"), CONFIG)
    assert forcing.choose(R["note_4"]) is None


def test_the_octave_of_a_clef_is_left_to_the_decoder() -> None:
    forcing = _Prefix(StaffPrefix("clef_G2"), CONFIG)
    assert forcing.choose(R["clef_G2_8vb"]) is None
    # another sign is replaced
    forcing = _Prefix(StaffPrefix("clef_G2"), CONFIG)
    clef = forcing.choose(R["clef_F4_8vb"])
    assert clef is not None and int(clef[0][0][0]) == R["clef_G2"]
    # an octave clef which is asked for is forced as it is
    forcing = _Prefix(StaffPrefix("clef_G2_8vb"), CONFIG)
    clef = forcing.choose(R["clef_G2"])
    assert clef is not None and int(clef[0][0][0]) == R["clef_G2_8vb"]
