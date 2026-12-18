# ruff: noqa: S101
"""
A real page on which homr misreads a clef, read with --clef-key-model.

tests/data/schoepfung-peters-p060.png: Haydn, Die Schöpfung, full score, Leipzig:
C.F. Peters, ca. 1882 (IMSLP #834036, public domain), page 60, at 300 dpi. The tenor
(the 11th staff of the system) starts with a tenor clef (C4) and two sharps. Without
the model homr reads an alto clef (C3) there and every note of the tenor comes out a
third too high: the first bar is F#4 D4 B3 G4 G4 G4 instead of D4 B3 G3 E4 E4 E4. The
other staffs are read the same with and without the model.

Before and after on the command line:
    homr --no-title tests/data/schoepfung-peters-p060.png
    homr --no-title --clef-key-model tests/data/schoepfung-peters-p060.png

The test needs homr's weights (homr --init) and is skipped without them. It downloads
the clef/key model if it is missing, and is skipped without a network.
"""

import os
import shutil
from pathlib import Path

import pytest

from homr import clef_key_model, number_recognition, staff_relations
from homr.main import ProcessingConfig, read_page
from homr.segmentation.config import segnet_path_onnx
from homr.transformer.configs import default_config
from homr.transformer.vocabulary import EncodedSymbol

DATA = Path(__file__).parent / "data"
PAGE = DATA / "schoepfung-peters-p060.png"
TENOR = 10
WEIGHTS = [
    segnet_path_onnx,
    default_config.filepaths.encoder_path,
    default_config.filepaths.decoder_path,
    staff_relations.model_path,
    staff_relations.horizontal_model_path,
    number_recognition.model_path,
]


def _clef_key_model() -> str:
    if not os.path.exists(clef_key_model.model_path):
        try:
            clef_key_model.download_model()
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"cannot download the clef/key model: {e}")
    return clef_key_model.model_path


def _first_bar(symbols: list[EncodedSymbol]) -> list[str]:
    pitches = []
    for symbol in symbols:
        if "barline" in symbol.rhythm:
            break
        if symbol.rhythm.startswith("note"):
            pitches.append(symbol.pitch)
    return pitches


@pytest.mark.skipif(
    not all(os.path.exists(w) for w in WEIGHTS), reason="needs homr's weights (homr --init)"
)
def test_the_tenor_clef_and_its_notes_are_read_with_the_model(tmp_path: Path) -> None:
    page = tmp_path / PAGE.name
    shutil.copy(PAGE, page)
    config = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        transformer_use_gpu=False,
        segnet_use_gpu=False,
        coreml_encoder=False,
        title_detection=False,
        clef_key_model=_clef_key_model(),
    )
    voices, _ = read_page(str(page), config)
    tenor = voices[TENOR]
    assert next(s.rhythm for s in tenor if s.rhythm.startswith("clef")) == "clef_C4"
    assert _first_bar(tenor) == ["D4", "B3", "G3", "E4", "E4", "E4"]
