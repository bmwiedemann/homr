import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import cast
from unittest import mock

import cv2
import numpy as np

from homr.clef_key_model import (
    HALF_HEIGHT,
    PX_SP,
    WIDTH,
    ClefKeyReader,
    LineReading,
    _staff_start,
    prefix_of_reading,
    reclef_line,
    voice_plans,
    voices_of,
)
from homr.model import MultiStaff
from homr.point_mapping import PointMapping
from homr.transformer.decoder_inference import StaffPrefix
from homr.transformer.vocabulary import EncodedSymbol


def _reading(
    clef: str = "G2", key: int = 0, clef_p: float = 0.999, key_p: float = 0.999
) -> LineReading:
    return LineReading(clef, clef_p, 0, 0.99, key, key_p)


class TestClefKeyModel(unittest.TestCase):
    def test_a_sure_reading_is_the_prefix(self) -> None:
        self.assertEqual(
            prefix_of_reading([_reading("C3", -2)]), StaffPrefix("clef_C3", "keySignature_-2")
        )

    def test_an_unsure_key_is_left_to_the_transformer(self) -> None:
        self.assertEqual(prefix_of_reading([_reading("F4", 1, key_p=0.9)]), StaffPrefix("clef_F4"))

    def test_an_unsure_clef_forces_nothing(self) -> None:
        self.assertIsNone(prefix_of_reading([_reading("C3", 0, clef_p=0.9)]))

    def test_no_clef_printed_forces_nothing(self) -> None:
        self.assertIsNone(prefix_of_reading([_reading("none", 2)]))
        self.assertIsNone(prefix_of_reading([_reading("perc", 0)]))
        self.assertIsNone(prefix_of_reading([]))

    def test_a_grand_staff_gets_the_key_its_staffs_share(self) -> None:
        self.assertEqual(
            prefix_of_reading([_reading("G2", 3), _reading("F4", 3)]),
            StaffPrefix(key="keySignature_3"),
        )
        self.assertIsNone(prefix_of_reading([_reading("C3", 3), _reading("C4", 2)]))
        self.assertIsNone(prefix_of_reading([_reading("G2", 3), _reading("F4", 3, key_p=0.5)]))

    def test_the_staff_start_is_found_by_its_lines(self) -> None:
        unit = 20
        image = np.full((200, 400), 255, np.uint8)
        lines = [60 + i * unit for i in range(5)]
        for y in lines:
            cv2.line(image, (100, y), (390, y), 0, 2)
        # the grid says the staff starts a staff space and a half to the right
        self.assertAlmostEqual(
            _staff_start(image, [float(y) for y in lines], 130.0, unit), 100, delta=1
        )

    def test_the_model_input_size(self) -> None:
        self.assertEqual((2 * HALF_HEIGHT * PX_SP, WIDTH * PX_SP), (96, 176))

    def test_the_lines_of_each_voice(self) -> None:
        systems = [["S1", "B1"], ["S2", "B2"]]
        self.assertEqual(
            voices_of(systems, [(0, 1), (0, 1)], 2, True),
            [[((0, 0), "S1"), ((1, 0), "S2")], [((0, 1), "B1"), ((1, 1), "B2")]],
        )

    def test_a_voice_hidden_in_a_system_skips_it(self) -> None:
        systems = [["S1", "A1", "B1"], ["S2", "B2"]]
        voices = voices_of(systems, [(0, 1, 2), (0, 2)], 3, True)
        self.assertEqual(voices[1], [((0, 1), "A1")])
        self.assertEqual(voices[2], [((0, 2), "B1"), ((1, 2), "B2")])

    def test_lines_which_dont_belong_together_are_voices_of_their_own(self) -> None:
        # the layout changes on the page: every staff is read on its own
        systems = [["a"], ["b"], ["c"]]
        self.assertEqual(
            voices_of(systems, [(0,)] * 3, 1, False),
            [[((0, 0), "a")], [((1, 0), "b")], [((2, 0), "c")]],
        )


class TestVoiceGuard(unittest.TestCase):
    def test_one_line_against_its_voice_is_not_forced(self) -> None:
        lines = [[_reading("F4", 3)] for _ in range(5)] + [[_reading("C3", 3)]]
        plans = voice_plans(lines)
        self.assertEqual(plans[0].force, StaffPrefix("clef_F4", "keySignature_3"))
        self.assertEqual(plans[5].force, StaffPrefix(key="keySignature_3"))

    def test_a_voice_without_a_clear_majority_is_forced_line_by_line(self) -> None:
        lines = [[_reading("C4")], [_reading("F4")], [_reading("C4")], [_reading("F4")]]
        clefs = [p.force.clef if p.force else None for p in voice_plans(lines)]
        self.assertEqual(clefs, ["clef_C4", "clef_F4", "clef_C4", "clef_F4"])

    def test_a_short_voice_is_not_guarded(self) -> None:
        lines = [[_reading("G2", 1)], [_reading("C1", 1)]]
        clefs = [p.force.clef if p.force else None for p in voice_plans(lines)]
        self.assertEqual(clefs, ["clef_G2", "clef_C1"])

    def test_a_line_without_clef_continues_its_voice(self) -> None:
        lines = [[_reading("F4", 2)], [_reading("none", 0, clef_p=1.0)]]
        plan = voice_plans(lines)[1]
        # not forced: the line is read freely and moved
        self.assertIsNone(plan.force)
        self.assertEqual(plan.move_to, StaffPrefix("clef_F4", "keySignature_2"))

    def test_a_key_printed_on_a_line_without_clef_wins(self) -> None:
        lines = [[_reading("C4", 2)], [_reading("none", 3, clef_p=1.0)]]
        self.assertEqual(voice_plans(lines)[1].move_to, StaffPrefix("clef_C4", "keySignature_3"))

    def test_a_first_line_without_clef_forces_nothing(self) -> None:
        lines = [[_reading("none", 0, clef_p=1.0)], [_reading("G2", 1)]]
        plan = voice_plans(lines)[0]
        self.assertIsNone(plan.force)
        self.assertIsNone(plan.move_to)

    def test_a_line_without_clef_inherits_only_from_the_line_before(self) -> None:
        # the cello may change clef on the unsure line: line 2 must not go back to line 0's
        lines = [[_reading("G2")], [_reading("C4", clef_p=0.9)], [_reading("none", clef_p=1.0)]]
        self.assertIsNone(voice_plans(lines)[2].move_to)

    def test_an_unsure_no_clef_reading_inherits_nothing(self) -> None:
        lines = [[_reading("F4", 2)], [_reading("none", 0, clef_p=0.9)]]
        self.assertIsNone(voice_plans(lines)[1].move_to)


def _line(*tokens: tuple[str, str, str]) -> list[EncodedSymbol]:
    return [EncodedSymbol(rhythm, pitch, lift) for rhythm, pitch, lift in tokens]


class TestContinuedClef(unittest.TestCase):
    def test_notes_keep_their_place_on_the_staff(self) -> None:
        # BGA Nr. 5 S: a soprano line without clef read as G2; its bottom line is C4 in C1
        line = _line(
            ("clef_G2", ".", "."),
            ("keySignature_0", ".", "."),
            ("note_4", "E4", "_"),
            ("note_4", "B4", "_"),
        )
        reclef_line(line, StaffPrefix("clef_C1", "keySignature_0"))
        self.assertEqual([s.rhythm for s in line[:2]], ["clef_C1", "keySignature_0"])
        self.assertEqual([s.pitch for s in line[2:]], ["C4", "G4"])

    def test_notes_following_the_key_follow_the_continued_key(self) -> None:
        line = _line(
            ("clef_G2", ".", "."),
            ("keySignature_0", ".", "."),
            ("note_4", "B4", "_"),
            ("note_4", "C5", "#"),
            ("note_4", "D5", "_"),
        )
        reclef_line(line, StaffPrefix("clef_C1", "keySignature_3"))
        self.assertEqual(line[1].rhythm, "keySignature_3")
        # G# by the key, A# by its own sharp, B by the key
        moved = [(s.pitch, s.lift) for s in line[2:]]
        self.assertEqual(moved, [("G4", "#"), ("A4", "#"), ("B4", "_")])

    def test_a_clef_within_the_line_ends_the_move(self) -> None:
        line = _line(
            ("clef_G2", ".", "."),
            ("note_4", "E4", "_"),
            ("clef_F4", ".", "."),
            ("note_4", "G2", "_"),
        )
        reclef_line(line, StaffPrefix("clef_F4"))
        self.assertEqual([s.pitch for s in line], [".", "G2", ".", "G2"])
        self.assertEqual(line[0].rhythm, "clef_F4")

    def test_a_line_written_without_clef_is_left_alone(self) -> None:
        line = _line(("keySignature_1", ".", "."), ("note_4", "E4", "_"))
        reclef_line(line, StaffPrefix("clef_F4", "keySignature_1"))
        unchanged = [(s.rhythm, s.pitch) for s in line]
        self.assertEqual(unchanged, [("keySignature_1", "."), ("note_4", "E4")])

    def test_after_a_clef_within_the_line_only_the_key_changes(self) -> None:
        line = _line(
            ("clef_G2", ".", "."),
            ("note_4", "F4", "_"),
            ("barline", ".", "."),
            ("clef_F4", ".", "."),
            ("note_4", "F3", "_"),
        )
        reclef_line(line, StaffPrefix("clef_G2", "keySignature_2"))
        notes = [(s.pitch, s.lift) for s in line if s.rhythm.startswith("note")]
        self.assertEqual(notes, [("F4", "#"), ("F3", "#")])

    def test_a_clef_after_the_first_rest_or_barline_is_no_start_clef(self) -> None:
        # a part resting at the start of the line, with a clef change later in it
        line = _line(
            ("measureRest", ".", "."),
            ("barline", ".", "."),
            ("clef_F4", ".", "."),
            ("note_4", "D3", "_"),
        )
        reclef_line(line, StaffPrefix("clef_C4", "keySignature_0"))
        unchanged = [(s.rhythm, s.pitch) for s in line]
        self.assertEqual(
            unchanged,
            [("measureRest", "."), ("barline", "."), ("clef_F4", "."), ("note_4", "D3")],
        )

    def test_an_octave_clef_is_left_alone(self) -> None:
        line = _line(("clef_G2_8vb", ".", "."), ("note_4", "E4", "_"))
        reclef_line(line, StaffPrefix("clef_C4", "keySignature_0"))
        self.assertEqual(
            [(s.rhythm, s.pitch) for s in line], [("clef_G2_8vb", "."), ("note_4", "E4")]
        )

    def test_the_continued_key_is_added_where_none_was_written(self) -> None:
        line = _line(("clef_G2", ".", "."), ("note_4", "F4", "_"))
        reclef_line(line, StaffPrefix("clef_G2", "keySignature_2"))
        self.assertEqual([s.rhythm for s in line], ["clef_G2", "keySignature_2", "note_4"])
        self.assertTrue(line[1].is_valid())
        self.assertEqual(line[2].lift, "#")

    def test_a_key_change_within_the_line_holds_after_it(self) -> None:
        line = _line(
            ("clef_G2", ".", "."),
            ("keySignature_0", ".", "."),
            ("note_4", "B4", "_"),
            ("barline", ".", "."),
            ("keySignature_-1", ".", "."),
            ("note_4", "B4", "b"),
            ("note_4", "E5", "_"),
        )
        reclef_line(line, StaffPrefix("clef_C1", "keySignature_2"))
        moved = [(s.pitch, s.lift) for s in line if s.rhythm.startswith("note")]
        # G under key 2, then G and C under the key -1 printed in the line
        self.assertEqual(moved, [("G4", "_"), ("G4", "_"), ("C5", "_")])

    def test_a_key_written_before_the_clef_is_the_lines_key(self) -> None:
        line = _line(
            ("keySignature_2", ".", "."),
            ("clef_G2", ".", "."),
            ("note_4", "F4", "#"),
            ("note_4", "C5", "#"),
        )
        reclef_line(line, StaffPrefix("clef_C1", "keySignature_2"))
        self.assertEqual([s.rhythm for s in line[:2]], ["keySignature_2", "clef_C1"])
        self.assertEqual([(s.pitch, s.lift) for s in line[2:]], [("D4", "_"), ("A4", "_")])


class TestClefKeyReader(unittest.TestCase):
    def test_the_lines_of_a_page_are_forced_guarded_and_moved(self) -> None:
        # one voice in five systems, and what the model reads at the start of each line
        readings = {
            "line 0": _reading("C3", 1),
            "line 1": _reading("C3", 1),
            "line 2": _reading("F4", 1),  # against its voice: the clef is not forced
            "line 3": _reading("C3", 1),
            "line 4": _reading("none", 0, clef_p=1.0),  # printed without clef
        }
        systems = cast(list[MultiStaff], [SimpleNamespace(staffs=[name]) for name in readings])
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "page.png")
            cv2.imwrite(image, np.zeros((8, 8), np.uint8))
            with (
                mock.patch("homr.clef_key_model.cached"),
                mock.patch(
                    "homr.clef_key_model.read_line",
                    side_effect=lambda _model, _image, staff, _to_image: [readings[staff]],
                ),
            ):
                reader = ClefKeyReader("model.onnx", image)
                reader.read_lines(systems, [(0,)] * 5, 1, True, cast(PointMapping, None))
        c3 = StaffPrefix("clef_C3", "keySignature_1")
        forced = [reader.prefix((k, 0)) for k in range(5)]
        self.assertEqual(forced, [c3, c3, StaffPrefix(key="keySignature_1"), c3, None])
        read = _line(("clef_C3", ".", "."), ("note_4", "E4", "_"))
        reader.after_reading((0, 0), read)
        self.assertEqual(read[1].pitch, "E4")
        # the line without clef, read freely as G2, is moved to C3 and one sharp
        read = _line(("clef_G2", ".", "."), ("keySignature_0", ".", "."), ("note_4", "E4", "_"))
        reader.after_reading((4, 0), read)
        self.assertEqual([s.rhythm for s in read[:2]], ["clef_C3", "keySignature_1"])
        self.assertEqual((read[2].pitch, read[2].lift), ("F3", "#"))
