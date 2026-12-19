import unittest

import cv2
import numpy as np

from homr.clef_key_model import (
    HALF_HEIGHT,
    PX_SP,
    WIDTH,
    LineReading,
    _staff_start,
    prefix_of_reading,
    voice_plans,
    voices_of,
)
from homr.transformer.decoder_inference import StaffPrefix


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
