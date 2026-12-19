"""
Clefs and key signatures read by a small model before the transformer reads a line,
see --clef-key-model.

When the transformer misreads a line's clef or key, the line's notes are mostly wrong
too. Correcting them afterwards does not work where a clef is printed: a line read with
a tenor clef token can carry the pitches of the printed bass clef. So the model's sure
reading is given to the transformer as the start of the line (StaffPrefix), and it reads
the notes under it.

The model (inkmap's clefkey reader) gets a straightened piece of the page around the
start of each staff, from 1.5 staff spaces before it to 20.5 after it, 6 spaces above
and below its middle line, at 8 pixels per staff space. It reads the clef (G2 G1 C1..C5
F3 F4 F5, percussion, or none printed), the key signature (-7..+7) and the octave of the
clef, each with its probability. The octave is not used: most of its labels on real
pages come from part conventions, not from the clef on the page.

The model (ck5h.onnx) is CC0. homr downloads it from MODEL_URL when the option is
first used, or with homr --init --clef-key-model. It was trained only on public-domain
material: mostly IMSLP scans of Bach's Christmas Oratorio (BWV 248: prints and the
manuscript score P 32), Haydn's Schöpfung and Mozart's Requiem (Breitkopf 1812), and
synthetic pages. The training code:
https://build.opensuse.org/package/show/home:bmwiedemannai:music/clefkey-training
"""

import os
from collections import Counter
from dataclasses import dataclass, replace
from typing import TypeVar

import cv2
import numpy as np
import onnxruntime as ort

from homr import download_utils
from homr.model import MultiStaff, Staff
from homr.point_mapping import PointMapping
from homr.simple_logging import eprint
from homr.transformer.decoder_inference import StaffPrefix
from homr.type_definitions import NDArray

MODEL_URL = "https://www.zq1.de/~bernhard/music/omr/tools/inkmap-omr/models/ck5h.onnx"
MODEL_SHA256 = "2c60dc04bc606c41a68ece5ba5c5d1b9ba6c737d58ea749725b378cc4437baa8"
model_path = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "clef_key_model", "ck5h.onnx"
)

CLEFS = ["G2", "G1", "C1", "C2", "C3", "C4", "C5", "F3", "F4", "F5", "perc", "none"]
UNPITCHED = ("perc", "none")
OCTAVES = [-1, 0, 1]
KEYS = list(range(-7, 8))

CLEF_SURE = 0.98  # the model's probability needed to force its clef,
KEY_SURE = 0.98  # and its key signature

PX_SP = 8  # the model's resolution: pixels per staff space
BEFORE = 1.5  # staff spaces before the start of the staff,
WIDTH = 22  # wide in staff spaces,
HALF_HEIGHT = 6  # above and below the middle line
LINES_PER_STAFF = 5


@dataclass
class LineReading:
    """What the model read at the start of one staff of a line."""

    clef: str
    clef_p: float
    octave: int
    octave_p: float
    key: int
    key_p: float

    def describe(self) -> str:
        return (
            f"{self.clef} {self.clef_p:.3f}, key {self.key} {self.key_p:.3f}, "
            f"8 {self.octave} {self.octave_p:.3f}"
        )


def download_model() -> None:
    """Downloads the model to model_path. ValueError if it is not the expected file."""
    download_utils.download_checked(MODEL_URL, model_path, MODEL_SHA256)


def _softmax(values: NDArray) -> NDArray:
    e = np.exp(values - values.max())
    return e / e.sum()


class ClefKeyModel:
    def __init__(self, path: str) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def read(self, piece: NDArray) -> LineReading:
        """piece: grey (paper white) [96, 176] uint8, as cut_line_start() gives it"""
        x = ((255 - piece.astype(np.float32)) / 255)[None, None]
        clef, octave, key = (o[0] for o in self.session.run(None, {self.input: x}))
        pc, po, pk = _softmax(clef), _softmax(octave), _softmax(key)
        return LineReading(
            CLEFS[int(np.argmax(pc))],
            float(pc.max()),
            OCTAVES[int(np.argmax(po))],
            float(po.max()),
            KEYS[int(np.argmax(pk))],
            float(pk.max()),
        )


_MODELS: dict[str, ClefKeyModel] = {}


def cached(path: str) -> ClefKeyModel:
    """One session per model file for all the pages of a run."""
    if path not in _MODELS:
        _MODELS[path] = ClefKeyModel(path)
    return _MODELS[path]


def _staff_start(image: NDArray, lines: list[float], x: float, unit: float) -> float:
    """Where the staff lines begin near x: the leftmost column where at least four of the
    five lines carry ink, and go on carrying it for a staff space to the right (the
    grid's first point may be up to two spaces off)."""
    height, width = image.shape
    rows = [int(round(y)) for y in lines]
    if min(rows) < 1 or max(rows) >= height - 1:
        return x
    band = np.min(
        np.stack([image[r - 1 : r + 2] for r in rows]), axis=1
    )  # per line: darkest of three rows
    ink = band < 128
    lo = max(int(x - 3 * unit), 0)
    hi = min(int(x + 2 * unit), width - 1)
    run = max(int(unit), 1)
    for column in range(lo, hi):
        if column + run >= width:
            break
        here = ink[:, column].sum()
        lines_with_ink = (ink[:, column : column + run].mean(axis=1) > 0.8).sum()
        if here >= 4 and lines_with_ink >= 4:
            return float(column)
    return x


def cut_line_start(
    image: NDArray, staff: Staff, first_line: int, to_image: PointMapping
) -> NDArray | None:
    """The start of one five-line staff of `staff` (first_line 0, or 5 for the lower
    staff of a grand staff), straightened, from the grey page image the user gave."""
    x_offset, y_offset = to_image((0.0, 0.0))
    x_scale = to_image((1.0, 0.0))[0] - x_offset
    y_scale = to_image((0.0, 1.0))[1] - y_offset
    points = [p for p in staff.grid if len(p.y) >= first_line + LINES_PER_STAFF]
    if len(points) < 2:
        return None
    xs = np.array([x_offset + x_scale * p.x for p in points])
    middles = np.array([y_offset + y_scale * p.y[first_line + 2] for p in points])
    first = [y_offset + y_scale * y for y in points[0].y[first_line : first_line + LINES_PER_STAFF]]
    unit = (first[4] - first[0]) / 4
    if unit <= 1:
        return None
    start = _staff_start(image, first, float(xs[0]), unit)
    # sample at the page's own resolution, then reduce by area as the model's training strips were
    columns = start - BEFORE * unit + np.arange(int(WIDTH * unit))
    rows = np.arange(-int(HALF_HEIGHT * unit), int(HALF_HEIGHT * unit))
    centre = np.interp(columns, xs, middles)
    map_x = np.broadcast_to(columns[None, :], (len(rows), len(columns))).astype(np.float32)
    map_y = (centre[None, :] + rows[:, None]).astype(np.float32)
    piece = cv2.remap(
        image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )
    return cv2.resize(piece, (WIDTH * PX_SP, 2 * HALF_HEIGHT * PX_SP), interpolation=cv2.INTER_AREA)


def read_line(
    model: ClefKeyModel, image: NDArray, staff: Staff, to_image: PointMapping
) -> list[LineReading]:
    """The model's reading of the start of one line: [reading] for a single staff,
    [upper, lower] for a grand staff, [] where it cannot be cut."""
    if not staff.grid:
        return []
    firsts = (0, LINES_PER_STAFF) if staff.is_grandstaff else (0,)
    readings = []
    for first in firsts:
        piece = cut_line_start(image, staff, first, to_image)
        if piece is None:
            return []
        readings.append(model.read(piece))
    return readings


def prefix_of_reading(readings: list[LineReading]) -> StaffPrefix | None:
    """The prefix the model's reading of a line asks for, or None. A single staff gets its
    clef and key where the model is sure of them; a grand staff its key only (it starts
    with two clefs), where both of its staffs show the same one."""
    if not readings or any(r.clef in UNPITCHED or r.clef_p < CLEF_SURE for r in readings):
        return None
    sure_keys = {r.key for r in readings if r.key_p >= KEY_SURE}
    key_sure = len(sure_keys) == 1 and all(r.key_p >= KEY_SURE for r in readings)
    key = f"keySignature_{readings[0].key}" if key_sure else None
    if len(readings) > 1:
        return StaffPrefix(key=key) if key else None
    return StaffPrefix("clef_" + readings[0].clef, key)


@dataclass
class LinePlan:
    """What the model gives one line: a prefix the transformer is forced to start with."""

    readings: list[LineReading]
    force: StaffPrefix | None = None

    def describe(self) -> str:
        read = " / ".join(r.describe() for r in self.readings) or "not read"
        if self.force is not None:
            return f"{read} -> forced {self.force.clef} {self.force.key}"
        return f"{read} -> left to the transformer"


VOICE_MIN = 2  # sure readings of a voice's other lines needed for its majority,
VOICE_SHARE = 0.75  # and the share of them that must agree


def _majority(values: list[str]) -> str | None:
    if len(values) < VOICE_MIN:
        return None
    value, count = Counter(values).most_common(1)[0]
    return value if count >= VOICE_SHARE * len(values) else None


def voice_plans(lines: list[list[LineReading]]) -> list[LinePlan]:
    """The plan of each line of one voice, from the model's readings of its lines in
    reading order."""
    plans = [LinePlan(readings, prefix_of_reading(readings)) for readings in lines]
    _guard_voice(plans)
    return plans


def _guard_voice(plans: list[LinePlan]) -> None:
    """A line's clef or key is not forced where the model surely read most of the voice's
    other lines with another one: a part keeps its clef and key, so one line that stands
    out is more likely misread than changed."""
    for i, plan in enumerate(plans):
        if plan.force is None:
            continue
        others = [p.force for j, p in enumerate(plans) if j != i and p.force is not None]
        for field in ("clef", "key"):
            value = getattr(plan.force, field)
            if value is None:
                continue
            majority = _majority(
                [getattr(p, field) for p in others if getattr(p, field) is not None]
            )
            if majority is not None and majority != value:
                eprint(
                    "Clef/key model: line",
                    i,
                    "of the voice reads",
                    value,
                    "against",
                    majority,
                    "on its other lines: not forced",
                )
                plan.force = replace(plan.force, **{field: None})
        if plan.force.clef is None and plan.force.key is None:
            plan.force = None


LineKey = tuple[int, int]  # (index of the system, voice), as parse_staffs counts them
T = TypeVar("T")


def voices_of(
    systems: list[list[T]], parts: list[tuple[int, ...]], voices: int, together: bool
) -> list[list[tuple[LineKey, T]]]:
    """The lines of each voice in reading order. systems: the staffs of each system;
    parts: the voice of each of them. Lines which don't belong together (the layout
    changes on the page) are voices of their own."""
    result = []
    for voice in range(voices):
        lines = [
            ((k, voice), staffs[part.index(voice)])
            for k, (staffs, part) in enumerate(zip(systems, parts, strict=True))
            if voice in part
        ]
        result += [lines] if together else [[line] for line in lines]
    return result


class ClefKeyReader:
    """The model with the page the user gave, in grey: the model was trained on pieces of
    original pages, cut at their own resolution."""

    def __init__(self, model_path: str, image_path: str) -> None:
        self.model = cached(model_path)
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Failed to read " + image_path)
        self.image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.plans: dict[LineKey, LinePlan] = {}

    def read_lines(
        self,
        systems: list[MultiStaff],
        parts: list[tuple[int, ...]],
        voices: int,
        together: bool,
        to_image: PointMapping,
    ) -> None:
        """Reads the start of every line of the page, before the transformer reads any:
        the lines of a voice check each other (see voices_of for the arguments)."""
        for lines in voices_of([s.staffs for s in systems], parts, voices, together):
            readings = [read_line(self.model, self.image, staff, to_image) for _, staff in lines]
            for (key, _), plan in zip(lines, voice_plans(readings), strict=True):
                self.plans[key] = plan

    def prefix(self, key: LineKey) -> StaffPrefix | None:
        """The prefix the transformer reads the line under."""
        plan = self.plans.get(key)
        if plan is None:
            return None
        eprint("Clef/key model, line", key, ":", plan.describe())
        return plan.force
