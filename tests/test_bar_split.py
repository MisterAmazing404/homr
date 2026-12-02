"""
A bar the model made of two (a skipped barline) is cut where the second begins (Odyssey, 2026-12-02).

Torch-free: builds the symbols by hand.
"""

import unittest
import xml.etree.ElementTree as ET

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import EncodedSymbol as E


def _quarters(n: int) -> list[E]:
    return [E("note_4", "C5", "_", "_", "_", "upper") for _ in range(n)]


def _page(bars: list[list[E]]) -> list[E]:
    symbols = [E("clef_G2", position="upper"), E("keySignature_0"), E("timeSignature/4")]
    for bar in bars:
        symbols.extend(bar)
        symbols.append(E("barline"))
    return symbols


def _lengths(xml: ET.Element) -> list[int]:
    divisions = int(xml.findtext(".//divisions") or 1)
    out = []
    for measure in xml.findall("part/measure"):
        total = sum(int(n.findtext("duration") or 0) for n in measure.findall("note") if n.find("chord") is None)
        out.append(total // divisions)
    return out


class BarSplitTest(unittest.TestCase):
    def test_a_bar_of_two_is_cut_in_two(self) -> None:
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(3), _quarters(3), _quarters(6), _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(_lengths(xml), [3, 3, 3, 3, 3, 3])
        self.assertEqual([t.text for t in xml.findall(".//time/beats")], ["3"])

    def test_a_bar_of_three_is_cut_in_three(self) -> None:
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(3), _quarters(9), _quarters(3), _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(_lengths(xml), [3, 3, 3, 3, 3, 3, 3])

    def test_a_bar_that_is_not_a_multiple_is_left_alone(self) -> None:
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(3), _quarters(3), _quarters(4), _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(_lengths(xml), [3, 3, 4, 3, 3])

    def test_a_note_across_the_middle_stops_the_cut(self) -> None:
        # three half notes are 6 quarters, but the boundary at 3 quarters is inside the second one
        halves = [E("note_2", p, "_", "_", "_", "upper") for p in ("C5", "D5", "E5")]
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(3), _quarters(3), halves, _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(_lengths(xml), [3, 3, 6, 3, 3])

    def test_the_hook_sees_each_added_barline(self) -> None:
        seen: list[tuple[str, str, str]] = []

        def hook(barline: E, before: list[E], after: list[E]) -> None:
            seen.append((barline.rhythm, before[0].pitch, after[0].pitch))

        generate_xml(
            XmlGeneratorArguments(image_positions=False, on_bar_split=hook),
            [_page([_quarters(3), _quarters(3), _quarters(6), _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(seen, [("barline", "C5", "C5")])


if __name__ == "__main__":
    unittest.main()


def _page_no_time(bars: list[list[E]]) -> list[E]:
    symbols = [E("clef_G2", position="upper"), E("keySignature_0")]
    for bar in bars:
        symbols.extend(bar)
        symbols.append(E("barline"))
    return symbols


def _rests(measure: ET.Element) -> list[str]:
    return [n.findtext("type") or "" for n in measure.findall("note") if n.find("rest") is not None]


class PadShortBarTest(unittest.TestCase):
    """A bar can never be shorter than its time signature: it is filled with rests (Odyssey, 2026-12-02)."""

    def test_a_short_bar_gets_a_rest_at_its_end(self) -> None:
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(3), _quarters(3), _quarters(2), _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(_lengths(xml), [3, 3, 3, 3, 3])
        measure = xml.findall("part/measure")[2]
        self.assertEqual(_rests(measure), ["quarter"])
        self.assertEqual(measure.findall("note")[-1].find("rest") is not None, True)

    def test_an_odd_gap_is_filled_with_more_than_one_rest(self) -> None:
        # 2 quarters + an eighth = 2.5 quarters: an eighth rest, not a quarter
        short = [*_quarters(2), E("note_8", "C5", "_", "_", "_", "upper")]
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(3), _quarters(3), short, _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(_lengths(xml), [3, 3, 3, 3, 3])
        self.assertEqual(_rests(xml.findall("part/measure")[2]), ["eighth"])

    def test_the_first_bar_may_be_a_pickup(self) -> None:
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(1), _quarters(3), _quarters(3), _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(_lengths(xml)[0], 1)
        self.assertEqual(_rests(xml.findall("part/measure")[0]), [])

    def test_a_short_first_bar_on_a_later_page_is_not_a_pickup(self) -> None:
        # the page continues the score in 3/4: its first bar is part of it, so it is filled
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page_no_time([_quarters(2), _quarters(3), _quarters(3), _quarters(3)])],
            "",
            [("3", "4")],
        )
        self.assertEqual(_lengths(xml), [3, 3, 3, 3])
        self.assertEqual(_rests(xml.findall("part/measure")[0]), ["quarter"])

    def test_a_later_page_that_prints_the_time_signature_again_is_still_not_a_pickup(self) -> None:
        # Carol of the Bells page 2: the page prints its 3/4 at the top, but it continues the score, so a lone half rest is a short bar
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(2), _quarters(3), _quarters(3), _quarters(3)])],
            "",
            [("3", "4")],
        )
        self.assertEqual(_lengths(xml), [3, 3, 3, 3])
        self.assertEqual(_rests(xml.findall("part/measure")[0]), ["quarter"])

    def test_full_bars_get_nothing(self) -> None:
        xml = generate_xml(
            XmlGeneratorArguments(image_positions=False),
            [_page([_quarters(3), _quarters(3), _quarters(3)])],
            "",
        )
        self.assertEqual(sum(len(_rests(m)) for m in xml.findall("part/measure")), 0)


class SplitBarlineSnapTest(unittest.TestCase):
    """The added barline takes the place of the barline the page shows between its notes, if one is free."""

    @staticmethod
    def _setup(bars: list[float], page=None):  # noqa: ANN001, ANN205
        import numpy as np  # noqa: PLC0415

        from homr.odyssey_align import OdysseyContext, StaffGeometry  # noqa: PLC0415

        context = OdysseyContext([], np.full((300, 1000), 255, dtype=np.uint8) if page is None else page)
        geometry = StaffGeometry(
            system=0, part=0, half=0, line_ys=[100.0, 110.0, 120.0, 130.0, 140.0], x_min=0.0, x_max=1000.0,
            unit=10.0, bars=bars, bar_boxes=[(x - 1, 100.0, 2.0, 40.0) for x in bars], id="0.0.0",
        )
        context.geometry.append(geometry)
        left, right = E("note_4", "C5", "_", "_", "_", "upper"), E("note_4", "D5", "_", "_", "_", "upper")
        for symbol, x in ((left, 400.0), (right, 600.0)):
            symbol.image_coordinates = (x, 120.0)
            symbol.odyssey_system, symbol.odyssey_part = 0, 0
        return context, left, right

    def test_it_takes_the_free_barline_between_the_notes(self) -> None:
        context, left, right = self._setup([100.0, 500.0, 900.0])
        barline = E("barline")
        context.place_split_barline(barline, [left], [right])
        self.assertTrue(barline.snapped)
        self.assertEqual(barline.image_coordinates, (500.0, 120.0))
        self.assertIn(barline.odyssey_id, context.symbols)

    def test_it_leaves_a_barline_another_one_has_taken(self) -> None:
        context, left, right = self._setup([100.0, 500.0, 900.0])
        taken = E("barline")
        taken.image_coordinates, taken.snapped, taken.odyssey_system, taken.odyssey_part = (500.0, 120.0), True, 0, 0
        context.symbols["0.0.0.9"] = taken
        barline = E("barline")
        context.place_split_barline(barline, [left], [right])
        self.assertFalse(barline.snapped)
        self.assertIsNone(barline.odyssey_id)

    def test_without_a_barline_on_the_page_it_stays_unplaced(self) -> None:
        context, left, right = self._setup([100.0, 900.0])
        barline = E("barline")
        context.place_split_barline(barline, [left], [right])
        self.assertFalse(barline.snapped)

    @staticmethod
    def _page(lines_at: list[int]):  # noqa: ANN205
        """A white page with the five staff lines (rows 100..140) and a full-height line at each x in `lines_at`."""
        import numpy as np  # noqa: PLC0415

        page = np.full((300, 1000), 255, dtype=np.uint8)
        for y in (100, 110, 120, 130, 140):
            page[y, :] = 0
        for x in lines_at:
            page[100:141, x - 1 : x + 2] = 0
        return page

    def test_it_finds_the_printed_barline_the_detector_missed(self) -> None:
        # Carol of the Bells p.3: a hairpin ends at the barline and the detector saw none there
        context, left, right = self._setup([100.0, 900.0], self._page([480]))
        barline = E("barline")
        context.place_split_barline(barline, [left], [right])
        self.assertTrue(barline.snapped)
        self.assertAlmostEqual(barline.image_coordinates[0], 480.5, delta=1.5)
        self.assertIn(barline.odyssey_id, context.symbols)
        self.assertIn(barline.image_coordinates[0], context.geometry[0].bars)

    def test_a_stem_beside_a_note_is_not_taken_for_a_barline(self) -> None:
        # a stem the height of the staff right beside the left note (x 400): not a barline
        context, left, right = self._setup([100.0, 900.0], self._page([405]))
        barline = E("barline")
        context.place_split_barline(barline, [left], [right])
        self.assertFalse(barline.snapped)

    def test_it_takes_the_line_nearest_the_middle_when_two_are_there(self) -> None:
        context, left, right = self._setup([100.0, 900.0], self._page([450, 520]))
        barline = E("barline")
        context.place_split_barline(barline, [left], [right])
        self.assertAlmostEqual(barline.image_coordinates[0], 520.5, delta=1.5)

    def test_a_barline_the_model_read_is_moved_onto_the_printed_line(self) -> None:
        # Carol of the Bells p.3 (snippet 1796204859617): the model read the barline but gave it a place
        # beside a note (x 440); the detector missed it, the page shows it at 480
        context, left, right = self._setup([100.0, 900.0], self._page([480]))
        left.snapped = right.snapped = True
        barline = E("barline")
        barline.image_coordinates = (440.0, 120.0)
        geometry = context.geometry[0]
        context._snap_bars_by_ink([left, barline, right], [barline], geometry)
        self.assertTrue(barline.snapped)
        self.assertAlmostEqual(barline.image_coordinates[0], 480.5, delta=1.5)

    def test_a_model_barline_with_no_line_near_it_stays_where_it_was(self) -> None:
        context, left, right = self._setup([100.0, 900.0], self._page([]))
        left.snapped = right.snapped = True
        barline = E("barline")
        barline.image_coordinates = (440.0, 120.0)
        context._snap_bars_by_ink([left, barline, right], [barline], context.geometry[0])
        self.assertFalse(barline.snapped)
        self.assertEqual(barline.image_coordinates[0], 440.0)
