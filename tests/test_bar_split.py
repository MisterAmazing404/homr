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


class SplitBarlineSnapTest(unittest.TestCase):
    """The added barline takes the place of the barline the page shows between its notes, if one is free."""

    @staticmethod
    def _setup(bars: list[float]):  # noqa: ANN205
        import numpy as np  # noqa: PLC0415

        from homr.odyssey_align import OdysseyContext, StaffGeometry  # noqa: PLC0415

        context = OdysseyContext([], np.zeros((10, 10), dtype=np.uint8))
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
