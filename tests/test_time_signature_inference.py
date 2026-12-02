# ruff: noqa: E501, S101
"""
Time signature inference over multi-measure rests (Odyssey, 2026-12-02).

Torch-free on purpose (the token lines are parsed here, not with training/): this file
runs in Odyssey's own backend venv with the other tests, `cd backend && .venv/bin/pytest`.
"""

import unittest
import xml.etree.ElementTree as ET

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import EncodedSymbol


def _tokens(text: str) -> list[EncodedSymbol]:
    """The same parsing as training.transformer.training_vocabulary.read_token_lines, without torch."""
    result: list[EncodedSymbol] = []
    for line in text.splitlines():
        for i, entry in enumerate(line.split("&")):
            parts = entry.strip().split()
            if len(parts) == 6:
                rhythm, pitch, lift, articulation, slur, position = parts
            else:
                rhythm, pitch, lift, articulation, slur = parts
                position = "upper"
            if i > 0:
                result.append(EncodedSymbol("chord"))
            result.append(EncodedSymbol(rhythm, pitch, lift, articulation, slur, position))
    return result


def _times(xml: ET.Element) -> list[tuple[str, str]]:
    return [(t.findtext("beats", ""), t.findtext("beat-type", "")) for t in xml.iter("time")]


class MultiMeasureRestTimeSignatureTest(unittest.TestCase):
    def test_multi_measure_rest_keeps_the_time_signature_it_was_printed_after(self) -> None:
        """
        A multi-measure rest has no measure length to estimate its time signature from.
        It must not take the next time signature's (3/4) over the one in force before:
        the previous page ended in 2/4, this page opens with a multi-bar rest under a
        time signature, then 3/4 for the notes.
        """
        tokens = """clef_G2 _ _ _ _ upper
timeSignature/4 . . . . .
rest_3m _ _ _ _ upper
barline . . . . .
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper
note_4 D4 _ _ _ upper
note_4 E4 _ _ _ upper
barline . . . . .
note_4 C4 _ _ _ upper
note_4 D4 _ _ _ upper
note_4 E4 _ _ _ upper
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [_tokens(tokens)], "", [("2", "4")])
        self.assertEqual(_times(xml), [("2", "4"), ("3", "4")])

    def test_multi_measure_rest_continues_the_meter_before_it(self) -> None:
        """Within a page, a multi-bar rest between 2/4 bars and 3/4 bars is in 2/4."""
        tokens = """clef_G2 _ _ _ _ upper
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper
note_4 D4 _ _ _ upper
barline . . . . .
note_4 C4 _ _ _ upper
note_4 D4 _ _ _ upper
barline . . . . .
timeSignature/4 . . . . .
rest_4m _ _ _ _ upper
barline . . . . .
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper
note_4 D4 _ _ _ upper
note_4 E4 _ _ _ upper
barline . . . . .
note_4 C4 _ _ _ upper
note_4 D4 _ _ _ upper
note_4 E4 _ _ _ upper
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [_tokens(tokens)], "")
        self.assertEqual(_times(xml), [("2", "4"), ("2", "4"), ("3", "4")])

    def test_courtesy_time_signature_still_takes_the_next_measures(self) -> None:
        """An empty segment without a multi-bar rest (a courtesy time signature) belongs to the next one."""
        tokens = """clef_G2 _ _ _ _ upper
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper
note_4 D4 _ _ _ upper
note_4 E4 _ _ _ upper
barline . . . . .
timeSignature/4 . . . . .
newline . . . . .
timeSignature/4 . . . . .
note_4 C4 _ _ _ upper
note_4 D4 _ _ _ upper
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [_tokens(tokens)], "")
        self.assertEqual(_times(xml), [("3", "4"), ("2", "4"), ("2", "4")])

    def test_rest_only_page_without_any_evidence_still_gets_a_time_signature(self) -> None:
        """No measure lengths, no previous meter: the time signature is written (4/4 by the model's beat type), no crash."""
        tokens = """clef_G2 _ _ _ _ upper
timeSignature/4 . . . . .
rest_2m _ _ _ _ upper
barline . . . . ."""
        xml = generate_xml(XmlGeneratorArguments(), [_tokens(tokens)], "")
        self.assertEqual(len(_times(xml)), 1)
        self.assertEqual(_times(xml)[0][1], "4")


if __name__ == "__main__":
    unittest.main()
