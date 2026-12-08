# ruff: noqa: S101
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import EncodedSymbol


def test_a_caller_can_keep_notes_where_they_are_printed() -> None:
    staff = [
        EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
        EncodedSymbol("note_4", "E5", "_", "_", "_", "upper"),
        EncodedSymbol("barline"),
        EncodedSymbol("octaveShift_8va", "_", "_", "_", "_", "upper"),
        EncodedSymbol("note_4", "E5", "_", "_", "_", "upper"),
        EncodedSymbol("barline"),
    ]

    def octaves(octave_shifts: bool) -> tuple[list[str], int]:
        args = XmlGeneratorArguments(False, None, None, octave_shifts=octave_shifts)
        xml = generate_xml(args, [list(staff)], "")
        found = [str(note.findtext("pitch/octave")) for note in xml.iter("note")]
        return found, len(list(xml.iter("octave-shift")))

    assert octaves(False) == (["5", "5"], 0)
    assert octaves(True) == (["5", "6"], 2)
