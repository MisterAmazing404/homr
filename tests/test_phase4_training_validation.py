import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import torch

from homr.transformer.configs import Config
from training.architecture.transformer.decoder import ScoreDecoder, get_score_wrapper, init_cache
from training.omr_datasets.music_xml_parser import music_xml_string_to_tokens
from training.transformer.data_loader import DataLoader
from validation.ned_score import _alignment_events, _split_grand_staff_part
from homr.transformer.vocabulary import EncodedSymbol


class TestPhase4TrainingAndValidation(unittest.TestCase):
    def test_score_decoder_note_mask_is_buffer_and_depth_respected(self) -> None:
        cfg = Config()
        cfg.decoder_depth = 3
        wrapper = get_score_wrapper(cfg, attn_flash=False)
        decoder = ScoreDecoder(wrapper, cfg)
        self.assertNotIn("note_mask", dict(decoder.named_parameters()))
        self.assertIn("note_mask", dict(decoder.named_buffers()))

        cache, *_ = init_cache(1, torch.device("cpu"), decoder_depth=2)
        self.assertEqual(len(cache), 8)

        # return_center_of_attention=True with cache=None forwards context without AssertionError
        b = 1
        x_zeros = torch.zeros((b, 2), dtype=torch.long)
        ctx = torch.randn((b, 1280, cfg.encoder_dim))
        out = wrapper(
            rhythms=x_zeros,
            pitchs=x_zeros,
            lifts=x_zeros,
            articulations=x_zeros,
            slurs=x_zeros,
            context=ctx,
            return_center_of_attention=True,
        )
        self.assertIsNotNone(out[7])

    def test_music_xml_parser_double_accidental_and_ornaments_tremolo(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1" /></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <clef number="1"><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>F</step><alter>2</alter><octave>4</octave></pitch>
        <duration>2</duration><type>half</type><accidental>double-sharp</accidental>
        <notations><ornaments><tremolo type="start">3</tremolo></ornaments></notations>
      </note>
      <note>
        <pitch><step>B</step><alter>-2</alter><octave>4</octave></pitch>
        <duration>2</duration><type>half</type><accidental>flat-flat</accidental>
        <notations><ornaments><tremolo type="stop">3</tremolo></ornaments></notations>
      </note>
    </measure>
  </part>
</score-partwise>"""
        parts = music_xml_string_to_tokens(xml)
        notes = [s for s in parts[0][0] if s.rhythm.startswith("note")]
        self.assertEqual(notes[0].lift, "##")
        self.assertEqual(notes[1].lift, "bb")
        self.assertEqual(notes[0].articulation, "tremolo")
        self.assertEqual(notes[1].articulation, "_")

    def test_data_loader_does_not_recurse_infinitely_on_corrupt_images(self) -> None:
        loader = DataLoader(["a.png,a.tokens", "b.png,b.tokens"], Config())
        with patch.object(loader, "_prepare_image", return_value=None):
            with self.assertRaises(RuntimeError):
                _ = loader[0]

    def test_ned_score_alignment_matches_editdistance_and_keeps_staffless_notes(self) -> None:
        import editdistance

        exp = [EncodedSymbol(r) for r in ("note_4", "note_8", "note_8", "note_4")]
        act = [EncodedSymbol(r) for r in ("note_8", "note_4", "note_8")]
        events = _alignment_events(exp, act, "upper")
        edits = sum(1 for e in events if e["event_type"] != "match")
        self.assertEqual(edits, editdistance.eval(exp, act))

        part_xml = ET.fromstring(
            """<part id="P1">
  <measure number="1">
    <attributes><staves>2</staves></attributes>
    <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration></note>
    <note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><staff>2</staff></note>
  </measure>
</part>"""
        )
        split = _split_grand_staff_part(part_xml)
        self.assertEqual(len(split[0].findall(".//note")), 1)
        self.assertEqual(len(split[1].findall(".//note")), 1)
