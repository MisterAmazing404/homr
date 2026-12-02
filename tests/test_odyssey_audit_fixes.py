import unittest
from fractions import Fraction
from unittest.mock import MagicMock, patch

import numpy as np
import requests

from homr import download_utils
from homr.model import Staff, StaffPoint
from homr.music_xml_generator import (
    XmlGeneratorArguments,
    _pick_measure_length,
    _split_mixed_chord,
    generate_xml,
)
from homr.noise_filtering import create_grid, create_noise_grid
from homr.segmentation.inference_segnet import merge_patches
from homr.staff_detection import (
    RawStaff,
    StaffAnchor,
    StaffLineSegment,
    break_wide_fragments,
    resample_staff_segment,
)
from homr.bounding_boxes import create_rotated_bounding_box
from homr.staff_dewarping import PiecewiseAffineTransform
from homr.transformer.decoder_inference import detokenize
from homr.transformer.vocabulary import (
    EncodedSymbol,
    _fix_over_eager_tuplets,
    _flatten_chords,
    _remove_duplicated_piches,
)
from homr.triplet_restoration import restore_unmarked_triplets


def _seg_box(x0: int, x1: int, y: int) -> object:
    contour = np.array([[[x0, y - 1]], [[x1, y - 1]], [[x1, y + 1]], [[x0, y + 1]]], dtype=np.int32)
    return create_rotated_bounding_box(contour, 0)


class TestOdysseyAuditFixes(unittest.TestCase):
    def test_merge_patches_averages_logits_not_class_ids(self) -> None:
        # Overlapping border: patch A favours class 0 (bg), patch B favours class 4 (staff).
        # Averaging class IDs (0 + 4) / 2 would fabricate class 2 (notehead).
        # Averaging logits keeps class 0 or 4, never fabricating class 2.
        patch_a = np.zeros((6, 320, 320), dtype=np.float32)
        patch_a[0] = 10.0
        patch_b = np.zeros((6, 320, 320), dtype=np.float32)
        patch_b[4] = 8.0

        merged = merge_patches([patch_a, patch_b], (320, 340), win_size=320, step_size=320)
        classes = np.argmax(merged, axis=0)
        self.assertFalse((classes == 2).any())
        self.assertEqual(int(classes[0, 30]), 0)

    def test_noise_grid_preserves_values_over_255_and_handles_tiny_images(self) -> None:
        rng = np.random.default_rng(1)
        noisy = rng.integers(0, 256, size=(40, 40), dtype=np.uint8)
        grid = create_grid(noisy, 20, 20)
        self.assertNotEqual(grid.dtype, np.uint8)
        self.assertTrue((grid >= 256).any())

        tiny = np.zeros((10, 10), dtype=np.uint8)
        debug = MagicMock(debug=False)
        self.assertIsNone(create_noise_grid(tiny, debug))

    def test_download_file_raises_on_http_error(self) -> None:
        resp = MagicMock()
        resp.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
        with patch("homr.download_utils.requests.get", return_value=resp):
            with self.assertRaises(requests.HTTPError):
                download_utils._download_file("https://example.com/bad.zip", "/tmp/unused.zip")

    def test_staff_point_grand_staff_unit_size_and_empty_grid_guard(self) -> None:
        # Two 5-line staves spaced by 15px within each staff, separated by a 100px inter-staff gap
        y = [10, 25, 40, 55, 70, 170, 185, 200, 215, 230]
        pt = StaffPoint(100.0, y, 0.0)
        self.assertAlmostEqual(pt.average_unit_size, 15.0)
        with self.assertRaises(ValueError):
            Staff([])

    def test_resample_staff_segment_handles_none_lines_without_index_shift(self) -> None:
        # Line 0 missing at x=200; lines 3 and 4 touch -> must null lines 3 & 4, not 2 & 3
        lines = [
            StaffLineSegment(0, [_seg_box(0, 100, 100)]),
            StaffLineSegment(1, [_seg_box(0, 250, 115)]),
            StaffLineSegment(2, [_seg_box(0, 250, 130)]),
            StaffLineSegment(3, [_seg_box(0, 250, 145)]),
            StaffLineSegment(4, [_seg_box(0, 100, 160), _seg_box(180, 250, 146)]),
        ]
        anchor = StaffAnchor(lines, _seg_box(40, 60, 130))
        raw = RawStaff(0, lines, [anchor])
        pts = list(resample_staff_segment(anchor, raw, [200]))
        self.assertEqual(len(pts), 1)
        # Line 2 at 130 was preserved (not nulled by shifted index)
        self.assertAlmostEqual(pts[0].y[2], 130.0, delta=2.0)

    def test_break_wide_fragments_connects_original_left_endpoint(self) -> None:
        contour = np.array([[[x, 10]] for x in range(0, 220, 20)], dtype=np.int32)
        frag = create_rotated_bounding_box(contour, 0)
        parts = break_wide_fragments([frag], limit=100)
        self.assertGreaterEqual(len(parts), 2)
        left_xs = [int(c[0][0]) for c in parts[0].contours]
        right_xs = [int(c[0][0]) for c in parts[1].contours]
        # Right part must contain the original last x of the left part (< 100), not right[0]
        self.assertTrue(any(x < 100 for x in right_xs))
        self.assertIn(min(x for x in range(100, 220, 20)), left_xs)

    def test_warp_image_white_fill_and_clamped_src_rect(self) -> None:
        src = np.array([[-5, -5], [50, 0], [50, 50], [0, 50]], dtype=np.float32)
        dst = np.array([[5, 5], [55, 5], [55, 55], [5, 55]], dtype=np.float32)
        tform = PiecewiseAffineTransform()
        tform.estimate(src, dst)
        img = np.full((60, 60), 255, dtype=np.uint8)
        warped = tform.warp_image(img, order=3)
        self.assertEqual(int(warped[0, 0]), 255)

    def test_detokenize_strips_unbracketed_special_tokens(self) -> None:
        vocab = {0: "PAD", 1: "BOS", 2: "EOS", 3: "note_4"}
        toks = detokenize(np.array([0, 1, 3, 2]), vocab)
        self.assertEqual(toks, ["note_4"])

    def test_vocabulary_dedup_flatten_and_tuplet_cleanup(self) -> None:
        s_short = EncodedSymbol("note_8", "C4", "_", "_", "_", "upper")
        s_long = EncodedSymbol("note_4", "C4", "_", "_", "_", "upper")
        dedup = _remove_duplicated_piches([s_short, s_long])
        self.assertEqual(len(dedup), 1)
        self.assertEqual(dedup[0].rhythm, "note_4")

        flat = _flatten_chords([[], [s_long]])
        self.assertEqual([s.rhythm for s in flat], ["note_4"])

        # Pickup bar with a triplet 8th should keep its triplet even though shorter than bar 2
        pickup = [[EncodedSymbol("note_12", "C4", "_", "_", "_", "upper")] for _ in range(3)]
        pickup.append([EncodedSymbol("barline")])
        full = [[EncodedSymbol("note_4", "D4", "_", "_", "_", "upper")] for _ in range(4)]
        full.append([EncodedSymbol("barline")])
        cleaned = _fix_over_eager_tuplets(pickup + full)
        self.assertEqual(cleaned[0][0].rhythm, "note_12")

    def test_musicxml_grace_tab5_articulations_multirest_and_mixed_chord(self) -> None:
        # _pick_measure_length never fabricates a half-step median
        self.assertIn(
            _pick_measure_length([Fraction(3, 4), Fraction(1, 2)]),
            (Fraction(3, 4), Fraction(1, 2)),
        )

        # Non-note mixed chord splits clef and dynamic cleanly
        split = _split_mixed_chord(
            [
                EncodedSymbol("clef_G2", position="upper"),
                EncodedSymbol("dynamic_p", position="upper"),
            ]
        )
        self.assertEqual(len(split), 2)

        voice = [
            EncodedSymbol("clef_TAB5", "_", "_", "_", "_", "upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", "_", "_", "_", "_", "lower"),
            EncodedSymbol("timeSignature/4"),
            EncodedSymbol("note_12G", "E4", "_", "_", "_", "upper"),
            EncodedSymbol("note_1", "C5", "_", "mordent_turn_unknownArt", "_", "upper"),
            EncodedSymbol("barline"),
            EncodedSymbol("rest_2m", "_", "_", "_", "_", "upper"),
            EncodedSymbol("barline"),
        ]
        xml = generate_xml(XmlGeneratorArguments(False, image_positions=False), [voice], "")
        clefs = xml.findall(".//clef")
        self.assertEqual(clefs[0].findtext("sign"), "TAB")
        self.assertEqual(clefs[0].findtext("line"), "5")

        ornaments = xml.find(".//notations/ornaments")
        self.assertIsNotNone(ornaments)
        self.assertIsNotNone(ornaments.find("mordent"))
        self.assertIsNotNone(ornaments.find("turn"))

        grace_notes = [n for n in xml.findall(".//note") if n.find("grace") is not None]
        self.assertEqual(len(grace_notes), 1)
        self.assertEqual(grace_notes[0].findtext("type"), "eighth")

        # Owner (2026-12-02): the multi-bar rest is one bar, no count (made by hand after the scan);
        # the lower staff of a grand staff has voice 5 in it
        measures = xml.findall(".//measure")
        self.assertIsNone(xml.find(".//multiple-rest"))
        m2 = measures[1]
        staff2_voices = [
            n.findtext("voice") for n in m2.findall("note") if n.findtext("staff") == "2"
        ]
        self.assertEqual(staff2_voices, ["5"])

    def test_triplet_restoration_preserves_compound_6_8_meter(self) -> None:
        # 6/8 measure: RH has 6 eighths, LH has a dotted quarter misread as quarter + dotted quarter
        symbols = [
            EncodedSymbol("clef_G2", "_", "_", "_", "_", "upper"),
            EncodedSymbol("chord"),
            EncodedSymbol("clef_F4", "_", "_", "_", "_", "lower"),
            EncodedSymbol("timeSignature/8"),
        ]
        for _ in range(4):
            symbols.extend(
                [
                    EncodedSymbol("note_8", "C5", "_", "_", "_", "upper"),
                    EncodedSymbol("chord"),
                    EncodedSymbol("note_4", "C3", "_", "_", "_", "lower"),  # missing dot!
                    EncodedSymbol("note_8", "D5", "_", "_", "_", "upper"),
                    EncodedSymbol("note_8", "E5", "_", "_", "_", "upper"),
                    EncodedSymbol("note_8", "F5", "_", "_", "_", "upper"),
                    EncodedSymbol("chord"),
                    EncodedSymbol("note_4.", "G2", "_", "_", "_", "lower"),
                    EncodedSymbol("note_8", "E5", "_", "_", "_", "upper"),
                    EncodedSymbol("note_8", "D5", "_", "_", "_", "upper"),
                    EncodedSymbol("barline"),
                ]
            )
        restored = restore_unmarked_triplets(symbols)
        upper_rhythms = [
            s.rhythm for s in restored if s.position == "upper" and s.rhythm.startswith("note")
        ]
        self.assertTrue(all(r == "note_8" for r in upper_rhythms))
