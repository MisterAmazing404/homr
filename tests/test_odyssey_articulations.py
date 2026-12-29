import cv2
import numpy as np

from homr.odyssey_glyphs import PageInk, find_hairpins_with_mask, verify_chord_accents
from homr.transformer.vocabulary import EncodedSymbol

UNIT = 20.0
LINES = [120.0 + i * UNIT for i in range(5)]  # 120, 140, 160, 180, 200


def _blank_staff(h: int = 360, w: int = 900) -> np.ndarray:
    gray = np.full((h, w), 255, dtype=np.uint8)
    for y in LINES:
        cv2.line(gray, (40, int(y)), (w - 40, int(y)), 0, 2)
    return gray


def _make_note(
    x: float,
    y: float,
    articulation: str = "_",
    pitch: str = "C5",
    stem_dir: str | None = None,
    gray: np.ndarray | None = None,
    homr_mask: np.ndarray | None = None,
) -> EncodedSymbol:
    bw, bh = 24.0, 18.0
    center = (int(round(x)), int(round(y)))
    stem = None
    if stem_dir == "up":
        stem = (int(round(x + 10)), int(round(y - 3.5 * UNIT)))
    elif stem_dir == "down":
        stem = (int(round(x - 10)), int(round(y + 3.5 * UNIT)))
    if gray is not None:
        cv2.ellipse(gray, center, (11, 8), -15, 0, 360, 0, -1)
        if stem is not None:
            cv2.line(gray, (stem[0], center[1]), stem, 0, 3)
    if homr_mask is not None:
        cv2.ellipse(homr_mask, center, (12, 9), -15, 0, 360, 1, -1)
        if stem is not None:
            cv2.line(homr_mask, (stem[0], center[1]), stem, 1, 4)
    sym = EncodedSymbol("note_4", pitch, "_", articulation, "_", "upper")
    sym.odyssey_box = (x - bw / 2, y - bh / 2, bw, bh)
    sym.image_coordinates = (x, y)
    sym.snapped = True
    return sym


def _page_ink(
    gray: np.ndarray, homr_mask: np.ndarray | None = None, staff_mask: np.ndarray | None = None
) -> PageInk:
    if staff_mask is None:
        staff_mask = np.zeros(gray.shape, dtype=np.uint8)
        for y in LINES:
            cv2.line(staff_mask, (40, int(y)), (gray.shape[1] - 40, int(y)), 1, 2)
    masks = {"staff": staff_mask}
    if homr_mask is not None:
        masks["notehead"] = homr_mask
    return PageInk(gray, masks)


def _draw_accent(gray: np.ndarray, cx: float, cy: float, w: float = 28.0, h: float = 14.0) -> None:
    p_top = (int(round(cx - w / 2)), int(round(cy - h / 2)))
    p_tip = (int(round(cx + w / 2)), int(round(cy)))
    p_bot = (int(round(cx - w / 2)), int(round(cy + h / 2)))
    cv2.line(gray, p_top, p_tip, 0, 3, cv2.LINE_AA)
    cv2.line(gray, p_bot, p_tip, 0, 3, cv2.LINE_AA)


def _draw_marcato(
    gray: np.ndarray, cx: float, cy: float, w: float = 18.0, h: float = 20.0, up: bool = True
) -> None:
    foot, tip = (cy + h / 2, cy - h / 2) if up else (cy - h / 2, cy + h / 2)
    p_l = (int(round(cx - w / 2)), int(round(foot)))
    p_tip = (int(round(cx)), int(round(tip)))
    p_r = (int(round(cx + w / 2)), int(round(foot)))
    cv2.line(gray, p_l, p_tip, 0, 4, cv2.LINE_AA)
    cv2.line(gray, p_r, p_tip, 0, 2, cv2.LINE_AA)


def test_find_hairpins_with_mask_protects_stems_and_staff_lines() -> None:
    gray = _blank_staff(h=380, w=900)
    homr_mask = np.zeros(gray.shape, dtype=np.uint8)
    staff_mask = np.zeros(gray.shape, dtype=np.uint8)
    for y in LINES:
        cv2.line(staff_mask, (40, int(y)), (860, int(y)), 1, 2)
    # The next staff's top line, below the hairpin.
    cv2.line(gray, (40, 290), (860, 290), 0, 2)
    cv2.line(staff_mask, (40, 290), (860, 290), 1, 2)
    # Vertical stem crossing through the hairpin.
    cv2.line(gray, (400, 140), (400, 290), 0, 3)
    cv2.line(homr_mask, (400, 140), (400, 290), 1, 3)
    # Crescendo hairpin below the staff, a little open at its point (cut by a system break).
    cv2.line(gray, (200, 244), (650, 236), 0, 3, cv2.LINE_AA)
    cv2.line(gray, (200, 256), (650, 264), 0, 3, cv2.LINE_AA)

    page = _page_ink(gray, homr_mask=homr_mask, staff_mask=staff_mask)
    wedges, mask = find_hairpins_with_mask(page, LINES, UNIT, 40.0, 860.0)
    assert [w["type"] for w in wedges] == ["crescendo"]
    # Both arms are in the mask.
    assert mask[238, 520] and mask[262, 520]
    # The stem and the next staff's line are not.
    assert not mask[241:260, 400].any()
    assert not mask[290].any()


def test_verify_chord_accents_strips_blank_and_hairpin_false_positives() -> None:
    gray = _blank_staff()
    homr_mask = np.zeros(gray.shape, dtype=np.uint8)
    # Hairpin below the staff.
    cv2.line(gray, (180, 240), (620, 224), 0, 3, cv2.LINE_AA)
    cv2.line(gray, (180, 240), (620, 256), 0, 3, cv2.LINE_AA)

    n1 = _make_note(220, 160, articulation="accent", stem_dir="up", gray=gray, homr_mask=homr_mask)
    n2 = _make_note(320, 160, articulation="accentStrong", stem_dir="up", gray=gray, homr_mask=homr_mask)
    n3 = _make_note(420, 160, articulation="accent_accentStrong", stem_dir="up", gray=gray, homr_mask=homr_mask)

    page = _page_ink(gray, homr_mask=homr_mask)
    _, hairpin_mask = find_hairpins_with_mask(page, LINES, UNIT, 40.0, 860.0)
    verify_chord_accents(page, [[n1], [n2], [n3]], LINES, UNIT, hairpin_mask)
    assert n1.articulation == "_"
    assert n2.articulation == "_"
    assert n3.articulation == "_"


def test_verify_chord_accents_strips_accent_over_staccato_tenuto_and_dynamic_text() -> None:
    gray = _blank_staff()
    homr_mask = np.zeros(gray.shape, dtype=np.uint8)
    n1 = _make_note(180, 160, articulation="accent_staccato", stem_dir="up", gray=gray, homr_mask=homr_mask)
    cv2.circle(gray, (180, 212), 4, 0, -1)  # staccato dot only

    n2 = _make_note(300, 160, articulation="accent_tenuto", stem_dir="up", gray=gray, homr_mask=homr_mask)
    cv2.line(gray, (288, 212), (312, 212), 0, 4)  # tenuto bar only

    n3 = _make_note(440, 160, articulation="accent", stem_dir="up", gray=gray, homr_mask=homr_mask)
    # Multi-character dynamic "mp" placed directly under the note.
    cv2.putText(gray, "mp", (420, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2, cv2.LINE_AA)

    page = _page_ink(gray, homr_mask=homr_mask)
    verify_chord_accents(page, [[n1], [n2], [n3]], LINES, UNIT)
    assert n1.articulation == "staccato"
    assert n2.articulation == "tenuto"
    assert n3.articulation == "_"


def test_verify_chord_accents_keeps_real_accent_marcato_and_stacked_pair() -> None:
    gray = _blank_staff()
    homr_mask = np.zeros(gray.shape, dtype=np.uint8)

    # Real > above note.
    n_acc_above = _make_note(120, 170, articulation="accent_accentStrong", stem_dir="down", gray=gray, homr_mask=homr_mask)
    _draw_accent(gray, 120, 102)

    # Real > below note.
    n_acc_below = _make_note(220, 160, articulation="accent", stem_dir="up", gray=gray, homr_mask=homr_mask)
    _draw_accent(gray, 220, 220)

    # Real > straddling top staff line (note inside staff, accent above on line 1).
    n_acc_line = _make_note(320, 150, articulation="accent", stem_dir="down", gray=gray, homr_mask=homr_mask)
    _draw_accent(gray, 320, 120)

    # Real ^ above note.
    n_marc_up = _make_note(420, 170, articulation="accent_accentStrong", stem_dir="down", gray=gray, homr_mask=homr_mask)
    _draw_marcato(gray, 420, 98, up=True)

    # Real v below note.
    n_marc_dn = _make_note(520, 160, articulation="accentStrong", stem_dir="up", gray=gray, homr_mask=homr_mask)
    _draw_marcato(gray, 520, 222, up=False)

    # Genuine stacked > and ^ above note.
    n_both = _make_note(620, 170, articulation="accent_accentStrong", stem_dir="down", gray=gray, homr_mask=homr_mask)
    _draw_accent(gray, 620, 102)
    _draw_marcato(gray, 620, 74, up=True)

    # Adjacent plain note next to accented note must NOT borrow its accent.
    n_adj = _make_note(662, 170, articulation="accent", stem_dir="down", gray=gray, homr_mask=homr_mask)

    page = _page_ink(gray, homr_mask=homr_mask)
    chords = [[n] for n in (n_acc_above, n_acc_below, n_acc_line, n_marc_up, n_marc_dn, n_both, n_adj)]
    verify_chord_accents(page, chords, LINES, UNIT)
    assert n_acc_above.articulation == "accent"
    assert n_acc_below.articulation == "accent"
    assert n_acc_line.articulation == "accent"
    assert n_marc_up.articulation == "accentStrong"
    assert n_marc_dn.articulation == "accentStrong"
    assert n_both.articulation == "accent_accentStrong"
    assert n_adj.articulation == "_"


def test_verify_chord_accents_finds_marks_that_touch_a_slur_or_the_notehead() -> None:
    gray = _blank_staff()
    slurred = _make_note(200, 170, articulation="accent", stem_dir="down", gray=gray)
    _draw_accent(gray, 200, 104)
    cv2.ellipse(gray, (270, 112), (62, 14), 0, 180, 360, 0, 3)  # starts on the accent's point
    touching = _make_note(500, 130, articulation="accentStrong", stem_dir="down", gray=gray)
    _draw_marcato(gray, 500, 111)

    verify_chord_accents(_page_ink(gray), [[slurred], [touching]], LINES, UNIT)
    assert slurred.articulation == "accent"
    assert touching.articulation == "accentStrong"


def test_verify_chord_accents_leaves_a_note_that_was_not_found_on_the_page() -> None:
    note = _make_note(200, 170, articulation="accent")
    note.snapped = False
    verify_chord_accents(_page_ink(_blank_staff()), [[note]], LINES, UNIT)
    assert note.articulation == "accent"
