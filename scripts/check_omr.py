#!/usr/bin/env python3
"""Measure how well an Audiveris conversion (.mxl) matches a reference MIDI file,
and summarize .mxl conversions that have no reference.

Usage:
  check_omr.py compare OMR.mxl REFERENCE.mid
  check_omr.py summary OMR.mxl [OMR.mxl ...]

Compares the order of note pitches (tempo, repeats and timing are ignored), so a
score of 95% means about 95 of every 100 reference notes were found in the right order.
Standard library only.
"""
import difflib
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def read_mxl(path):
    """Return (notes, measures, pages) where notes = [(onset_in_quarters, midi_pitch)]."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist()
                    if n.endswith(".xml") and not n.startswith("META-INF"))
        root = ET.fromstring(z.read(name))
    notes, measure_count, pages = [], 0, 1
    for part in root.iter("part"):
        divisions, t = 1, 0.0
        part_measures = 0
        for m in part.iter("measure"):
            part_measures += 1
            pr = m.find("print")
            if pr is not None and pr.get("new-page") == "yes":
                pages += 1
            last_onset = t
            for el in m:
                if el.tag == "attributes" and el.find("divisions") is not None:
                    divisions = int(float(el.find("divisions").text))
                elif el.tag == "backup":
                    t -= int(el.find("duration").text) / divisions
                elif el.tag == "forward":
                    t += int(el.find("duration").text) / divisions
                elif el.tag == "note":
                    is_chord = el.find("chord") is not None
                    is_grace = el.find("grace") is not None
                    dur_el = el.find("duration")
                    dur = int(dur_el.text) / divisions if dur_el is not None else 0.0
                    onset = last_onset if is_chord else t
                    p = el.find("pitch")
                    tied_stop = any(ti.get("type") == "stop" for ti in el.findall("tie"))
                    if p is not None and not tied_stop:
                        alter = p.find("alter")
                        midi = (12 * (int(p.find("octave").text) + 1)
                                + STEPS[p.find("step").text]
                                + (int(float(alter.text)) if alter is not None else 0))
                        notes.append((round(onset, 3), midi))
                    if not is_chord and not is_grace:
                        last_onset = t
                        t += dur
        measure_count = max(measure_count, part_measures)
    # Pages are counted per part; with N parts each new page is counted N times.
    n_parts = max(1, len(list(root.iter("part"))))
    pages = 1 + (pages - 1) // n_parts
    notes.sort()
    return notes, measure_count, pages


def read_midi(path):
    """Return [(onset_in_quarters, midi_pitch)] for every note-on in the file."""
    data = open(path, "rb").read()
    assert data[:4] == b"MThd"
    _, ntracks, division = struct.unpack(">HHH", data[8:14])
    pos, notes = 14, []
    for _ in range(ntracks):
        assert data[pos:pos + 4] == b"MTrk"
        length = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        i, end, tick, status = pos + 8, pos + 8 + length, 0, 0
        while i < end:
            delta = 0
            while True:
                b = data[i]; i += 1
                delta = (delta << 7) | (b & 0x7F)
                if b < 0x80:
                    break
            tick += delta
            b = data[i]
            if b >= 0x80:
                status = b; i += 1
            if status == 0xFF:
                i += 1  # meta type
                ln = 0
                while True:
                    c = data[i]; i += 1
                    ln = (ln << 7) | (c & 0x7F)
                    if c < 0x80:
                        break
                i += ln
            elif status in (0xF0, 0xF7):
                ln = 0
                while True:
                    c = data[i]; i += 1
                    ln = (ln << 7) | (c & 0x7F)
                    if c < 0x80:
                        break
                i += ln
            else:
                kind = status & 0xF0
                nbytes = 1 if kind in (0xC0, 0xD0) else 2
                args = data[i:i + nbytes]; i += nbytes
                if kind == 0x90 and args[1] > 0:
                    notes.append((round(tick / division, 3), args[0]))
        pos = end
    notes.sort()
    return notes


def compare(omr_path, ref_path):
    omr, measures, pages = read_mxl(omr_path)
    ref = read_midi(ref_path)
    a, b = [p for _, p in ref], [p for _, p in omr]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(bl.size for bl in sm.get_matching_blocks())
    recall = matched / max(1, len(a))
    precision = matched / max(1, len(b))
    print(f"{omr_path.split('/')[-1]}")
    print(f"  reference notes {len(a):5d}   converted notes {len(b):5d}   "
          f"measures {measures}   pages {pages}")
    print(f"  found {recall:6.1%} of reference notes; {precision:6.1%} of converted notes are right")


def rhythm_check(path):
    """Fraction of measures whose notes fill exactly the time signature.

    Audiveris reports its own uncertainty this way: a bar that doesn't add up
    usually has a missed note, a wrong duration or a misread tuplet.
    Pickup bars (implicit="yes") and the last bar of each part are skipped.
    """
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist()
                    if n.endswith(".xml") and not n.startswith("META-INF"))
        root = ET.fromstring(z.read(name))
    good = total = 0
    for part in root.iter("part"):
        divisions, expected = 1, None
        measures = list(part.iter("measure"))
        for idx, m in enumerate(measures):
            t = longest = 0.0
            for el in m:
                if el.tag == "attributes":
                    if el.find("divisions") is not None:
                        divisions = int(float(el.find("divisions").text))
                    ts = el.find("time")
                    if ts is not None and ts.find("beats") is not None:
                        try:
                            expected = (float(ts.find("beats").text) * 4
                                        / float(ts.find("beat-type").text))
                        except ValueError:
                            pass
                elif el.tag == "backup":
                    t -= int(el.find("duration").text) / divisions
                elif el.tag == "forward":
                    t += int(el.find("duration").text) / divisions
                elif el.tag == "note":
                    if el.find("chord") is None and el.find("grace") is None:
                        d = el.find("duration")
                        t += int(d.text) / divisions if d is not None else 0
                longest = max(longest, t)
            if m.get("implicit") == "yes" or idx == len(measures) - 1 or expected is None:
                continue
            total += 1
            good += abs(longest - expected) < 0.02
    return good / max(1, total)


def summary(paths):
    for path in paths:
        notes, measures, pages = read_mxl(path)
        print(f"{path.split('/')[-1][:44]:44s} notes {len(notes):5d}  "
              f"measures {measures:4d}  pages {pages:2d}  "
              f"bars that add up {rhythm_check(path):6.1%}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == "summary":
        summary(sys.argv[2:])
    else:
        print(__doc__)
        sys.exit(1)
