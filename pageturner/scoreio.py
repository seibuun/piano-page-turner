"""Read notes from MIDI files and MusicXML (.mxl) files. Standard library only.

Every reader returns a list of Note, sorted by onset. Times are in quarter notes,
so tempo never matters.
"""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class Note:
    onset: float          # quarter notes from the start
    pitch: int            # MIDI pitch, 60 = middle C
    dur: float = 0.5      # quarter notes
    page: int = 0         # 0-based page in the printed score (MusicXML only)
    measure: int = 0      # 1-based measure counter (MusicXML only)


def _mxl_root(path: str) -> ET.Element:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist()
                    if n.endswith(".xml") and not n.startswith("META-INF"))
        return ET.fromstring(z.read(name))


def read_mxl(path: str) -> list[Note]:
    """Notes from an Audiveris/MusicXML export, tagged with page and measure."""
    root = _mxl_root(path)
    notes: list[Note] = []
    for part in root.iter("part"):
        divisions, t, page = 1, 0.0, 0
        for m_idx, m in enumerate(part.iter("measure"), start=1):
            pr = m.find("print")
            if pr is not None and pr.get("new-page") == "yes":
                page += 1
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
                    d = el.find("duration")
                    dur = int(d.text) / divisions if d is not None else 0.0
                    onset = last_onset if is_chord else t
                    p = el.find("pitch")
                    tied_stop = any(ti.get("type") == "stop" for ti in el.findall("tie"))
                    if p is not None and not tied_stop:
                        alter = p.find("alter")
                        midi = (12 * (int(p.find("octave").text) + 1)
                                + STEPS[p.find("step").text]
                                + (int(float(alter.text)) if alter is not None else 0))
                        notes.append(Note(round(onset, 3), midi, max(dur, 0.125), page, m_idx))
                    if not is_chord and not is_grace:
                        last_onset = t
                        t += dur
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


def mxl_page_count(path: str) -> int:
    root = _mxl_root(path)
    part = next(root.iter("part"))
    return 1 + sum(1 for m in part.iter("measure")
                   if (pr := m.find("print")) is not None and pr.get("new-page") == "yes")


def _varlen(data: bytes, i: int) -> tuple[int, int]:
    v = 0
    while True:
        b = data[i]; i += 1
        v = (v << 7) | (b & 0x7F)
        if b < 0x80:
            return v, i


def read_midi(path: str) -> list[Note]:
    """Every note in a standard MIDI file, with durations from the note-offs."""
    data = open(path, "rb").read()
    assert data[:4] == b"MThd", "not a MIDI file"
    _, ntracks, division = struct.unpack(">HHH", data[8:14])
    pos, notes = 14, []
    for _ in range(ntracks):
        assert data[pos:pos + 4] == b"MTrk"
        length = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        i, end, tick, status = pos + 8, pos + 8 + length, 0, 0
        open_notes: dict[tuple[int, int], int] = {}
        while i < end:
            delta, i = _varlen(data, i)
            tick += delta
            if data[i] >= 0x80:
                status = data[i]; i += 1
            if status == 0xFF:
                i += 1
                ln, i = _varlen(data, i)
                i += ln
            elif status in (0xF0, 0xF7):
                ln, i = _varlen(data, i)
                i += ln
            else:
                kind, ch = status & 0xF0, status & 0x0F
                nbytes = 1 if kind in (0xC0, 0xD0) else 2
                args = data[i:i + nbytes]; i += nbytes
                if kind == 0x90 and args[1] > 0:
                    open_notes[(ch, args[0])] = tick
                elif kind == 0x80 or (kind == 0x90 and args[1] == 0):
                    start = open_notes.pop((ch, args[0]), None)
                    if start is not None:
                        notes.append(Note(round(start / division, 3), args[0],
                                          max((tick - start) / division, 0.125)))
        pos = end
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


def read_notes(path: str) -> list[Note]:
    if path.lower().endswith((".mid", ".midi")):
        return read_midi(path)
    return read_mxl(path)
