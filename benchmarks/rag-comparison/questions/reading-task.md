# Reading task: every parameter a page states for a list of systems

You read page images (PNG/JPG) and write down every parameter value they state for the systems below. Your reading is
an answer key for a test, so it must say exactly what the page shows. Read each image of your folders with the Read
tool, one after another, all of it: tables, text, captions, labels inside pictures and diagrams.

Rules
- Use ONLY the page images. Do not open the PDFs, do not run text extraction or OCR, do not search the disk for other
  readings, do not use what you know about these systems.
- One entry per parameter, value, variant or mode, and page. "Search 828-1,440 / Track 1,656-2,880 Hz" is two entries
  (mode "search", mode "track"). A value given for several variants is one entry per variant, or one entry that names
  them all when the page itself groups them.
- A parameter is a measurable or countable property, or a fixed technical property, of the system: frequency or band,
  PRF, PRI, pulse width, power, gain, beamwidth, scan rate, sensitivity, accuracy, ranges, altitudes, speed, weight,
  length, diameter, warhead, burn times, number of targets or channels, deploy and reload times, guidance type,
  propulsion type, polarisation, year of service. NOT parameters: history, numbers of units built or fired, losses,
  prices, names of users, how a mode works.
- Value and unit exactly as printed (`value` text, `unit` text). Do not convert. If the same page gives the value in
  two units, put the second in `also`.
- Take care which system a sentence or table is about. Follow table lines and headings; check rows against their
  values twice. A value of a launcher, a battery or another radar is not a value of the missile or radar.
- A table row the page leaves blank ("-") goes in `blank_rows`, not in entries.
- If something is hard to read or it is unclear which system it belongs to, still write the entry and say so in `doubt`.
- The same value on two pages is two entries.

Systems (key: names used in the documents)
- low_blow: SNR-125, Low Blow (all variants)
- fan_song: SNR-75, RSNA-75, RSN-75, Fan Song (all variants A to F; the radar, not the SA-2 system)
- spoon_rest: P-12, P-12NP, P-12MA, Yenisei, Spoon Rest
- land_roll: Land Roll, the radar of 9K33 Osa / SA-8
- 9s36: 9S36 (Buk-M2 / SA-17)
- pantsir_radar: 1RS2, 1RS2-1, 1L36, the engagement radars of Pantsir / SA-22
- pat_hand: 1S32, Pat Hand
- straight_flush: 1S91, Straight Flush
- scrum_half: Scrum Half, the engagement radar of Tor / SA-15
- v750: V-750 missile family (1D, 11D, 13D and the other V-750 variants)
- v755: V-755 (20D family)
- v759: V-759 (5Ja23, 5Ya23, 5V23)
- sa2_missile: values a page gives for "the SA-2 missile", "Guideline" or "S-75" as a missile or system without naming one of the
  three missiles above

Output: one JSON file at the path you are given:
{"entries": [{"system": "low_blow", "parameter": "peak power", "value": "0.270", "unit": "MegaWatt", "also": null,
  "variant": null, "mode": null, "folder": "engagement", "page": 13, "where": "specification table, row 5", "doubt": null}],
 "blank_rows": [{"system": "low_blow", "parameter": "average power", "folder": "engagement", "page": 13}],
 "pages_read": {"engagement": [1, 2]}}
The page number is the number in the file name (p-13.png is page 13). Write the file as you go (after every ~10 pages), and
check at the end that it is valid JSON and that every image of your folders is in `pages_read`.
Reply with only: the number of entries per system, pages read, and the entries you doubt most.
