*As the two readers were given them; `docs/` held the text of each document, one file each.*

# Which key values does each graph hold?
key.tsv: id, system, parameter, variant/mode, value, source page. graphA.tsv and graphB.tsv: every fact stored in two graphs: id, system, parameter, value, source.
For every key line and each graph, one of:
- `yes`: a stored fact gives this value for this system (or another name of it, or the named variant) and this parameter. Unit conversion, rounding to the last digit, and different wording of the parameter are fine.
- `partial`: one end of the range only; or right value and parameter under a name too generic to tell the system (e.g. "Acquisition Radar") or under the wrong variant.
- `no`: otherwise. The same number for another parameter or an unrelated system is `no`.
A range whose two ends are stored as two facts is `yes`.
Text values (antenna type, function, polarisation, designation, ...) count as well: `yes` if the stored text says the same.
Output: matches.tsv in the same folder: key id, A verdict, A fact ids, B verdict, B fact ids. Every key id once. Do not use anything but these files and, for the meaning of a name, docs/*.txt.
