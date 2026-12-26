*As the two readers were given them; `docs/` held the text of each document, one file each.*

# Is each stored fact right?
Input: list.tsv, one fact per line, tab-separated: id, system, parameter, value, where it is said to come from (a hint; may be vague).
Source texts: docs/*.txt (one file per document, pages marked `===== PAGE n =====`, printed layout kept, so table columns line up by position). A page's picture: `pdftoppm -r 90 -f N -l N -png "<the PDF>" <file in your own folder>` when text is not enough.

Verdict per fact:
- `right`: some document states this value for this system and this parameter. Unit conversion and ordinary rounding are fine. Other names of the same system are fine when a document equates them.
- `partial`: true, but incomplete in a way that would mislead a reader who sees only this fact: one end of a stated range or one of two dimensions with nothing saying so (when BOTH ends are separate facts in the list, still `partial`); "up to"/">" lost; a system name so generic that nobody could tell which system is meant (e.g. "Acquisition Radar", "Lethal radius"); a value that holds for one variant given to the whole family.
- `wrong`: the documents give this value to another system or another parameter, or the value differs, or the relation is false (a radar that belongs to a missile system is not a "variant of" it; a system related to itself is wrong).
- `not_found`: no document states it. Search all documents by number (also converted units) and by name before using this.
For a function or type: right if a document describes the system so. For an "other designation": right if a document gives it as a name of that same system, wrong if it names another system or variant.
Judge every fact on its own by looking it up. Do not guess from background knowledge. Many facts can share one value: check each system.
Output: verdicts.tsv in your own folder: id, verdict, evidence (document, page, the few words that decide it, at most 20 words). Every id once.
