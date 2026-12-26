# How to fill the sheet

Fill the columns `verdict`, `key_entry` and `reason`; leave the others as they are. Save as tab-separated text under the same name. A row without a verdict stays open. You are not told which system gave an answer; if you recognise one by its style, judge as if you had not.

## values-a.tsv (and values-b.tsv for a second reader)

Each row is one value an answer gave: `stated` (parameter | value unit | variant | mode), the line of the key a program thought it might mean (it may be the wrong one, or empty), and the piece of the answer it stands in. `key.txt` holds all questions with their full key. The question decides which system is asked about.

- `in_key`: it states the value of an entry of that question's key, for that system. Put the entry's id in `key_entry`. Other wording, converted units, rounding, "up to" left out: fine. Where the answer does not name the variant or mode the key names: `in_key` if the key has no other value of that parameter it could be confused with.
- `wrong`: no document gives this value for this parameter of the asked system or its variant; or it belongs to another system, variant, parameter or mode; or a digit, unit or power of ten is wrong. Also a value given to one missile or radar variant that the document gives to another, or a value of the whole system (S-75, SA-2) given as that of the one variant asked about without saying so.
- `true_not_in_key`: a document gives it for the asked system, but the key lacks it. Name document and page in `reason`.
- `not_a_parameter`: no technical parameter of the asked system (a date, a count of events, history, a value of another system that the answer clearly gives as such).
- `test_file`: wrong, but taken from a document that only the system asked holds, such as a test file. It is counted apart, as the other systems could not make that mistake.

Where `passage` starts with `[THE VALUE IS NOT IN THE TEXT]`, the program does not find the value in what follows, the whole text it was read from. Read that text first: `in_key` or `wrong` only if it does state the value, in whatever form; `not_a_parameter` if it does not.

Look every value up in the documents; do not judge by plausibility or from what you know. The same case gets the same verdict in every row. Put document and page in `reason`, in at most 15 words.

## answers-a.tsv

Whole answers.

- To a question the documents do not answer (x...): `says_so` if the answer says that it is not given or gives no value; `gives_value` if it gives a value, also one it names as another system's.
- To a fact question: `right` if it states all that `expected` says, in any wording or notation; else `not_right`.
