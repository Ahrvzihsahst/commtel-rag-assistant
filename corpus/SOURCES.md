# Corpus sources

All pages come from the official Python 3.12 documentation, pinned to **Python 3.12.16**
(offline HTML archive `python-3.12-docs-html.zip`, downloaded 2026-12-04 from
https://docs.python.org/3.12/download.html). The service never fetches anything at runtime.

| doc id | File | Online URL (same version) | Why it is in the corpus |
|---|---|---|---|
| datetime | datetime.html | https://docs.python.org/3.12/library/datetime.html | strftime/strptime format-code tables; many "Changed/Deprecated in version" notes (e.g. `utcnow()` deprecated in 3.12) |
| pathlib | pathlib.html | https://docs.python.org/3.12/library/pathlib.html | pathlib-to-os correspondence table; overlaps with os.path; 3.12 version notes |
| os.path | os.path.html | https://docs.python.org/3.12/library/os.path.html | dozens of near-identical function entries (getmtime/getctime/getatime, isfile/isdir/islink, ...) |
| itertools | itertools.html | https://docs.python.org/3.12/library/itertools.html | summary tables of iterators; many similar function entries |

Licence: Python documentation is distributed under the PSF License Agreement / Zero-Clause BSD for code examples, which permits local copies.
