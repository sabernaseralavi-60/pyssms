# SoftwareX submission: Version 0.3.0 -- pyssms (software update)

Built from the repository by `python tools/build_article.py papers/softwarex_update/article.yaml`
and `python papers/softwarex_update/make_submission.py`. Template: SoftwareX software-update
template, version 6 (March 2026); Guide for authors in `../`.

## Files to upload

| File | Upload as | Notes |
|---|---|---|
| `manuscript.tex` + `Figure_1.pdf` ... `Figure_6.pdf` (also in `latex_source.zip`) | Manuscript (LaTeX source) and figures | Figures are separate vector files named as the guide asks |
| `highlights.txt` | Highlights | 5 bullets, each at most 85 characters |
| `graphical_abstract.pdf` | Graphical abstract | 2.5:1, vector |
| `cover_letter.pdf` (`.tex` source) | Cover letter | |
| `data_statement.txt` | Data statement (submission form) | |
| `manuscript_preview.pdf` | Not for upload | Compiled with a local stand-in for `elsarticle.cls`: layout check only |

## Checked against the Guide for authors

* Title in the mandatory format "Version [number] - [title of the first SoftwareX publication]";
  "Refers to" note with the DOI of the original article; code metadata C1-C9 (GitHub only).
* Words (3420 at last build): see `../check.json` (limit 4000; abstract, text, captions and footnotes); abstract under
  250 words; 7 keywords; references numbered in order of citation, journal style, with DOIs
  where they exist (checked against Crossref: all match, none retracted; SciPy 1.0 and
  Simonsohn et al. 2020 have published corrections that do not affect what is cited).
* Declarations: competing interests, CRediT, generative AI (journal wording), acknowledgements
  before the references, data availability.

## Before submitting (author)

1. **Release 0.3.0** (C1, C2 and C3 point to `v0.3.0`; today PyPI and GitHub still show 0.2.0):
   the repository already says 0.3.0 (commit it is built from); tag `v0.3.0`, publish to PyPI, let Zenodo archive it, then put the
   version DOI into `CITATION.cff` and `refs.py` (entry `zenodo`) and rebuild.
2. **Compile with the official class**: download the LaTeX software-update template and
   `elsarticle.cls` from the Guide for authors (CTAN is not reachable from the build machine),
   compile `manuscript.tex`, and check figure and table placement.
3. Generate the declaration-of-interest Word file with Elsevier's declarations tool
   (the guide asks for it at upload) and fill the submission forms (data statement above).
4. Decide on the LevelX terms: the article shows only aggregates of highD, inD, rounD, uniD
   and exiD (counts, shares, rates); confirm this is allowed before submission.
