# Release 0.3.0: steps (checked on 2026-12-21)

State: commit `725f9ce` (or later) of the private repository is the release; the public export
builds (`trajflow-0.3.0` wheel and sdist pass `twine check`, install and import work).

The release needs the owner's GitHub and PyPI rights, so these steps are run once by the author
(about ten minutes; PyPI Trusted Publishing is already configured per `.github/workflows/release.yml`):

0. One command does steps 1-3a: `powershell -ExecutionPolicy Bypass -File tools\release_public.ps1 -Public D:\path\to\trajflow` (then publish the release from the tag).
1. Export a clean snapshot into your clone of the public repository `trajflow`:
   `python tools/export_public.py D:\path\to\trajflow` (keeps its `.git`).
2. In that clone: `git add -A`, `git commit -m "trajflow 0.3.0"`, `git push origin main`.
3. Tag and publish: `git tag v0.3.0`, `git push origin v0.3.0`; on GitHub create a release from
   the tag `v0.3.0` (this runs the `release` workflow: PyPI `trajflow` and `pyssms` 0.3.0).
4. Zenodo (GitHub integration) archives the release; copy the *version* DOI of 0.3.0.
5. Put the DOI into `papers/softwarex_update/refs.py` (entry `zenodo`) and `CITATION.cff`
   (identifiers), run `python tools/build_article.py papers/softwarex_update/article.yaml` and
   `python papers/softwarex_update/make_submission.py`; commit (the DOI-only change does not
   alter the release code; cite the concept DOI if you prefer not to move the tag).
