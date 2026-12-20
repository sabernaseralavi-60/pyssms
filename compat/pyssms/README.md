# pyssms (compatibility package)

`pyssms` was renamed **trajflow** in version 0.2.0. This distribution installs `trajflow` and an
alias package, so `import pyssms` and `import pyssms.<module>` keep working (each is the
`trajflow` module itself). New code: `pip install trajflow` and `import trajflow`.

Version 0.1.0 (the surrogate-safety release, DOI 10.5281/zenodo.24050397) stays available as
`pip install pyssms==0.1.0`.
