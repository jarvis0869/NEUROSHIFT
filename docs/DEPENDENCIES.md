# Dependency changes

| Dependency | Reason | Licence and source |
|---|---|---|
| matplotlib >= 3.8 | Existing benchmark figure generation and its integration test require plotting after a normal package installation. | Matplotlib licence, PSF based and BSD compatible: https://matplotlib.org/stable/project/license.html (retrieved 2026-12-04). |

This declares an existing runtime import. No GPL or AGPL package is added. Matplotlib's bundled FreeType permits the FreeType License alternative; its GPL alternative is not required. No optional GUI toolkit is installed. Existing project licence and historical attribution are preserved pending the owner's separate decision about the supplied proprietary-software instruction versus the repository's MIT licence.
