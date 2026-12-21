FT-JMP Information Sciences LaTeX source, final check 2026-12-21

Quick start
-----------
Run:

    bash build_all.sh

The script builds the submission manuscript, supplementary material,
Highlights, and Cover Letter. It also performs the alternating passes needed
by the xr-hyper cross-document references. Build logs are written as
build_<document>.log.

Requirements
------------
A standard TeX Live installation with pdflatex, BibTeX, elsarticle,
xr-hyper, hyperref, and the packages loaded by the source files is required.
No files from the author's machine are referenced by absolute path.

Main files
----------
- ftjmp_no_highlights.tex: submission manuscript without the Highlights environment
- ftjmp.tex: same manuscript with the editable Highlights environment
- supplementary.tex: supplementary material
- salary_reversal_clique_rows.tex: table fragment included by supplementary.tex
- highlights.tex: standalone Highlights source
- cover_letter.tex: cover letter source

Manual build order
------------------
The automated script is preferred. If building manually, use alternating
passes because supplementary.tex imports labels from ftjmp.aux and
ftjmp_no_highlights.tex imports labels from supplementary.aux:

1. pdflatex ftjmp
2. bibtex ftjmp
3. pdflatex ftjmp twice
4. pdflatex ftjmp_no_highlights
5. bibtex ftjmp_no_highlights
6. pdflatex ftjmp_no_highlights twice
7. pdflatex supplementary
8. bibtex supplementary
9. pdflatex supplementary twice
10. Alternate pdflatex supplementary and pdflatex ftjmp_no_highlights until
    cross-document references stabilize.

The included .bbl files allow compilation without rerunning BibTeX when the
.bib-derived bibliography data are already present. The figures/ directory
contains all image files and the chart-generation script referenced by the
current sources. Historical backups, old PDFs, logs, caches, and experiment
output files are intentionally excluded.
