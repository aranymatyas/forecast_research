#!/bin/bash
# Compile thesis.tex to PDF in a dedicated .build subfolder.
# packages.tex falls back to fontenc/inputenc/lmodern under pdflatex,
# so a plain pdflatex build works.
# Requires: pdflatex, bibtex
#
# Note: pdflatex returns a non-zero exit code on recoverable LaTeX errors
# (e.g. undefined references in leftover template demo chapters), so we do
# NOT use `set -e` around the compile steps. Success is decided solely by
# whether the final PDF was produced.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

DOCUMENT=thesis

# Start from a clean build directory so stale .aux/.toc files can't leave
# deleted content (e.g. old table-of-contents entries) in the output.
rm -rf .build
mkdir -p .build

# pdflatex writes per-chapter .aux files mirroring the source tree, so the
# subdirectories must already exist under the output directory.
for d in $(find include content bib -type d); do
    mkdir -p ".build/$d"
done

# First pass
pdflatex -interaction=nonstopmode -output-directory=.build "$DOCUMENT.tex"

# bibtex needs the .bib/.bst alongside the .aux it reads, so run it in .build
cp -r bib .build/
(cd .build && bibtex "$DOCUMENT")

# Resolve references and citations (two more passes)
pdflatex -interaction=nonstopmode -output-directory=.build "$DOCUMENT.tex"
pdflatex -interaction=nonstopmode -output-directory=.build "$DOCUMENT.tex"

if [ -f ".build/$DOCUMENT.pdf" ]; then
    cp ".build/$DOCUMENT.pdf" "$SCRIPT_DIR/"
    echo ""
    echo "Done: $SCRIPT_DIR/$DOCUMENT.pdf generated."
else
    echo ""
    echo "Error: $DOCUMENT.pdf was not generated. See .build/$DOCUMENT.log"
    exit 1
fi
