#!/bin/sh
# Camera-ready build (pdfLaTeX, as aaai2027.sty requires) plus pre-flight checks.
# Usage: ./build.sh            -> builds main.pdf and reports problems
set -e
cd "$(dirname "$0")"
command -v pdflatex >/dev/null 2>&1 || PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"

pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null
# one more pass: float placement settles a pass late in this layout
pdflatex -interaction=nonstopmode -halt-on-error main >/dev/null

status=0
echo "pages: $(pdfinfo main.pdf | awk '/^Pages/{print $2}')"

# AAAI: body limit is 8 pages; references do not count. Report where they start.
n=$(pdfinfo main.pdf | awk '/^Pages/{print $2}')
for p in $(seq 1 "$n"); do
  if pdftotext -f "$p" -l "$p" main.pdf - | grep -qx "References"; then
    echo "references start on page $p (body must end by page 8)"; break
  fi
done

if grep -q "Rerun to get\|undefined" main.log; then
  echo "WARNING: unresolved references or rerun needed (see main.log)"; status=1
fi
# A badness-10000 underfull \vbox in the output routine means a column was
# stretched to fill (a visible blank gap, like the old page-7 gap). Fix it by
# moving a float in the source or resizing a figure; AAAI forbids \vspace and
# page breaks.
if grep -q "Underfull \\\\vbox (badness 10000)" main.log; then
  echo "WARNING: a column is stretched (blank gap). Check the pages listed near:"
  grep -B3 "Underfull \\\\vbox (badness 10000)" main.log | grep -o "\[[0-9]*" | tr -d '[' | sort -u | sed 's/^/  after page /'
  status=1
fi
if grep -q "Overfull" main.log; then
  echo "WARNING: overfull boxes:"; grep -A1 "Overfull" main.log | head -20
fi
if pdftotext main.pdf - | grep -q "TODO"; then
  echo "BLOCKER: placeholder text still in the PDF:"; pdftotext main.pdf - | grep "TODO"; status=1
fi
# Every font must be embedded (pdffonts 'emb' column).
if pdffonts main.pdf | awk 'NR>2 && $(NF-4)!="yes"' | grep -q .; then
  echo "BLOCKER: non-embedded fonts:"; pdffonts main.pdf | awk 'NR>2 && $(NF-4)!="yes"'; status=1
fi
[ $status -eq 0 ] && echo "pre-flight: OK"
exit $status
