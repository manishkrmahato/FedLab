# Research report

[Read the PDF](fedlab-report.pdf) or edit [the LaTeX source](report.tex). The source references the vector figures in the repository results directory. Build from the repository root with pdfLaTeX, amsmath, graphicx and standard Computer Modern fonts:

~~~powershell
New-Item -ItemType Directory -Force runs/report-build | Out-Null
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=runs/report-build paper/report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=runs/report-build paper/report.tex
~~~

The second pass resolves bibliography labels. The installed MiKTeX instance was used with automatic package installation disabled.
