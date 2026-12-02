# Research report

[Read the PDF](fedlab-report.pdf) or edit [the LaTeX source](report.tex). The report uses vector figures from the results directory. The build requires pdfLaTeX, amsmath, graphicx and Computer Modern fonts. Run these commands from the repository root:

~~~powershell
New-Item -ItemType Directory -Force runs/report-build | Out-Null
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=runs/report-build paper/report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=runs/report-build paper/report.tex
~~~

The second pass resolves citations. For MiKTeX, add `--disable-installer` to both commands to use only installed packages.
