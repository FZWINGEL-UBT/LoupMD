# Flagship LoupMD Path A Manuscript Build Rules (WSL / Linux)
PYTHON ?= /home/fzwin/environments/mace_cueq_latest/bin/python
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export PYTHONDONTWRITEBYTECODE = 1
export MPLCONFIGDIR = $(CURDIR)/build/mpl

.PHONY: all figures tables article verify deliver draft clean

all: figures tables article verify

figures:
	mkdir -p build/mpl figures
	$(PYTHON) analysis/build_figures.py

tables:
	mkdir -p tables
	$(PYTHON) analysis/build_tables.py

article:
	mkdir -p build/tex
	TEXINPUTS="$(CURDIR)::" BIBINPUTS="$(CURDIR)::" \
	  latexmk -norc -pdf -interaction=nonstopmode -halt-on-error -outdir=build/tex tex/main.tex

verify: article
	$(PYTHON) analysis/verify_paper.py

deliver: figures tables article verify
	$(PYTHON) analysis/package.py
	$(PYTHON) analysis/verify_paper.py

draft:
	mkdir -p build/mpl figures tables build/tex
	$(PYTHON) analysis/build_figures.py --draft-stubs
	$(PYTHON) analysis/build_tables.py --draft-stubs
	TEXINPUTS="$(CURDIR)::" BIBINPUTS="$(CURDIR)::" \
	  latexmk -norc -pdf -interaction=nonstopmode -halt-on-error -outdir=build/tex tex/main.tex
	$(PYTHON) analysis/verify_paper.py --allow-draft

clean:
	rm -rf build output
