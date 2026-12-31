PYTHON ?= python3
PY = $(PYTHON) -IB

.PHONY: check edge tables paper

check:
	$(PY) scripts/prepare.py --check
	$(PY) tests/arithmetic.py
	$(PY) tests/release.py
	$(PY) tests/quantization.py
	$(PY) tests/prefill.py
	$(PY) tests/matched.py
	$(PY) tests/b200.py

edge:
	$(PY) tests/edge525.py --cpu
	$(PY) tests/edgehi525.py --cpu
	$(PY) tests/stress_hi525.py --cpu

tables:
	$(PY) paper/matched.py
	$(PY) paper/tables.py
	$(PY) paper/b200.py

paper: tables
	cd paper && latexmk -pdf -latexoption=-no-shell-escape -interaction=nonstopmode -halt-on-error -outdir=build report.tex
	cp paper/build/report.pdf paper/report.pdf
