# Thin wrappers for the three things a reader actually does.
# Windows users without `make`: copy the command out of the recipe.
.PHONY: help setup test index main tables figures check clean

help:
	@echo "make setup    conda env from environment.yml"
	@echo "make test     metric + anchor tests (no GPU, no data)"
	@echo "make index    build the VisA index (needs D:/data)"
	@echo "make main     reproduce C1 on both backbones (~80 min on a 4060)"
	@echo "make tables   regenerate docs/TABLES.md + docs/results.csv"
	@echo "make figures  regenerate the two SVGs in docs/figures/"
	@echo "make check    fail if docs/ is stale w.r.t. docs/runs/"

setup:
	conda env create -f environment.yml

test:
	python tests/test_metrics.py
	python tests/test_anchor.py
	python tests/test_score.py

index:
	python scripts/make_index.py --dataset visa --root D:/data --out data/index/visa_1cls.json

main:
	python scripts/repro/run_c1.py --model vit_small_patch14_dinov2.lvd142m --out runs/c1/c1_round1.json
	python scripts/repro/run_c1.py --model vit_base_patch14_dinov2.lvd142m --out runs/c1_vitb/c1_vitb.json
	python scripts/repro/make_tables.py

tables:
	python scripts/repro/make_tables.py

figures:
	python scripts/repro/make_figures.py

check:
	python scripts/repro/make_tables.py --check

clean:
	python -c "import shutil,pathlib;[shutil.rmtree(p,ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
