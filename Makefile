PYTHON ?= .venv/bin/python
CONFIG ?= configs/default.yaml

.PHONY: setup data tsne autoencoder supervised pruning all test clean

setup:
	python3 -m venv --system-site-packages .venv
	$(PYTHON) -m pip install --no-build-isolation --no-deps -e .

data:
	$(PYTHON) -m pv_fault.cli data --config $(CONFIG) --force-data

tsne:
	$(PYTHON) -m pv_fault.cli tsne --config $(CONFIG)

autoencoder:
	$(PYTHON) -m pv_fault.cli autoencoder --config $(CONFIG)

supervised:
	$(PYTHON) -m pv_fault.cli supervised --config $(CONFIG)

pruning:
	$(PYTHON) -m pv_fault.cli pruning --config $(CONFIG)

all:
	$(PYTHON) -m pv_fault.cli all --config $(CONFIG) --force-data

test:
	@if $(PYTHON) -m pytest --version >/dev/null 2>&1; then \
		$(PYTHON) -m pytest tests; \
	else \
		$(PYTHON) -m unittest discover -s tests -v; \
	fi

clean:
	rm -rf data/processed/* reports/tables/* reports/figures/* .pytest_cache
