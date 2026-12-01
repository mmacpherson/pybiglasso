default: test

# Runs inside manylinux, or after maturin has selected the host toolchain.
WHEEL_PYTHON = $(if $(filter Windows_NT,$(OS)),python,python3)
.PHONY: wheel-provenance
wheel-provenance:
	$(WHEEL_PYTHON) scripts/wheel_provenance.py --expected-rust-version "$(RUSTUP_TOOLCHAIN)"

# one abi3 wheel serves every supported Python, from 3.11
.PHONY: check-wheel
check-wheel:
	@ls dist/*.whl | grep -q -- '-cp311-abi3-' || { echo "not a cp311-abi3 wheel: $$(ls dist/*.whl)"; exit 1; }
	uv run --isolated --no-project --with dist/*.whl python scripts/check_wheel.py

# The built wheel against the stored R output, and its bit snapshot, from an
# environment that holds the wheel and not the source
WHEEL_TEST_PYTHON ?= 3.11
WHEEL_BITS ?= wheel-bits.json
WHEEL_ENV = uv run --isolated --no-project --python $(WHEEL_TEST_PYTHON) --with dist/*.whl --with pytest --with hypothesis --with pyarrow
.PHONY: check-wheel-r
check-wheel-r:
	$(WHEEL_ENV) python -c "import pathlib, pybiglasso; assert 'site-packages' in pathlib.Path(pybiglasso.__file__).parts, pybiglasso.__file__"
	$(WHEEL_ENV) python -m pytest -q -p no:cacheprovider tests/test_vs_r.py tests/test_gaussian.py -k stored_r
	$(WHEEL_ENV) python scripts/check_arch_bits.py record $(WHEEL_BITS)

.PHONY: test
# across every core (pytest-xdist); the R comparison below stays in one
# process, which runs R once
test:
	uv run pytest -n auto

# Optional competitor checks use the bench group, whose tabmat wheel needs 3.14.
BENCH_PYTHON ?= 3.14
.PHONY: test-bench
test-bench:
	uv run -p $(BENCH_PYTHON) --locked --group bench pytest tests/test_gaussian_benchmark.py -m bench

.PHONY: test-speed
test-speed:
	uv run --locked pytest -n 0 -m speed -s tests/test_prediction_speed.py

# the newest versions pyproject.toml allows, ignoring uv.lock: what a new
# install gets
.PHONY: test-latest
test-latest:
	UV_LOCKED=false uv run --upgrade pytest -n auto

# Exercise declared floors on the oldest supported Python, without changing uv.lock.
MINIMUM_PYTHON ?= 3.11
.PHONY: test-minimum
test-minimum:
	UV_LOCKED=false uv run --isolated --no-project --python $(MINIMUM_PYTHON) --with packaging python scripts/test_minimum_versions.py

.PHONY: lint
lint:
	uv run ruff check src tests

# its kernels against plain scalar sums, at every SIMD width this CPU runs
.PHONY: test-rust
test-rust:
	uv run --no-project python scripts/test_rust.py

# The browser build's Rust (rust/src/wasm.rs, behind the wasm feature), which
# no other check compiles; needs the wasm32-unknown-unknown target
.PHONY: lint-wasm
lint-wasm:
	cargo clippy --manifest-path rust/Cargo.toml --target wasm32-unknown-unknown --no-default-features --features wasm -- -D warnings

.PHONY: browser test-browser
browser:
	cd web && npm ci && npm run build

test-browser: browser
	uv run python scripts/check_wasm.py
	cd web && npm test && npm run test:browser

# No hook imports pybiglasso, so neither builds the extension (about six
# minutes in CI); cargo clippy compiles the Rust it checks itself. --inexact
# leaves an extension already installed in the environment in place.
HOOKS_ENV = uv sync --quiet --inexact --no-install-project
.PHONY: update-hooks run-hooks-all-files
update-hooks:
	$(HOOKS_ENV)
	uv run --no-sync pre-commit autoupdate

run-hooks-all-files:
	$(HOOKS_ENV)
	uv run --no-sync pre-commit run --all-files

# every snippet in docs/data.md, run verbatim, except those needing a
# database or external tools (below)
.PHONY: test-recipes test-recipes-postgres test-recipes-tools
test-recipes:
	uv run --group recipes pytest -m 'recipes and not postgres and not genotype_tools'

# the PostgreSQL recipe: against DATABASE_URL if set (as in CI), otherwise a
# throwaway container
PG_IMAGE = postgres:17
test-recipes-postgres:
	@if [ -n "$$DATABASE_URL" ]; then \
		uv run --group recipes pytest -m postgres; \
	else \
		name=pybiglasso-recipes-pg; \
		$(CONTAINER) run -d --rm --name $$name -e POSTGRES_PASSWORD=recipes \
			-p 127.0.0.1::5432 $(PG_IMAGE) >/dev/null || exit 1; \
		trap "$(CONTAINER) stop $$name >/dev/null" EXIT; \
		tries=0; \
		until $(CONTAINER) exec $$name pg_isready -U postgres -h 127.0.0.1 >/dev/null 2>&1; do \
			tries=$$((tries + 1)); \
			if [ $$tries -ge 60 ]; then \
				echo "PostgreSQL not ready after 60 s; its log:" >&2; \
				$(CONTAINER) logs $$name >&2; exit 1; \
			fi; \
			sleep 1; \
		done; \
		port=$$($(CONTAINER) port $$name 5432/tcp | head -1 | sed 's/.*://'); \
		DATABASE_URL=postgresql://postgres:recipes@127.0.0.1:$$port/postgres \
			uv run --group recipes pytest -m postgres; \
	fi

# recipes that run external tools (plink2); each skips, with its reason,
# unless the tool is on PATH
test-recipes-tools:
	uv run --group recipes pytest -m genotype_tools

# R comparisons; set CONTAINER=podman to use podman instead
CONTAINER ?= docker
# the R release whose package snapshot made tests/fixtures (biglasso 1.7.2)
FIXTURES_R = 4.6.1
R_VERSION ?= $(FIXTURES_R)
R_TAG = $(if $(filter latest,$(R_VERSION)),latest,r$(R_VERSION))
R_ENV = CONTAINER=$(CONTAINER) R_IMAGE=pybiglasso-r:$(R_TAG)

.PHONY: r-image
r-image:
	$(CONTAINER) build --build-arg R_VERSION=$(R_VERSION) -t pybiglasso-r:$(R_TAG) -f docker/r-biglasso.Dockerfile docker

.PHONY: r-versions
r-versions: r-image
	$(CONTAINER) run --rm pybiglasso-r:$(R_TAG) Rscript -e 'cat(R.version.string, "/ biglasso", format(packageVersion("biglasso")), "\n")'

.PHONY: test-r
test-r: r-image
	$(R_ENV) uv run pytest -m r

# first, since it's quick and needs no R
.PHONY: soak
soak: soak-hypothesis r-image
	$(R_ENV) uv run pytest -m soak -s

# the property tests on thousands of random examples each (make test runs a
# fixed 20); a failure is kept in .hypothesis/ and replayed first next time
.PHONY: soak-hypothesis
soak-hypothesis:
	HYPOTHESIS_PROFILE=soak uv run pytest tests/test_hypothesis.py tests/test_hypothesis_boundaries.py

.PHONY: fixtures
fixtures:
	$(MAKE) r-image R_VERSION=$(FIXTURES_R)
	CONTAINER=$(CONTAINER) R_IMAGE=pybiglasso-r:r$(FIXTURES_R) uv run python scripts/make_r_fixtures.py

# the README's benchmark figures and tables, from the committed results
GAUSSIAN_RESULTS = benchmarks/results/path-gaussian-memory-conditioned.jsonl
LOGISTIC_RESULTS = benchmarks/results/path-binomial-memory-conditioned.jsonl

.PHONY: benchmark-figures
benchmark-figures:
	uv run benchmarks/plot.py --family gaussian $(GAUSSIAN_RESULTS) -o docs/benchmarks-least-squares
	uv run benchmarks/plot.py --family binomial $(LOGISTIC_RESULTS) -o docs/benchmarks-logistic
	uv run benchmarks/table.py $(GAUSSIAN_RESULTS)
	uv run benchmarks/table.py $(LOGISTIC_RESULTS)

.PHONY: build
build:
	rm -rf dist
	uv build

# the check before tagging a release: the full CI matrix, macOS included, on
# main (or REF=<branch>), run by hand and waited for
REF = main
.PHONY: release-check
release-check:
	scripts/release_check.sh $(REF)

# the sdist release.yml publishes, and a wheel built from it: build them,
# check the metadata PyPI will render, and fit from the wheel with no extras
.PHONY: check-dist
check-dist: build
	uvx twine==7.0.0 check --strict dist/*
	uv run --isolated --no-project --with dist/*.whl python scripts/check_wheel.py
