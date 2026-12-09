# Portfolio-management task runner. All targets use the project venv explicitly.
PY := .venv/bin/python
PIP := .venv/bin/pip
T ?= URNM

.PHONY: help setup check test lint typecheck fmt brief macro collect fundamentals profile nb nb-clean clean query sync-db app outcomes check-picks holdings watch base-rates edca review snapshot signal-test rule-replay business-test consensus-test rating-test leverage-test growth-replay pillar-check beat-qqq-test idea-new idea-run idea-board idea-dip-add

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	 awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

setup: ## create venv (py3.13) and install deps
	/usr/local/bin/python3.13 -m venv .venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -r requirements.txt
	$(PY) -m ipykernel install --user --name portfolio-management
	@echo "ok — use $(PY)"

check: lint typecheck test ## everything an agent must pass before calling code work done (offline)

test: ## run pytest (offline, no network)
	$(PY) -m pytest

lint: ## ruff check + format check
	$(PY) -m ruff check src config tests
	$(PY) -m ruff format --check src config tests

typecheck: ## pyright, errors only (imports, undefined names); full warning list: .venv/bin/pyright
	.venv/bin/pyright --level error

fmt: ## apply ruff formatting + import sort
	$(PY) -m ruff check --fix src config tests
	$(PY) -m ruff format src config tests

brief: ## FULL evidence pack -> analysis/runs/<date>/  (start here; ARGS="--as-of 2026-06-30")
	$(PY) src/brief.py $(ARGS)

macro: ## print macro measurements (add ARGS="--md" for the LLM digest)
	$(PY) src/macro.py $(ARGS)

collect: ## price/trend/momentum facts only -> data/etf_facts.{csv,json,md} (~40s)
	$(PY) src/collect.py $(ARGS)

fundamentals: ## business-demand metrics from constituents:  make fundamentals T="GDXJ COPX"
	$(PY) src/fundamentals.py $(T) $(ARGS)

profile: ## deep profile one ETF:  make profile T=XBI  (ARGS="--as-of 2026-06-30")
	$(PY) src/fund_profile.py $(T) $(ARGS)

check-picks: ## validate every analysis/runs/*/picks.json (offline, no prices)
	$(PY) src/outcomes.py --check

outcomes: ## realised returns + level breaches of every analysis/runs/*/picks.json -> data/outcomes.*
	$(PY) src/outcomes.py $(ARGS)

edca: ## this month's EDCA under config/edca.yaml (runs review first) -> data/edca.md + analysis/edca/ledger.csv; BUDGET=6000 caps this month; ARGS=--replay; one-off: PLAN="IBB=35,SKYY=35" BASE=300 STEP=150
	$(PY) src/edca.py $(if $(PLAN),--plan "$(PLAN)" --base $(BASE) --step $(STEP)) $(if $(BUDGET),--budget $(BUDGET)) $(ARGS)

base-rates: ## outside view: make base-rates WHEN="close_vs_sma200<0,sma50_above_sma200==1"
	$(PY) src/base_rates.py --when "$(WHEN)" $(ARGS)

signal-test: ## which pack facts ranked forward returns on this watchlist -> data/signal_test.md (ARGS="--as-of 2026-06-30")
	$(PY) src/signal_test.py $(ARGS)

business-test: ## point-in-time test of the business layer on SEC data (holdings + reported revenue) -> data/business_test.md
	$(PY) src/business_test.py $(ARGS)

consensus-test: ## point-in-time test of consensus revenue growth + EPS revisions of the holdings (DoltHub, from 2021-05) -> data/consensus_test.md
	$(PY) src/consensus_test.py $(ARGS)

rating-test: ## point-in-time test of the change in analysts' ratings of the holdings (FMP, from 2019-05) -> data/rating_test.md
	$(PY) src/rating_test.py $(ARGS)

rule-replay: ## what the trend gate of make review did historically vs holding -> data/rule_replay.md (ARGS="--schedule daily")
	$(PY) src/rule_replay.py $(ARGS)

leverage-test: ## RAM-style leveraged sleeve: locked entry/exit rules vs holding the core -> data/leverage_test.md (ARGS="--as-of 2026-06-30")
	$(PY) src/leverage_test.py $(ARGS)

growth-replay: ## 3-7Y max-growth tournament: 1x portfolios, deep_dip_cap, 6M rebalancing/rotation & stresses -> data/growth_replay.md
	$(PY) src/growth_replay.py $(ARGS)

pillar-check: ## 6-month Multi-Pillar health & Kill-Switch diagnostic -> data/pillar_check.md (PILLARS="SMH=40,DRAM=20,VGT=25,CIBR=15")
	$(PY) src/pillar_check.py $(if $(PILLARS),--pillars "$(PILLARS)") $(ARGS)

beat-qqq-test: ## pre-registered test of 43 portfolio procedures vs QQQ -> data/beat_qqq_test_<stage>.md (ARGS="--stage design|confirm|etf")
	$(PY) src/beat_qqq_test.py $(ARGS)

idea-new: ## scaffold a new Beat-QQQ Lab idea -> experiments/ideas/<NNN>_<name>.py (NAME=slug CHANNEL=leverage)
	$(PY) src/lab/registry.py new --name "$(NAME)" --channel "$(CHANNEL)" $(ARGS)

idea-run: ## run a Beat-QQQ Lab idea against the canonical QQQ yardstick (ID=000 or ARGS="--all")
	$(PY) src/lab/registry.py run $(if $(ID),--id "$(ID)") $(ARGS)

idea-board: ## print the Beat-QQQ Experiment Leaderboard & Graveyard from experiments/ledger.csv
	$(PY) src/lab/registry.py board

idea-dip-add: ## stress: add more after a drawdown vs QQQ on identical flows -> data/ideas/dip_add_stress.md (IDS=007,008)
	$(PY) src/lab/dip_add.py $(if $(IDS),--ids "$(IDS)") $(ARGS)

watch: ## check config/watch.yaml conditions against recent closes -> data/watch.md
	$(PY) src/watch.py $(ARGS)

snapshot: ## weekly analyst-estimate + ETF-asset snapshot -> analysis/snapshots/<date>/ (ARGS="--force")
	$(PY) src/snapshots.py $(ARGS)

holdings: ## risk of config/holdings.yaml; what-if: make holdings MIX="SMH=30,SKYY=35,IBB=35"
	$(PY) src/holdings.py $(if $(MIX),--mix "$(MIX)") $(ARGS)

review: ## your rules applied to your holdings -> data/review.md  (MIX="IBB=50,CASH=50" ARGS="--top 15")
	$(PY) src/review.py $(if $(MIX),--mix "$(MIX)") $(ARGS)

nb: ## execute notebooks/cio_analysis.ipynb headless -> data/notebooks/ (committed copy stays output-free)
	cd notebooks && ../$(PY) -m jupyter nbconvert --to notebook --execute \
	  --output-dir ../data/notebooks cio_analysis.ipynb --ExecutePreprocessor.timeout=300

nb-clean: ## strip outputs from notebooks/*.ipynb before committing (tests/test_notebooks.py checks)
	$(PY) -m jupyter nbconvert --clear-output --inplace notebooks/*.ipynb

query: ## run SQL via DuckDB: make query SQL="SELECT * FROM latest_facts LIMIT 5"
	$(PY) src/db.py "$(SQL)"

sync-db: ## sync historical analysis/runs into DuckDB Parquet store
	$(PY) src/db.py --sync

app: ## Streamlit dashboard (holdings + evidence pack) at http://localhost:8501
	$(PY) -m streamlit run src/dashboard.py --server.headless true --server.address 127.0.0.1 --browser.gatherUsageStats false

clean: ## remove caches and generated data (keeps config/ + notebooks/)
	find . -name __pycache__ -not -path './.venv/*' -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache data/.cache data/parquet
	rm -f data/*.csv data/*.parquet data/*.json data/*.md data/*.meta.json data/*.duckdb*
