# Kaggle Russian numbers — venv на shared-longhorn; см. env-kaggle-russian-numbers.sh
SHELL := /bin/bash
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

longhorn-dirs:
	@source $(ROOT)env-kaggle-russian-numbers.sh && mkdir -p "$$UV_PROJECT_ENVIRONMENT" "$$UV_CACHE_DIR" "$$TMPDIR"

no-local-venv:
	@if [ -e $(ROOT).venv ] || [ -L $(ROOT).venv ]; then \
	  echo 'Removing $(ROOT).venv (use longhorn .venv via env-kaggle-russian-numbers.sh)'; \
	  rm -rf $(ROOT).venv; \
	fi

sync: longhorn-dirs no-local-venv
	source $(ROOT)env-kaggle-russian-numbers.sh && cd $(ROOT) && "$(UV)" sync

sync-kenlm: longhorn-dirs no-local-venv
	source $(ROOT)env-kaggle-russian-numbers.sh && cd $(ROOT) && "$(UV)" sync --extra kenlm

lock:
	source $(ROOT)env-kaggle-russian-numbers.sh && cd $(ROOT) && "$(UV)" lock

train:
	bash -lc 'source $(ROOT)env-kaggle-russian-numbers.sh && cd $(ROOT) && uv run python scripts/train.py'

eval:
	bash -lc 'source $(ROOT)env-kaggle-russian-numbers.sh && cd $(ROOT) && uv run python scripts/eval_dev.py --checkpoint /home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/outputs/checkpoints/best.pt'

predict:
	bash -lc 'source $(ROOT)env-kaggle-russian-numbers.sh && cd $(ROOT) && uv run python scripts/predict_test.py --checkpoint /home/jovyan/shared-longhorn/michil-exp/kaggle-russian-numbers/outputs/checkpoints/best.pt --out submission.csv'

# LM corpus + KenLM binary (needs lmplz/build_binary on PATH; see scripts/build_kenlm.py)
LM_CORPUS ?= $(ROOT)outputs/lm/number_corpus.txt
LM_BIN ?= $(ROOT)outputs/lm/number_corpus.bin

lm-corpus:
	source $(ROOT)env-kaggle-russian-numbers.sh && cd $(ROOT) && "$(UV)" run python scripts/build_lm_corpus.py --out "$(LM_CORPUS)"

kenlm-build: lm-corpus
	source $(ROOT)env-kaggle-russian-numbers.sh && cd $(ROOT) && "$(UV)" run python scripts/build_kenlm.py --corpus "$(LM_CORPUS)" --bin-out "$(LM_BIN)"

.PHONY: longhorn-dirs no-local-venv sync sync-kenlm lock train eval predict lm-corpus kenlm-build
