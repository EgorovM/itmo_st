# Source before uv sync / uv run for kaggle-russian-numbers.
# Usage: source /home/jovyan/michil-exp/kaggle-russian-numbers/env-kaggle-russian-numbers.sh
_MICHIL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
# shellcheck source=/dev/null
source "${_MICHIL_ROOT}/env-longhorn.sh"

export UV_PROJECT_ENVIRONMENT="${MICHIL_LONGHORN_ROOT}/kaggle-russian-numbers/.venv"
export UV_CACHE_DIR="${MICHIL_LONGHORN_ROOT}/kaggle-russian-numbers/uv-cache"
export TMPDIR="${MICHIL_LONGHORN_ROOT}/kaggle-russian-numbers/tmp"
mkdir -p "${UV_CACHE_DIR}" "${TMPDIR}"

unset VIRTUAL_ENV 2>/dev/null || true
unset CONDA_PREFIX 2>/dev/null || true
