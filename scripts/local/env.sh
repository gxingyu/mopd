# Source from Bash to use this checkout's isolated Python and local data.
MOPD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || return 1
export MOPD_ROOT
source "$MOPD_ROOT/.venv/bin/activate" || return 1
export PYTHONNOUSERSITE=1
# The host may default to ModelScope. This recipe uses local Hugging Face snapshots.
export VLLM_USE_MODELSCOPE=False
export HF_HOME="$MOPD_ROOT/.cache/huggingface"
export NLTK_DATA="$MOPD_ROOT/.cache/nltk_data"
if [[ ":${PYTHONPATH:-}:" != *":$MOPD_ROOT:"* ]]; then
    export PYTHONPATH="$MOPD_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
