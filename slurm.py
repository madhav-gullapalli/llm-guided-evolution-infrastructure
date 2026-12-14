import os
import yaml
from src.cfg.constants import *


class RuntimeConfig:
    def __init__(self):
        root_dir = os.path.dirname(os.path.abspath(__file__))
        sota_root = os.path.join(root_dir, "sota", "Titanic")

        # Allow per-cluster overrides without importing heavyweight cfg modules.
        self.ROOT_DIR = os.getenv("LLMGE_ROOT_DIR", root_dir)
        self.SLURM_CONFIG_DIR = os.getenv(
            "LLMGE_SLURM_CONFIG_DIR",
            os.path.join(self.ROOT_DIR, "slurm-config"),
        )
        self.CLUSTER = os.getenv("LLMGE_CLUSTER", "pace-ice")
        self.SOTA_ROOT = os.getenv("LLMGE_SOTA_ROOT", sota_root)
        self.SEED_NETWORK = os.getenv(
            "LLMGE_SEED_NETWORK",
            os.path.join(self.SOTA_ROOT, "model.py"),
        )
        self.PORT = int(os.getenv("LLMGE_PORT", str(PORT)))


CONFIG = RuntimeConfig()


def replace_script_configuration(file_path, new_config):
    with open(file_path, 'w') as f:
        f.write(new_config if new_config.endswith('\n') else new_config + '\n')


def save_to_yaml(llm, python, gpu, islands, file_path=CONFIG.SLURM_CONFIG_DIR):
    yaml_data = {
        "gpu_selection": gpu,
        "python_bash_script": python,
        "llm_bash_script": llm,
        "islands_bash_script": islands,
    }
    with open(f'{file_path}/slurm_config.yaml', 'w') as f:
        yaml.dump(yaml_data, f, indent=4)


def parse_config_sections(content):
    """Parse the configuration file into named sections."""
    sections = {}
    current_name = None
    current_lines = []
    in_section = False
    
    for line in content:
        stripped = line.strip()
        if stripped == "------":
            if in_section:
                # End of section content
                sections[current_name] = "\n".join(current_lines)
                current_lines = []
                in_section = False
                current_name = None
            else:
                # Start of section content
                in_section = True
        elif not in_section and stripped:
            # This is a section name
            current_name = stripped
        elif in_section:
            current_lines.append(line)
    
    return sections


if __name__ == "__main__":
    configuration_path = os.path.join(CONFIG.SLURM_CONFIG_DIR, f"{CONFIG.CLUSTER}.txt")

    with open(configuration_path, 'r') as file:
        content = [item.strip() for item in file.readlines()]

    sections = parse_config_sections(content)

    # Generate run.sh
    run_sh = sections.get("run.sh", "") + f"""
echo "launching LLM Guided Evolution"
hostname
module load uv

export UV_CACHE_DIR="${{TMPDIR:-${{SLURM_TMPDIR:-/tmp}}}}/uv-cache-${{SLURM_JOB_ID:-$$}}"
mkdir -p "$UV_CACHE_DIR"
echo "Using UV cache: $UV_CACHE_DIR"

export SERVER_HOSTNAME=$(hostname)
uv run python run_improved.py titanic_test
"""
    replace_script_configuration("run.sh", run_sh)

    # Generate src/mixt.sh
    mixt_sh = sections.get("mixt.sh", "") + f"""
echo "Launching AIsurBL"
hostname
module load gcc/13.2.0
module load uv
source ~/.bashrc
export TOKENIZERS_PARALLELISM=false
export UV_CACHE_DIR="${{TMPDIR:-${{SLURM_TMPDIR:-/tmp}}}}/uv-cache-${{SLURM_JOB_ID:-$$}}"
mkdir -p "$UV_CACHE_DIR"
echo "Using UV cache: $UV_CACHE_DIR"
uv run python llm_crossover.py '{CONFIG.SEED_NETWORK}' '{CONFIG.SOTA_ROOT}/models/Menghao/model_x.py' '{CONFIG.SOTA_ROOT}/models/Menghao/model_z.py'  --top_p 0.15   --temperature 0.1 --apply_quality_control 'True' --bit 8
"""
    replace_script_configuration("src/mixt.sh", mixt_sh)

    # Get LLM GPU constraint
    llm_gpu = sections.get("llm-gpu", "").strip()

    # Generate python evaluation script template
    python_script = sections.get("python-bash-script", "") + f"""
echo "Launching Python Evaluation"
hostname

module load cuda
module load uv
export LLMGE_PYTHON="${{LLMGE_PYTHON:-${{SLURM_SUBMIT_DIR}}/.venv/bin/python}}"
export UV_CACHE_DIR="${{TMPDIR:-${{SLURM_TMPDIR:-/tmp}}}}/uv-cache-${{SLURM_JOB_ID:-$$}}"
mkdir -p "$UV_CACHE_DIR"
echo "Using UV cache: $UV_CACHE_DIR"

# Run Python script
{{}}
"""

    # Generate LLM bash script template
    llm_script = sections.get("llm-bash-script", "") + f"""
echo "Launching AIsurBL"
hostname

module load cuda
module load uv
export LLMGE_PYTHON="${{LLMGE_PYTHON:-${{SLURM_SUBMIT_DIR}}/.venv/bin/python}}"
export UV_CACHE_DIR="${{TMPDIR:-${{SLURM_TMPDIR:-/tmp}}}}/uv-cache-${{SLURM_JOB_ID:-$$}}"
mkdir -p "$UV_CACHE_DIR"
echo "Using UV cache: $UV_CACHE_DIR"

# Run Python script
{{}}
"""

    # Generate islands bash script template (for islands_wrapper.py)
    islands_script = sections.get("island-controller", "") + """
cd $SLURM_SUBMIT_DIR
echo "launching AIsurBL"
echo "Started on `/bin/hostname`"

module load cuda
export LLMGE_PYTHON="${{LLMGE_PYTHON:-${{SLURM_SUBMIT_DIR}}/.venv/bin/python}}"

export HF_HOME=/storage/ice-shared/vip-vvk/llm_storage/

# Run Python script
"$LLMGE_PYTHON" run_improved.py --checkpoints {} --global_path {} --llm_model {} --prompt_group {}
"""

    # Generate server.sh
    local_llm_server = f"""
echo "launching LLM Server"

# Optional chained submission count to work around walltime limits
COUNT=${{1:-1}}
if ! [[ "$COUNT" =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a positive integer restart count; got: $COUNT" >&2
    exit 2
fi

hostname

module load cuda
module load uv

export UV_CACHE_DIR="${{TMPDIR:-${{SLURM_TMPDIR:-/tmp}}}}/uv-cache-${{SLURM_JOB_ID:-$$}}"
mkdir -p "$UV_CACHE_DIR"
echo "Using UV cache: $UV_CACHE_DIR"

export LLMGE_PYTHON="${{LLMGE_PYTHON:-${{SLURM_SUBMIT_DIR}}/.venv/bin/python}}"
export LLMGE_RUN_ID="${{LLMGE_RUN_ID:-${{SLURM_JOB_ID}}}}"
export LLMGE_CHECKPOINT_DIR="${{LLMGE_CHECKPOINT_DIR:-titanic_islands_run_${{LLMGE_RUN_ID}}}}"
export LLMGE_OUTPUT_DIR="${{LLMGE_OUTPUT_DIR:-titanic_test_${{LLMGE_RUN_ID}}}}"
if [[ "${{LLMGE_TINY_TEST:-0}}" == "1" ]]; then
    export LLMGE_NUM_ISLANDS=1
    export LLMGE_PROMPT_GROUPS=naslib/general
    export LLMGE_MAX_ERAS=1
    export LLMGE_NUM_GENERATIONS=1
    export LLMGE_START_POPULATION_SIZE=5
    export LLMGE_POPULATION_SIZE=5
    export LLMGE_CHECKPOINT_DIR="titanic_smoke_${{SLURM_JOB_ID}}"
    export LLMGE_OUTPUT_DIR="titanic_smoke_${{SLURM_JOB_ID}}"
fi

"$LLMGE_PYTHON" - <<'PY'
import os
import torch
print(f"torch={{torch.__version__}} CUDA build={{torch.version.cuda}}")
print(f"CUDA_VISIBLE_DEVICES={{os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access an allocated CUDA GPU.")
torch.cuda.init()
print(f"CUDA device count={{torch.cuda.device_count()}}")
for index in range(torch.cuda.device_count()):
    print(f"GPU {{index}}: {{torch.cuda.get_device_name(index)}}")
torch.empty(1, device="cuda")
PY
export SERVER_HOSTNAME=$(hostname)

HOSTNAME_FILE="${{SLURM_SUBMIT_DIR}}/hostname.log"

echo "Writing server hostname '$SERVER_HOSTNAME' to file: $HOSTNAME_FILE"
echo "$SERVER_HOSTNAME" > "$HOSTNAME_FILE"
echo "Starting LLM server on host: $SERVER_HOSTNAME (count=$COUNT)"

cd "$SLURM_SUBMIT_DIR"
"$LLMGE_PYTHON" -m uvicorn server:app --host 0.0.0.0 --port {CONFIG.PORT} --workers 1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

STARTUP_TIMEOUT=${{LLM_SERVER_STARTUP_TIMEOUT:-1800}}
READY=0
for ((elapsed=0; elapsed<STARTUP_TIMEOUT; elapsed+=10)); do
    if curl --silent --show-error --fail --max-time 5 \\
        "http://${{SERVER_HOSTNAME}}:{CONFIG.PORT}/" >/dev/null; then
        READY=1
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        wait "$SERVER_PID"
        SERVER_STATUS=$?
        echo "LLM server exited before becoming ready (status $SERVER_STATUS)." >&2
        exit "$SERVER_STATUS"
    fi
    sleep 10
done

if (( READY == 0 )); then
    echo "LLM server did not become ready within ${{STARTUP_TIMEOUT}}s." >&2
    exit 1
fi

echo "LLM server is ready; submitting island controller (count=$COUNT)"
if ! sbatch --export=ALL island_controller.sbatch "$COUNT" "$SLURM_JOB_ID"; then
    echo "Failed to submit island controller." >&2
    exit 1
fi

wait "$SERVER_PID"
"""
    server_config = sections.get("server-sh", "")
    replace_script_configuration("server.sh", server_config + local_llm_server)
    print(f"Generated server.sh with config:\n{server_config}")

    # Generate unified island_controller.sbatch
    island_controller = sections.get("island-controller", "") + f"""
# Island controller arguments:
# $1 (COUNT): Number of remaining restart iterations
# $2 (PREV_SERVER_JOB_ID): Job ID of the currently-running server (to cancel)
COUNT=$1
PREV_SERVER_JOB_ID=${{2:-}}

cd $SLURM_SUBMIT_DIR
echo "launching AIsurBL"
echo "Started on `/bin/hostname`"
echo "$COUNT iterations remaining"

module load cuda

# LLM_Storage
export HF_HOME=/storage/ice-shared/vip-vvk/llm_storage/

# Change to the repository root
cd {CONFIG.ROOT_DIR}

# Starts running Island Migration with 3 surrogate-prompt islands
CHECKPOINT_DIR="$LLMGE_CHECKPOINT_DIR"
NUM_ISLANDS="${{LLMGE_NUM_ISLANDS:-3}}"
PROMPT_GROUPS="${{LLMGE_PROMPT_GROUPS:-naslib/efficiency,naslib/general,naslib/ranking}}"
MAX_ERAS="${{LLMGE_MAX_ERAS:-1}}"
"$LLMGE_PYTHON" islands_wrapper.py "$CHECKPOINT_DIR" \\
    --num_islands "$NUM_ISLANDS" \\
    --llms llama3 \\
    --prompt_groups "$PROMPT_GROUPS" \\
    --max-eras "$MAX_ERAS"

if (( COUNT > 1 )); then
    NEXT_COUNT=$((COUNT - 1))
    if [[ -n "$PREV_SERVER_JOB_ID" ]]; then
        echo "Stopping previous server job: $PREV_SERVER_JOB_ID"
        scancel "$PREV_SERVER_JOB_ID"
    fi
    echo "Controller completed; launching next server iteration with count: $NEXT_COUNT"
    sbatch --export=ALL server.sh "$NEXT_COUNT"
fi
"""
    replace_script_configuration("island_controller.sbatch", island_controller)
    print(f"Generated island_controller.sbatch")

    # Save templates to YAML for runtime use
    save_to_yaml(llm_script, python_script, llm_gpu, islands_script)
    print(f"Saved configuration to {CONFIG.SLURM_CONFIG_DIR}/slurm_config.yaml")
