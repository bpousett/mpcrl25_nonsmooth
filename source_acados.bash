SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:"${SCRIPT_DIR}/external/leap-c/external/acados/lib"
export ACADOS_SOURCE_DIR="${SCRIPT_DIR}/external/leap-c/external/acados"
