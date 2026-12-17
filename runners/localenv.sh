# Source from shell runners: machine-local settings from CLASPR_ENV (default ~/.claspr/env), then defaults.
set -a
[ -f "${CLASPR_ENV:-$HOME/.claspr/env}" ] && . "${CLASPR_ENV:-$HOME/.claspr/env}"
: "${CLASPR_SSD:=$HOME}" "${CLASPR_MODELS:=$HOME/claspr_models}" "${HF_HOME:=$HOME/claspr_hf}" "${ORIN_HOST:=orin}" "${ORIN_USER:=$USER}"
: "${ORIN_SSH:=$ORIN_USER@$ORIN_HOST}"
set +a
