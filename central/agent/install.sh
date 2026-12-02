#!/bin/sh
# vllm-omni worker agent installer.
#
# Served by central at <base>/agent/install.sh; the Hosts page ("Add host")
# prints the full command with a one-time token:
#
#   curl -fsSL <base>/agent/install.sh | sudo sh -s -- <token> [options]
#
# Options:
#   --name <id>        host id shown in the dashboard (default: short hostname)
#   --dir <path>       where the agent checkout lives   (default: /opt/vllm-omni)
#   --hf-cache <path>  Hugging Face cache for model weights
#                      (default: /var/lib/vllm-omni/huggingface)
#   --port <port>      agent control port               (default: 8085)
#   --hf-token <tok>   Hugging Face token for gated models (or env HF_TOKEN)
#
# What it does: checks docker / compose / git / NVIDIA runtime, trades the token
# at central for the agent settings, clones the repo, writes .env files (mode
# 600), reserves the engine ports, and starts the agent with docker compose. The
# agent then registers with central and is accepted automatically. Re-running
# with the same token and name updates the install in place.
set -eu

BASE_URL="__OMNI_BASE_URL__"

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

TOKEN="${1:-}"
[ $# -gt 0 ] && shift
NAME=""
DIR=/opt/vllm-omni
HF_CACHE=/var/lib/vllm-omni/huggingface
PORT=8085
HF_TOKEN="${HF_TOKEN:-}"
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || die "option $1 needs a value"
  case "$1" in
    --name) NAME=$2 ;;
    --dir) DIR=$2 ;;
    --hf-cache) HF_CACHE=$2 ;;
    --port) PORT=$2 ;;
    --hf-token) HF_TOKEN=$2 ;;
    *) die "unknown option: $1" ;;
  esac
  shift 2
done

# ── checks ──────────────────────────────────────────────────────────────────
[ "$(id -u)" = 0 ] || die "run as root: curl -fsSL $BASE_URL/agent/install.sh | sudo sh -s -- <token>"
case "$TOKEN" in
  omni_*) ;;
  *) die "missing or malformed token; copy the command from the dashboard (Hosts → Add host)" ;;
esac
printf '%s' "$TOKEN" | grep -q '^[A-Za-z0-9_-]*$' || die "malformed token"
printf '%s' "$PORT" | grep -Eq '^[0-9]{2,5}$' || die "--port must be a number"

for c in curl git docker; do
  command -v "$c" >/dev/null 2>&1 || die "'$c' is not installed"
done
docker info >/dev/null 2>&1 || die "docker daemon is not reachable"
docker compose version >/dev/null 2>&1 || die "docker compose v2 plugin is missing (apt install docker-compose-plugin)"
if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia \
   && [ ! -e /etc/cdi/nvidia.yaml ] && [ ! -e /var/run/cdi/nvidia.yaml ]; then
  warn "NVIDIA container runtime not detected; engines need nvidia-container-toolkit"
fi

if [ -z "$NAME" ]; then
  NAME=$(hostname -s 2>/dev/null || hostname)
  NAME=$(printf '%s' "$NAME" | tr 'A-Z' 'a-z' | sed 's/[_.]/-/g' | tr -cd 'a-z0-9-')
fi

# ── enroll ──────────────────────────────────────────────────────────────────
say "Enrolling '$NAME' with $BASE_URL"
TMP=$(mktemp)
trap 'rm -f "$TMP"' EXIT
CODE=$(curl -sS -o "$TMP" -w '%{http_code}' -X POST "$BASE_URL/agent/enroll" \
  -H 'Content-Type: application/json' \
  -d "{\"token\":\"$TOKEN\",\"worker_id\":\"$NAME\"}") || die "cannot reach $BASE_URL"
[ "$CODE" = 200 ] || die "enrollment refused ($CODE): $(cat "$TMP")"

val() { sed -n "s/^$1=//p" "$TMP" | head -n 1; }
CENTRAL_URL=$(val CENTRAL_URL)
WORKER_ID=$(val WORKER_ID)
API_KEY=$(val OMNI_API_KEY)
REPO_URL=$(val REPO_URL)
BRANCH=$(val BRANCH)
DYNAMO_IMAGE=$(val DYNAMO_IMAGE)
[ -n "$CENTRAL_URL" ] && [ -n "$WORKER_ID" ] && [ -n "$REPO_URL" ] || die "unexpected enrollment response"
[ "$(val EXISTING)" = 1 ] && warn "a host named '$WORKER_ID' already exists in the dashboard; this install takes it over"

# Address central reaches this host on: the source address of our route to it.
CHOST=$(printf '%s' "$CENTRAL_URL" | sed -E 's#^[a-z]+://([^/:]+).*#\1#')
CIP=$(getent ahostsv4 "$CHOST" 2>/dev/null | awk 'NR==1{print $1}')
WORKER_HOST=""
[ -n "$CIP" ] && WORKER_HOST=$(ip -4 route get "$CIP" 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -n 1)
[ -n "$WORKER_HOST" ] || WORKER_HOST=$(hostname -I 2>/dev/null | awk '{print $1}')
[ -n "$WORKER_HOST" ] || die "could not determine this host's IP address"

# ── checkout ────────────────────────────────────────────────────────────────
if [ -d "$DIR/.git" ]; then
  say "Updating $DIR ($BRANCH)"
  git -C "$DIR" fetch --quiet origin "$BRANCH"
  git -C "$DIR" checkout --quiet -B "$BRANCH" "origin/$BRANCH"
else
  [ -e "$DIR" ] && [ -n "$(ls -A "$DIR" 2>/dev/null)" ] && die "$DIR exists and is not a vllm-omni checkout; pass --dir"
  say "Cloning $REPO_URL into $DIR"
  git clone --quiet --branch "$BRANCH" "$REPO_URL" "$DIR"
fi
mkdir -p "$HF_CACHE" "$DIR/worker/data"

# ── configuration ───────────────────────────────────────────────────────────
umask 077
API_VERSION=$(docker version --format '{{.Server.APIVersion}}' 2>/dev/null || true)
cat > "$DIR/.env" <<EOF
# Written by the vllm-omni installer; read by docker compose.
OMNI_API_KEY=$API_KEY
HOST_HF_CACHE_DIR=$HF_CACHE
WORKER_PORT=$PORT
WORKER_BRANCH=$BRANCH
EOF
cat > "$DIR/.env.worker" <<EOF
# Written by the vllm-omni installer.
CENTRAL_URL=$CENTRAL_URL
WORKER_ID=$WORKER_ID
WORKER_NAME=$WORKER_ID
WORKER_HOST=$WORKER_HOST
WORKER_PORT=$PORT
DOCKER_API_VERSION=$API_VERSION
EOF
[ -n "$DYNAMO_IMAGE" ] && printf 'DYNAMO_IMAGE=%s\n' "$DYNAMO_IMAGE" >> "$DIR/.env.worker"
if [ -n "$HF_TOKEN" ]; then
  printf 'HUGGING_FACE_HUB_TOKEN=%s\nHF_TOKEN=%s\n' "$HF_TOKEN" "$HF_TOKEN" >> "$DIR/.env.worker"
fi
umask 022

# Engines listen on fixed ports inside the kernel's ephemeral range; without a
# reservation an outgoing connection can take one first and the engine
# crash-loops with "Address already in use".
RES=31000-31099,33000-33099
CUR=$(sysctl -n net.ipv4.ip_local_reserved_ports 2>/dev/null || true)
case ",$CUR," in
  *",31000-31099,"*) ;;
  *)
    NEW=$RES
    [ -n "$CUR" ] && NEW="$CUR,$RES"
    say "Reserving engine ports $RES"
    mkdir -p /etc/sysctl.d
    printf '# vllm-omni engine ports (system 31000+gpu, request plane 33000+gpu)\nnet.ipv4.ip_local_reserved_ports = %s\n' "$NEW" \
      > /etc/sysctl.d/60-vllm-omni-worker-ports.conf
    sysctl -q -p /etc/sysctl.d/60-vllm-omni-worker-ports.conf || warn "could not apply the port reservation"
    ;;
esac

# ── runtime image ───────────────────────────────────────────────────────────
# Every model runs in the platform's Dynamo image, and the agent uses the same
# image to read GPU status. Pull it now (tens of GB, takes a while the first
# time) so the agent can report its GPUs the moment it starts.
if [ -n "$DYNAMO_IMAGE" ]; then
  if docker image inspect "$DYNAMO_IMAGE" >/dev/null 2>&1; then
    say "Runtime image $DYNAMO_IMAGE already present"
  else
    say "Pulling the runtime image $DYNAMO_IMAGE (large; first time takes several minutes)"
    docker pull "$DYNAMO_IMAGE" || warn "pull failed; the agent will retry it in the background"
  fi
fi

# ── start ───────────────────────────────────────────────────────────────────
docker network inspect vllm_default >/dev/null 2>&1 || docker network create vllm_default >/dev/null
say "Building and starting the agent (first run takes a few minutes)"
cd "$DIR"
docker compose -f docker-compose.worker.yml up -d --build

say "Waiting for the agent to register with central"
i=0
until docker logs vllm_omni_worker_1 2>&1 | grep -q 'Registered with central server'; do
  i=$((i + 1))
  if [ "$i" -ge 90 ]; then
    warn "no successful registration yet; check: docker logs vllm_omni_worker_1"
    warn "central ($CENTRAL_URL) must be reachable from here"
    exit 1
  fi
  sleep 2
done

cat <<EOF

  Done. '$WORKER_ID' ($WORKER_HOST:$PORT) is registered and appears on the Hosts page.

  Central and the inference frontend must be able to reach this host on TCP
    $PORT (agent), 31000-31099 (engine metrics), 33000-33099 (engine requests),
    63000-63099 (response streams), 65000-65099 (KV events),
  and engines here must reach etcd on the central host (TCP 2379).
  Model weights are cached in $HF_CACHE.
EOF
