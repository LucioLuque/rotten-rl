#!/bin/bash
# Leaves a computer ready to play with PIMC and the explanations: Linux with AVX2 (the notebook) or a
# Mac with Apple Silicon (JAX runs on its CPU):
#   bash scripts/setup/play_setup.sh
# 1. updates the repo, 2. installs what play.py needs in .venv (pygame, JAX for the CPU, optax),
# 3. copies the networks (data/agents/<n>p: checkpoints/ and value.npz, not in git) from the server,
# 4. checks that PIMC and the explanations run, and how long a move takes.
# SERVER can point elsewhere: SERVER=luqo@luqo-server bash scripts/setup/play_setup.sh
set -e
cd "$(dirname "$0")/../.."
SERVER=${SERVER:-luqo@100.99.95.28}

if [ "$(uname -s)" = Darwin ]; then
  [ "$(uname -m)" = arm64 ] || { echo "Mac con Intel: no probado; JAX necesita AVX2."; exit 1; }
  MAC=1
else
  grep -qw avx2 /proc/cpuinfo || { echo "Este procesador no tiene AVX2: JAX no corre acá."; exit 1; }
  MAC=0
fi
echo "== 1. Repositorio"
git pull --ff-only

echo "== 2. Paquetes (.venv)"
[ -x .venv/bin/python ] || python3 -m venv .venv
if command -v uv >/dev/null; then
  uv pip install --python .venv/bin/python -q -e ".[play,jax]"
else
  .venv/bin/python -m pip install -q -e ".[play,jax]"
fi
.venv/bin/python -c "import torch" 2>/dev/null || {
  echo "   instalando torch (CPU)"
  INDEX="--index-url https://download.pytorch.org/whl/cpu"
  [ "$MAC" = 1 ] && INDEX=""                       # on a Mac, the default wheels already run on the CPU
  if command -v uv >/dev/null; then
    uv pip install --python .venv/bin/python -q torch $INDEX
  else
    .venv/bin/python -m pip install -q torch $INDEX
  fi
}
.venv/bin/python -c "import pyspiel" 2>/dev/null || {
  echo "   instalando open_spiel"
  if command -v uv >/dev/null; then uv pip install --python .venv/bin/python -q open_spiel
  else .venv/bin/python -m pip install -q open_spiel; fi
}

echo "== 3. Redes (data/agents, desde $SERVER)"
rsync -a "$SERVER:Documents/PodridaRL/data/agents/" data/agents/        # macOS's rsync too
ls data/agents/*/checkpoints/*.pt >/dev/null

echo "== 4. Prueba"
.venv/bin/python scripts/setup/play_check.py
echo
echo "Listo. Para jugar:"
echo "  .venv/bin/python scripts/play.py --players 3 --pimc --explain --profile lucio"
echo "Teclas: E (por qué jugó eso / qué haría la red), M (tus momentos críticos), T (cómo canta la red)."
