#!/bin/bash
# Leaves a computer with AVX2 (the notebook) ready to play with PIMC and the explanations:
#   bash scripts/setup/play_setup.sh
# 1. updates the repo, 2. installs what play.py needs in .venv (pygame, JAX for the CPU, optax),
# 3. copies the networks (data/agents/<n>p: checkpoints/ and value.npz, not in git) from the server,
# 4. checks that PIMC and the explanations run, and how long a move takes.
# SERVER can point elsewhere: SERVER=luqo@luqo-server bash scripts/setup/play_setup.sh
set -e
cd "$(dirname "$0")/../.."
SERVER=${SERVER:-luqo@100.99.95.28}

grep -qw avx2 /proc/cpuinfo || { echo "Este procesador no tiene AVX2: JAX no corre acá."; exit 1; }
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
  if command -v uv >/dev/null; then
    uv pip install --python .venv/bin/python -q torch --index-url https://download.pytorch.org/whl/cpu
  else
    .venv/bin/python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  fi
}

echo "== 3. Redes (data/agents, desde $SERVER)"
rsync -a --info=stats0 "$SERVER:Documents/PodridaRL/data/agents/" data/agents/
ls data/agents/*/checkpoints/*.pt >/dev/null

echo "== 4. Prueba"
.venv/bin/python scripts/setup/play_check.py
echo
echo "Listo. Para jugar:"
echo "  .venv/bin/python scripts/play.py --players 3 --pimc --explain --profile lucio"
echo "Teclas: E (por qué jugó eso / qué haría la red), M (tus momentos críticos), T (cómo canta la red)."
