#!/bin/bash
# Leaves a Mac with Apple Silicon ready to play with PIMC and the explanations (JAX on its CPU):
#   python3.12 -m venv .venv      # once, with Python 3.12 (brew install python@3.12)
#   bash scripts/setup/play_setup_mac.sh
# 1. updates the repo, 2. installs what play.py needs in .venv (pygame, JAX, optax, torch, OpenSpiel),
# 3. copies the networks (data/agents/<n>p: checkpoints/ and value.npz, not in git) from the server
#    (needs Tailscale on the Mac), 4. checks that PIMC and the explanations run, and how long a move takes.
# The Linux version is play_setup.sh. SERVER can point elsewhere: SERVER=luqo@luqo-server bash ...
set -e
cd "$(dirname "$0")/../.."
SERVER=${SERVER:-luqo@100.99.95.28}

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || {
  echo "Este script es para una Mac con Apple Silicon; en Linux, scripts/setup/play_setup.sh."; exit 1; }
echo "== 1. Repositorio"
git pull --ff-only

echo "== 2. Paquetes (.venv)"
[ -x .venv/bin/python ] || { echo "Falta .venv: python3.12 -m venv .venv"; exit 1; }
PIP=".venv/bin/python -m pip"
command -v uv >/dev/null && PIP="uv pip --python .venv/bin/python"
$PIP install -q -e ".[play,jax]"
.venv/bin/python -c "import torch" 2>/dev/null || { echo "   instalando torch"; $PIP install -q torch; }
.venv/bin/python -c "import pyspiel" 2>/dev/null || { echo "   instalando open_spiel"; $PIP install -q open_spiel; }

echo "== 3. Redes (data/agents, desde $SERVER)"
rsync -a "$SERVER:Documents/PodridaRL/data/agents/" data/agents/
ls data/agents/*/checkpoints/*.pt >/dev/null

echo "== 4. Prueba"
.venv/bin/python scripts/setup/play_check.py
echo
echo "Listo. Para jugar:"
echo "  .venv/bin/python scripts/play.py --players 3 --pimc --explain --profile lucio"
echo "Teclas: E (por qué jugó eso / qué haría la red), M (tus momentos críticos), T (cómo canta la red)."
