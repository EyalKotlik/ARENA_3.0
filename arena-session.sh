#!/bin/bash
# Run once per pod, after SSH-ing in. Safe to re-run.
#   arena-session                  use the ARENA commit this image was built for
#   ARENA_REF=main arena-session   use the latest ARENA instead (may not match the image)
# Optional template env vars: MY_REPO=owner/repo, GITHUB_TOKEN, GIT_NAME, GIT_EMAIL, HF_TOKEN
set -euo pipefail
source /etc/profile.d/20-pod-env.sh 2>/dev/null || true
cd /root

PINNED=$(cat /opt/arena-image/arena_commit.txt)
REF="${ARENA_REF:-$PINNED}"

# --- git identity + token auth (the token stays in the env var, never written to disk) ---
if [ -n "${GIT_NAME:-}" ];  then git config --global user.name  "$GIT_NAME";  fi
if [ -n "${GIT_EMAIL:-}" ]; then git config --global user.email "$GIT_EMAIL"; fi
if [ -n "${GITHUB_TOKEN:-}" ]; then
    git config --global credential.https://github.com.helper \
        '!f() { test "$1" = get && echo username=x-access-token && echo "password=$GITHUB_TOKEN"; }; f'
fi

# --- your repo first, so an ARENA problem can't block access to your own work ---
if [ -n "${MY_REPO:-}" ]; then
    name=$(basename "$MY_REPO" .git)
    if [ ! -d "$name" ]; then
        git clone "https://github.com/${MY_REPO}.git"
    else
        git -C "$name" pull --ff-only || echo "WARNING: could not fast-forward $name; left as it is."
    fi
fi

# --- ARENA at the chosen version ---
if [ ! -d ARENA_materials ]; then
    git clone --filter=blob:none --no-checkout https://github.com/ARENA-education/ARENA_materials.git
else
    git -C ARENA_materials fetch origin
fi
if [ "$REF" = main ]; then REF=origin/main; fi
git -C ARENA_materials checkout -q --detach "$REF"
echo "ARENA: $(git -C ARENA_materials log -1 --format='%h %cs')"
if ! git -C ARENA_materials diff --quiet "$PINNED" HEAD -- requirements.txt; then
    echo "NOTE: requirements.txt differs from the one this image was built with."
fi

# --- arena_lib: ARENA's shared helpers. --no-deps so the locked packages are never touched ---
uv pip install --python /opt/venv/bin/python --no-deps --quiet -e /root/ARENA_materials
/opt/venv/bin/python -c "import arena_lib"
echo "arena_lib: OK"

# --- your symlink step, if the repo has one (needs both repos in place) ---
if [ -n "${MY_REPO:-}" ] && [ -x "$name/setup-links.sh" ]; then (cd "$name" && ./setup-links.sh); fi

# --- VS Code settings; they only apply when the opened folder is /root ---
mkdir -p /root/.vscode
cat > /root/.vscode/settings.json <<JSON
{
    "python.defaultInterpreterPath": "/opt/venv/bin/python",
    "python.analysis.extraPaths": [
        "/root/ARENA_materials",
        "/root/ARENA_materials/chapter0_fundamentals/exercises",
        "/root/ARENA_materials/chapter1_transformer_interp/exercises",
        "/root/ARENA_materials/chapter2_rl/exercises",
        "/root/ARENA_materials/chapter3_llm_evals/exercises",
        "/root/ARENA_materials/chapter4_alignment_science/exercises"
    ]
}
JSON

if [ -z "${HF_TOKEN:-}" ]; then echo "WARNING: HF_TOKEN not set - gated models (Llama, Gemma) won't download."; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "Done. Open /root in VS Code (Remote-SSH)."
