#!/bin/bash
# ══════════════════════════════════════════════════════════════════
#  Push AI-ICU-System to GitHub
#  Usage:  bash push_to_github.sh <YOUR_GITHUB_TOKEN>
# ══════════════════════════════════════════════════════════════════

set -e

GITHUB_USER="muralibezawada"
REPO_NAME="AI-ICU-System"
TOKEN="${1:-}"

if [ -z "$TOKEN" ]; then
  echo "❌  Please pass your GitHub Personal Access Token as argument:"
  echo "    bash push_to_github.sh ghp_xxxxxxxxxxxxx"
  exit 1
fi

REMOTE="https://${TOKEN}@github.com/${GITHUB_USER}/${REPO_NAME}.git"

echo "📡  Creating GitHub repository (if it doesn't exist)..."
curl -s -o /dev/null -w "%{http_code}" \
  -H "Authorization: token ${TOKEN}" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/user/repos \
  -d "{\"name\":\"${REPO_NAME}\",\"description\":\"AI ICU Early Warning System — XGBoost + FastAPI + Live Dashboard\",\"private\":false}" \
  | grep -qE "^(201|422)" && echo "✅  Repo ready" || echo "⚠️  Check token/repo"

echo "🚀  Pushing code to GitHub..."
git remote remove origin 2>/dev/null || true
git remote add origin "$REMOTE"
git push -u origin main --force

echo ""
echo "════════════════════════════════════════════════"
echo "✅  Done! Your repo is live at:"
echo "    https://github.com/${GITHUB_USER}/${REPO_NAME}"
echo "════════════════════════════════════════════════"
