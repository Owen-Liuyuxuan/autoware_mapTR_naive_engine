#!/bin/bash
# Quick test runner for BEVFormer verification

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=================================================="
echo "Running BEVFormer Verification Tests"
echo "=================================================="
echo ""

export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"
cd "$SCRIPT_DIR"

python3 tests/test_verification.py

exit $?

