#!/bin/bash
# Quick test launcher for BEVFormer
# Usage: ./test.sh [verify|examples|smoke|unit|functional|all]

set -e

# Set up Python path to find bevformer_map as a package
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

cd "$SCRIPT_DIR/tests"

MODE=${1:-all}

echo "======================================================================"
echo "BEVFormer Test Suite"
echo "======================================================================"
echo ""

case $MODE in
    verify)
        echo "Running setup verification..."
        ./verify_setup.py
        ;;
    examples)
        echo "Running quick examples..."
        ./quick_examples.py
        ;;
    smoke)
        echo "Running smoke test..."
        ./run_tests.py --mode smoke
        ;;
    unit)
        echo "Running unit tests..."
        ./run_tests.py --mode unit
        ;;
    functional)
        echo "Running functional tests..."
        ./run_tests.py --mode functional
        ;;
    all)
        echo "Running all tests..."
        ./run_tests.py --mode all
        ;;
    *)
        echo "Unknown mode: $MODE"
        echo ""
        echo "Usage: $0 [verify|examples|smoke|unit|functional|all]"
        echo ""
        echo "  verify     - Verify test infrastructure setup"
        echo "  examples   - Run quick usage examples"
        echo "  smoke      - Quick sanity check (~5s)"
        echo "  unit       - Unit tests only (~30s)"
        echo "  functional - Functional tests only (~60s)"
        echo "  all        - Complete test suite (~2min)"
        echo ""
        exit 1
        ;;
esac

echo ""
echo "======================================================================"
echo "Done!"
echo "======================================================================"

