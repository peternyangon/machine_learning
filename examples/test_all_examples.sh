#!/bin/bash
echo "========================================================================"
echo "TESTING ALL EXAMPLES"
echo "========================================================================"
echo ""

for example in 01_xor_problem.py 02_binary_classification.py 03_regression.py 04_optimizer_comparison.py 05_model_save_load.py; do
    echo "Testing $example..."
    if python3 "$example" > /dev/null 2>&1; then
        echo "✓ PASSED: $example"
    else
        echo "✗ FAILED: $example"
    fi
    echo ""
done

echo "========================================================================"
echo "TEST SUMMARY"
echo "========================================================================"
