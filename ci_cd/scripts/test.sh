#!/bin/bash
# Test automation script

set -e

echo "Running ML model tests..."

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Run unit tests
echo "Running unit tests..."
python -m pytest src/testing/unit_tests.py -v --cov=src --cov-report=html

# Run integration tests
echo "Running integration tests..."
python -m pytest src/testing/integration_tests.py -v

# Run validation tests
echo "Running validation tests..."
python -m pytest src/testing/validation_tests.py -v

echo "All tests completed!"
