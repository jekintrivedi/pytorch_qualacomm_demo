#!/bin/bash
# Deployment automation script

set -e

echo "Deploying ML model..."

# Set environment variables
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Run deployment
python scripts/deploy_model.py

echo "Deployment completed!"
