#!/bin/bash
# Build automation script

set -e

echo "Building ML model deployment package..."

# Create build directory
mkdir -p build

# Build C++ extensions
echo "Building C++ extensions..."
cd src/cpp
mkdir -p build
cd build
cmake ..
make -j4
cd ../../..

# Build Python package
echo "Building Python package..."
python setup.py build

echo "Build completed!"
