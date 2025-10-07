
from setuptools import setup, find_packages

setup(
    name="ai-model-deployment-showcase",
    version="1.0.0",
    author="Deep Learning Engineer",
    author_email="your.email@example.com",
    description="AI Model Deployment & Optimization Showcase for Automotive Systems",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.9.0",
        "onnx>=1.9.0",
        "onnxruntime>=1.8.0",
        "numpy>=1.20.0",
        "opencv-python>=4.5.0",
        "matplotlib>=3.3.0",
        "scipy>=1.7.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "pyyaml>=5.4.0",
        "click>=8.0.0",
        "tqdm>=4.60.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "pytest-cov>=2.12.0",
            "flake8>=3.9.0",
            "black>=21.0.0",
            "jupyter>=1.0.0",
        ],
        "cpp": [
            "pybind11>=2.7.0",
        ],
        "profiling": [
            "memory-profiler>=0.58.0",
            "line-profiler>=3.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "train-model=scripts.train_model:main",
            "optimize-model=scripts.optimize_model:main",
            "deploy-model=scripts.deploy_model:main",
            "benchmark-model=scripts.benchmark:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
