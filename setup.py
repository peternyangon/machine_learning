"""
Setup configuration for machine.py - A minimalist deep learning framework
"""

from setuptools import setup, find_packages
import os

# Read the README file for long description
def read_file(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return f.read()

# Get version from machine.py
def get_version():
    """Extract version from module without importing it"""
    return "1.0.0"

setup(
    name="machine-learning-py",
    version=get_version(),
    author="Machine.py Contributors",
    author_email="",
    description="A minimalist deep learning framework built from scratch for education",
    long_description=read_file("README.md"),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/machine-py",
    py_modules=["machine"],
    packages=find_packages(exclude=["tests", "examples"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Education",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=[
        # No dependencies for core functionality!
        # This is a pure Python implementation
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "flake8>=6.0",
        ],
        "viz": [
            "numpy>=1.20",
            "matplotlib>=3.5",
        ],
    },
    entry_points={
        "console_scripts": [
            # Add CLI tools here if needed in the future
        ],
    },
    include_package_data=True,
    zip_safe=False,
    keywords=[
        "deep-learning",
        "neural-networks",
        "machine-learning",
        "education",
        "autograd",
        "automatic-differentiation",
        "backpropagation",
        "gradient-descent",
        "mlp",
        "perceptron",
    ],
    project_urls={
        "Documentation": "https://github.com/yourusername/machine-py/blob/main/README.md",
        "Source": "https://github.com/yourusername/machine-py",
        "Bug Reports": "https://github.com/yourusername/machine-py/issues",
        "Examples": "https://github.com/yourusername/machine-py/tree/main/examples",
    },
)
