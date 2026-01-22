#!/usr/bin/env python3
# Copyright 2024 QBlock Authors
# SPDX-License-Identifier: Apache-2.0
"""Setup script for QBlock Python CLI."""

from setuptools import setup, find_packages

setup(
    name="qblock-cli",
    version="1.0.0",
    description="QBlock: Efficient sparse vector retrieval with block-based quantization",
    author="QBlock Authors",
    license="Apache-2.0",
    py_modules=["cli"],
    install_requires=[
        "click>=8.0",
        "numpy>=1.20",
        "scipy>=1.7",
    ],
    entry_points={
        "console_scripts": [
            "qblock=cli:cli",
        ],
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
