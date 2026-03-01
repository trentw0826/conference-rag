"""Setup script for conference-rag package."""

from setuptools import setup, find_packages
import os

# Read the README file
readme_file = os.path.join(os.path.dirname(__file__), "README.md")
long_description = ""
if os.path.exists(readme_file):
    with open(readme_file, encoding="utf-8") as f:
        long_description = f.read()

# Read requirements
requirements_file = os.path.join(os.path.dirname(__file__), "requirements.txt")
requirements = []
if os.path.exists(requirements_file):
    with open(requirements_file, encoding="utf-8") as f:
        requirements = [
            line.strip() for line in f if line.strip() and not line.startswith("#")
        ]

setup(
    name="conference-rag",
    version="0.1.0",
    author="Your Name",
    description="Educational project for testing RAG effectiveness with conference talks",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/conference-rag",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Education",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "conference-scraper=src.scraper:main",
        ],
    },
)
