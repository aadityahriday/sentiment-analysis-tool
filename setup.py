"""
Sentiment Analysis Tool - Package Setup
Author: Aaditya Hriday
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [
        line.strip()
        for line in f.readlines()
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="sentiment-analysis-tool",
    version="1.0.0",
    author="Aaditya Hriday",
    author_email="contact@hriday.gandivlive.com",
    description="Production-grade NLP sentiment analysis system for tweet classification",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/aadityahriday/sentiment-analysis-tool",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=requirements,
    classifiers=[
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    entry_points={
        "console_scripts": [
            "sentiment-train=scripts.train:main",
            "sentiment-infer=scripts.inference:main",
        ],
    },
)
