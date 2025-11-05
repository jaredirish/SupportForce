"""Setup configuration for SupportForce."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text() if readme_path.exists() else ""

setup(
    name="supportforce",
    version="1.0.0",
    author="Jared Irish",
    author_email="jared@example.com",
    description="Predictive staffing intelligence for support operations",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jaredirish/SupportForce",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.11",
    install_requires=[
        "pandas>=2.1.4",
        "numpy>=1.26.2",
        "pydantic>=2.5.3",
        "prophet>=1.1.5",
        "statsmodels>=0.14.1",
        "scikit-learn>=1.3.2",
        "streamlit>=1.29.0",
        "plotly>=5.18.0",
        "matplotlib>=3.8.2",
        "seaborn>=0.13.0",
        "pyyaml>=6.0.1",
        "python-dotenv>=1.0.0",
        "loguru>=0.7.2",
        "click>=8.1.7",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-cov>=4.1.0",
            "black>=23.12.1",
            "flake8>=7.0.0",
            "mypy>=1.7.1",
        ]
    },
    entry_points={
        "console_scripts": [
            "supportforce=run_pipeline:main",
        ],
    },
)
