from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent.parent
long_description = (ROOT / "README.md").read_text(encoding="utf-8")
requirements = [
    line
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line and not line.lstrip().startswith("#")
]

setup(
    name="finetrainers",
    version="0.2.0.dev0",
    description="Training and inference runtime for LoRCA",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Yukun Si, Jing Xue, Rixin Zhou, Xi Yang",
    author_email="",
    python_requires=">=3.10",
    license="Apache-2.0",
    packages=find_packages(),
    install_requires=requirements,
)
