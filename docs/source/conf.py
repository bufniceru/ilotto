"""Sphinx configuration for iLotto's documentation."""

from importlib.metadata import version as package_version

project = "iLotto"
release = package_version("ilotto")
version = release
extensions = ["sphinx_rtd_theme"]
html_theme = "sphinx_rtd_theme"
