"""Imported first by every entry point. Must run before chromadb is imported.

Streamlit Community Cloud ships a Debian image whose system sqlite3 is older than the
3.35 that Chroma requires, and the failure is an ImportError deep inside chromadb that
says nothing about sqlite. Swapping in the pysqlite3 wheel before chromadb loads is the
standard fix; locally the try/except is a no-op.
"""
import sys

try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass
