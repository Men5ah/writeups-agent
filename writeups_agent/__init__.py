"""A Claude tool-use agent that answers questions from a vault of security writeups."""

from .agent import AgentResult, WriteupsAgent
from .corpus import Corpus, load_corpus

__all__ = ["AgentResult", "Corpus", "WriteupsAgent", "load_corpus"]
__version__ = "0.1.0"
