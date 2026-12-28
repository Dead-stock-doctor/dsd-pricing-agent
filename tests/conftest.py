"""No memory in unit tests: the sell-through fetch is off and the bandit falls back to its posteriors."""
import os

os.environ["MEMORY_URL"] = ""
