from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple

class LLMProvider(ABC):
    """Abstract Base Class for LLM providers."""

    @abstractmethod
    def generate(self, query: str, evidence: List[Dict[str, Any]]) -> Tuple[str, str]:
        """
        Generate a grounded answer based on query and retrieved evidence.
        Returns a tuple of (answer_text, provider_details_string).
        """
        pass
