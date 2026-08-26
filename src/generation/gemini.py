import logging
import re
from typing import List, Dict, Any, Tuple
from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.generation.base import LLMProvider
from src.ingestion.pipeline import tokenize

logger = logging.getLogger(__name__)

# Try to import Google GenAI SDK
try:
    from google import genai
    from google.genai import types
    GEMINI_SDK_AVAILABLE = True
except ImportError:
    GEMINI_SDK_AVAILABLE = False
    logger.warning("google-genai SDK not installed. Running in fallback-only mode.")

class GeminiProvider(LLMProvider):
    """Google Gemini LLM provider with robust local fallback mechanisms."""
    
    def __init__(self):
        self.client = None
        self.configured = False
        
        if not GEMINI_SDK_AVAILABLE:
            return
            
        if not GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY is not set. Local fallback will be used.")
            return
            
        try:
            # Initialize official Google GenAI Client
            self.client = genai.Client(api_key=GEMINI_API_KEY)
            self.configured = True
        except Exception as e:
            logger.error(f"Failed to initialize Gemini Client: {e}")
            self.configured = False

    def local_extractive_fallback(self, query: str, evidence: List[Dict[str, Any]]) -> str:
        """
        Extractive fallback that selects the most relevant sentences from 
        the retrieved authorized evidence.
        """
        if not evidence:
            return ("I cannot answer that from the policies available to your selected role. "
                    "Please contact the compliance team if you need authorized access.")
                    
        # Tokenize query to find overlapping terms
        query_words = set(tokenize(query))
        all_sentences = []
        
        for doc in evidence:
            doc_id = doc["id"]
            # Split text into sentences using simple punctuation patterns
            sentences = re.split(r'(?<=[.!?])\s+', doc["text"].replace('\n', ' '))
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                overlap = len(query_words & set(tokenize(sent)))
                all_sentences.append((overlap, sent, doc_id))
                
        # Sort sentences by overlap score
        all_sentences.sort(key=lambda x: x[0], reverse=True)
        
        # Take the top 2 sentences and format with citations
        top_sentences = all_sentences[:2]
        if not top_sentences or top_sentences[0][0] == 0:
            # If no matches, return first sentence of the top document
            first_doc = evidence[0]
            first_sent = re.split(r'(?<=[.!?])\s+', first_doc["text"].replace('\n', ' '))[0]
            return f"{first_sent} [{first_doc['id']}]"
            
        formatted_sents = []
        for _, text, doc_id in top_sentences:
            formatted_sents.append(f"{text} [{doc_id}]")
            
        return " ".join(formatted_sents)

    def generate(self, query: str, evidence: List[Dict[str, Any]]) -> Tuple[str, str]:
        """
        Generates grounded policy answer using Gemini, falling back to extractive local matching if needed.
        """
        if not evidence:
            return (
                "I cannot answer that from the policies available to your selected role. "
                "Please contact the compliance team if you need authorized access.",
                "Safe refusal"
            )
            
        # If API is not configured, go straight to local fallback
        if not self.configured or not self.client:
            fallback_text = self.local_extractive_fallback(query, evidence)
            return fallback_text, "Local fallback (Gemini API key missing/unconfigured)"
            
        # Format the evidence context
        context_str = "\n\n".join([f"[{doc['id']}] {doc['title']}:\n{doc['text']}" for doc in evidence])
        
        system_instruction = (
            "You are a professional banking-policy assistant. "
            "Your task is to answer the user's question using ONLY the provided authorized evidence. "
            "Do not use external or general knowledge. Do not invent policy rules. "
            "Do not infer requirements that are not explicitly stated. "
            "If the provided evidence is insufficient to answer the question, clearly state that you cannot answer. "
            "Never reveal or refer to any unauthorized or restricted documents. "
            "You MUST cite source IDs (e.g. [01_kyc_onboarding-1]) in square brackets directly after the statement they support. "
            "Keep the answer highly concise and natural."
        )
        
        prompt = f"Question: {query}\n\nAuthorized Evidence:\n{context_str}"
        
        try:
            # Query Gemini API using google-genai Client
            response = self.client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    max_output_tokens=300
                )
            )
            
            answer_text = response.text.strip() if response.text else ""
            if not answer_text:
                raise ValueError("Received empty response from Gemini API.")
                
            return answer_text, f"Gemini ({GEMINI_MODEL})"
            
        except Exception as e:
            logger.error(f"Gemini generation error: {e}")
            fallback_text = self.local_extractive_fallback(query, evidence)
            return fallback_text, f"Local fallback (Gemini API Error: {type(e).__name__})"
