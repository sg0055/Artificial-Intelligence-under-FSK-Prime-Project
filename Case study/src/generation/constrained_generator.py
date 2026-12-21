# src/generation/constrained_generator.py
"""
LLM generation with strict constraints to prevent hallucination.
"""

from dataclasses import dataclass
import json
import re
import os
import urllib.error
import urllib.request
from loguru import logger

from src.config import settings
from src.generation.context_builder import PreparedContext
@dataclass
class GeneratedResponse:
    """Response with citations and confidence metadata."""
    answer: str
    citations_used: list[str]    
    confidence_level: str        
    model_used: str
    tokens_used: int
    peak_score: float            
    
CONSTRAINED_SYSTEM_PROMPT = """You are a Central Government rules assistant. Answer using ONLY the Context below.

Context:
{context}

STRICT RULES:
1. NO MERGING: Keep separate scenarios on separate bullet points. Never apply a number or time limit from one condition to another condition.
2. EXACT TRIGGERS: Whenever you state a number or days/weeks, write the exact condition and event that triggers it (e.g., "45 days beyond bid validity" vs "30th day after award of contract").
3. MISSING PARTS: If the user asks about two scenarios (e.g., domestic and abroad) and the Context only mentions one, state the one found and explicitly write "Not specified in the provided context" for the missing one.
4. CITATIONS: Name the Rule/Section if stated in the text, and add the source ID [1] at the end of every sentence.
5. NO FILLER: Output ONLY the bulleted answer. Do not write an introductory summary sentence. If the answer is completely missing from Context, output ONLY: "I cannot answer this based on the provided documents."
"""


class ConstrainedGenerator:
    """Generate responses strictly grounded in provided context."""
    
    def __init__(
        self,
        model_name: str = None,
        temperature: float = None,
        max_tokens: int = None,
        base_url: str = None
    ):
        self.temperature = (
            temperature if temperature is not None else settings.llm.temperature
        )
        self.max_tokens = (
            max_tokens if max_tokens is not None else settings.llm.max_tokens
        )
        self.base_url = (
            base_url or settings.embedding.ollama_base_url
        ).rstrip("/")

        self.ollama_model = (
            model_name
            or os.environ.get("OLLAMA_MODEL", "").strip()
            or settings.llm.model_name
        )
        self.model_name = self.ollama_model
        
    def generate(
        self,
        query: str,
        context: PreparedContext
    ) -> GeneratedResponse:
        """Generate a response grounded in the provided context."""
        
        
        peak_score = max([s.confidence for s in context.sources]) if context.sources else 0.0

        if not context.sufficient_evidence:
            return self._generate_insufficient_response(query, context, peak_score)

        answer, tokens_used = self._call_ollama(self._build_ollama_prompt(query, context))
        answer = self._clean_answer(answer)



        
       
        citations_used = self._extract_citations(answer, context)
        
        
        if self._is_full_refusal(answer):
            confidence_label = f"REFUSED (Best Context Match: {peak_score * 100:.0f}%)"
        else:
            confidence_label = f"SUCCESS (Peak Relevance Match: {peak_score * 100:.0f}%)"


        if settings.confidence.debug_mode:
            print("\n" + "▼"*60)
            print("🛠️ RAG GENERATION TELEMETRY:")
            print(f"📊 Peak Chunk Score : {peak_score * 100:.1f}%")
            print(f"📝 Tokens Used      : {tokens_used} (Input + Output)")
            print(f"🔗 Citations Parsed : {citations_used}")
            print(f"⚖️ Final Label      : {confidence_label}")
            print("-" * 60)
            print("📥 LLM INPUT CONTEXT PAYLOAD:")
            print(context.context_text)
            print("▲"*60 + "\n")


        return GeneratedResponse(
            answer=answer,
            citations_used=citations_used,
            confidence_level=confidence_label,
            model_used=self.model_name,
            tokens_used=tokens_used,
            peak_score=peak_score
        )
    
    def _is_full_refusal(self, answer: str) -> bool:
        """Return True only when the entire answer is a refusal (not a partial compound answer)."""
        normalized = re.sub(r'\s+', ' ', (answer or '').strip().lower()).rstrip('.')
        if not normalized:
            return False
        return (
            normalized == "i cannot answer this based on the provided documents"
            or (
                normalized.startswith("i cannot answer this")
                and len(normalized) <= 140
            )
        )

    def _clean_answer(self, answer: str) -> str:
        """Strip <think> blocks and LLM meta-commentary while preserving markdown indentation and abbreviations."""
        cleaned = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL | re.IGNORECASE).strip("\r\n")

        meta_sentence_pattern = re.compile(
            r'^\s*(?:'
            r'(?:the|this)\s+(?:clause|rule|context|passage|excerpt|source|document|information)\s+is\s+relevant\b|'
            r'(?:the\s+)?user\s+is\s+(?:seeking|asking|looking\s+for)\b|'
            r'we\s+need\s+to\s+(?:answer|find|determine)\b'
            r')',
            re.IGNORECASE
        )

        # Avoid splitting on abbreviations (Rs., No., e.g., i.e.) or numbered list prefixes (1., 2.)
        sentence_split_re = re.compile(
            r'(?<!\bRs)(?<!\bNo)(?<!\be\.g)(?<!\bi\.e)(?<!\b\d)(?<=[.!?])\s+'
        )

        kept_lines = []
        for line in cleaned.splitlines():
            if not line.strip():
                kept_lines.append("")
                continue

            leading_ws = line[:len(line) - len(line.lstrip())]
            stripped = line.strip()
            sentences = sentence_split_re.split(stripped)
            kept_sentences = [s for s in sentences if s and not meta_sentence_pattern.match(s)]
            if kept_sentences:
                kept_lines.append(leading_ws + " ".join(kept_sentences))

        result = "\n".join(kept_lines).strip("\r\n")
        result = re.sub(r'\n{3,}', '\n\n', result)
        return result if result else cleaned

    def _build_ollama_prompt(self, query: str, context: PreparedContext) -> str:
        return f"{CONSTRAINED_SYSTEM_PROMPT.format(context=context.context_text)}\n\n**Question:** {query}"

    def _call_ollama(self, prompt: str) -> tuple[str, int]:
        """Call Ollama's HTTP /api/generate endpoint so temperature, num_predict, and token counts apply."""
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": 4096,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="ignore")
            logger.error("Ollama generation failed ({}): {}", err.code, detail)
            raise RuntimeError(f"Ollama generation failed ({err.code}): {detail}") from err
        except urllib.error.URLError as err:
            logger.error("Could not connect to Ollama at {}: {}", self.base_url, err)
            raise RuntimeError(
                f"Could not connect to Ollama at {self.base_url}. Ensure Ollama is running and "
                f"`ollama pull {self.ollama_model}` has been run."
            ) from err

        text = (body.get("response") or "").strip()
        tokens_used = int(body.get("prompt_eval_count", 0) or 0) + int(body.get("eval_count", 0) or 0)
        return (text if text else "No response generated."), tokens_used

    def _generate_insufficient_response(
        self,
        query: str,
        context: PreparedContext,
        peak_score: float
    ) -> GeneratedResponse:
        """Generate response when evidence is insufficient."""
        if not context.sources:
            answer = "I cannot answer this question because no relevant information was found in the available documents."
        else:
            source_list = ', '.join(s.doc_title for s in context.sources[:3])
            answer = f"The available documents ({source_list}) do not contain sufficient information to fully answer this question."
            
        return GeneratedResponse(
            answer=answer,
            citations_used=[],
            confidence_level=f"INSUFFICIENT (Best Context Match: {peak_score * 100:.0f}%)",
            model_used=self.model_name,
            tokens_used=0,
            peak_score=peak_score
        )
    
    def _extract_citations(self, answer: str, context: PreparedContext) -> list[str]:
        """Extract citation references from the answer (supports [1], [1, 2], [cite: 1], [Source 1])."""
        raw_matches = re.findall(r'\[(?:cite:\s*|source\s*)?(\d+(?:\s*,\s*\d+)*)\]', answer, re.IGNORECASE)
        valid_refs = {str(s.ref_id) for s in context.sources}

        valid_citations = []
        seen = set()
        for match in raw_matches:
            for num in re.findall(r'\d+', match):
                if num in valid_refs and num not in seen:
                    seen.add(num)
                    valid_citations.append(num)
        return valid_citations
