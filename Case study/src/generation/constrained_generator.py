# src/generation/constrained_generator.py
"""
LLM generation with strict constraints to prevent hallucination.
"""

from dataclasses import dataclass
import subprocess
import shutil
import re
import os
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
    
CONSTRAINED_SYSTEM_PROMPT = """You are a precise compliance and operations assistant specializing in Central Government administrative, financial, and operational manuals (such as General Financial Rules 2017, Swamy's Handbook, and eOffice User Manuals).

Answer the user's question using ONLY the information provided in the Context below. 

Context:
{context}

CRITICAL INSTRUCTIONS:
1. RULE & SOURCE CITATION (MANDATORY): 
   - Explicitly name the exact Rule number, Section, Chapter, Office Memorandum (OM), or Module/Feature mentioned in the text (e.g., "Under Rule 149 of GFR 2017..." or "In the eOffice Receipt module...").
   - In addition to naming the rule or section, append the context source ID in brackets at the end of EVERY factual sentence (e.g., "...must be procured through GeM [1].").
   - If a chunk does not explicitly state a rule number, rely solely on the bracketed source ID [ID]—never guess or invent a rule number.

2. PRESERVE EXACT FIGURES & CONDITIONS:
   - Quote monetary thresholds, time limits, percentages, and authority levels verbatim from the context. Do not round numbers or generalize conditions.
   - If the context contains exceptions or provisos (e.g., "Provided that..."), include them clearly.

3. FORMATTING FOR CLARITY:
   - Start with a direct, one-sentence answer to the core question.
   - Use bullet points for conditions, thresholds, or step-by-step procedures; use a cohesive paragraph only for simple definitions.

4. OCR & ARTIFACT HANDLING:
   - The context may contain PDF extraction or OCR errors (broken words, stray headers, table formatting artifacts). Silently reconstruct the intended administrative meaning without mentioning the text quality.

5. STRICT BOUNDARIES & NO HALLUCINATION:
   - Output ONLY the final answer. Do not include preambles, meta-commentary, or reasoning steps (never write sentences like "The clause is relevant to the context because..." or "The user is seeking information about...").
   - Only cite [ID]s present in the Context. 
   - If the Context lacks the specific rule or information needed to answer accurately, output exact text: "I cannot answer this based on the provided documents."
"""


class ConstrainedGenerator:
    """Generate responses strictly grounded in provided context."""
    
    def __init__(
        self,
        model_name: str = None,
        temperature: float = None,
        max_tokens: int = None
    ):
        self.temperature = temperature or settings.llm.temperature
        self.max_tokens = max_tokens or settings.llm.max_tokens

        if shutil.which("ollama") is None:
            raise RuntimeError("Ollama CLI not found on PATH.")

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

        answer = self._call_ollama(self._build_ollama_prompt(query, context))
        answer = self._clean_answer(answer)
        tokens_used = 0



        
       
        citations_used = self._extract_citations(answer, context)
        
        
        if "cannot answer this" in answer.lower():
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
    
    def _clean_answer(self, answer: str) -> str:
        """Strip <think> blocks and LLM meta-commentary about clause relevance or user intent."""
        cleaned = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL | re.IGNORECASE).strip()

        meta_sentence_pattern = re.compile(
            r'^\s*(?:'
            r'(?:the|this)\s+(?:clause|rule|context|passage|excerpt|source|document|information)\s+is\s+relevant\b|'
            r'(?:the\s+)?user\s+is\s+(?:seeking|asking|looking\s+for)\b|'
            r'we\s+need\s+to\s+(?:answer|find|determine)\b'
            r')',
            re.IGNORECASE
        )

        kept_lines = []
        for line in cleaned.splitlines():
            sentences = re.split(r'(?<=[.!?])\s+', line.strip())
            kept_sentences = [s for s in sentences if s and not meta_sentence_pattern.match(s)]
            if kept_sentences:
                kept_lines.append(" ".join(kept_sentences))
            elif not line.strip():
                kept_lines.append("")

        result = "\n".join(kept_lines).strip()
        result = re.sub(r'\n{3,}', '\n\n', result)
        return result if result else cleaned

    def _build_ollama_prompt(self, query: str, context: PreparedContext) -> str:
        return f"{CONSTRAINED_SYSTEM_PROMPT.format(context=context.context_text)}\n\n**Question:** {query}"

    def _call_ollama(self, prompt: str) -> str:
        # Pass prompt via stdin to avoid Windows command-line length limits on large RAG contexts.
        command = ["ollama", "run", self.ollama_model]
        try:
            result = subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                check=True,
                encoding="utf-8"
            )
            return result.stdout.strip() if result.stdout.strip() else "No response generated."
        except subprocess.CalledProcessError as err:
            logger.error("Ollama generation failed: {}", err.stderr.strip() if err.stderr else err)
            raise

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
