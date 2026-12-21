# src/generation/citation_validator.py
"""
Validate that generated responses are properly grounded in citations.
"""

import re
from dataclasses import dataclass

from src.generation.constrained_generator import GeneratedResponse
from src.generation.context_builder import PreparedContext


# Shared strict bracketed citation pattern (supports [1], [1, 2], [cite: 1], [Source 1])
BRACKETED_CITATION_RE = re.compile(
    r'\[(?:cite:\s*|source\s*)?(\d+(?:\s*,\s*\d+)*)\]',
    re.IGNORECASE
)


@dataclass
class ValidationResult:
    """Result of citation validation."""
    is_valid: bool
    uncited_claims: list[str]       # Statements without citations
    invalid_citations: list[str]    # Citations to non-existent sources
    citation_coverage: float        # % of sentences with citations
    warnings: list[str]


class CitationValidator:
    """
    Validate that responses properly cite their sources.

    Checks:
    1. Every factual claim has a citation (when require_all_claims_cited=True)
    2. All citations reference valid sources
    3. No hallucinated citations to non-existent sources
    """

    def __init__(
        self,
        require_all_claims_cited: bool = True,
        min_citation_coverage: float = 0.1
    ):
        self.require_all_claims_cited = require_all_claims_cited
        self.min_citation_coverage = min_citation_coverage

        # Patterns for factual claims (including Indian currency, limits, and durations)
        self.factual_patterns = [
            r'\d+(?:\.\d+)?%',                                        # Percentages
            r'(?:Rs\.?|INR|Rupees)\s*[\d,]+(?:\.\d+)?',               # Indian currency
            r'\b\d+(?:\.\d+)?\s*(?:lakhs?|crores?)\b',                # Lakh / crore amounts
            r'\$[\d,]+',                                              # Dollar amounts
            r'\b\d+\s*(?:working\s+)?(?:days?|weeks?|months?|years?|hours?)\b',  # Timeframes
            r'\b\d+\s*(?:MB|GB|KB|DPI)\b',                            # Technical limits
            r'\b\d{4}\b',                                             # Years
            r'\b(?:increased|decreased|grew|fell|rose)\b',            # Trends
            r'\b(?:according to|stated|reported|found)\b',            # Attribution words
        ]

    def validate(
        self,
        response: GeneratedResponse,
        context: PreparedContext
    ) -> ValidationResult:
        """
        Validate citations in a generated response.
        """
        answer = response.answer
        valid_refs = {str(s.ref_id).strip() for s in context.sources}

        # Find all strict bracketed citations in the response
        raw_matches = BRACKETED_CITATION_RE.findall(answer)
        cited_refs = set()
        for match in raw_matches:
            for num in re.findall(r'\d+', match):
                cited_refs.add(num.strip())

        invalid_citations = sorted(
            ref for ref in cited_refs
            if ref not in valid_refs
        )

        # Skip coverage penalty on explicit refusal responses
        is_refusal = (
            response.confidence_level.upper().startswith("REFUSED")
            or response.confidence_level.upper().startswith("INSUFFICIENT")
        )

        sentences = self._split_sentences(answer)
        uncited_claims = []
        cited_sentences = 0

        for sentence in sentences:
            has_citation = bool(BRACKETED_CITATION_RE.search(sentence))
            is_factual = self._is_factual_claim(sentence)

            if has_citation:
                cited_sentences += 1
            elif is_factual and self.require_all_claims_cited and not is_refusal:
                uncited_claims.append(sentence)

        coverage = 1.0 if is_refusal else (cited_sentences / len(sentences) if sentences else 0.0)

        warnings = []
        if invalid_citations:
            warnings.append(
                f"Found {len(invalid_citations)} citations to non-existent sources: {invalid_citations}"
            )
        if not is_refusal and coverage < self.min_citation_coverage:
            warnings.append(
                f"Citation coverage ({coverage:.0%}) below threshold "
                f"({self.min_citation_coverage:.0%})"
            )
        if uncited_claims:
            warnings.append(
                f"Found {len(uncited_claims)} factual claims without citations"
            )

        is_valid = (
            len(invalid_citations) == 0
            and (is_refusal or coverage >= self.min_citation_coverage)
            and (not self.require_all_claims_cited or len(uncited_claims) == 0)
        )

        return ValidationResult(
            is_valid=is_valid,
            uncited_claims=uncited_claims,
            invalid_citations=invalid_citations,
            citation_coverage=coverage,
            warnings=warnings
        )

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences without breaking common abbreviations."""
        sentences = re.split(
            r'(?<!\bRs)(?<!\bNo)(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+',
            text
        )
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def _is_factual_claim(self, sentence: str) -> bool:
        """Heuristically determine if a sentence is a factual claim."""
        if sentence.endswith('?'):
            return False
        if any(phrase in sentence.lower() for phrase in [
            'i cannot', "i don't know", 'insufficient',
            'no information', 'sources do not'
        ]):
            return False

        for pattern in self.factual_patterns:
            if re.search(pattern, sentence, re.IGNORECASE):
                return True

        return False
