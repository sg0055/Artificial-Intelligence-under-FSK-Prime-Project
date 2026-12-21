# src/ingestion/deduplicator.py
"""
Multi-level deduplication to prevent index bloat and retrieval noise.
"""

import hashlib
import re
from typing import Optional
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class DeduplicationResult:
    """Result of deduplication process."""
    original_count: int
    deduplicated_count: int
    exact_duplicates: int
    near_duplicates: int
    duplicate_map: dict[str, str]


class ChunkDeduplicator:
    """
    Three-level deduplication:
    1. Exact hash match (within-document and cross-document)
    2. Near-duplicate detection (TF-IDF cosine similarity >= similarity_threshold)
    3. Cross-document rule-overlap detection (same Rule/Section label with
       TF-IDF similarity >= cross_doc_rule_threshold, e.g. summary vs full text,
       without dropping unrelated rules that happen to share a number)
    """

    def __init__(
        self,
        similarity_threshold: float = 0.95,
        cross_doc_rule_threshold: float = 0.40,
        use_minhash: bool = True
    ):
        self.similarity_threshold = similarity_threshold
        self.cross_doc_rule_threshold = cross_doc_rule_threshold
        self.use_minhash = use_minhash
        self.hash_index: dict[str, str] = {}
        self.existing_chunks: list = []

    def register_existing_chunks(self, chunks: list) -> None:
        """Seed cross-document state with already-indexed chunks (e.g. on startup)."""
        seen_ids = {c.chunk_id for c in self.existing_chunks}
        for chunk in chunks:
            if chunk.chunk_id in seen_ids:
                continue
            seen_ids.add(chunk.chunk_id)
            self.existing_chunks.append(chunk)
            content_hash = self._hash_content(chunk.content)
            self.hash_index.setdefault(content_hash, chunk.chunk_id)

    def deduplicate(
        self,
        chunks: list,
        cross_document: bool = True
    ) -> tuple[list, DeduplicationResult]:
        """
        Remove exact and near-duplicate chunks, keeping the first/existing occurrence.

        Returns:
            Tuple of (deduplicated_chunks, deduplication_stats)
        """
        exact_duplicates = 0
        near_duplicates = 0
        duplicate_map: dict[str, str] = {}
        unique_chunks = []

        local_hashes: dict[str, str] = {}
        for chunk in chunks:
            content_hash = self._hash_content(chunk.content)

            if content_hash in local_hashes:
                exact_duplicates += 1
                duplicate_map[chunk.chunk_id] = local_hashes[content_hash]
            elif cross_document and content_hash in self.hash_index:
                exact_duplicates += 1
                duplicate_map[chunk.chunk_id] = self.hash_index[content_hash]
            else:
                local_hashes[content_hash] = chunk.chunk_id
                unique_chunks.append(chunk)

        # Within-document near-duplicate check
        if len(unique_chunks) > 1:
            unique_chunks, near_dups, near_map = self._find_near_duplicates(unique_chunks)
            near_duplicates += near_dups
            duplicate_map.update(near_map)

        # Cross-document near-duplicate and same-rule summary check
        if cross_document and unique_chunks and self.existing_chunks:
            unique_chunks, cross_dups, cross_map = self._find_cross_document_duplicates(
                unique_chunks
            )
            near_duplicates += cross_dups
            duplicate_map.update(cross_map)

        # Update persistent cross-document state with surviving chunks
        if cross_document and unique_chunks:
            self.register_existing_chunks(unique_chunks)

        return unique_chunks, DeduplicationResult(
            original_count=len(chunks),
            deduplicated_count=len(unique_chunks),
            exact_duplicates=exact_duplicates,
            near_duplicates=near_duplicates,
            duplicate_map=duplicate_map
        )

    def _hash_content(self, content: str) -> str:
        """Create normalized hash of content."""
        normalized = content.lower().strip()
        normalized = ' '.join(normalized.split())
        return hashlib.md5(normalized.encode()).hexdigest()

    def _extract_rule_refs(self, chunk) -> set[str]:
        """Extract normalized Rule/Section references from metadata and content."""
        refs: set[str] = set()
        hierarchy = (chunk.metadata.get('hierarchy') or '').split('>')[-1].strip()
        for source in [hierarchy, *(str(r) for r in (chunk.metadata.get('rules') or [])), chunk.content]:
            for match in re.finditer(r'\b(rule|section)\s+(\d+(?:\.\d+)*)\b', source, flags=re.IGNORECASE):
                refs.add(f"{match.group(1).lower()} {match.group(2)}")
        return refs

    def _find_near_duplicates(
        self,
        chunks: list
    ) -> tuple[list, int, dict]:
        """Find and remove near-duplicate chunks within the same document using TF-IDF."""
        if len(chunks) < 2:
            return chunks, 0, {}

        texts = [c.content for c in chunks]
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )

        try:
            tfidf_matrix = vectorizer.fit_transform(texts)
        except ValueError:
            return chunks, 0, {}

        similarities = cosine_similarity(tfidf_matrix)

        duplicates = set()
        duplicate_map = {}

        for i in range(len(chunks)):
            if i in duplicates:
                continue
            for j in range(i + 1, len(chunks)):
                if j in duplicates:
                    continue
                if similarities[i, j] >= self.similarity_threshold:
                    duplicates.add(j)
                    duplicate_map[chunks[j].chunk_id] = chunks[i].chunk_id

        unique = [c for idx, c in enumerate(chunks) if idx not in duplicates]
        return unique, len(duplicates), duplicate_map

    def _find_cross_document_duplicates(
        self,
        new_chunks: list
    ) -> tuple[list, int, dict]:
        """Compare new chunks against existing chunks from other documents using sparse TF-IDF."""
        existing = self.existing_chunks
        if not existing or not new_chunks:
            return new_chunks, 0, {}

        new_texts = [c.content for c in new_chunks]
        existing_texts = [c.content for c in existing]

        # Fit on existing + new so vocabulary covers both sides; compute only (new x existing)
        vectorizer = TfidfVectorizer(
            stop_words='english',
            ngram_range=(1, 2)
        )
        try:
            matrix = vectorizer.fit_transform(existing_texts + new_texts)
        except ValueError:
            return new_chunks, 0, {}

        n_existing = len(existing)
        existing_mat = matrix[:n_existing]
        new_mat = matrix[n_existing:]
        sim_matrix = cosine_similarity(new_mat, existing_mat, dense_output=True)

        existing_refs = [self._extract_rule_refs(c) for c in existing]
        new_refs = [self._extract_rule_refs(c) for c in new_chunks]

        # Only inspect existing candidates sharing a rule ref, or exceeding high threshold
        unique = []
        duplicate_map = {}
        for i, chunk in enumerate(new_chunks):
            matched_existing_id = None
            row = sim_matrix[i]

            # 1. Exact/near duplicate across documents (any rule/no rule)
            best_idx = int(row.argmax())
            if row[best_idx] >= self.similarity_threshold:
                matched_existing_id = existing[best_idx].chunk_id
            elif new_refs[i]:
                # 2. Same Rule/Section number with substantial textual overlap
                best_rule_sim = 0.0
                best_rule_idx = -1
                for j, ex_refs in enumerate(existing_refs):
                    if existing[j].doc_id == chunk.doc_id:
                        continue
                    if new_refs[i] & ex_refs and row[j] > best_rule_sim:
                        best_rule_sim = float(row[j])
                        best_rule_idx = j
                if best_rule_idx >= 0 and best_rule_sim >= self.cross_doc_rule_threshold:
                    matched_existing_id = existing[best_rule_idx].chunk_id

            if matched_existing_id is not None:
                duplicate_map[chunk.chunk_id] = matched_existing_id
            else:
                unique.append(chunk)

        return unique, len(duplicate_map), duplicate_map


class DocumentDeduplicator:
    """Document-level deduplication based on file hash."""

    def __init__(self):
        self.document_hashes: dict[str, str] = {}

    def load_existing_hashes(self, hash_to_doc_id: dict[str, str]) -> None:
        """Seed known file hashes from persisted version metadata."""
        for file_hash, doc_id in hash_to_doc_id.items():
            if file_hash and doc_id:
                self.document_hashes.setdefault(file_hash, doc_id)

    def is_duplicate(self, file_hash: str, doc_id: str) -> Optional[str]:
        """
        Check if document is a duplicate.
        Returns existing doc_id if duplicate, None otherwise.
        """
        if file_hash in self.document_hashes:
            return self.document_hashes[file_hash]

        self.document_hashes[file_hash] = doc_id
        return None
