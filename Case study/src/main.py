# src/main.py
"""
Main RAG pipeline integrating all components.
"""

import json
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from loguru import logger

from src.config import settings
from src.ingestion.batch_processor import BatchProcessor, BatchReport
from src.ingestion.parser import DocumentParser, ParsedDocument
from src.ingestion.normalizer import TextNormalizer
from src.ingestion.chunker import SemanticChunker, Chunk
from src.ingestion.deduplicator import ChunkDeduplicator, DocumentDeduplicator
from src.ingestion.versioning import VersionManager
from src.retrieval.embedder import EmbeddingManager
from src.retrieval.bm25 import BM25Index
from src.retrieval.ann import ANNIndex
from src.retrieval.hybrid import HybridRetriever
from src.reranking.cross_encoder import CrossEncoderReranker
from src.reranking.source_confidence import SourceConfidenceScorer
from src.generation.context_builder import ContextBuilder, PreparedContext
from src.generation.constrained_generator import ConstrainedGenerator
from src.generation.citation_validator import CitationValidator
from src.generation.fallback_handler import FallbackHandler, FallbackReason
from src.caching.cache_manager import CacheManager


@dataclass
class QueryResponse:
    """Complete response to a user query."""
    answer: str
    citations: list[dict]
    confidence_level: str
    is_fallback: bool
    fallback_reason: Optional[str]
    raw_confidence: float = 0.0
    citations_explicit: bool = True
    

class HallucinationProofRAG:
    """
    Complete RAG pipeline with hallucination prevention.
    
    Pipeline:
    1. Ingest documents → chunk → deduplicate → embed → index
    2. Query → hybrid retrieval → rerank → confidence score
    3. Build context → constrained generation → citation validation
    4. Fallback handling → observability → return response
    """
    
    def __init__(self, data_dir: Path = None):
        self.data_dir = Path(data_dir or settings.storage.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Initializing Hallucination-Proof RAG pipeline...")
        
        # Ingestion components
        self.parser = DocumentParser()
        self.normalizer = TextNormalizer()
        self.chunker = SemanticChunker(
            chunk_size=settings.chunking.chunk_size,
            chunk_overlap=settings.chunking.chunk_overlap
        )
        self.chunk_deduplicator = ChunkDeduplicator()
        self.doc_deduplicator = DocumentDeduplicator()
        self.version_manager = VersionManager(self.data_dir / "versions")
        
        # Retrieval components
        self.embedder = EmbeddingManager()
        self.bm25_index = BM25Index(storage_path=self.data_dir / "bm25")
        self.ann_index = ANNIndex(
            dimension=self.embedder.dimension,
            storage_path=self.data_dir / "ann"
        )
        
        # Store chunks for retrieval
        self.chunk_store: dict[str, Chunk] = {}
        self.chunk_store_path = self.data_dir / "chunks"
        self.chunk_store_path.mkdir(parents=True, exist_ok=True)
        
        # Reranking
        self.reranker = CrossEncoderReranker()
        self.confidence_scorer = SourceConfidenceScorer()
        
        # Generation
        self.context_builder = ContextBuilder()
        self.generator = ConstrainedGenerator()
        self.citation_validator = CitationValidator(
            require_all_claims_cited=settings.confidence.citation_required,
            min_citation_coverage=0.1 if settings.confidence.citation_required else 0.0
        )
        self.fallback_handler = FallbackHandler()
        
        # Infrastructure
        self.cache = CacheManager()
        
        
        self._load_chunk_store()
        self._load_indexes()
        self._seed_deduplicators()
        
        logger.info("RAG pipeline initialized")
        
    def _seed_deduplicators(self):
        """Restore persisted file and chunk hashes so cross-document deduplication works across restarts."""
        known_hashes = {}
        for doc_id, versions in self.version_manager._versions.items():
            for v in versions:
                known_hashes[v.file_hash] = doc_id
        self.doc_deduplicator.load_existing_hashes(known_hashes)
        self.chunk_deduplicator.register_existing_chunks(list(self.chunk_store.values()))
        if known_hashes or self.chunk_store:
            logger.info(
                "Seeded deduplicators: {} document hashes, {} chunks",
                len(known_hashes),
                len(self.chunk_store)
            )

    def _load_indexes(self):
        """Load existing indexes from disk."""
        if self.bm25_index.load_index():
            logger.info("Loaded existing BM25 index")
        if self.ann_index.load_index():
            logger.info("Loaded existing ANN index")

    def _load_chunk_store(self):
        """Load persisted chunks from disk into the in-memory store."""
        if not self.chunk_store_path.exists():
            return

        loaded = 0
        for chunk_file in self.chunk_store_path.glob("*.json"):
            try:
                with open(chunk_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                chunk = Chunk(
                    chunk_id=data['chunk_id'],
                    content=data['content'],
                    doc_id=data['doc_id'],
                    page_numbers=data['page_numbers'],
                    start_char=data['start_char'],
                    end_char=data['end_char'],
                    chunk_index=data['chunk_index'],
                    total_chunks=data['total_chunks'],
                    metadata=data['metadata']
                )
                self.chunk_store[chunk.chunk_id] = chunk
                loaded += 1
            except Exception as exc:
                logger.warning(
                    "Failed to load chunk file %s: %s",
                    chunk_file.name,
                    exc
                )

        logger.info("Loaded {} persisted chunks", loaded)

    def _persist_chunk(self, chunk: Chunk):
        """Persist a single chunk to disk."""
        chunk_file = self.chunk_store_path / f"{chunk.chunk_id}.json"
        with open(chunk_file, 'w', encoding='utf-8') as f:
            json.dump({
                'chunk_id': chunk.chunk_id,
                'content': chunk.content,
                'doc_id': chunk.doc_id,
                'page_numbers': chunk.page_numbers,
                'start_char': chunk.start_char,
                'end_char': chunk.end_char,
                'chunk_index': chunk.chunk_index,
                'total_chunks': chunk.total_chunks,
                'metadata': chunk.metadata
            }, f, ensure_ascii=False, indent=2)
            
    def ingest_document(self, file_path: Path) -> dict:
        """
        Ingest a Markdown/PDF document into the system.
        
        Returns:
            Dict with ingestion statistics
        """
        file_path = Path(file_path)
        logger.info(f"Ingesting document: {file_path.name}")
        
       
        parsed = self.parser.parse(file_path)
        
        # Check for duplicate document
        existing_doc = self.doc_deduplicator.is_duplicate(
            parsed.metadata.file_hash,
            parsed.metadata.doc_id
        )
        if existing_doc:
            logger.info(f"Document already exists: {existing_doc}")
            return {
                'status': 'duplicate',
                'existing_doc_id': existing_doc
            }
            
        
        parsed.raw_text = self.normalizer.normalize(parsed.raw_text)
        
        
        chunks = self.chunker.chunk_document(parsed)
        logger.info(f"Created {len(chunks)} chunks")
        
        
        chunks, dedup_result = self.chunk_deduplicator.deduplicate(
            chunks,
            cross_document=True
        )
        logger.info(
            f"Deduplication: {dedup_result.exact_duplicates} exact, "
            f"{dedup_result.near_duplicates} near duplicates removed"
        )

        if not chunks:
            logger.info(f"All chunks in {file_path.name} were duplicates; skipping indexing")
            return {
                'status': 'duplicate',
                'existing_doc_id': None,
                'chunks_created': 0,
                'duplicates_removed': dedup_result.exact_duplicates + dedup_result.near_duplicates
            }
        
        
        for chunk in chunks:
            self.chunk_store[chunk.chunk_id] = chunk
            self._persist_chunk(chunk)
            
        
        chunk_ids = [c.chunk_id for c in chunks]
        version = self.version_manager.create_version(
            doc_id=parsed.metadata.doc_id,
            file_hash=parsed.metadata.file_hash,
            chunk_ids=chunk_ids
        )
        
        
        texts = [c.content for c in chunks]
        chunk_ids = [c.chunk_id for c in chunks]
        embeddings = self.embedder.embed_passages(texts, show_progress=True)
        
        
        self._update_indexes(chunks, embeddings, chunk_ids)
        
        
        self.cache.invalidate('retrieval')
        
        return {
            'status': 'success',
            'doc_id': parsed.metadata.doc_id,
            'version': version.version_number,
            'chunks_created': len(chunks),
            'exact_duplicates': dedup_result.exact_duplicates,
            'near_duplicates': dedup_result.near_duplicates,
            'duplicates_removed': dedup_result.exact_duplicates + dedup_result.near_duplicates
        }

    def ingest_folder(self, folder_path: Path, recursive: bool = False) -> BatchReport:
        """Ingest all Markdown files in a folder via BatchProcessor."""
        processor = BatchProcessor(self)
        return processor.process_folder(
            Path(folder_path),
            convert_pdf=False,
            recursive=recursive
        )
    
    def _update_indexes(self, chunks: list[Chunk], embeddings, chunk_ids: list[str]):
        """Update BM25 and FAISS indexes independently so chunk IDs and vectors never misalign."""
        if not self.bm25_index.is_built:
            all_chunks = list(self.chunk_store.values())
            self.bm25_index.build_index(all_chunks)
            logger.info(f"Built BM25 index with {len(all_chunks)} chunks")
        else:
            self.bm25_index.add_documents(chunks)
            logger.info(f"Added {len(chunks)} new documents to BM25 index")

        if not self.ann_index.is_built:
            if len(embeddings) != len(chunk_ids):
                raise ValueError(
                    f"Embedding/chunk_id count mismatch: {len(embeddings)} != {len(chunk_ids)}"
                )
            self.ann_index.build_index(embeddings, chunk_ids)
            logger.info(f"Built FAISS index with {len(chunk_ids)} vectors")
        else:
            self.ann_index.add_vectors(embeddings, chunk_ids)
            logger.info(f"Added {len(chunk_ids)} new embeddings to FAISS index")
        
    def query(self, query: str) -> QueryResponse:
        """
        Process a user query through the full pipeline.
        """
        return self._process_query(query)
            
    def _process_query(self, query: str) -> QueryResponse:
        """Internal query processing."""
        
        if settings.confidence.force_fallback:
            reason = FallbackReason.NO_RELEVANT_DOCS
            empty_ctx = PreparedContext(
                context_text="",
                sources=[],
                total_tokens_estimate=0,
                sufficient_evidence=False
            )
            fallback = self.fallback_handler.create_fallback(
                reason=reason,
                context=empty_ctx
            )
            return QueryResponse(
                answer=fallback.message,
                citations=[],
                confidence_level="insufficient",
                is_fallback=True,
                fallback_reason=reason.value
            )

        retriever = HybridRetriever(
            embedder=self.embedder,
            ann_index=self.ann_index,
            bm25_index=self.bm25_index,
            chunk_store=self.chunk_store
        )
        
        sub_queries = self._split_compound_query(query)
        if len(sub_queries) > 1:
            logger.info("Split compound query into {} sub-queries: {}", len(sub_queries), sub_queries)
            per_query_scored = [
                self._retrieve_and_score(retriever, sq)
                for sq in sub_queries
            ]
            scored_results = self._merge_scored_results(per_query_scored)
        else:
            scored_results = self._retrieve_and_score(retriever, query)

        best_raw_confidence = max(
            (getattr(s.confidence, 'overall_confidence', 0.0) for s in scored_results),
            default=0.0
        )
        
        context = self.context_builder.build_context(scored_results, query)
        
        response = self.generator.generate(query, context)
        
        validation = self.citation_validator.validate(response, context)
        
        needs_fallback, fallback_reason = self.fallback_handler.should_fallback(
            confidence_score=response,
            has_sources=len(context.sources) > 0 if context and context.sources else False,
            validation_result=validation
        )
        
        if needs_fallback and fallback_reason:
            fallback = self.fallback_handler.create_fallback(
                reason=fallback_reason,
                context=context,
                response=response,
                validation_result=validation
            )
            
            return QueryResponse(
                answer=fallback.message,
                citations=[],
                confidence_level="insufficient",
                is_fallback=True,
                fallback_reason=fallback_reason.value,
                raw_confidence=best_raw_confidence
            )
        
        is_model_refusal = response.confidence_level.upper().startswith("REFUSED")
        explicit_cited_sources = [
            s for s in context.sources
            if s.ref_id in response.citations_used
        ]
        citations_explicit = bool(explicit_cited_sources)

        if is_model_refusal:
            cited_sources = []
            citations_explicit = True
        elif explicit_cited_sources:
            cited_sources = explicit_cited_sources
        else:
            # Surface retrieved chunks transparently without claiming the model explicitly cited them
            cited_sources = context.sources

        citations = []
        seen_sections = set()
        for s in cited_sources:
            section_key = (s.doc_title, s.section)
            if section_key in seen_sections:
                continue
            seen_sections.add(section_key)
            citations.append({
                'ref': s.ref_id,
                'document': s.doc_title,
                'section': s.section,
                'confidence': s.confidence
            })
        
        return QueryResponse(
            answer=response.answer,
            citations=citations,
            confidence_level=response.confidence_level,
            is_fallback=is_model_refusal,
            fallback_reason="model_refusal" if is_model_refusal else None,
            raw_confidence=best_raw_confidence,
            citations_explicit=citations_explicit
        )

    def _split_compound_query(self, query: str, max_subqueries: int = 3) -> list[str]:
        """Split a multi-intent question into standalone sub-queries without calling the LLM."""
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        # First split on explicit question-mark boundaries if multiple questions are present
        if cleaned.count("?") >= 2:
            raw_parts = [p.strip() for p in cleaned.split("?") if p.strip()]
        else:
            # Split on clause joins that introduce a new question/topic
            split_pattern = re.compile(
                r',\s+and\s+(?=(?:what|which|how|when|where|who|within|are|is|can|must|under|for|if|in\s+what)\b)',
                re.IGNORECASE
            )
            raw_parts = [p.strip(" ,;") for p in split_pattern.split(cleaned) if p.strip()]

        valid_parts = []
        for part in raw_parts:
            if len(part.split()) < 4:
                continue
            part = part[0].upper() + part[1:] if len(part) > 1 else part.upper()
            if not part.endswith("?"):
                part += "?"
            valid_parts.append(part)

        if len(valid_parts) < 2:
            return [cleaned]

        return valid_parts[:max_subqueries]

    def _retrieve_and_score(self, retriever: HybridRetriever, query: str) -> list:
        """Run hybrid retrieval, reranking, and confidence scoring for a single query."""
        initial_results = retriever.retrieve(
            query,
            top_k=settings.retrieval.initial_candidates
        )
        reranked = self.reranker.rerank(
            query,
            initial_results,
            top_k=settings.reranker.top_k
        )
        return self.confidence_scorer.score_results(reranked, query)

    def _merge_scored_results(self, per_query_scored: list[list]) -> list:
        """Interleave scored results round-robin across sub-queries so every sub-query gets top context slots."""
        merged = []
        index_by_chunk_id: dict[str, int] = {}
        max_len = max((len(items) for items in per_query_scored), default=0)

        for rank in range(max_len):
            for items in per_query_scored:
                if rank >= len(items):
                    continue
                candidate = items[rank]
                chunk_id = candidate.result.chunk.chunk_id
                cand_conf = getattr(candidate.confidence, 'overall_confidence', 0.0)

                if chunk_id in index_by_chunk_id:
                    existing_idx = index_by_chunk_id[chunk_id]
                    existing_conf = getattr(merged[existing_idx].confidence, 'overall_confidence', 0.0)
                    if cand_conf > existing_conf:
                        merged[existing_idx] = candidate
                else:
                    index_by_chunk_id[chunk_id] = len(merged)
                    merged.append(candidate)

        return merged
        
    def get_health_status(self) -> dict:
        """Get system health metrics."""
        cache_stats = self.cache.get_stats()
        
        return {
            'documents_indexed': len(set(c.doc_id for c in self.chunk_store.values())),
            'chunks_indexed': len(self.chunk_store),
            'cache': cache_stats
        }

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run RAG ingestion and interactive query CLI.")
    parser.add_argument(
        "paths",
        nargs="*",
        help="Markdown file(s) or folder(s) containing .md files to ingest.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan subfolders when a directory path is provided.",
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Exit after ingesting the provided files/folders without starting the query prompt.",
    )
    args = parser.parse_args()

    rag = HallucinationProofRAG()

    for raw_path in args.paths:
        target = Path(raw_path)
        if not target.exists():
            print(f"❌ Path not found: {target}")
            continue

        if target.is_dir():
            report = rag.ingest_folder(target, recursive=args.recursive)
            print(
                f"Folder {target}: {report.successful}/{report.total_files} ingested, "
                f"{report.duplicates_skipped} duplicates skipped, {report.failed} failed, "
                f"{report.total_chunks_created} chunks created"
            )
            for err in report.errors:
                print(f"  ⚠️ {err.get('filename')}: {err.get('error')}")
        else:
            result = rag.ingest_document(target)
            print(f"Ingested {target}: {result}")

    if args.ingest_only:
        raise SystemExit(0)

    print("\nRAG system ready. Enter queries (Ctrl+C to exit):")
    
    while True:
        try:
            query = input("\nQuery: ").strip()
            if not query:
                continue
                
            response = rag.query(query)
            
            print(f"\n{'='*60}")
            print(f"Confidence: {response.confidence_level}")
            if response.is_fallback:
                print(f"⚠️  Fallback triggered: {response.fallback_reason}")
            print(f"\n{response.answer}")
            
            if response.citations:
                print("\n📚 Sources:")
                for cite in response.citations:
                    section_name = cite.get('section', 'General Rules')
                    print(f"  [{cite['ref']}] Document: {cite['document']} | Section: {section_name}")
                    
        except KeyboardInterrupt:
            print("\nExiting...")
            break