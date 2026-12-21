# src/ingestion/chunker.py
"""
Markdown-Native Semantic Chunker.
Optimized specifically for pristine Docling Markdown output.
"""

import uuid
import datetime
import os
import re
from dataclasses import dataclass, field

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter
)
from src.ingestion.parser import ParsedDocument

@dataclass
class Chunk:
    """Standardized chunk object for the RAG pipeline."""
    chunk_id: str
    content: str
    doc_id: str
    page_numbers: list[int]
    start_char: int
    end_char: int
    chunk_index: int
    total_chunks: int
    metadata: dict = field(default_factory=dict)

class SemanticChunker:
    """
    Slices Docling Markdown into RAG-optimized chunks using Markdown headers,
    preserving the document hierarchy (Chapter -> Section -> Rule) in the metadata.
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        
        self.headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
            ("#####", "Header 5")
        ]
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False
        )
        
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def _normalize_header_hierarchy(self, text: str) -> str:
        """Restore Chapter/Module (#) > Section/Topic (##) > Rule/Steps/Note (###) hierarchy for flat Docling ## output."""
        if re.search(r'^# ', text, re.MULTILINE):
            return text

        top_level_pattern = re.compile(
            r'^##\s+((?:'
            r'Ch\.?\s*-?\s*\d+|Chapter\s+\d+|Part\s+[IVX\d]+|Module\s+\d+|'
            r'Annexure(?:\s*-?\s*[IVX\dA-Z]+)?|Appendix\b|Schedule\b|'
            r'Form\s+(?:GFR|[A-Z0-9-]+)|THE\s+(?:FIRST|SECOND)\s+SCHEDULE|'
            r'GENERAL FINANCIAL RULES|GOVERNMENT\s+GUARANTEES'
            r').*)$',
            re.IGNORECASE
        )
        sub_rule_pattern = re.compile(
            r'^##\s+((?:'
            r'Ru[l1]e\s*\d+|Section\s+\d+|Clause\s+\d+|\d+\.\d+(?:\.\d+)*\b|'
            r'Steps?\s+to\b|Important\s+Points\b|Description\b|Note\b|Exception\b|Modifications\b'
            r').*)$',
            re.IGNORECASE
        )
        plain_rule_pattern = re.compile(
            r'^\s*(?:[-*•]\s*)?Ru[l1]e\s*(\d+)\s+(.{20,})$',
            re.IGNORECASE
        )

        normalized_lines = []
        for line in text.splitlines():
            if top_level_pattern.match(line):
                normalized_lines.append(top_level_pattern.sub(r'# \1', line))
            elif sub_rule_pattern.match(line):
                normalized_lines.append(sub_rule_pattern.sub(r'### \1', line))
            elif not line.lstrip().startswith('#'):
                plain_match = plain_rule_pattern.match(line)
                if plain_match:
                    rule_num, rest = plain_match.group(1), plain_match.group(2).strip()
                    title_match = re.match(r'^([A-Za-z][^.:(]{2,70}?)\s*[.:](?:\s|$)', rest)
                    header_title = (
                        f"Rule {rule_num} {title_match.group(1).strip()}"
                        if title_match
                        else f"Rule {rule_num}"
                    )
                    normalized_lines.append(f"### {header_title}")
                normalized_lines.append(line)
            else:
                normalized_lines.append(line)

        return "\n".join(normalized_lines)

    def _extract_line_rules(self, text: str) -> list[str]:
        """Extract normalized Rule numbers appearing at line, bullet, or table-cell starts."""
        matches = re.findall(
            r'(?:^|\n|\|)\s*(?:[-*•]\s*)?Ru[l1]e\s*(\d+)\b',
            text,
            flags=re.IGNORECASE
        )
        seen = set()
        rules = []
        for num in matches:
            label = f"Rule {num}"
            if label not in seen:
                seen.add(label)
                rules.append(label)
        return rules

    def chunk_document(self, document: ParsedDocument) -> list[Chunk]:
        """Processes the Docling Markdown string into structured, context-aware chunks."""
        text = document.raw_text
        if not text:
            return []

        text = self._normalize_header_hierarchy(text)
        md_splits = self.markdown_splitter.split_text(text)
        
        chunks = []
        current_char_pos = 0
        
        # 1. Safely extract existing metadata
        raw_metadata = getattr(document.metadata, '__dict__', {})
        if not raw_metadata and isinstance(document.metadata, dict):
            raw_metadata = document.metadata
            
        safe_metadata = {}
        for key, value in raw_metadata.items():
            if isinstance(value, datetime.datetime):
                safe_metadata[key] = value.isoformat()
            else:
                safe_metadata[key] = value
                
        
        file_path = safe_metadata.get('filename') or safe_metadata.get('source') or safe_metadata.get('file_path') or "Unknown_Document.pdf"
        
      
        raw_filename = os.path.basename(file_path)
        clean_name = os.path.splitext(raw_filename)[0]
        document_title = clean_name.replace("_", " ").title()
        # -----------------------------------------
                
        for md_doc in md_splits:
            sub_splits = self.recursive_splitter.split_documents([md_doc])
            active_rule: str | None = None

            for split in sub_splits:
                chunk_text = re.sub(r'<!--.*?-->', '', split.page_content, flags=re.DOTALL).strip()
                if not chunk_text or not re.search(r'[A-Za-z0-9]', chunk_text):
                    continue
                    
                headers_metadata = split.metadata
                
                context_breadcrumbs = " > ".join(
                    [val for key, val in headers_metadata.items() if key.startswith("Header")]
                )

                header_has_rule = bool(re.search(r'\bRu[l1]e\s*\d+\b', context_breadcrumbs, re.IGNORECASE))
                detected_rules = self._extract_line_rules(chunk_text)
                if detected_rules:
                    active_rule = detected_rules[-1]

                if header_has_rule:
                    effective_rules = [
                        f"Rule {n}"
                        for n in re.findall(r'\bRu[l1]e\s*(\d+)\b', context_breadcrumbs, re.IGNORECASE)
                    ]
                    hierarchy_string = context_breadcrumbs
                else:
                    effective_rules = detected_rules or ([active_rule] if active_rule else [])
                    rule_suffix = ", ".join(effective_rules)
                    if context_breadcrumbs and rule_suffix:
                        hierarchy_string = f"{context_breadcrumbs} > {rule_suffix}"
                    elif context_breadcrumbs:
                        hierarchy_string = context_breadcrumbs
                    elif rule_suffix:
                        hierarchy_string = rule_suffix
                    else:
                        hierarchy_string = "General Rules"

                if hierarchy_string != "General Rules":
                    chunk_text = f"Context: {hierarchy_string}\n\n{chunk_text}"
                
                chunk_length = len(chunk_text)
                
                chunk = Chunk(
                    chunk_id=str(uuid.uuid4()),
                    content=chunk_text,
                    doc_id=safe_metadata.get('doc_id', "doc_1"),
                    page_numbers=[1], 
                    start_char=current_char_pos,
                    end_char=current_char_pos + chunk_length,
                    chunk_index=len(chunks),
                    total_chunks=0,
                    metadata={
                        **safe_metadata,      
                        **headers_metadata,
                        "rules": effective_rules,
                        "hierarchy": hierarchy_string, 
                        "title": document_title,       
                        "filename": raw_filename        
                    }
                )
                chunks.append(chunk)
                current_char_pos += chunk_length

        total_chunks = len(chunks)
        for chunk in chunks:
            chunk.total_chunks = total_chunks
            
        return chunks
    




if __name__ == "__main__":
    
    import json
    
    print("🚀 Running Standalone Chunker Test...\n")
    
   
    class MockMetadata:
        def __init__(self):
            self.doc_id = "test_doc_123"
            self.filename = "C:/downloads/swamy_handbook_2026.pdf" 
            self.author = "Gov of India"
            self.processed_at = datetime.datetime.now()

    class MockParsedDocument:
        def __init__(self):
            self.metadata = MockMetadata()
            
            self.raw_text = """# Chapter 9
## Subsistence Allowance
### Review Timeline
A Government servant under suspension is not paid any pay but is allowed a Subsistence Allowance. 
The allowance is to be reviewed after the first 3 months.

# Chapter 10
## Reinstatement
The payment is subject to adjustment of any amount earned during the period.
"""

   
    chunker = SemanticChunker(chunk_size=500, chunk_overlap=50)
    dummy_doc = MockParsedDocument()
    
    
   
    test_chunks = chunker.chunk_document(dummy_doc)
    
    
    print(f"✅ Successfully generated {len(test_chunks)} chunks.\n")
    
    for i, chunk in enumerate(test_chunks):
        print("=" * 40)
        print(f"📦 CHUNK {i+1}")
        print("=" * 40)
        print(f"TEXT CONTENT:\n{chunk.content}\n")
        
        
        print("METADATA:")
        print(json.dumps(chunk.metadata, indent=2))
        print("\n")