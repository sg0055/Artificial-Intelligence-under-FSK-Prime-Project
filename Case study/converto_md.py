import gc
import fitz
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

pdf_path = r"C:\Users\Indian\Documents\ccs-companion-main\eOffice_User_Manual.pdf"
out_path = r"C:\Users\Indian\Documents\ccs-companion-main\eOffice_User_Manual.md"
pipeline_options = PdfPipelineOptions(
    do_ocr=False,
    layout_batch_size=1,
    table_batch_size=1,
    queue_max_size=4,
    generate_page_images=False,
    generate_picture_images=False,
    generate_table_images=False,
)

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)

with fitz.open(pdf_path) as pdf_doc:
    total_pages = len(pdf_doc)

batch_size = 15
with open(out_path, "w", encoding="utf-8") as f:
    for start in range(1, total_pages + 1, batch_size):
        end = min(start + batch_size - 1, total_pages)
        print(f"Converting pages {start}-{end} of {total_pages}...")
        result = converter.convert(pdf_path, page_range=(start, end))
        markdown = result.document.export_to_markdown()
        f.write(markdown + "\n\n")
        del result
        gc.collect()

print("Done")