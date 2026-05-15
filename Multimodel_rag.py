# pip install openai lancedb pymupdf pillow numpy pyarrow

import os, base64, fitz, lancedb, pyarrow as pa
import numpy as np
from pathlib import Path
from PIL import Image
from openai import OpenAI
import io, re

# ── Config ──────────────────────────────────────────────────────────────────
client       = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
EMBED_MODEL  = "text-embedding-3-small"
VISION_MODEL = "gpt-4o"
DB_PATH      = "./lancedb_multimodal"
TOP_K        = 3

# ── LanceDB setup ────────────────────────────────────────────────────────────
db = lancedb.connect(DB_PATH)

TEXT_SCHEMA = pa.schema([
    pa.field("id",        pa.string()),
    pa.field("text",      pa.string()),
    pa.field("source",    pa.string()),
    pa.field("page",      pa.int32()),
    pa.field("vector",    pa.list_(pa.float32(), 1536)),   # text-embedding-3-small dim
])

IMAGE_SCHEMA = pa.schema([
    pa.field("id",          pa.string()),
    pa.field("description", pa.string()),
    pa.field("source",      pa.string()),
    pa.field("page",        pa.int32()),
    pa.field("image_b64",   pa.string()),
    pa.field("vector",      pa.list_(pa.float32(), 1536)),
])

# ── Helpers ──────────────────────────────────────────────────────────────────

def embed(text: str) -> list[float]:
    resp = client.embeddings.create(input=text, model=EMBED_MODEL)
    return resp.data[0].embedding

def describe_image_b64(b64: str) -> str:
    """Ask GPT-4o to describe a base64-encoded image."""
    data_uri = f"data:image/png;base64,{b64}"
    resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text",
                 "text": "Describe this image in detail for a knowledge base. "
                         "Include any text, data, charts, or key visual elements."},
            ],
        }],
        max_tokens=400,
    )
    return resp.choices[0].message.content

def chunk_text(text: str, size=600, overlap=60) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks

# ── PDF Ingestion (mimics LlamaIndex SimpleDirectoryReader) ──────────────────

def ingest_pdf(pdf_path: str):
    """Extract text chunks and images from a PDF, store both in LanceDB."""
    path   = Path(pdf_path)
    doc    = fitz.open(pdf_path)
    source = path.name

    # Create or open LanceDB tables
    if "text_nodes" in db.table_names():
        text_table = db.open_table("text_nodes")
    else:
        text_table = db.create_table("text_nodes", schema=TEXT_SCHEMA)

    if "image_nodes" in db.table_names():
        img_table = db.open_table("image_nodes")
    else:
        img_table = db.create_table("image_nodes", schema=IMAGE_SCHEMA)

    text_rows, img_rows = [], []
    img_dir = Path("extracted_images")
    img_dir.mkdir(exist_ok=True)

    print(f"Processing {len(doc)} pages from '{source}' …")

    for page_num, page in enumerate(doc):
        # ── Text nodes ──────────────────────────────────────────────────────
        raw_text = page.get_text("text")
        for i, chunk in enumerate(chunk_text(raw_text)):
            node_id = f"{source}_p{page_num}_t{i}"
            print(f"  Embedding text node {node_id}")
            text_rows.append({
                "id":     node_id,
                "text":   chunk,
                "source": source,
                "page":   page_num,
                "vector": embed(chunk),
            })

        # ── Image nodes ─────────────────────────────────────────────────────
        images = page.get_images(full=True)
        for img_idx, img_ref in enumerate(images):
            xref = img_ref[0]
            try:
                base_image = doc.extract_image(xref)
                img_bytes  = base_image["image"]
                # Convert to PNG via PIL for consistency
                pil_img    = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                # Skip tiny images (icons, decorations)
                if pil_img.width < 80 or pil_img.height < 80:
                    continue
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

                node_id = f"{source}_p{page_num}_img{img_idx}"
                print(f"  Describing image node {node_id} ({pil_img.width}x{pil_img.height})")
                description = describe_image_b64(b64)

                img_rows.append({
                    "id":          node_id,
                    "description": description,
                    "source":      source,
                    "page":        page_num,
                    "image_b64":   b64,
                    "vector":      embed(description),  # embed the description for retrieval
                })
            except Exception as e:
                print(f"  Skipping image {xref}: {e}")

    if text_rows:
        text_table.add(text_rows)
        print(f"Added {len(text_rows)} text nodes to LanceDB")
    if img_rows:
        img_table.add(img_rows)
        print(f"Added {len(img_rows)} image nodes to LanceDB")

    doc.close()

# ── Retrieval ────────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = TOP_K):
    """Retrieve top-k text and image nodes from LanceDB."""
    q_vec = embed(query)

    text_results, img_results = [], []

    if "text_nodes" in db.table_names():
        text_table   = db.open_table("text_nodes")
        text_results = (
            text_table.search(q_vec)
                      .limit(top_k)
                      .to_list()
        )

    if "image_nodes" in db.table_names():
        img_table   = db.open_table("image_nodes")
        img_results = (
            img_table.search(q_vec)
                     .limit(top_k)
                     .to_list()
        )

    return text_results, img_results

# ── Generation ───────────────────────────────────────────────────────────────

def answer(query: str, top_k: int = TOP_K) -> str:
    """Full multimodal RAG: retrieve text + images → GPT-4o → answer."""
    text_hits, img_hits = retrieve(query, top_k)

    # Build multimodal message
    content = [{"type": "text", "text": f"Question: {query}\n\nRelevant context:\n"}]

    # Add text context
    for i, hit in enumerate(text_hits, 1):
        content.append({
            "type": "text",
            "text": f"\n[Text {i} — {hit['source']} p.{hit['page']}]\n{hit['text']}\n",
        })

    # Add image context (description + actual image)
    for i, hit in enumerate(img_hits, 1):
        content.append({
            "type": "text",
            "text": f"\n[Image {i} — {hit['source']} p.{hit['page']}]\nDescription: {hit['description']}\n",
        })
        content.append({
            "type":      "image_url",
            "image_url": {"url": f"data:image/png;base64,{hit['image_b64']}"},
        })

    content.append({
        "type": "text",
        "text": "\nUsing the text and images above, answer the question accurately and concisely.",
    })

    resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=800,
    )
    return resp.choices[0].message.content

# ── Demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import urllib.request

    # Download a sample PDF with text + images
    pdf_url  = "https://arxiv.org/pdf/1706.03762"   # Attention is All You Need
    pdf_path = "attention_paper.pdf"

    if not Path(pdf_path).exists():
        print("Downloading sample PDF …")
        urllib.request.urlretrieve(pdf_url, pdf_path)

    # Ingest into LanceDB
    ingest_pdf(pdf_path)

    # Query
    questions = [
        "What is the architecture of the Transformer model?",
        "What do the attention visualizations show?",
        "How does multi-head attention work?",
    ]

    print("\n" + "="*65)
    for q in questions:
        print(f"\nQ: {q}")
        print(f"A: {answer(q)}")
        print("-"*65)