"""V5 inference policy + locked V6 answer-aware citation selection for one PDF."""
from __future__ import annotations
import hashlib
import io
import math
import os
from pathlib import Path
import re
import threading
import time

from .assets import sha, verify

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 120
MAX_CHARS = 600_000
MAX_BLOCKS = 800
V5_SHA = "668796e9d039ded417d869440f93aac49cf448e952c50ece157dc82a84cf496f"
V6_MARGIN = 1.0
V6_MAX = 8
ROOT = Path(__file__).resolve().parent.parent

class InputError(ValueError):
    pass

class Unavailable(RuntimeError):
    pass

def benchmark_code():
    path = ROOT / "scripts" / "scientific_benchmark_v5.py"
    if not path.is_file() or hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != V5_SHA:
        raise Unavailable("Restore the exact V5 benchmark script from the V5 release before using scientific mode.")
    from scripts import scientific_benchmark_v5 as v5
    return v5

def checked_text(s):
    # The exact V5 chat serialization uses literal control markers.
    if re.search(r"<\|[^<>]{1,80}\|>", s):
        raise InputError("Input contains a reserved model control marker.")
    return s

def check_question(s):
    s = s.strip()
    if not 1 <= len(s) <= 500:
        raise InputError("Enter a question of 1–500 characters.")
    return checked_text(s)

def pdf_paper(data, filename="paper.pdf"):
    """Page-local text blocks, NOT true QASPER paragraphs. Preserve page provenance."""
    from pypdf import PdfReader
    if len(data) > MAX_BYTES or not data.startswith(b"%PDF-"):
        raise InputError("Upload a PDF no larger than 20 MiB.")
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise InputError("Encrypted PDFs are not supported.")
        if len(reader.pages) > MAX_PAGES:
            raise InputError("PDF exceeds the 120-page limit.")
        sections, total, blocks = [], 0, 0
        for i, page in enumerate(reader.pages, 1):
            raw = page.extract_text() or ""
            total += len(raw)
            if total > MAX_CHARS:
                raise InputError("Extracted PDF text exceeds the application limit.")
            checked_text(raw)
            # Preserve blank-line paragraph boundaries when available. For
            # layout-flattened pages, split at word boundaries into short blocks.
            paragraphs = []
            for part in re.split(r"\n\s*\n", raw.replace("\r\n", "\n")):
                words = part.split()
                for j in range(0, len(words), 180):
                    paragraphs.append(" ".join(words[j:j+180]))
            blocks += len(paragraphs)
            if blocks > MAX_BLOCKS:
                raise InputError("PDF has too many text blocks.")
            # Keep an empty section for a blank page so the section index is the page number.
            sections.append({"section_name": f"Page {i}", "paragraphs": paragraphs})
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Could not read PDF text. Try an unencrypted, text-based PDF.") from exc
    if not blocks:
        raise InputError("No extractable text. Scanned/image-only PDFs require OCR, which is not included.")
    return {"id": hashlib.sha256(data).hexdigest(), "title": Path(filename).name[:200] or "Paper",
            "abstract": "", "full_text": sections}

def select_citations(candidates, scores):
    """V6's locked margin-one, max-eight policy, retaining source IDs."""
    if len(scores) != len(candidates) or any(not math.isfinite(s) for s in scores):
        raise ValueError("Invalid citation scores")
    if not scores:
        return []
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return [dict(candidates[i], selector_logit=float(scores[i])) for i in order
            if scores[i] >= scores[order[0]] - V6_MARGIN][:V6_MAX]

def run_policy(v5, question, chunks, tk, rank, rerank, generate, cite):
    """Dependency-injected core. All context and expansion decisions are V5's."""
    raw = [{k: v for k, v in c.items() if k != "original_paragraph"} for c in chunks]
    if not raw:
        raise InputError("No readable PDF text.")
    by = {c["chunk_id"]: c for c in chunks}
    dense = rank([question], raw)
    if len(dense) != 1:
        raise ValueError("Unexpected dense ranking")
    ids = [c["chunk_id"] for c in dense[0]]
    if len(ids) != len(by) or set(ids) != set(by):
        raise ValueError("Incomplete dense ranking")
    top = ids[:80]
    scores = rerank([(question, by[i]["text"]) for i in top])
    if len(scores) != len(top) or any(not math.isfinite(s) for s in scores):
        raise ValueError("Invalid reranker scores")
    contexts = v5.build_contexts({"question": question, "chunks": chunks, "orders": {"dense": top}},
                                dict(zip(top, scores)), tk)
    groups = {c["paragraph_id"]: {"id": c["paragraph_id"], "page": c["section_index"],
              "block": c["paragraph_index"], "text": c["original_paragraph"]} for c in chunks}
    for c in groups.values():
        c["paragraph_id"] = c["id"]
    q = {"question": question}
    role = "mmr"
    messages = v5.get_context_messages(q, groups, contexts[role], tk)
    if not contexts[role]["ids"]:
        return {"answer": "Unanswerable", "status": "no_context", "context_role": role,
                "expanded_attempted": False, "citations": [], "context": [],
                "prompt_tokens": contexts[role]["tokens"], "generation_calls": 0}
    pred = generate(messages)
    attempted = False
    if v5.abstains(pred) and contexts["expanded"]["prompt_sha"] != contexts["mmr"]["prompt_sha"]:
        attempted = True
        expanded = generate(v5.get_context_messages(q, groups, contexts["expanded"], tk))
        if v5.valid_candidate(expanded):
            pred, role = expanded, "expanded"
    context = [groups[i] for i in contexts[role]["ids"]]
    # UI safety guard: do not display truncated/empty output as an answer.
    # The V5 scorer retained these rare cases; disclose this runtime difference.
    valid = v5.valid_candidate(pred)
    citations = select_citations(context, cite(question, pred["answer"], context)) if valid else []
    return {"answer": pred["answer"] if valid else "Unanswerable",
            "status": "answered" if valid else ("incomplete" if not v5.abstains(pred) else "abstained"),
            "context_role": role, "expanded_attempted": attempted, "citations": citations,
            "context": context, "prompt_tokens": contexts[role]["tokens"],
            "generation_calls": 1 + int(attempted)}

class Engine:
    """Single-worker, lazy-loading GPU engine; no model loads at import."""
    def __init__(self, assets, gpu=0):
        self.assets = Path(assets)
        self.gpu = gpu
        self.lock = threading.Lock()
        self.loaded = False

    def preflight(self):
        benchmark_code()
        try:
            verify(self.assets)
        except (OSError, ValueError) as exc:
            raise Unavailable(str(exc)) from exc
        try:
            import torch
        except ImportError as exc:
            raise Unavailable("Install the scientific GPU requirements and CUDA PyTorch.") from exc
        if not torch.cuda.is_available() or not 0 <= self.gpu < torch.cuda.device_count():
            raise Unavailable("CUDA GPU is not visible to PyTorch. No weights downloaded.")
        return {"device": torch.cuda.get_device_name(self.gpu), "cuda": torch.version.cuda}

    def load(self):
        self.preflight()
        import torch
        from sentence_transformers import SentenceTransformer
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        v5 = benchmark_code()
        torch.cuda.set_device(self.gpu)
        torch.manual_seed(v5.SEED)
        self.device = torch.device("cuda", self.gpu)
        self.tk = v5.get_tokenizer(self.assets / "reader")
        embedder = SentenceTransformer(v5.EMBED_MODEL, revision=v5.EMBED_REV,
                                      device=str(self.device), trust_remote_code=False)
        embedder.max_seq_length = 512
        self.rank = v5.make_ranker(embedder)
        self.rerank = v5.rerank_predictor(self.gpu)
        self.reader = v5.load_reader(v5.reader_snapshot(), self.gpu, torch.float16)
        v5.load_adapter(self.reader, load_file(str(self.assets / "reader" / "adapter_model.safetensors"), device="cpu"))
        self.reader.eval().requires_grad_(False)
        self.reader.gradient_checkpointing_disable()
        self.reader.config.use_cache = True
        self.selector = AutoModelForSequenceClassification.from_pretrained(
            self.assets / "selector", local_files_only=True, trust_remote_code=False).to(self.device).eval()
        self.selector.requires_grad_(False)
        self.selector_tokenizer = AutoTokenizer.from_pretrained(
            self.assets / "selector", local_files_only=True, trust_remote_code=False)
        self.v5 = v5
        self.loaded = True

    def cite(self, q, answer, context):
        import torch
        query = "Question: " + q + "\nCandidate answer: " + (answer or "[not supplied]")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            inp = self.selector_tokenizer([query]*len(context), [c["text"] for c in context],
                    padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            return self.selector(**inp).logits.float().reshape(-1).cpu().tolist()

    def answer(self, paper, question):
        question = check_question(question)
        with self.lock:
            start = time.monotonic()
            model_was_loaded = self.loaded
            if not self.loaded:
                self.load()
            chunks = self.v5.source_chunks(paper)
            result = run_policy(self.v5, question, chunks, self.tk, self.rank, self.rerank,
                                lambda msg: self.v5.generate(self.reader, self.tk, msg, self.device), self.cite)
            return dict(result, question=question, paper=paper["title"],
                        elapsed_seconds=round(time.monotonic()-start, 3), cold_start=not model_was_loaded,
                        pipeline="V5 adaptive 4B + V6 answer-aware citations",
                        caveat="Citations are relevance-ranked PDF text blocks, not verified factual entailment.")
