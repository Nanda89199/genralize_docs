"""
document_extractor.py - ONE self-contained file. Works for ANY uploaded document + ANY prompt
that contains a JSON schema. Nothing is hard-coded to one report type.

  pip install requests pillow python-dotenv gradio
  .env (same folder):
      UNSILOED_API_KEY=your_unsiloed_key
      LLM_API_KEY=your_llm_key
      LLM_BASE_URL=https://api.groq.com/openai/v1     # any OpenAI-compatible endpoint
      LLM_MODEL=openai/gpt-oss-120b

  python document_extractor.py                                   # opens the web UI
  python document_extractor.py report.pdf --prompt-file p.txt    # command line (pdf/jpg/png/tif)
  python document_extractor.py report.pdf --prompt-file p.txt -o out.json
  python document_extractor.py --prompt-file p.txt --print-plan  # shows the plan, calls no API
  options: --var title="..." --var category="..."  --llm-fields result,modality  --no-ai

HOW IT WORKS
  1. The JSON schema is cut out of your prompt; the rest of the prompt is the "rules" text.
  2. Schema fields are sorted into three groups:
       - fields to EXTRACT from the document  -> sent to Unsiloed (rules text supplies descriptions)
       - fields the LLM must WRITE/INFER      -> keys starting with ai_, or whose rule says
                                                 "infer / set to / write / summarize / recommend"
       - constants (booleans, "${title}" ...)  -> filled by this code
  3. Unsiloed extracts group 1 (values + confidence scores).
  4. gpt-oss-120b fills group 2 from the extracted values only.
  5. Output = your exact schema, wrapped with missing_fields / low_confidence_fields.
"""
import os
import re
import sys
import json
import time
import datetime
import argparse
import tempfile
import requests
from PIL import Image, ImageSequence
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


def _env(name, default=""):
    return os.environ.get(name, default).strip().strip('"').strip("'")


UNSILOED_API_KEY = _env("UNSILOED_API_KEY")
BASE_URL = "https://prod.visionapi.unsiloed.ai"
MAX_WAIT_SECONDS = 600
POLL_EVERY = 3

LLM_API_KEY = _env("LLM_API_KEY") or _env("GROQ_API_KEY")
EXTRACTOR = _env("EXTRACTOR", "vision").lower()          # "vision" (Groq, default) or "unsiloed"
VISION_MODEL = _env("VISION_MODEL", "qwen/qwen3.8-27b")   # must accept images
TEXT_MODEL = _env("TEXT_MODEL", "openai/gpt-oss-120b")    # used for text-only documents
PAGES_PER_CALL = int(_env("PAGES_PER_CALL", "3") or 3)    # Groq vision limit: 3 images per request
RENDER_DPI = int(_env("RENDER_DPI", "110") or 110)
LLM_BASE_URL = _env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = _env("LLM_MODEL", "openai/gpt-oss-120b")
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "8000") or 8000)

LOW_CONFIDENCE = 0.5
DISCLAIMER = ("AI-generated from the uploaded document. Verify against the original. Summaries, "
              "impressions and recommendations are drafts for physician review, not a diagnosis.")


class ExtractionError(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


# =====================================================================
# 1. SPLIT THE PROMPT INTO  (schema block)  +  (rules text)
# =====================================================================
NOISE_RE = re.compile(r"Confidential\s*\|\s*Page\s*\d+|^\s*Page\s+\d+\s*$", re.I)
PLACEHOLDER_RE = re.compile(r"\$\{(\w+)\}|\{\{(\w+)\}\}")


def _clean_json_text(s):
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
    return re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas


def _try_parse(s):
    try:
        return json.loads(_clean_json_text(s))
    except ValueError:
        return None


def _scan_block(text, start):
    """String-aware bracket scan from text[start]. Returns (end_index, parsed) or (None, None).
    Repairs an unterminated block (missing closing brackets) by closing it after the last bracket."""
    stack, snaps = [], []
    in_str = esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            stack.append("}" if c == "{" else "]")
        elif c in "}]":
            if not stack or stack[-1] != c:
                break
            stack.pop()
            if not stack:
                parsed = _try_parse(text[start:i + 1])
                return (i + 1, parsed) if parsed is not None else (None, None)
            snaps.append((i + 1, "".join(reversed(stack))))
    for end, closers in reversed(snaps):  # unterminated: close it ourselves
        parsed = _try_parse(text[start:end] + closers)
        if parsed is not None:
            return end, parsed
    return None, None


def split_prompt(prompt):
    """Return (schema_object_or_None, rules_text)."""
    # page footers pasted from a PDF/doc (e.g. "Company - Confidential | Page 6") can sit INSIDE the schema
    prompt = "\n".join(ln for ln in prompt.splitlines() if not NOISE_RE.search(ln))
    for m in re.finditer(r"[{\[]", prompt):
        s = m.start()
        prev = prompt[s - 1] if s else ""
        if prev == "$" or (prompt[s] == "{" and prompt[s + 1:s + 2] == "{") or prev == "{":
            continue  # ${title} / {{title}} placeholders, not a schema
        if prompt[s] == "[" and prompt[max(0, prompt.rfind("\n", 0, s) + 1):s].strip():
            continue  # a '[' in the middle of a sentence, e.g. radiology_reports[]
        end, parsed = _scan_block(prompt, s)
        if parsed is not None and isinstance(parsed, (dict, list)) and len(parsed) > 0:
            return parsed, (prompt[:s] + "\n" + prompt[end:]).strip()
    return None, prompt.strip()


def fill_placeholders(obj, variables):
    def sub(s):
        return PLACEHOLDER_RE.sub(lambda m: str(variables.get(m.group(1) or m.group(2), "")), s)
    if isinstance(obj, str):
        return sub(obj)
    if isinstance(obj, list):
        return [fill_placeholders(x, variables) for x in obj]
    if isinstance(obj, dict):
        return {k: fill_placeholders(v, variables) for k, v in obj.items()}
    return obj


# =====================================================================
# 2. READ THE RULES TEXT  ->  descriptions + which fields the LLM owns
# =====================================================================
HEADING_RE = re.compile(r"^(\d+(\.\d+)*\s+\S.*|[A-Z][A-Z0-9 /&\-]{4,}:?)$")
ENTRY_RE = re.compile(r"^\s*([-\u2022*]\s*)?([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?\s*:\s*(.*)$")
LLM_HINTS = ("infer", "set to", "write ", "summar", "recommend", "classify")
EXTRACT_HINTS = ("look for", "verbatim", "extract", "exact", "as printed")


def all_keys(tpl, acc=None):
    acc = set() if acc is None else acc
    if isinstance(tpl, dict):
        for k, v in tpl.items():
            acc.add(k)
            all_keys(v, acc)
    elif isinstance(tpl, list):
        for v in tpl:
            all_keys(v, acc)
    return acc


def parse_rules(text, known_keys):
    """{key: [[qualifier, description], ...]} from lines like '- key (qualifier): description'."""
    entries, cur = {}, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            cur = None
            continue
        if NOISE_RE.search(line):
            continue
        m = ENTRY_RE.match(raw)
        if m and (m.group(1) or m.group(2) in known_keys):
            cur = [m.group(3) or "", m.group(4) or ""]
            entries.setdefault(m.group(2), []).append(cur)
        elif cur is not None and not HEADING_RE.match(line) and not line.startswith(("-", "\u2022", "*")):
            cur[1] += " " + line
        else:
            cur = None
    return entries


def detect_llm_keys(rules, extra=()):
    keys = {k.strip() for k in extra if k.strip()}
    for k, entries in rules.items():
        if k.startswith("ai_"):
            keys.add(k)
            continue
        text = " ".join(t for _, t in entries).lower()
        if any(h in text for h in LLM_HINTS) and not any(h in text for h in EXTRACT_HINTS):
            keys.add(k)
    return keys


def is_llm_key(key, ctx):
    return bool(key) and (key.startswith("ai_") or key in ctx["llm_keys"])


def is_const(v):
    return isinstance(v, bool) or (isinstance(v, str) and bool(PLACEHOLDER_RE.search(v)))


def humanize(key):
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", key).replace("_", " ").strip().capitalize()


def describe(key, parent, hint, rules):
    cands = rules.get(key, [])
    pick = None
    if parent:
        pick = next((c for c in cands if parent.lower() in c[0].lower()), None)
    pick = pick or next((c for c in cands if not c[0]), None) or (cands[0] if cands else None)
    if pick and pick[1].strip():
        return re.sub(r"\s+", " ", pick[1]).strip()[:500]
    d = humanize(key)
    if parent:
        d += f" (part of {humanize(parent)})"
    if hint:
        d += f". Example/hint: {hint}"
    return d


# =====================================================================
# 3. SCHEMA TEMPLATE  ->  UNSILOED SCHEMA
# =====================================================================
def build_schema(tpl, key, parent, ctx):
    """Only 'to extract' fields go to Unsiloed. Returns None if nothing in this branch is extractable."""
    if isinstance(tpl, dict):
        props = {}
        for k, v in tpl.items():
            if is_llm_key(k, ctx) or is_const(v):
                continue
            child = build_schema(v, k, key or parent, ctx)
            if child:
                props[k] = child
        if not props:
            return None
        node = {"type": "object", "properties": props}
        if key:
            node["description"] = describe(key, parent, "", ctx["rules"])
        return node
    if isinstance(tpl, list):
        item = build_schema(tpl[0], None, key or parent, ctx) if tpl else {"type": "string"}
        if not item:
            return None
        return {"type": "array", "description": describe(key, parent, "", ctx["rules"]), "items": item}
    if isinstance(tpl, (int, float)) and not isinstance(tpl, bool):
        return {"type": "number", "description": describe(key, parent, "", ctx["rules"])}
    hint = tpl if isinstance(tpl, str) else ""
    return {"type": "string", "description": describe(key, parent, hint, ctx["rules"])}


# =====================================================================
# 4. FILE -> PDF  and  UNSILOED CALL
# =====================================================================
def to_pdf(file_path):
    """PDFs pass through. Images (incl. multi-page TIF) become one temp PDF. Returns (path, is_temp)."""
    if file_path.lower().endswith(".pdf"):
        return file_path, False
    frames = []
    with Image.open(file_path) as img:
        for fr in ImageSequence.Iterator(img):
            frames.append(fr.convert("RGB"))
    if not frames:
        raise ExtractionError("No image pages found in file.")
    fd, pdf_path = tempfile.mkstemp(suffix=".pdf", prefix="upload_")
    os.close(fd)
    frames[0].save(pdf_path, "PDF", resolution=200, save_all=True, append_images=frames[1:])
    return pdf_path, True


def extract_with_unsiloed(file_path, schema, on_status=lambda m: None):
    """Upload PDF/image + schema to Unsiloed, poll until done, return the raw result."""
    if not UNSILOED_API_KEY:
        raise ExtractionError("UNSILOED_API_KEY not found. Put UNSILOED_API_KEY=your_key in a '.env' next to this script.")
    headers = {"accept": "application/json", "api-key": UNSILOED_API_KEY}
    pdf_path, is_temp = to_pdf(file_path)
    try:
        on_status("uploading")
        with open(pdf_path, "rb") as fh:
            files = {"pdf_file": (os.path.basename(pdf_path), fh, "application/pdf")}
            data = {"schema_data": json.dumps(schema), "enable_citations": "true", "model": "gamma"}
            response = requests.post(f"{BASE_URL}/v2/extract", headers=headers, files=files, data=data)
    finally:
        if is_temp:
            try:
                os.remove(pdf_path)
            except OSError:
                pass
    if response.status_code != 200:
        raise ExtractionError(f"Upload failed ({response.status_code}): {response.text}")

    job_id = response.json().get("job_id")
    status_url = f"{BASE_URL}/extract/{job_id}"
    start = time.time()
    while time.time() - start < MAX_WAIT_SECONDS:
        time.sleep(POLL_EVERY)
        on_status(f"extracting ({int(time.time() - start)}s)")
        r = requests.get(status_url, headers=headers)
        if r.status_code != 200:
            continue
        sd = r.json()
        status = str(sd.get("status", "")).lower()
        if status in ("completed", "succeeded"):
            return sd.get("result") or sd.get("data") or sd
        if status == "failed":
            raise ExtractionError(f"Extraction failed: {sd.get('error')}")
    raise ExtractionError("Extraction timed out.")



# =====================================================================
# 4b. GENERIC EXTRACTOR: Groq LLMs read the page text AND the page images
#     (works for any document type; the schema comes from your prompt)
# =====================================================================
def _render_pages(file_path):
    """Return [{'n': page_no, 'text': str, 'has_images': bool, 'jpeg_b64': str}, ...]"""
    import base64
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ExtractionError("PyMuPDF missing. Run: pip install pymupdf")
    pdf_path, is_temp = to_pdf(file_path)
    pages = []
    try:
        doc = fitz.open(pdf_path)
        for i, page in enumerate(doc, 1):
            text = page.get_text("text").strip()
            pix = page.get_pixmap(dpi=RENDER_DPI)
            jpg = base64.b64encode(pix.tobytes("jpeg", jpg_quality=75)).decode()
            pages.append({"n": i, "text": text, "has_images": bool(page.get_images(full=True)) or len(text) < 30,
                          "jpeg_b64": jpg})
        doc.close()
    finally:
        if is_temp:
            try:
                os.remove(pdf_path)
            except OSError:
                pass
    if not pages:
        raise ExtractionError("The document has no pages.")
    return pages


def _schema_to_template(sch):
    t = sch.get("type")
    if t == "object":
        return {k: _schema_to_template(v) for k, v in sch["properties"].items()}
    if t == "array":
        return [_schema_to_template(sch["items"])]
    return None if t == "number" else ""


def _field_guide(sch, path="", out=None):
    out = [] if out is None else out
    t = sch.get("type")
    if t == "object":
        for k, v in sch["properties"].items():
            _field_guide(v, f"{path}.{k}" if path else k, out)
    elif t == "array":
        _field_guide(sch["items"], path + "[]", out)
    else:
        out.append(f"- {path}: {sch.get('description', '')}")
    return out


EXTRACT_SYSTEM = """You are a precise document data extractor for medical and other documents.
You are given the text layer and/or page images of a document. Return ONLY valid JSON (no markdown, no commentary)
in exactly the template shape provided.
Rules:
- Use ONLY what is visible in the document. Never invent values, names, dates, units or reference ranges.
- Copy numbers, units and names exactly as printed. Use "" for a missing string, null for a missing number, [] for no rows.
- Read text inside images too (labels, measurements, annotations, stamps, handwriting if legible).
- Repeating items (tables, measurements, reports) become one array item each.
- If a value appears on several pages, report it once."""


def _merge(a, b):
    """Merge two extraction results of the same shape (page batches)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: _merge(a.get(k), b.get(k)) if k in b else a.get(k) for k in {**b, **a}}
    if isinstance(a, list) and isinstance(b, list):
        out = list(a)
        for x in b:
            if x not in out:
                out.append(x)
        return out
    return a if a not in ("", None, []) else b


def extract_with_vision(file_path, schema, on_status=lambda m: None):
    """Send the document (text + page images) to Groq and get back values in the schema's shape."""
    pages = _render_pages(file_path)
    template = json.dumps(_schema_to_template(schema), indent=2)
    guide = "\n".join(_field_guide(schema))
    text_only = not any(p["has_images"] for p in pages)

    def ask(batch, model, with_images):
        parts = [{"type": "text", "text":
                  "Extract the data from this document into the JSON template below.\n\nTEMPLATE:\n" + template +
                  "\n\nFIELD GUIDE:\n" + guide +
                  f"\n\nThis request covers pages {batch[0]['n']}-{batch[-1]['n']} of {len(pages)}."}]
        for p in batch:
            parts.append({"type": "text", "text": f"\n--- PAGE {p['n']} TEXT LAYER ---\n{p['text'] or '(none)'}"})
            if with_images:
                parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + p["jpeg_b64"]}})
        msgs = [{"role": "system", "content": EXTRACT_SYSTEM},
                {"role": "user", "content": parts if with_images else parts[0]["text"] + "".join(
                    x["text"] for x in parts[1:] if x["type"] == "text")}]
        return llm_json(msgs, model=model)

    if text_only:
        on_status(f"extracting text with {TEXT_MODEL}")
        return ask(pages, TEXT_MODEL, False)

    result = None
    batches = [pages[i:i + PAGES_PER_CALL] for i in range(0, len(pages), PAGES_PER_CALL)]
    for i, b in enumerate(batches, 1):
        on_status(f"reading pages with {VISION_MODEL} ({i}/{len(batches)})")
        part = ask(b, VISION_MODEL, True)
        result = part if result is None else _merge(result, part)
    return result

# =====================================================================
# 5. UNSILOED RESULT  ->  clean values + confidence scores
# =====================================================================
def locate(result, keys, depth=0):
    """Find the dict (result may be nested) that holds our top-level keys."""
    if isinstance(result, dict):
        if any(k in result for k in keys):
            return result
        if depth < 5:
            for v in result.values():
                found = locate(v, keys, depth + 1)
                if found is not None:
                    return found
    elif isinstance(result, list) and depth < 5:
        for v in result:
            found = locate(v, keys, depth + 1)
            if found is not None:
                return found
    return None


def unwrap(node, sch, path, scores):
    """Walk the result alongside the schema; a leaf may be a plain value or {'value':..,'score':..}."""
    t = sch.get("type")
    if t == "object":
        d = node if isinstance(node, dict) else {}
        return {k: unwrap(d.get(k), sub, f"{path}.{k}" if path else k, scores)
                for k, sub in sch["properties"].items()}
    if t == "array":
        if isinstance(node, dict) and isinstance(node.get("value"), list):
            node = node["value"]
        if not isinstance(node, list):
            return []
        return [unwrap(x, sch["items"], f"{path}[{i}]", scores) for i, x in enumerate(node)]
    if isinstance(node, dict):
        sc = node.get("score", node.get("confidence"))
        if isinstance(sc, (int, float)):
            scores[path] = float(sc)
        node = node.get("value", node.get("text", node.get("answer")))
    if isinstance(node, list):
        node = node[0] if node else None
    if node is None or (isinstance(node, str) and not node.strip()):
        return None if t == "number" else ""
    if t == "number":
        try:
            f = float(str(node).replace(",", "").strip())
            return int(f) if f.is_integer() else f
        except ValueError:
            return None
    return str(node).strip()


def normalise_date(raw):
    m = re.match(r"^\s*(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\b", raw or "")
    if not m:
        return None
    mo, d, y = int(m[1]), int(m[2]), int(m[3])
    try:
        datetime.date(y, mo, d)
    except ValueError:
        return None
    return f"{mo:02d}/{d:02d}/{y}"


def fix_dates(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and "date" in k.lower():
                obj[k] = normalise_date(v) or v
            else:
                fix_dates(v)
    elif isinstance(obj, list):
        for x in obj:
            fix_dates(x)


def list_missing(ext, sch, path=""):
    out = []
    t = sch.get("type")
    if t == "object":
        for k, sub in sch["properties"].items():
            out += list_missing((ext or {}).get(k), sub, f"{path}.{k}" if path else k)
    elif t == "array":
        if not ext:
            out.append(f"{path}[]")
        else:
            for i, x in enumerate(ext):
                out += list_missing(x, sch["items"], f"{path}[{i}]")
    elif ext in ("", None):
        out.append(path)
    return out


# =====================================================================
# 6. BUILD THE OUTPUT IN THE EXACT SHAPE OF THE PROMPT'S SCHEMA
# =====================================================================
def empty_like(tpl):
    if isinstance(tpl, dict):
        return {k: empty_like(v) for k, v in tpl.items()}
    if isinstance(tpl, list):
        return []
    if isinstance(tpl, bool):
        return tpl
    if isinstance(tpl, (int, float)):
        return None
    return ""


def assemble(tpl, ext, key, ctx):
    if is_llm_key(key, ctx):
        return empty_like(tpl)
    if isinstance(tpl, dict):
        e = ext if isinstance(ext, dict) else {}
        return {k: assemble(v, e.get(k), k, ctx) for k, v in tpl.items()}
    if isinstance(tpl, list):
        if not tpl:
            return list(ext) if isinstance(ext, list) else []
        return [assemble(tpl[0], x, None, ctx) for x in (ext if isinstance(ext, list) else [])]
    if is_const(tpl):
        return fill_placeholders(tpl, ctx["vars"]) if isinstance(tpl, str) else tpl
    if ext is None:
        return None if isinstance(tpl, (int, float)) else ""
    return ext


def _to_text(v):
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return " ".join(_to_text(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return "" if v is None else str(v)


def merge_llm(data, resp, ctx):
    """Copy ONLY the LLM-owned fields from the model's answer; extracted values are never overwritten."""
    if isinstance(data, dict) and isinstance(resp, dict):
        for k in list(data):
            if is_llm_key(k, ctx):
                if resp.get(k) is not None:
                    data[k] = _to_text(resp[k]) if isinstance(data[k], str) else resp[k]
            else:
                merge_llm(data[k], resp.get(k), ctx)
    elif isinstance(data, list) and isinstance(resp, list):
        for d, r in zip(data, resp):
            merge_llm(d, r, ctx)


# =====================================================================
# 7. LLM (gpt-oss-120b through any OpenAI-compatible endpoint)
# =====================================================================
SYSTEM_RULES = """You are a precise medical documentation assistant. Return ONLY valid JSON: no markdown, no backticks, no commentary.
SAFETY RULES (they override any length or style requirement in the task instructions):
- Use ONLY the extracted document data you are given. Never invent measurements, findings, dates, names, vessels, sides, medicines or reference ranges.
- Copy numbers and values exactly. Do not recalculate or round them.
- Summaries: describe what the document actually contains (who, when, which study, vitals, every measurement with its exact value and unit, and which parts are absent, e.g. no written findings, impression or reference ranges). Write as many sentences as the real data supports, not padding; a short factual summary is correct when the document is short.
- For a measurement row, state its name, exact value and unit, what it measures, that no reference range is printed (if so), and what it is NOT possible to conclude from the document. Do not judge normal/abnormal unless a reference range or the physician's text says so; if you add general knowledge, label it "general reference".
- Recommendations: base them only on a physician impression or findings present in the data. If none is present, say so plainly and recommend that the interpreting physician reviews the measurements in clinical context. Do not invent follow-up imaging, treatments or urgency. Use "Insufficient information in the document." only when there is truly nothing to base the field on.
- For short categorical fields (for example result, flag, modality) leave the value "" when the data does not support it.
- General medical knowledge may be mentioned only if labelled "general reference"; never present a normal range as certain and never state a definite diagnosis.
- Keep left and right sides correct."""


def call_llm(messages, json_mode=True, model=None):
    if not LLM_API_KEY:
        raise LLMError("LLM_API_KEY not found. Put LLM_API_KEY=... (and LLM_BASE_URL, LLM_MODEL) in the '.env' file.")
    payload = {"model": model or LLM_MODEL, "messages": messages, "temperature": 0.2, "max_tokens": LLM_MAX_TOKENS}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    url = LLM_BASE_URL.rstrip("/") + "/chat/completions"
    r = requests.post(url, headers=headers, json=payload, timeout=300)
    if r.status_code == 400 and json_mode:  # provider without JSON mode: retry plain
        payload.pop("response_format")
        r = requests.post(url, headers=headers, json=payload, timeout=300)
    if r.status_code != 200:
        raise LLMError(f"LLM request failed ({r.status_code}): {r.text[:300]}")
    try:
        return r.json()["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, ValueError):
        raise LLMError("Unexpected LLM response format.")


def parse_json_loose(text):
    text = re.sub(r"```(?:json)?", "", text or "").strip()
    for m in re.finditer(r"[{\[]", text):
        end, parsed = _scan_block(text, m.start())
        if parsed is not None:
            return parsed
    raise LLMError("Model did not return valid JSON.")


def llm_json(messages, tries=2, model=None):
    last = None
    for _ in range(tries):
        try:
            return parse_json_loose(call_llm(messages, model=model))
        except LLMError as e:
            last = e
    raise last


def generate_template_from_prompt(prompt):
    """Fallback when the prompt carries no JSON schema: let the LLM propose an empty template."""
    msgs = [
        {"role": "system", "content": "Return ONLY valid JSON, no markdown."},
        {"role": "user", "content":
            "Read the task below and return an EMPTY JSON template (all values \"\") listing the fields it "
            "asks for. Use snake_case keys. Fields you must write or infer (summary, diagnosis, impression, "
            "recommendation) must start with ai_. Use a list with one example object for repeating rows.\n\nTASK:\n" + prompt},
    ]
    out = llm_json(msgs)
    if not isinstance(out, (dict, list)) or not out:
        raise LLMError("Could not derive a schema from the prompt.")
    return out


def llm_fill(data, rules_text, ctx):
    fields = sorted({k for k in all_keys(ctx["tpl"]) if is_llm_key(k, ctx)})
    user = (
        "TASK INSTRUCTIONS:\n" + rules_text +
        "\n\nEXTRACTED DOCUMENT DATA (already extracted; keep every value exactly as given):\n" +
        json.dumps(data, indent=2, ensure_ascii=False) +
        "\n\nFILL ONLY THESE FIELDS (at every level where they appear): " + ", ".join(fields) +
        "\nReturn the complete JSON with the same structure, the same arrays and the same item order. "
        "Leave every other value unchanged."
        + _array_note(data, ctx))
    resp = llm_json([{"role": "system", "content": SYSTEM_RULES}, {"role": "user", "content": user}])
    merge_llm(data, _align(resp, data), ctx)
    ctx["last_response"] = resp
    return empty_llm_fields(data, ctx)


def _align(resp, data):
    """The model may wrap or unwrap the JSON differently (e.g. add 'radiology_reports'). Find the part
    of its answer that has the same keys as our data."""
    if not isinstance(data, dict):
        return resp
    keys = set(data)
    if len(keys) == 1:  # data = {"radiology_reports": [...]} but the model answered with just the item / the list
        only = next(iter(keys))
        if isinstance(data[only], list) and not (isinstance(resp, dict) and only in resp):
            if isinstance(resp, list):
                return {only: resp}
            item_keys = set(data[only][0]) if data[only] and isinstance(data[only][0], dict) else set()
            if isinstance(resp, dict) and item_keys & set(resp):
                return {only: [resp]}

    def find(x, depth):
        if isinstance(x, dict):
            if keys & set(x):
                return x
            if depth < 4:
                for v in x.values():
                    r = find(v, depth + 1)
                    if r is not None:
                        return r
        elif isinstance(x, list) and depth < 4:
            for v in x:
                r = find(v, depth + 1)
                if r is not None:
                    return r
        return None
    return find(resp, 0) or resp


def _array_note(data, ctx, path=""):
    """Tell the model how many rows each array has so it fills EVERY row."""
    notes = []
    if isinstance(data, dict):
        for k, v in data.items():
            notes.append(_array_note(v, ctx, f"{path}.{k}" if path else k))
    elif isinstance(data, list):
        if data and isinstance(data[0], dict) and any(is_llm_key(k, ctx) for k in data[0]):
            keys = [k for k in data[0] if is_llm_key(k, ctx)]
            notes.append(f"\n'{path}' has {len(data)} items: return all {len(data)}, and fill {', '.join(keys)} in EVERY item.")
        for i, v in enumerate(data):
            notes.append(_array_note(v, ctx, f"{path}[{i}]"))
    return "".join(n for n in notes if n)


def empty_llm_fields(data, ctx, path=""):
    out = []
    if isinstance(data, dict):
        for k, v in data.items():
            p = f"{path}.{k}" if path else k
            if is_llm_key(k, ctx) and v in ("", None):
                out.append(p)
            elif not is_llm_key(k, ctx):
                out += empty_llm_fields(v, ctx, p)
    elif isinstance(data, list):
        for i, v in enumerate(data):
            out += empty_llm_fields(v, ctx, f"{path}[{i}]")
    return out


# =====================================================================
# 8. MAIN PIPELINE
# =====================================================================
def make_plan(prompt, variables=None, extra_llm_fields=(), use_llm=True):
    variables = dict(variables or {})
    schema_obj, rules_text = split_prompt(prompt)
    if schema_obj is None:
        if not use_llm:
            raise ExtractionError("No JSON schema found in the prompt (and AI is off, so one cannot be generated).")
        schema_obj = generate_template_from_prompt(prompt)
        rules_text = prompt
    wrapped = not isinstance(schema_obj, dict)
    tpl = {"result": schema_obj} if wrapped else schema_obj
    rules_text = fill_placeholders(rules_text, variables)
    rules = parse_rules(rules_text, all_keys(tpl))
    ctx = {"tpl": tpl, "rules": rules, "vars": variables, "wrapped": wrapped,
           "llm_keys": detect_llm_keys(rules, extra_llm_fields)}
    props = {}
    for k, v in tpl.items():
        if is_llm_key(k, ctx) or is_const(v):
            continue
        child = build_schema(v, k, None, ctx)
        if child:
            props[k] = child
    if not props:
        raise ExtractionError("Nothing to extract: every field in the schema is generated by the AI or is a constant.")
    schema = {"type": "object", "properties": props, "additionalProperties": False}
    return ctx, schema, rules_text


def process(file_path, prompt, variables=None, use_llm=True, extra_llm_fields=(), on_status=lambda m: None):
    variables = {"title": os.path.splitext(os.path.basename(file_path))[0], "category": "", **(variables or {})}
    ctx, schema, rules_text = make_plan(prompt, variables, extra_llm_fields, use_llm)

    extractor = extract_with_unsiloed if EXTRACTOR == "unsiloed" else extract_with_vision
    raw = extractor(file_path, schema, on_status)
    located = locate(raw, list(schema["properties"])) or {}
    scores = {}
    ext = unwrap(located, schema, "", scores)
    if "MM/DD/YYYY" in rules_text.upper():
        fix_dates(ext)
    data = assemble(ctx["tpl"], ext, None, ctx)

    llm_info = {"used": False, "model": LLM_MODEL, "error": None}
    has_llm_fields = any(is_llm_key(k, ctx) for k in all_keys(ctx["tpl"]))
    if use_llm and has_llm_fields:
        on_status(f"asking {LLM_MODEL}")
        try:
            llm_info["empty_fields"] = llm_fill(data, rules_text, ctx)
            llm_info["used"] = True
            n_llm = len(llm_info["empty_fields"])
            if n_llm and "last_response" in ctx:
                llm_info["response_preview"] = json.dumps(ctx["last_response"], ensure_ascii=False)[:800]
        except LLMError as e:
            llm_info["error"] = str(e)

    return {
        "data": data["result"] if ctx["wrapped"] else data,
        "missing_fields": list_missing(ext, schema),
        "low_confidence_fields": [{"field": p, "score": round(s, 3)} for p, s in scores.items() if s < LOW_CONFIDENCE],
        "llm": llm_info,
        "needs_physician_review": llm_info["used"],
        "disclaimer": DISCLAIMER,
    }


# =====================================================================
# 9. UI + COMMAND LINE
# =====================================================================
def launch_ui():
    import gradio as gr

    def run(file_path, prompt, title, category, use_ai, progress=gr.Progress()):
        if not file_path:
            raise gr.Error("Please upload a PDF or image first.")
        if not (prompt or "").strip():
            raise gr.Error("Please paste the prompt (with its JSON schema).")
        variables = {k: v for k, v in (("title", title), ("category", category)) if v}
        try:
            out = process(file_path, prompt, variables, use_ai, on_status=lambda m: progress(0.5, desc=m))
        except (ExtractionError, LLMError) as e:
            raise gr.Error(str(e))
        note = (f"Missing fields: {len(out['missing_fields'])} · Low confidence: {len(out['low_confidence_fields'])}"
                + (f" · AI error: {out['llm']['error']}" if out["llm"]["error"] else ""))
        return note, out

    with gr.Blocks(title="Document Extractor") as demo:
        gr.Markdown("# Document Extractor\nUpload any document (PDF, JPG, PNG, TIF) and paste the prompt that contains the JSON schema.")
        with gr.Row():
            file_in = gr.File(label="Document", file_types=[".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff"], type="filepath")
            with gr.Column():
                prompt_in = gr.Textbox(label="Prompt (rules + JSON schema)", lines=14)
                with gr.Row():
                    title_in = gr.Textbox(label="title (for ${title})", scale=2)
                    cat_in = gr.Textbox(label="category (for ${category})", scale=2)
                    ai_in = gr.Checkbox(label="Use AI for summary fields", value=True)
        btn = gr.Button("Extract", variant="primary")
        note_out = gr.Markdown()
        json_out = gr.JSON(label="Result")
        gr.Markdown("AI-extracted. Verify against the original document.")
        btn.click(run, [file_in, prompt_in, title_in, cat_in, ai_in], [note_out, json_out])
    demo.queue().launch(theme=gr.themes.Soft(),
                    server_name="0.0.0.0",
                    server_port=int(os.environ.get("PORT", 7860)))


def main():
    ap = argparse.ArgumentParser(description="Extract any document using the JSON schema inside your prompt.")
    ap.add_argument("file", nargs="?", help="pdf / jpg / png / tif")
    ap.add_argument("--prompt", help="prompt text (rules + JSON schema)")
    ap.add_argument("--prompt-file", help="text file holding the prompt")
    ap.add_argument("--var", action="append", default=[], help="placeholder value, e.g. --var title=Report")
    ap.add_argument("--llm-fields", default="", help="extra field names the LLM must fill, comma separated")
    ap.add_argument("--no-ai", action="store_true", help="skip the LLM step")
    ap.add_argument("--print-plan", action="store_true", help="show the Unsiloed schema and LLM fields, call no API")
    ap.add_argument("-o", "--output", help="write JSON to this file")
    a = ap.parse_args()

    if not a.file and not a.print_plan:
        launch_ui()
        return
    prompt = a.prompt or (open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else "")
    if not prompt.strip():
        sys.exit("Give the prompt with --prompt or --prompt-file.")
    variables = dict(v.split("=", 1) for v in a.var if "=" in v)
    extra = a.llm_fields.split(",") if a.llm_fields else []
    try:
        if a.print_plan:
            ctx, schema, _ = make_plan(prompt, variables, extra, not a.no_ai)
            print("LLM fields:", sorted(k for k in all_keys(ctx["tpl"]) if is_llm_key(k, ctx)))
            print(json.dumps(schema, indent=2))
            return
        out = process(a.file, prompt, variables, not a.no_ai, extra, lambda m: print(m, file=sys.stderr))
    except (ExtractionError, LLMError) as e:
        sys.exit(f"Error: {e}")
    text = json.dumps(out, indent=2, ensure_ascii=False)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
