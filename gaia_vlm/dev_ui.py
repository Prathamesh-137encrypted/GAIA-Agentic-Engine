"""Optional local development HTML UI & manual testing server (non-production)."""

from __future__ import annotations

import base64
import io
import json
import re
import time
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel

from gaia.config import Settings
from gaia.services.vision_diagnosis import ImageValidationError, VisionDiagnosisService
from gaia_vlm.maharashtra_schema import list_crops


class ChatCompletionRequest(BaseModel):
    model: str = "gaia-qwen3-vl-2b-plant"
    messages: list[dict[str, Any]]
    crop_hint: str | None = None
    max_tokens: int = 360


def _extract_image_and_crop_from_messages(
    messages: list[dict[str, Any]], explicit_crop: str | None = None
) -> tuple[Image.Image, str | None]:
    img: Image.Image | None = None
    crop = explicit_crop
    for msg in reversed(messages):
        content = msg.get("content")
        if isinstance(content, str) and crop is None:
            m = re.search(r"crop(?:_hint)?\s*[:=]\s*([A-Za-z ()/]+)", content, flags=re.IGNORECASE)
            if m:
                crop = m.group(1).strip()
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "text" and crop is None:
                m = re.search(r"crop(?:_hint)?\s*[:=]\s*([A-Za-z ()/]+)", item.get("text", ""), flags=re.IGNORECASE)
                if m:
                    crop = m.group(1).strip()
            if item.get("type") == "image_url" and img is None:
                url = item.get("image_url", {}).get("url", "")
                if url.startswith("data:image") and "," in url:
                    raw = base64.b64decode(url.split(",", 1)[1])
                    img = Image.open(io.BytesIO(raw))
    if img is None:
        raise HTTPException(status_code=400, detail="No base64 data:image URL found in messages")
    return img, crop


def _build_index_html() -> str:
    crop_options = "\n".join(f'          <option value="{c}">{c}</option>' for c in list_crops())
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>GAIA Dev UI — Local Vision Pipeline Check</title>
  <style>
    body {{ margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:#f5f7f4; color:#1b261d; }}
    .wrap {{ max-width: 820px; margin: 28px auto; padding: 0 16px; }}
    .card {{ background:#fff; border:1px solid #dce4dc; border-radius:14px; padding:24px; }}
    select {{ padding:8px 12px; border:1px solid #dce4dc; border-radius:8px; }}
    .btn {{ background:#2d7a46; color:#fff; border:none; border-radius:8px; padding:10px 20px; cursor:pointer; margin-top:12px; }}
    pre {{ background:#161c17; color:#e6f2e8; padding:12px; border-radius:8px; overflow:auto; font-size:.82rem; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h2>GAIA Local Development Vision UI (Non-Production)</h2>
      <p>Tests the hybrid ConvNeXt-Tiny + Qwen3-VL model directly via <code>POST /diagnose</code>.</p>
      <label for="cropSelect"><strong>Crop (optional):</strong></label>
      <select id="cropSelect">
        <option value="">Auto-detect</option>
{crop_options}
      </select>
      <div style="margin-top:12px;"><input id="fileInput" type="file" accept="image/*" /></div>
      <button class="btn" id="runBtn">Diagnose Leaf</button>
      <pre id="out" style="display:none;margin-top:14px;"></pre>
    </div>
  </div>
<script>
document.getElementById('runBtn').addEventListener('click', async () => {{
  const f = document.getElementById('fileInput').files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('file', f);
  const c = document.getElementById('cropSelect').value;
  if (c) fd.append('crop_hint', c);
  const res = await fetch('/diagnose', {{ method: 'POST', body: fd }});
  const out = document.getElementById('out');
  out.textContent = JSON.stringify(await res.json(), null, 2);
  out.style.display = 'block';
}});
</script>
</body>
</html>"""


def create_dev_app(vision_service: VisionDiagnosisService | None = None) -> FastAPI:
    """Create optional standalone development HTML UI application."""
    vis = vision_service or VisionDiagnosisService(settings=Settings())
    dev_app = FastAPI(title="GAIA Development Vision UI (Optional)", version="2.0.0-dev")

    @dev_app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _build_index_html()

    @dev_app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "mode": "dev_ui"}

    @dev_app.get("/crops")
    def crops() -> dict[str, list[str]]:
        return {"crops": list_crops()}

    @dev_app.post("/diagnose")
    async def diagnose_upload(
        file: UploadFile = File(...),
        crop_hint: str | None = Form(default=None),
    ) -> dict[str, Any]:
        raw = await file.read()
        try:
            exec_res = await vis.diagnose_image_async(raw, crop_hint=crop_hint)
        except ImageValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        d = exec_res.diagnosis.model_dump()
        return {
            "raw_observations": d["raw_observations"],
            "plant": d["plant"],
            "health_status": d["health_status"],
            "condition": d["condition"],
            "possible_diagnosis": d["possible_diagnosis"],
            "issue_categories": d["issue_categories"],
            "visible_evidence": d["visible_evidence"],
            "assumptions": d["assumptions"],
            "differential": d["differential"],
            "image_quality": d["image_quality"],
            "is_confused": d["is_confused"],
            "confidence": d["confidence"],
            "confidence_caveat": d["confidence_caveat"],
            "top_candidates": [
                {k: v for k, v in c.items() if k != "score_type"} for c in d["top_candidates"]
            ],
            "uncertainty_reason": d["uncertainty_reason"],
            "recommended_capture": d["recommended_capture"],
            "quality_metrics": d["quality_metrics"],
        }

    @dev_app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
        img, crop_hint = _extract_image_and_crop_from_messages(req.messages, req.crop_hint)
        try:
            exec_res = await vis.diagnose_image_async(img, crop_hint=crop_hint, max_new_tokens=req.max_tokens)
        except ImageValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return {
            "id": f"chatcmpl-gaia-dev-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": exec_res.diagnosis.model_dump_json(),
                    },
                    "finish_reason": "stop",
                }
            ],
        }

    return dev_app


if __name__ == "__main__":
    uvicorn.run(create_dev_app(), host="127.0.0.1", port=8011)
