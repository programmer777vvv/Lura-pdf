from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from brain import SpoxBrain

app = FastAPI(title="Spox AI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

brain = SpoxBrain()


class AskPayload(BaseModel):
    prompt: str
    current_type: str = "sales"
    auto_execute: bool = False


class RunPayload(BaseModel):
    prompt: str = ""
    current_type: str = "sales"
    auto_execute: bool = True
    actions: Optional[List[Dict[str, Any]]] = None


@app.get("/ai/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "firestore_connected": brain.db is not None,
    }


@app.post("/ai/ask")
def ask(payload: AskPayload) -> Dict[str, Any]:
    return brain.answer_prompt(
        prompt=payload.prompt,
        current_type=payload.current_type,
        auto_execute=payload.auto_execute,
    )


@app.post("/ai/run")
def run(payload: RunPayload) -> Dict[str, Any]:
    if payload.actions:
        results = brain.execute_actions(payload.actions)
        return {"reply": f"تم تنفيذ {len(results)} إجراء.", "actions": [], "execution": results}
    return brain.answer_prompt(
        prompt=payload.prompt,
        current_type=payload.current_type,
        auto_execute=payload.auto_execute,
    )


@app.post("/ai/ocr-ask")
async def ocr_ask(
    file: UploadFile = File(...),
    message: str = Form(""),
    current_type: str = Form("sales"),
    auto_execute: str = Form("true"),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    ocr_data = brain.ocr_image_bytes(raw_bytes)
    auto_exec = auto_execute.lower() in ("1", "true", "yes")

    actions: List[Dict[str, Any]] = []
    if ocr_data["parsed_items"]:
        for entry in ocr_data["parsed_items"]:
            actions.append({
                "op": "add_sheet_row",
                "type": "missing" if current_type == "missing" else "sales",
                "item": entry["item"],
                "price": entry["price"],
            })

    execution = brain.execute_actions(actions) if (auto_exec and actions) else []

    if ocr_data["parsed_items"]:
        items_preview = "، ".join(f"{x['item']} ({x['price']})" for x in ocr_data["parsed_items"][:6])
        reply = f"تمت قراءة الفاتورة واستخراج {len(ocr_data['parsed_items'])} صنف: {items_preview}."
        if execution:
            reply += f"\nتمت إضافة {len(execution)} سطر إلى Firestore."
    else:
        reply = f"تم استخراج النص ({ocr_data['lines_count']} سطر) لكن لم يتم التقاط أسعار واضحة."

    if message.strip():
        msg_res = brain.answer_prompt(message, current_type=current_type, auto_execute=auto_exec)
        reply = f"{reply}\n{msg_res['reply']}"

    return {
        "reply": reply,
        "actions": [] if execution else actions,
        "execution": execution,
        "ocr": ocr_data,
    }