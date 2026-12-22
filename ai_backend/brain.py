import io
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import firebase_admin
import numpy as np
import pandas as pd
import pytesseract
from firebase_admin import credentials, firestore
from PIL import Image, ImageOps
from rapidfuzz import fuzz, process


def _init_firestore() -> Optional[firestore.Client]:
    """يهيئ firebase-admin مرة واحدة ويرجع عميل Firestore أو None لو مفيش بيانات اعتماد."""
    if not firebase_admin._apps:
        cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        project_id = os.getenv("FIREBASE_PROJECT_ID", "").strip()
        options: Dict[str, Any] = {}
        if project_id:
            options["projectId"] = project_id

        try:
            if cred_path and os.path.exists(cred_path):
                cred = credentials.Certificate(cred_path)
                firebase_admin.initialize_app(cred, options or None)
            else:
                firebase_admin.initialize_app(options=options or None)
        except Exception:
            return None

    try:
        return firestore.client()
    except Exception:
        return None


class SpoxBrain:
    def __init__(self) -> None:
        self.db = _init_firestore()
        tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip()
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    # -------------------- قراءة وتجهيز البيانات --------------------

    def fetch_sheets(self, sheet_type: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self.db:
            return []
        col = self.db.collection("sheets")
        if sheet_type in ("sales", "missing"):
            docs = col.where("type", "==", sheet_type).stream()
        else:
            docs = col.stream()
        return [d.to_dict() or {} for d in docs]

    def fetch_accounts(self) -> List[Dict[str, Any]]:
        if not self.db:
            return []
        return [d.to_dict() or {} for d in self.db.collection("accounts").stream()]

    def _rows_dataframe(self, sheets: List[Dict[str, Any]]) -> pd.DataFrame:
        records: List[Dict[str, Any]] = []
        for s in sheets:
            s_type = s.get("type", "sales")
            s_date = str(s.get("date", ""))
            for r in s.get("rows") or []:
                records.append({
                    "sheet_id": str(s.get("id", "")),
                    "type": s_type,
                    "sheet_date": s_date,
                    "row_id": str(r.get("id", "")),
                    "item": str(r.get("item", "")).strip(),
                    "price": float(r.get("price") or 0.0),
                    "day": str(r.get("day", "")),
                    "date": str(r.get("date", s_date)),
                    "time": str(r.get("time", "")),
                })
        if not records:
            return pd.DataFrame(columns=["sheet_id", "type", "sheet_date", "row_id", "item", "price", "day", "date", "time"])
        return pd.DataFrame(records)

    # -------------------- التحليل الإحصائي (pandas + numpy) --------------------

    def summarize_sheets(self, sheet_type: str = "sales") -> Dict[str, Any]:
        sheets = self.fetch_sheets(sheet_type)
        df = self._rows_dataframe(sheets)
        if df.empty:
            return {
                "sheets_count": len(sheets),
                "rows_count": 0,
                "total": 0.0,
                "mean": 0.0,
                "std": 0.0,
                "anomalies": [],
                "by_date": {},
            }

        prices = df["price"].to_numpy(dtype=float)
        mean_val = float(np.mean(prices))
        std_val = float(np.std(prices))

        anomalies: List[Dict[str, Any]] = []
        if std_val > 0:
            z_scores = np.abs((prices - mean_val) / std_val)
            outlier_idx = np.where(z_scores >= 1.8)[0]
            for i in outlier_idx:
                row = df.iloc[int(i)]
                anomalies.append({
                    "item": row["item"],
                    "price": float(row["price"]),
                    "date": row["date"],
                })

        by_date = (
            df.groupby("date", dropna=False)["price"]
            .sum()
            .sort_index(ascending=False)
            .head(5)
            .to_dict()
        )

        return {
            "sheets_count": len(sheets),
            "rows_count": int(len(df)),
            "total": float(np.sum(prices)),
            "mean": round(mean_val, 2),
            "std": round(std_val, 2),
            "anomalies": anomalies[:10],
            "by_date": {str(k): float(v) for k, v in by_date.items()},
        }

    def predict_missing(self) -> List[Dict[str, Any]]:
        sales_df = self._rows_dataframe(self.fetch_sheets("sales"))
        missing_df = self._rows_dataframe(self.fetch_sheets("missing"))
        if sales_df.empty:
            return []

        freq = sales_df.groupby("item")["price"].agg(["count", "mean"]).reset_index()
        existing_missing = set(missing_df["item"].str.lower()) if not missing_df.empty else set()

        candidates = freq[freq["count"] >= 2].sort_values("count", ascending=False)
        suggestions: List[Dict[str, Any]] = []
        for _, row in candidates.head(10).iterrows():
            name = str(row["item"])
            if name.lower() not in existing_missing:
                suggestions.append({
                    "item": name,
                    "sales_count": int(row["count"]),
                    "avg_price": round(float(row["mean"]), 2),
                })
        return suggestions

    def audit_accounts(self) -> Dict[str, Any]:
        accounts = self.fetch_accounts()
        if not accounts:
            return {"count": 0, "duplicates": [], "outliers": []}

        rows = []
        for acc in accounts:
            rows.append({
                "id": str(acc.get("id", "")),
                "name": str(acc.get("name", acc.get("title", ""))).strip(),
                "amount": float(acc.get("amount", acc.get("balance", acc.get("total", 0))) or 0.0),
            })
        df = pd.DataFrame(rows)
        dupes = df[df.duplicated(subset=["name"], keep=False)]["name"].unique().tolist()

        amounts = df["amount"].to_numpy(dtype=float)
        mean_a = float(np.mean(amounts))
        std_a = float(np.std(amounts))
        outliers = []
        if std_a > 0:
            mask = np.abs((amounts - mean_a) / std_a) >= 1.8
            outliers = df[mask].to_dict(orient="records")

        return {
            "count": int(len(df)),
            "total": float(np.sum(amounts)),
            "duplicates": [d for d in dupes if d],
            "outliers": outliers[:10],
        }

    # -------------------- مطابقة الأسماء (rapidfuzz) --------------------

    def match_item_name(self, query_name: str, choices: List[str]) -> Tuple[Optional[str], float]:
        if not query_name or not choices:
            return None, 0.0
        best = process.extractOne(query_name, choices, scorer=fuzz.WRatio)
        if not best:
            return None, 0.0
        return str(best[0]), float(best[1])

    # -------------------- معالجة الصور والـ OCR (PIL + OpenCV + pytesseract) --------------------

    def ocr_image_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")

        # ضبط الحجم لو الصورة كبيرة جداً لتسريع المعالجة
        max_w = 1800
        if pil_img.width > max_w:
            ratio = max_w / float(pil_img.width)
            pil_img = pil_img.resize((max_w, int(pil_img.height * ratio)), Image.Resampling.LANCZOS)

        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
        cv_img = cv2.bilateralFilter(cv_img, 7, 50, 50)
        thresh = cv2.adaptiveThreshold(
            cv_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
        )

        # قص الهوامش البيضاء المحيطة لو وجدت
        coords = cv2.findNonZero(255 - thresh)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            if w > 50 and h > 50:
                pad = 12
                y0 = max(0, y - pad)
                x0 = max(0, x - pad)
                y1 = min(thresh.shape[0], y + h + pad)
                x1 = min(thresh.shape[1], x + w + pad)
                thresh = thresh[y0:y1, x0:x1]

        text = pytesseract.image_to_string(thresh, lang="ara+eng", config="--psm 6")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        parsed_items: List[Dict[str, Any]] = []
        price_pattern = re.compile(r"([0-9]+(?:\.[0-9]{1,2})?)\s*$")
        for ln in lines:
            m = price_pattern.search(ln)
            if m:
                price = float(m.group(1))
                name = price_pattern.sub("", ln).strip(" -:|،")
                if name:
                    parsed_items.append({"item": name, "price": price})

        return {
            "raw_text": text.strip(),
            "lines_count": len(lines),
            "parsed_items": parsed_items,
        }

    # -------------------- تخطيط وتنفيذ الأوامر --------------------

    def build_actions_from_prompt(self, prompt: str, current_type: str = "sales") -> List[Dict[str, Any]]:
        p = prompt.strip()
        actions: List[Dict[str, Any]] = []

        add_match = re.search(r"(?:ضيف|سجل|اضف)\s+(.+?)\s+(?:ب|بسعر)\s*([0-9]+(?:\.[0-9]{1,2})?)", p)
        if add_match:
            item_name = add_match.group(1).strip()
            price = float(add_match.group(2))
            target_type = "missing" if "ناقص" in p else current_type
            actions.append({
                "op": "add_sheet_row",
                "type": target_type,
                "item": item_name,
                "price": price,
            })
        return actions

    def execute_actions(self, actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if not self.db:
            return [{"ok": False, "reason": "Firestore غير مهيأ على السيرفر"}]

        for act in actions:
            if act.get("op") == "add_sheet_row":
                sheet_type = "missing" if act.get("type") == "missing" else "sales"
                sheets = self.fetch_sheets(sheet_type)
                sheets.sort(key=lambda s: int(s.get("createdAt") or s.get("id") or 0), reverse=True)

                now_ms = int(time.time() * 1000)
                new_row = {
                    "id": str(now_ms),
                    "item": str(act.get("item", "")).strip(),
                    "price": float(act.get("price") or 0.0),
                    "day": "",
                    "date": time.strftime("%Y-%m-%d"),
                    "time": time.strftime("%H:%M:%S"),
                }

                if sheets:
                    target = sheets[0]
                    sheet_id = str(target.get("id"))
                    rows = list(target.get("rows") or [])
                    rows.append(new_row)
                    self.db.collection("sheets").document(sheet_id).set(
                        {**target, "rows": rows, "updatedAt": now_ms},
                        merge=True,
                    )
                    results.append({"ok": True, "sheet_id": sheet_id, "added": new_row})
                else:
                    sheet_id = str(now_ms)
                    doc_data = {
                        "id": sheet_id,
                        "createdAt": now_ms,
                        "updatedAt": now_ms,
                        "type": sheet_type,
                        "day": "",
                        "date": time.strftime("%Y-%m-%d"),
                        "time": time.strftime("%H:%M:%S"),
                        "rows": [new_row],
                    }
                    self.db.collection("sheets").document(sheet_id).set(doc_data)
                    results.append({"ok": True, "sheet_id": sheet_id, "added": new_row})
        return results

    def answer_prompt(self, prompt: str, current_type: str = "sales", auto_execute: bool = True) -> Dict[str, Any]:
        p = prompt.strip()
        actions = self.build_actions_from_prompt(p, current_type=current_type)
        exec_results: List[Dict[str, Any]] = []

        if auto_execute and actions:
            exec_results = self.execute_actions(actions)

        if "حساب" in p or "راجع" in p:
            audit = self.audit_accounts()
            reply = (
                f"مراجعة الحساب: عدد الأوراق {audit['count']}، الإجمالي {audit.get('total', 0)}، "
                f"التكرارات: {', '.join(audit['duplicates']) or 'لا يوجد'}، "
                f"الفروق الشاذة: {len(audit['outliers'])}."
            )
            return {"reply": reply, "actions": [] if exec_results else actions, "execution": exec_results, "data": audit}

        if "ناقص" in p or "نواقص" in p or "توقع" in p:
            suggestions = self.predict_missing()
            if suggestions:
                names = "، ".join(f"{s['item']} ({s['sales_count']} مرات)" for s in suggestions[:5])
                reply = f"أكثر الأصناف المرشحة للنواقص بناءً على سجل المبيعات: {names}."
            else:
                reply = "لا توجد بيانات كافية في المبيعات لتوقع النواقص حالياً."
            return {"reply": reply, "actions": [] if exec_results else actions, "execution": exec_results, "data": suggestions}

        summary = self.summarize_sheets("missing" if current_type == "missing" else "sales")
        reply = (
            f"ملخص ({'الناقص' if current_type == 'missing' else 'المبيعات'}): "
            f"{summary['sheets_count']} ورقة، {summary['rows_count']} سطر، "
            f"الإجمالي {summary['total']}، المتوسط {summary['mean']}."
        )
        if exec_results:
            reply += f"\nتم تنفيذ {len(exec_results)} أمر على Firestore."

        return {"reply": reply, "actions": [] if exec_results else actions, "execution": exec_results, "data": summary}