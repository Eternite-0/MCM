# -*- coding: utf-8 -*-
"""多源异构文件文本抽取。

特点：
- txt 自动尝试多种编码；
- docx 抽取段落和表格；
- pdf 优先 PyMuPDF，失败或文本过少时尝试 pdfplumber；
- xlsx/xls 读取所有 sheet 并转为文本；
- 图片 OCR 可选，无环境时标记 need_ocr=True；
- 每个文件抽取后立刻保存 cache/extracted_docs/{file_id}.json，可断点续跑。
"""
from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

import config
from src.utils import (
    append_error,
    ensure_dirs,
    file_size,
    get_logger,
    load_json,
    normalize_text,
    save_df_csv,
    save_json,
    safe_str,
    truncate_text,
)


def _read_txt(path: Path) -> Tuple[str, str]:
    last_err = None
    for enc in config.TEXT_ENCODINGS:
        try:
            return path.read_text(encoding=enc, errors="strict"), enc
        except Exception as exc:
            last_err = exc
    # 最后使用宽松模式，尽量保留可读文本。
    try:
        return path.read_text(encoding="gb18030", errors="ignore"), "gb18030-ignore"
    except Exception as exc:
        raise RuntimeError(f"txt 编码尝试失败：{last_err}; ignore 读取仍失败：{exc}")


def _read_docx(path: Path) -> str:
    try:
        from docx import Document
    except Exception as exc:
        raise RuntimeError("缺少 python-docx，请 pip install python-docx") from exc

    doc = Document(str(path))
    parts: List[str] = []

    for para in doc.paragraphs:
        text = normalize_text(para.text)
        if text:
            parts.append(text)

    for table_idx, table in enumerate(doc.tables, start=1):
        parts.append(f"[TABLE {table_idx}]")
        for row in table.rows:
            cells = [normalize_text(cell.text) for cell in row.cells]
            cells = [c for c in cells if c]
            if cells:
                parts.append(" | ".join(cells))

    # 部分文件的页眉页脚含关键标题。
    for sec_idx, section in enumerate(doc.sections, start=1):
        for para in section.header.paragraphs:
            text = normalize_text(para.text)
            if text:
                parts.append(f"[HEADER {sec_idx}] {text}")
        for para in section.footer.paragraphs:
            text = normalize_text(para.text)
            if text:
                parts.append(f"[FOOTER {sec_idx}] {text}")

    return "\n".join(parts)


def _read_pdf_pymupdf(path: Path) -> str:
    try:
        import fitz  # PyMuPDF
    except Exception as exc:
        raise RuntimeError("缺少 PyMuPDF，请 pip install pymupdf") from exc

    parts: List[str] = []
    with fitz.open(str(path)) as doc:
        n_pages = len(doc)
        max_pages = getattr(config, "MAX_PDF_PAGES", None)
        if max_pages and max_pages > 0:
            n_pages = min(n_pages, int(max_pages))
        for page_no in range(n_pages):
            page = doc.load_page(page_no)
            text = page.get_text("text") or ""
            text = normalize_text(text)
            if text:
                parts.append(f"[PAGE {page_no + 1}] {text}")
    return "\n".join(parts)


def _read_pdf_pdfplumber(path: Path) -> str:
    try:
        import pdfplumber
    except Exception as exc:
        raise RuntimeError("缺少 pdfplumber，请 pip install pdfplumber") from exc

    parts: List[str] = []
    with pdfplumber.open(str(path)) as pdf:
        pages = pdf.pages
        max_pages = getattr(config, "MAX_PDF_PAGES", None)
        if max_pages and max_pages > 0:
            pages = pages[: int(max_pages)]
        for page_no, page in enumerate(pages, start=1):
            text = page.extract_text() or ""
            text = normalize_text(text)
            if text:
                parts.append(f"[PAGE {page_no}] {text}")
    return "\n".join(parts)


def _read_pdf(path: Path) -> str:
    errors: List[str] = []
    text = ""
    try:
        text = _read_pdf_pymupdf(path)
    except Exception as exc:
        errors.append(f"PyMuPDF: {exc}")
    if len(normalize_text(text)) < 20:
        try:
            text2 = _read_pdf_pdfplumber(path)
            if len(normalize_text(text2)) > len(normalize_text(text)):
                text = text2
        except Exception as exc:
            errors.append(f"pdfplumber: {exc}")
    if not text and errors:
        raise RuntimeError("; ".join(errors))
    return text


def _read_excel(path: Path) -> str:
    try:
        sheets = pd.read_excel(path, sheet_name=None, dtype=str, nrows=getattr(config, "MAX_EXCEL_ROWS_PER_SHEET", None))
    except Exception as exc:
        # 对 .xls 文件，pandas 可能需要 xlrd；直接抛出可解释错误。
        raise RuntimeError(f"Excel 读取失败：{exc}") from exc

    parts: List[str] = []
    max_cols = getattr(config, "MAX_EXCEL_COLS_PER_SHEET", None)
    for sheet_name, df in sheets.items():
        if df is None:
            continue
        if max_cols and df.shape[1] > int(max_cols):
            df = df.iloc[:, : int(max_cols)]
        df = df.fillna("")
        parts.append(f"[SHEET {sheet_name}] rows={len(df)} cols={len(df.columns)}")
        cols = [normalize_text(c) for c in df.columns]
        if cols:
            parts.append(" | ".join(cols))
        for _, row in df.iterrows():
            vals = [normalize_text(v) for v in row.tolist()]
            vals = [v for v in vals if v]
            if vals:
                parts.append(" | ".join(vals))
    return "\n".join(parts)


def _read_image(path: Path) -> Tuple[str, bool, str]:
    if not getattr(config, "ENABLE_IMAGE_OCR", False):
        return "", True, "图片文件未启用 OCR，已标记 need_ocr=True"
    try:
        from PIL import Image
        import pytesseract
    except Exception as exc:
        return "", True, f"OCR 依赖不可用：{exc}"

    if getattr(config, "TESSERACT_CMD", ""):
        try:
            pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
        except Exception:
            pass
    try:
        text = pytesseract.image_to_string(Image.open(path), lang="chi_sim+eng")
        return text, False, ""
    except Exception as exc:
        return "", True, f"OCR 执行失败：{exc}"


def _guess_title(text: str, file_name: str = "", title_field: str = "") -> str:
    if normalize_text(title_field):
        return truncate_text(normalize_text(title_field), 120)
    for line in safe_str(text).splitlines():
        line = normalize_text(line)
        if len(line) >= 4:
            return truncate_text(line, 120)
    return Path(file_name).stem


def extract_one(row: Dict[str, Any]) -> Dict[str, Any]:
    """抽取单个文件/记录。返回包含文本和状态的字典。"""
    file_id = safe_str(row.get("file_id", ""))
    dataset_name = safe_str(row.get("dataset_name", ""))
    source_kind = safe_str(row.get("source_kind", "file"))
    file_path = safe_str(row.get("file_path", ""))
    file_name = safe_str(row.get("file_name", ""))
    file_ext = safe_str(row.get("file_ext", Path(file_name).suffix)).lower()

    result: Dict[str, Any] = {
        **{k: safe_str(v) if isinstance(v, Path) else v for k, v in row.items()},
        "extracted_text": "",
        "title_guess": "",
        "text_length": 0,
        "need_ocr": False,
        "read_status": "pending",
        "read_engine": "",
        "error_message": "",
    }

    try:
        if source_kind == "record" or file_ext == ".record":
            text = safe_str(row.get("inline_text", ""))
            result.update(
                {
                    "extracted_text": normalize_text(text),
                    "title_guess": _guess_title(text, file_name, safe_str(row.get("title_field", ""))),
                    "text_length": len(normalize_text(text)),
                    "need_ocr": False,
                    "read_status": "success" if normalize_text(text) else "empty_text",
                    "read_engine": "inline_record",
                }
            )
            return result

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在：{path}")
        if not file_ext:
            file_ext = path.suffix.lower()
            result["file_ext"] = file_ext
        if not result.get("file_size"):
            result["file_size"] = file_size(path)

        engine = ""
        need_ocr = False
        note = ""
        if file_ext == ".txt":
            text, engine = _read_txt(path)
        elif file_ext == ".docx":
            text = _read_docx(path)
            engine = "python-docx"
        elif file_ext == ".pdf":
            text = _read_pdf(path)
            engine = "PyMuPDF/pdfplumber"
        elif file_ext in {".xlsx", ".xls"}:
            text = _read_excel(path)
            engine = "pandas-openpyxl/xlrd"
        elif file_ext in {".jpg", ".jpeg", ".png"}:
            text, need_ocr, note = _read_image(path)
            engine = "pytesseract" if text else "ocr-not-run"
        else:
            result.update(
                {
                    "extracted_text": "",
                    "title_guess": Path(file_name).stem,
                    "text_length": 0,
                    "need_ocr": False,
                    "read_status": "unsupported",
                    "read_engine": "",
                    "error_message": f"未知或暂不支持的文件格式：{file_ext}",
                }
            )
            return result

        text = normalize_text(text)
        status = "success"
        error_message = note
        if need_ocr and not text:
            status = "need_ocr"
        elif not text:
            status = "empty_text"
        result.update(
            {
                "extracted_text": text,
                "title_guess": _guess_title(text, file_name, safe_str(row.get("title_field", ""))),
                "text_length": len(text),
                "need_ocr": bool(need_ocr),
                "read_status": status,
                "read_engine": engine,
                "error_message": error_message,
            }
        )
        return result
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        result.update(
            {
                "extracted_text": "",
                "title_guess": Path(file_name).stem,
                "text_length": 0,
                "need_ocr": file_ext in {".jpg", ".jpeg", ".png"},
                "read_status": "read_failed",
                "read_engine": "",
                "error_message": err,
            }
        )
        append_error(file_id, dataset_name, file_path, "extract_failed", err)
        return result


def _cache_path(file_id: str) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in file_id)
    return Path(config.EXTRACTION_CACHE_DIR) / f"{safe_id}.json"


def _prepare_output_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if "extracted_text" in df.columns:
        df["extracted_text"] = df["extracted_text"].map(lambda x: truncate_text(x, config.OUTPUT_TEXT_MAX_CHARS))
    preferred_cols = [
        "file_id",
        "dataset_name",
        "file_path",
        "file_name",
        "relative_path",
        "file_ext",
        "file_group",
        "file_size",
        "extracted_text",
        "title_guess",
        "text_length",
        "need_ocr",
        "read_status",
        "error_message",
        "read_engine",
        "record_id",
        "time_info",
        "source_kind",
    ]
    cols = [c for c in preferred_cols if c in df.columns] + [c for c in df.columns if c not in preferred_cols]
    return df[cols]


def extract_all(index_df: pd.DataFrame, force: bool = False, save_every: int = 20) -> pd.DataFrame:
    """批量抽取文本。

    每个文件处理完都会保存独立 JSON 缓存；每 save_every 个文件刷新一次 outputs/file_index.csv。
    """
    ensure_dirs()
    logger = get_logger("extract_text")
    records: List[Dict[str, Any]] = []
    total = len(index_df)
    logger.info("开始文本抽取，共 %d 个文件/记录，force=%s", total, force)

    try:
        from tqdm import tqdm
        iterator = tqdm(index_df.to_dict("records"), total=total, desc="extract")
    except Exception:
        iterator = index_df.to_dict("records")

    for i, row in enumerate(iterator, start=1):
        file_id = safe_str(row.get("file_id", f"row_{i}"))
        cpath = _cache_path(file_id)
        if cpath.exists() and not force:
            cached = load_json(cpath, default=None)
            if cached is not None:
                records.append(cached)
            else:
                result = extract_one(row)
                save_json(result, cpath)
                records.append(result)
        else:
            result = extract_one(row)
            # 每个文件处理完成后立即保存，满足断点续跑要求。
            save_json(result, cpath)
            records.append(result)

        if i % max(1, int(save_every)) == 0:
            out_df = _prepare_output_df(records)
            save_df_csv(out_df, config.FILE_INDEX_CSV)
            logger.info("已抽取 %d/%d，阶段性保存 outputs/file_index.csv", i, total)

    out_df = _prepare_output_df(records)
    save_df_csv(out_df, config.FILE_INDEX_CSV)
    logger.info("文本抽取完成：%s；成功/需OCR/失败统计：%s", config.FILE_INDEX_CSV, out_df["read_status"].value_counts(dropna=False).to_dict() if len(out_df) else {})
    return out_df


if __name__ == "__main__":
    import argparse
    from src.build_index import build_file_index

    parser = argparse.ArgumentParser(description="抽取多源异构文件文本")
    parser.add_argument("--mode", default=config.RUN_MODE_DEFAULT, choices=["sample", "full"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    idx = build_file_index(mode=args.mode, max_files=args.max_files)
    extract_all(idx, force=args.force)
