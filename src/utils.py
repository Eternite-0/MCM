# -*- coding: utf-8 -*-
"""通用工具函数。"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

import config

ILLEGAL_EXCEL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
SPACE_RE = re.compile(r"\s+")
DATE_RE = re.compile(
    r"(\d{4}[年\-/\.](?:0?[1-9]|1[0-2])(?:[月\-/\.](?:0?[1-9]|[12]\d|3[01])日?)?"
    r"|\d{4}\s*Q[1-4]|\d{4}年第?[一二三四1234]季度|\d{1,2}月\d{1,2}日)"
)
AMOUNT_RE = re.compile(r"((?:人民币)?\s*\d+(?:\.\d+)?\s*(?:万|亿)?\s*(?:元|万元|亿元|人民币|RMB|￥|¥)|[￥¥]\s*\d+(?:\.\d+)?)")
URL_RE = re.compile(r"(https?://\S+|www\.\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
SPACED_CHINESE_RUN_RE = re.compile(r"(?<![\u4e00-\u9fff])(?:[\u4e00-\u9fff]\s+){2,}[\u4e00-\u9fff](?![\u4e00-\u9fff])")
TRUNCATION_MARKER_RE = re.compile(r"\s*\.\.\.\[TRUNCATED\s+\d+\s+chars\]\s*", re.IGNORECASE)
LATIN_OR_NUMBER_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*|\d+(?:\.\d+)?")
SHORT_LATIN_RE = re.compile(r"[A-Za-z]{1,3}")
SHORT_LATINISH_RE = re.compile(r"[A-Za-z][A-Za-z0-9]{0,2}")
PURE_LATIN_RE = re.compile(r"[A-Za-z]+")
LATIN_DIGIT_RE = re.compile(r"(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9]+")
PURE_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
PUNCT_ONLY_RE = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)


def ensure_dirs() -> None:
    """创建工程运行所需目录。"""
    for d in [config.DATA_DIR, config.OUTPUT_DIR, config.LOG_DIR, config.CACHE_DIR, config.EXTRACTION_CACHE_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)


def get_logger(name: str = "project") -> logging.Logger:
    """获取同时写入控制台和 logs/run.log 的 logger。"""
    ensure_dirs()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    log_path = Path(config.LOG_DIR) / "run.log"

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def normalize_name_for_match(name: str) -> str:
    """去掉常见重复上传后缀，便于在 /mnt/data 中寻找附件。"""
    p = Path(str(name))
    stem = re.sub(r"\(\d+\)$", "", p.stem)
    return f"{stem}{p.suffix}".lower()


def resolve_data_path(path_like: Any, *, env_var: Optional[str] = None, must_exist: bool = False) -> Path:
    """解析数据路径。

    优先级：环境变量 > 原路径 > project/data 同名文件 > EXTRA_INPUT_DIRS 同名文件 > 近似文件名。
    该函数兼容中文路径和 ChatGPT 沙盒中带 (1) 后缀的附件名。
    """
    if env_var and os.environ.get(env_var):
        p = Path(os.environ[env_var])
        if p.exists() or not must_exist:
            return p

    p = Path(path_like)
    candidates: List[Path] = []
    candidates.append(p)
    if not p.is_absolute():
        candidates.append(config.DATA_DIR / p)
    candidates.append(config.DATA_DIR / p.name)
    for base in getattr(config, "EXTRA_INPUT_DIRS", []):
        candidates.append(Path(base) / p.name)

    for cand in candidates:
        if cand.exists():
            return cand

    target_norm = normalize_name_for_match(p.name)
    for base in [config.DATA_DIR, *getattr(config, "EXTRA_INPUT_DIRS", [])]:
        base = Path(base)
        if not base.exists() or not base.is_dir():
            continue
        try:
            for child in base.iterdir():
                if child.is_file() and normalize_name_for_match(child.name) == target_norm:
                    return child
        except OSError:
            continue

    if must_exist:
        raise FileNotFoundError(f"找不到数据文件：{path_like}")
    return p


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value)
    text = ILLEGAL_EXCEL_CHARS_RE.sub(" ", text)
    return text


def normalize_text(text: Any) -> str:
    """标准化文本，去除非法字符并压缩空白。"""
    text = safe_str(text)
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = ILLEGAL_EXCEL_CHARS_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text


def merge_spaced_chinese_ocr(text: Any) -> str:
    """合并 OCR 常见的按字加空格中文片段。

    例如将“分 地 区 居 民 消 费 价 格”还原为“分地区居民消费价格”。
    只合并至少 3 个中文单字组成的连续片段，避免误伤普通词间空格。
    """
    text = safe_str(text)
    if not getattr(config, "MERGE_SPACED_CHINESE_OCR", True):
        return normalize_text(text)

    def _compact(match: re.Match[str]) -> str:
        return re.sub(r"\s+", "", match.group(0))

    prev = None
    cur = text
    # OCR 文本可能经过多轮空白压缩后仍出现相邻可合并片段，迭代几次即可稳定。
    for _ in range(4):
        if cur == prev:
            break
        prev = cur
        cur = SPACED_CHINESE_RUN_RE.sub(_compact, cur)
    return normalize_text(cur)


def strip_truncation_marker(text: Any) -> str:
    """去除输出截断说明，避免工程标记进入建模文本。"""
    return normalize_text(TRUNCATION_MARKER_RE.sub(" ", safe_str(text)))


def is_year_token(token: Any) -> bool:
    text = safe_str(token).strip()
    return bool(re.fullmatch(r"(?:19|20)\d{2}", text))


def is_noise_keyword(value: Any) -> bool:
    """判断关键词/token 是否属于 OCR 或工程元数据噪声。"""
    text = normalize_text(value)
    if not text:
        return True
    lower = text.lower()
    artifact_tokens = {str(x).lower() for x in getattr(config, "MODEL_ARTIFACT_TOKENS", set())}
    meta_tokens = {str(x).lower() for x in getattr(config, "URL_META_TOKENS", set())}
    metadata_phrases = {normalize_text(x) for x in getattr(config, "MODEL_METADATA_PHRASES", set())}
    allow_tokens = {str(x).lower() for x in getattr(config, "LATIN_TOKEN_ALLOWLIST", set())}
    if lower in allow_tokens:
        return False
    if lower in artifact_tokens or lower in meta_tokens:
        return True
    if text in metadata_phrases:
        return True
    phrase_parts = [p for p in re.split(r"[，,；;\s]+", text) if p]
    if phrase_parts and all(p in metadata_phrases for p in phrase_parts):
        return True
    if PUNCT_ONLY_RE.fullmatch(text):
        return True
    if PURE_NUMBER_RE.fullmatch(text):
        if getattr(config, "KEEP_YEAR_NUMBER_TOKENS", True) and is_year_token(text):
            return False
        return bool(getattr(config, "DROP_STANDALONE_DECIMAL_NUMBERS", True))
    if CHINESE_CHAR_RE.search(text):
        return False

    pieces = [p for p in re.split(r"[\s_\-./]+", text) if p]
    if pieces:
        noisy_pieces = 0
        for piece in pieces:
            plower = piece.lower()
            if plower in allow_tokens:
                continue
            if plower in artifact_tokens or plower in meta_tokens:
                noisy_pieces += 1
            elif PURE_NUMBER_RE.fullmatch(piece):
                if getattr(config, "KEEP_YEAR_NUMBER_TOKENS", True) and is_year_token(piece):
                    continue
                noisy_pieces += 1
            elif getattr(config, "DROP_SHORT_LATIN_TOKENS", True) and (
                SHORT_LATIN_RE.fullmatch(piece) or SHORT_LATINISH_RE.fullmatch(piece)
            ):
                noisy_pieces += 1
            elif getattr(config, "DROP_PURE_LATIN_TOKENS", True) and (
                PURE_LATIN_RE.fullmatch(piece) or LATIN_DIGIT_RE.fullmatch(piece)
            ):
                noisy_pieces += 1
        if noisy_pieces == len(pieces):
            return True

    if getattr(config, "DROP_SHORT_LATIN_TOKENS", True) and (
        SHORT_LATIN_RE.fullmatch(text) or SHORT_LATINISH_RE.fullmatch(text)
    ):
        return True
    if getattr(config, "DROP_PURE_LATIN_TOKENS", True) and (
        PURE_LATIN_RE.fullmatch(text) or LATIN_DIGIT_RE.fullmatch(text)
    ):
        return True
    return False


def filter_informative_keywords(values: Iterable[Any]) -> List[str]:
    """保留可解释性较强的关键词，剔除 OCR/截断/URL 片段。"""
    out: List[str] = []
    for value in values:
        kw = normalize_text(value)
        if kw and not is_noise_keyword(kw) and kw not in out:
            out.append(kw)
    return out


def clean_text_for_model(text: Any) -> str:
    """清洗进入向量化模型的文本。

    保留中文业务语义和年份，删除短拉丁 OCR 乱码、截断说明、URL/文件格式片段和孤立数字。
    """
    text = strip_truncation_marker(text)
    text = merge_spaced_chinese_ocr(text)
    metadata_phrases = sorted((normalize_text(x) for x in getattr(config, "MODEL_METADATA_PHRASES", set())), key=len, reverse=True)
    for phrase in metadata_phrases:
        if phrase:
            text = text.replace(phrase, " ")

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return " " if is_noise_keyword(token) else token

    text = LATIN_OR_NUMBER_TOKEN_RE.sub(_replace, text)
    text = re.sub(r"\.{2,}", " ", text)
    return normalize_text(text)


def truncate_text(text: Any, max_chars: Optional[int] = None) -> str:
    text = safe_str(text)
    if not max_chars or max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f" ...[TRUNCATED {len(text) - max_chars} chars]"


def make_file_id(dataset_name: str, file_name: str, relative_path: str = "", index: Optional[int] = None) -> str:
    """生成稳定 file_id。优先保留 Dxxxx/Fxxxx/Nxxxx 等编号。"""
    base = Path(file_name).stem if file_name else ""
    if re.fullmatch(r"[A-Za-z]\d{3,8}", base):
        return base.upper()
    if base:
        raw = f"{dataset_name}|{relative_path}|{file_name}"
    else:
        raw = f"{dataset_name}|{relative_path}|{index}"
    h = hashlib.md5(raw.encode("utf-8", errors="ignore")).hexdigest()[:10]
    prefix = re.sub(r"[^A-Za-z0-9]", "", dataset_name.upper())[:3] or "DOC"
    return f"{prefix}_{h}"


def file_size(path_like: Any) -> int:
    try:
        return int(Path(path_like).stat().st_size)
    except Exception:
        return 0


def read_csv_smart(path_like: Any, **kwargs: Any) -> pd.DataFrame:
    path = resolve_data_path(path_like, must_exist=True)
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb18030"]
    last_err: Optional[Exception] = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except Exception as exc:  # pragma: no cover - 仅记录最后一次错误
            last_err = exc
    raise RuntimeError(f"读取 CSV 失败：{path}；最后错误：{last_err}")


def save_json(obj: Any, path_like: Any) -> None:
    path = Path(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_json(path_like: Any, default: Any = None) -> Any:
    path = Path(path_like)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sanitize_dataframe_for_excel(df: pd.DataFrame, max_cell_chars: int = 32700) -> pd.DataFrame:
    """清理非法字符并截断过长单元格。"""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            out[col] = out[col].map(lambda x: truncate_text(safe_str(x), max_cell_chars))
    return out


def save_df_csv(df: pd.DataFrame, path_like: Any) -> None:
    path = Path(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    df2 = df.copy()
    for col in df2.columns:
        if df2[col].dtype == "object":
            df2[col] = df2[col].map(lambda x: safe_str(x))
    df2.to_csv(path, index=False, encoding="utf-8-sig")


def save_excel_sheets(sheets: Dict[str, pd.DataFrame], path_like: Any) -> None:
    """将多个 DataFrame 保存到 Excel，自动清理过长文本。"""
    path = Path(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            safe_name = str(sheet_name)[:31] or "Sheet1"
            df2 = sanitize_dataframe_for_excel(df)
            df2.to_excel(writer, sheet_name=safe_name, index=False)
            worksheet = writer.sheets[safe_name]
            for idx, col in enumerate(df2.columns, start=1):
                sample_vals = [str(col)] + [safe_str(v) for v in df2[col].head(50).tolist()]
                width = min(max(len(v) for v in sample_vals) + 2, 45)
                worksheet.column_dimensions[chr(64 + idx) if idx <= 26 else worksheet.cell(1, idx).column_letter].width = width
            worksheet.freeze_panes = "A2"


def append_error(file_id: str, dataset_name: str, file_path: str, error_type: str, error_message: str) -> None:
    """写入 logs/error_log.csv。"""
    ensure_dirs()
    path = Path(config.LOG_DIR) / "error_log.csv"
    is_new = not path.exists()
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "file_id": file_id,
        "dataset_name": dataset_name,
        "file_path": file_path,
        "error_type": error_type,
        "error_message": truncate_text(error_message, 1000),
    }
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def bool_to_int(value: Any) -> int:
    return int(bool(value))


def contains_any(text: str, words: Sequence[str]) -> bool:
    text = safe_str(text)
    return any(w and w in text for w in words)


def matched_keywords(text: str, words: Sequence[str], max_items: int = 20) -> List[str]:
    text = safe_str(text)
    found: List[str] = []
    for w in words:
        if w and w in text and w not in found:
            found.append(w)
        if len(found) >= max_items:
            break
    return found


def regex_flags(text: str) -> Dict[str, Any]:
    text = safe_str(text)
    return {
        "has_date": bool(DATE_RE.search(text)),
        "has_amount": bool(AMOUNT_RE.search(text)),
        "has_url": bool(URL_RE.search(text)),
        "date_examples": "；".join(DATE_RE.findall(text)[:5]),
        "amount_examples": "；".join([m[0] if isinstance(m, tuple) else m for m in AMOUNT_RE.findall(text)[:5]]),
        "url_examples": "；".join(URL_RE.findall(text)[:5]),
    }


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """计算余弦相似度矩阵。输入会自动做 L2 归一化。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_norm[a_norm == 0] = 1.0
    b_norm[b_norm == 0] = 1.0
    return (a / a_norm) @ (b / b_norm).T


def join_nonempty(items: Iterable[Any], sep: str = "；") -> str:
    vals = [safe_str(x).strip() for x in items if safe_str(x).strip()]
    return sep.join(vals)


def parse_keywords(value: Any) -> List[str]:
    text = safe_str(value)
    if not text:
        return []
    parts = re.split(r"[，,；;\s]+", text)
    return [p for p in parts if p]


def clip01(x: Any) -> float:
    try:
        val = float(x)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, val))


def safe_read_excel_all_sheets(path_like: Any, **kwargs: Any) -> Dict[str, pd.DataFrame]:
    path = resolve_data_path(path_like, must_exist=True)
    return pd.read_excel(path, sheet_name=None, **kwargs)
