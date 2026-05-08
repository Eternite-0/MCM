# -*- coding: utf-8 -*-
"""构建统一文件索引表。"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

import config
from src.utils import ensure_dirs, file_size, get_logger, make_file_id, normalize_text, read_csv_smart, resolve_data_path, save_df_csv, safe_str


def _ensure_sample_zip_extracted(zip_path: Path, target_dir: Path, logger) -> Path:
    """sample 模式下自动解压样本 zip。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    if any(target_dir.rglob("*")):
        return target_dir
    zip_path = resolve_data_path(zip_path, must_exist=False)
    if not zip_path.exists():
        logger.warning("样本 zip 不存在：%s；将尝试直接扫描目录：%s", zip_path, target_dir)
        return target_dir
    logger.info("解压样本数据：%s -> %s", zip_path, target_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    return target_dir


def _scan_directory(dataset_name: str, base_dir: Path) -> pd.DataFrame:
    rows: List[Dict] = []
    base_dir = Path(base_dir)
    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in config.SUPPORTED_EXTS:
            # 未知格式也保留，后续抽取模块会记录 unsupported。
            pass
        try:
            rel = str(path.relative_to(base_dir))
        except Exception:
            rel = path.name
        rows.append(
            {
                "file_id": make_file_id(dataset_name, path.name, rel),
                "dataset_name": dataset_name,
                "source_kind": "file",
                "file_path": str(path),
                "file_name": path.name,
                "relative_path": rel,
                "file_ext": ext,
                "file_group": _guess_file_group(ext),
                "file_size": file_size(path),
                "record_id": "",
                "inline_text": "",
                "title_field": "",
                "time_info": "",
            }
        )
    return pd.DataFrame(rows)


def _guess_file_group(ext: str) -> str:
    ext = ext.lower()
    if ext in {".jpg", ".jpeg", ".png"}:
        return "image"
    if ext == ".txt":
        return "txt"
    if ext == ".docx":
        return "word"
    if ext == ".pdf":
        return "pdf"
    if ext in {".xlsx", ".xls"}:
        return "excel"
    if ext == ".record":
        return "record"
    return "other"


def _index_from_manifest(dataset_name: str, manifest_path: Path, base_dir: Path) -> pd.DataFrame:
    manifest_path = resolve_data_path(manifest_path, must_exist=True)
    df = read_csv_smart(manifest_path)
    rows: List[Dict] = []
    for i, row in df.iterrows():
        file_name = safe_str(row.get("file_name", "")) or Path(safe_str(row.get("relative_path", ""))).name
        relative_path = safe_str(row.get("relative_path", file_name)) or file_name
        ext = safe_str(row.get("file_ext", Path(file_name).suffix)).lower() or Path(file_name).suffix.lower()
        actual_path = Path(base_dir) / relative_path
        size = row.get("file_size_bytes", row.get("file_size", row.get("file_size_kb", 0)))
        if "file_size_kb" in df.columns and "file_size_bytes" not in df.columns:
            try:
                size = int(float(size) * 1024)
            except Exception:
                size = 0
        try:
            size = int(size)
        except Exception:
            size = 0
        if actual_path.exists():
            size = file_size(actual_path)
        rows.append(
            {
                "file_id": make_file_id(dataset_name, file_name, relative_path, int(i)),
                "dataset_name": dataset_name,
                "source_kind": "file",
                "file_path": str(actual_path),
                "file_name": file_name,
                "relative_path": relative_path,
                "file_ext": ext,
                "file_group": safe_str(row.get("file_group", _guess_file_group(ext))) or _guess_file_group(ext),
                "file_size": size,
                "record_id": "",
                "inline_text": "",
                "title_field": "",
                "time_info": "",
            }
        )
    return pd.DataFrame(rows)


def _build_file_dataset_index(dataset_name: str, mode: str, logger) -> pd.DataFrame:
    if dataset_name == "dataset1_history":
        if mode == "sample":
            base_dir = _ensure_sample_zip_extracted(resolve_data_path(config.SAMPLE_DATASET1_ZIP, must_exist=False), Path(config.SAMPLE_DATASET1_DIR), logger)
            manifest = resolve_data_path(config.DATASET1_SAMPLE_MANIFEST, must_exist=False)
        else:
            base_dir = Path(os.environ.get("DATASET1_FULL_DIR", config.DATASET1_FULL_DIR))
            manifest = resolve_data_path(config.DATASET1_MANIFEST, must_exist=False)
    elif dataset_name == "dataset2_new_files":
        if mode == "sample":
            base_dir = _ensure_sample_zip_extracted(resolve_data_path(config.SAMPLE_DATASET2_ZIP, must_exist=False), Path(config.SAMPLE_DATASET2_DIR), logger)
            manifest = resolve_data_path(config.DATASET2_SAMPLE_MANIFEST, must_exist=False)
        else:
            base_dir = Path(os.environ.get("DATASET2_FULL_DIR", config.DATASET2_FULL_DIR))
            manifest = resolve_data_path(config.DATASET2_MANIFEST, must_exist=False)
    else:
        raise ValueError(f"未知数据集：{dataset_name}")

    if manifest.exists():
        try:
            df = _index_from_manifest(dataset_name, manifest, base_dir)
            logger.info("%s 使用清单构建索引：%s，共 %d 条", dataset_name, manifest, len(df))
            return df
        except Exception as exc:
            logger.warning("读取清单失败，将改为递归扫描目录：%s；错误：%s", manifest, exc)

    if base_dir.exists():
        df = _scan_directory(dataset_name, base_dir)
        logger.info("%s 递归扫描目录：%s，共 %d 条", dataset_name, base_dir, len(df))
        return df

    logger.warning("%s 目录不存在，索引为空：%s", dataset_name, base_dir)
    return pd.DataFrame()


def _detect_column(cols: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    cols = list(cols)
    for c in candidates:
        if c in cols:
            return c
    for c in cols:
        for cand in candidates:
            if cand in c:
                return c
    return None


def _build_dataset3_index(mode: str, logger) -> pd.DataFrame:
    if mode == "sample":
        xlsx_path = resolve_data_path(config.DATASET3_SAMPLE_XLSX, must_exist=False)
        if not xlsx_path.exists():
            # 附件在沙盒里常带 (1)，或者用户只保留完整路径。
            xlsx_path = resolve_data_path(config.DATASET3_XLSX, must_exist=False)
    else:
        xlsx_path = Path(os.environ.get("DATASET3_XLSX", config.DATASET3_XLSX))
        if not xlsx_path.exists():
            xlsx_path = resolve_data_path(config.DATASET3_SAMPLE_XLSX, must_exist=False)

    if not xlsx_path.exists():
        logger.warning("数据集3 Excel 不存在，跳过：%s", xlsx_path)
        return pd.DataFrame()

    sheets = pd.read_excel(xlsx_path, sheet_name=None, dtype=str)
    rows: List[Dict] = []
    for sheet_name, df in sheets.items():
        df = df.fillna("")
        if mode == "sample" and getattr(config, "SAMPLE_DATASET3_MAX_ROWS", 0):
            df = df.head(int(config.SAMPLE_DATASET3_MAX_ROWS))
        id_col = _detect_column(df.columns, ["文件编号", "编号", "file_id", "id"])
        title_col = _detect_column(df.columns, ["标题", "题名", "名称", "title"])
        body_col = _detect_column(df.columns, ["正文片段", "正文", "内容", "文本", "片段", "body", "text"])
        time_col = _detect_column(df.columns, ["时间信息", "时间", "日期", "date", "time"])
        for idx, row in df.iterrows():
            record_id = safe_str(row.get(id_col, "")) if id_col else ""
            if not record_id:
                record_id = f"N{idx + 1:05d}"
            title_text = safe_str(row.get(title_col, "")) if title_col else ""
            body_text = safe_str(row.get(body_col, "")) if body_col else ""
            time_info = safe_str(row.get(time_col, "")) if time_col else ""
            if not body_text:
                parts = [f"{col}: {row.get(col, '')}" for col in df.columns]
                body_text = " ".join(parts)
            inline_text = normalize_text(" ".join([title_text, body_text, time_info]))
            file_name = f"{record_id}.record"
            rows.append(
                {
                    "file_id": make_file_id("dataset3_new_records", file_name, f"{sheet_name}/{idx}", int(idx)),
                    "dataset_name": "dataset3_new_records",
                    "source_kind": "record",
                    "file_path": f"{xlsx_path}#{sheet_name}!row={idx + 2}",
                    "file_name": file_name,
                    "relative_path": f"{sheet_name}!row={idx + 2}",
                    "file_ext": ".record",
                    "file_group": "record",
                    "file_size": len(inline_text.encode("utf-8", errors="ignore")),
                    "record_id": record_id,
                    "inline_text": inline_text,
                    "title_field": title_text,
                    "time_info": time_info,
                }
            )
    out = pd.DataFrame(rows)
    logger.info("dataset3_new_records 从 Excel 构建索引：%s，共 %d 条", xlsx_path, len(out))
    return out


def build_file_index(mode: str = "sample", include_dataset3: bool = True, max_files: Optional[int] = None) -> pd.DataFrame:
    """构建统一索引并保存 outputs/file_index.csv（抽取前版本）。"""
    ensure_dirs()
    logger = get_logger("build_index")
    mode = mode.lower().strip()
    if mode not in {"sample", "full"}:
        raise ValueError("mode 必须是 sample 或 full")

    parts = [
        _build_file_dataset_index("dataset1_history", mode, logger),
        _build_file_dataset_index("dataset2_new_files", mode, logger),
    ]
    if include_dataset3:
        parts.append(_build_dataset3_index(mode, logger))
    df = pd.concat([p for p in parts if p is not None and len(p) > 0], ignore_index=True) if parts else pd.DataFrame()
    if max_files is not None and max_files > 0:
        # 为调试提供全局截断。正式实验不要使用。
        df = df.head(max_files).copy()
    df = df.drop_duplicates(subset=["file_id"], keep="first").reset_index(drop=True)
    save_df_csv(df, config.OUTPUT_DIR / "raw_file_index.csv")
    logger.info("统一索引构建完成，共 %d 条，已保存 raw_file_index.csv", len(df))
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="构建文件索引")
    parser.add_argument("--mode", default=config.RUN_MODE_DEFAULT, choices=["sample", "full"])
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()
    build_file_index(mode=args.mode, max_files=args.max_files)
