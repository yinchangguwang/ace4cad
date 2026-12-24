"""Backend service for browsing, rendering, and exporting FutureCAD shards.

Reads ``data/FutureCAD/rewritten/*.parquet`` (using in-process ``pyarrow``
when installed, or automatically delegating to :mod:`app._parquet_reader` via
a discovered Python interpreter that has ``pyarrow``).

All generated preview/cache artifacts live under
``<state_dir>/cache/futurecad/<id>/``.  Nothing in ``data/FutureCAD/`` or
``results/`` is ever modified.  Exported experiment datasets are written to
``data/curated/<name>.jsonl`` (+ ``_config.json`` + ``_import_report.json``).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from cadkit.executor import execute_program
from cadkit.features import derive_constraints_from_report
from cadkit.futurecad_compat import inspect_futurecad_code, transpile_futurecad_code
from cadkit.sandbox import check_program_source
from cadkit.task_schema import CadTask

ROOT = Path(__file__).resolve().parents[1]
FUTURECAD_DIR = ROOT / "data" / "FutureCAD"
REWRITTEN_DIR = FUTURECAD_DIR / "rewritten"
CURATED_DIR = ROOT / "data" / "curated"

_HELPER_SCRIPT = Path(__file__).resolve().with_name("_parquet_reader.py")
_PARQUET_PYTHON_LOCK = threading.Lock()
_PARQUET_PYTHON: Optional[str] = None
_PARQUET_CHECKED = False

_SHARD_CACHE_LOCK = threading.Lock()
_SHARD_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_SHARD_CACHE_MAX = 3

_RENDER_SEMAPHORE = threading.Semaphore(2)
_ID_LOCKS_GUARD = threading.Lock()
_ID_LOCKS: Dict[str, threading.Lock] = {}

MODEL_FILES = frozenset(
    {"model.stl", "model.step", "program.py", "original.py", "geometry_report.json"}
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_SPLIT_ORDER = {"test": 0, "validation": 1, "train": 2}

MIN_BBOX_DIM = 1e-3
MAX_BBOX_DIM = 1e6


# ---------------------------------------------------------------------------
# validation & path safety
# ---------------------------------------------------------------------------
def _safe_id(model_id: str) -> str:
    value = str(model_id or "").strip()
    if not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"invalid model id: {model_id!r}")
    return value


def _safe_dataset_name(name: str) -> str:
    value = str(name or "").strip()
    if not _SAFE_NAME_RE.fullmatch(value):
        raise ValueError("数据集名称只能包含字母、数字、下划线和连字符（1-64 字符）")
    return value


def resolve_shard(shard: str) -> Path:
    """Resolve a relative shard path strictly inside ``REWRITTEN_DIR``."""
    raw = str(shard or "").strip().replace("\\", "/")
    if not raw:
        raise ValueError("shard is required")
    parts = [p for p in raw.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise ValueError(f"invalid shard path: {shard!r}")
    if parts[0] == "rewritten":
        rel = Path(*parts[1:])
    else:
        rel = Path(*parts)
    if not rel.name.endswith(".parquet"):
        raise ValueError(f"not a parquet shard: {shard!r}")
    base = REWRITTEN_DIR.resolve()
    target = (base / rel).resolve()
    if base not in target.parents or not target.is_file():
        raise FileNotFoundError(f"shard not found: {shard}")
    return target


def _id_lock(model_id: str) -> threading.Lock:
    with _ID_LOCKS_GUARD:
        lock = _ID_LOCKS.get(model_id)
        if lock is None:
            lock = threading.Lock()
            _ID_LOCKS[model_id] = lock
        return lock


def _sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()


def _load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Parquet backend (in-process pyarrow or helper subprocess)
# ---------------------------------------------------------------------------
def _try_import_pyarrow() -> Any:
    try:
        import pyarrow.parquet as pq  # type: ignore

        return pq
    except ImportError:
        return None


def _probe_python_has_pyarrow(py_exe: str) -> bool:
    if not py_exe:
        return False
    exe_path = Path(py_exe)
    if ("/" in py_exe or "\\" in py_exe) and not exe_path.is_file():
        return False
    try:
        proc = subprocess.run(
            [py_exe, "-c", "import pyarrow.parquet"],
            capture_output=True,
            timeout=10,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _find_parquet_python() -> str:
    global _PARQUET_PYTHON, _PARQUET_CHECKED
    with _PARQUET_PYTHON_LOCK:
        if _PARQUET_CHECKED and _PARQUET_PYTHON:
            return _PARQUET_PYTHON
        candidates: List[str] = []
        env_py = os.environ.get("FUTURECAD_PARQUET_PYTHON")
        if env_py:
            candidates.append(env_py)
        exe = Path(sys.executable).resolve()
        # e.g. E:\Anaconda\envs\cad_agent\python.exe -> E:\Anaconda\python.exe
        if len(exe.parents) >= 3:
            candidates.append(str(exe.parents[2] / "python.exe"))
            candidates.append(str(exe.parents[2] / "bin" / "python"))
        for name in ("python", "python3"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
        seen = set()
        for candidate in candidates:
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            if Path(candidate).resolve() == exe:
                continue
            if _probe_python_has_pyarrow(candidate):
                _PARQUET_PYTHON = candidate
                _PARQUET_CHECKED = True
                return candidate
        _PARQUET_CHECKED = True
        raise RuntimeError(
            "未找到安装 pyarrow 的 Python 解释器。请设置环境变量 FUTURECAD_PARQUET_PYTHON "
            "或在当前环境安装 pyarrow。"
        )


def _run_parquet_helper(mode: str, paths: Sequence[Path]) -> Any:
    py_exe = _find_parquet_python()
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [py_exe, str(_HELPER_SCRIPT), "--mode", mode, *[str(p) for p in paths]]
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:500]
        raise RuntimeError(f"parquet reader failed ({proc.returncode}): {detail}")
    return json.loads(proc.stdout)


def _read_parquet_metadata(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    if not paths:
        return []
    pq = _try_import_pyarrow()
    if pq is not None:
        out: List[Dict[str, Any]] = []
        for path in paths:
            pf = pq.ParquetFile(path)
            out.append(
                {
                    "path": str(path),
                    "num_rows": int(pf.metadata.num_rows),
                    "columns": list(pf.schema_arrow.names),
                }
            )
        return out
    return _run_parquet_helper("metadata", paths)


def _read_parquet_rows(path: Path) -> List[Dict[str, Any]]:
    pq = _try_import_pyarrow()
    if pq is not None:
        return pq.ParquetFile(path).read().to_pylist()
    return _run_parquet_helper("rows", [path])


# ---------------------------------------------------------------------------
# shard listing & LRU cache
# ---------------------------------------------------------------------------
def _split_from_name(filename: str) -> str:
    prefix = filename.split("-", 1)[0].lower()
    if prefix in _SPLIT_ORDER:
        return prefix
    return "other"


def list_shards() -> List[Dict[str, Any]]:
    """List available ``rewritten/*.parquet`` shards with row counts."""
    if not REWRITTEN_DIR.is_dir():
        return []
    files = sorted(REWRITTEN_DIR.glob("*.parquet"))
    if not files:
        return []
    meta_list = _read_parquet_metadata(files)
    meta_by_path = {str(Path(item["path"]).resolve()): item for item in meta_list}
    shards: List[Dict[str, Any]] = []
    for path in files:
        info = meta_by_path.get(str(path.resolve())) or {}
        rel = f"rewritten/{path.name}"
        shards.append(
            {
                "shard": rel,
                "name": path.name,
                "split": _split_from_name(path.name),
                "num_rows": int(info.get("num_rows", 0)),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "columns": info.get("columns") or [],
            }
        )
    shards.sort(key=lambda s: (_SPLIT_ORDER.get(s["split"], 99), s["name"]))
    return shards


def _load_shard(shard: str) -> Dict[str, Any]:
    path = resolve_shard(shard)
    canonical = f"rewritten/{path.name}"
    with _SHARD_CACHE_LOCK:
        cached = _SHARD_CACHE.get(canonical)
        if cached is not None:
            _SHARD_CACHE.move_to_end(canonical)
            return cached

    raw_rows = _read_parquet_rows(path)
    records: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    standard_count = 0
    query_count = 0
    for raw in raw_rows:
        model_id = str(raw.get("id") or "").strip()
        if not model_id:
            continue
        code = str(raw.get("code") or "")
        detail_desc = str(raw.get("detail_description") or "")
        overall_desc = str(raw.get("overall_description") or "")
        info = inspect_futurecad_code(code)
        if info["has_query"]:
            query_count += 1
        else:
            standard_count += 1
        rec = {
            "id": model_id,
            "shard": canonical,
            "code": code,
            "detail_description": detail_desc,
            "overall_description": overall_desc,
            "has_query": info["has_query"],
            "has_revolve": info["has_revolve"],
            "has_extrude_bidir": info["has_extrude_bidir"],
            "has_neg_plane": info["has_neg_plane"],
            "ops": info["ops"],
            "code_lines": info["code_lines"],
            "desc_len": len(detail_desc),
            "_search_hay": f"{model_id} {detail_desc} {overall_desc}".lower(),
        }
        records.append(rec)
        by_id[model_id] = rec

    entry = {
        "shard": canonical,
        "records": records,
        "by_id": by_id,
        "total_in_shard": len(records),
        "standard_in_shard": standard_count,
        "query_in_shard": query_count,
    }
    with _SHARD_CACHE_LOCK:
        _SHARD_CACHE[canonical] = entry
        _SHARD_CACHE.move_to_end(canonical)
        while len(_SHARD_CACHE) > _SHARD_CACHE_MAX:
            _SHARD_CACHE.popitem(last=False)
    return entry


# ---------------------------------------------------------------------------
# querying / filtering / pagination
# ---------------------------------------------------------------------------
def query_shard(
    shard: str,
    *,
    q: str = "",
    compat: str = "standard",
    op: str = "all",
    max_lines: int = 0,
    sort: str = "id",
    page: int = 1,
    page_size: int = 30,
    state_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Filter, sort, and paginate models inside one shard."""
    data = _load_shard(shard)
    search = str(q or "").strip().lower()
    compat_mode = str(compat or "standard").strip().lower()
    op_filter = str(op or "all").strip()
    try:
        max_lines_int = max(0, int(max_lines or 0))
    except (TypeError, ValueError):
        max_lines_int = 0
    try:
        page_int = max(1, int(page or 1))
    except (TypeError, ValueError):
        page_int = 1
    try:
        size_int = max(1, min(int(page_size or 30), 200))
    except (TypeError, ValueError):
        size_int = 30

    matched: List[Dict[str, Any]] = []
    for rec in data["records"]:
        if compat_mode == "standard" and rec["has_query"]:
            continue
        if compat_mode == "query_only" and not rec["has_query"]:
            continue
        if op_filter and op_filter != "all" and op_filter not in rec["ops"]:
            continue
        if max_lines_int > 0 and rec["code_lines"] > max_lines_int:
            continue
        if search and search not in rec["_search_hay"]:
            continue
        matched.append(rec)

    if sort == "code_lines_asc":
        matched.sort(key=lambda r: (r["code_lines"], r["id"]))
    elif sort == "code_lines_desc":
        matched.sort(key=lambda r: (-r["code_lines"], r["id"]))
    elif sort == "desc_len_desc":
        matched.sort(key=lambda r: (-r["desc_len"], r["id"]))
    elif sort == "random":
        matched = list(matched)
        random.Random(42).shuffle(matched)
    else:
        matched.sort(key=lambda r: r["id"])

    total = len(matched)
    total_pages = max(1, (total + size_int - 1) // size_int)
    if page_int > total_pages:
        page_int = total_pages
    start = (page_int - 1) * size_int
    slice_rows = matched[start : start + size_int]

    cache_root = (Path(state_dir) / "cache" / "futurecad") if state_dir else None
    items: List[Dict[str, Any]] = []
    for rec in slice_rows:
        rendered = False
        if cache_root is not None:
            rendered = (cache_root / rec["id"] / "model.stl").is_file()
        items.append(
            {
                "id": rec["id"],
                "shard": rec["shard"],
                "overall_description": rec["overall_description"],
                "detail_description": rec["detail_description"],
                "has_query": rec["has_query"],
                "has_revolve": rec["has_revolve"],
                "ops": rec["ops"],
                "code_lines": rec["code_lines"],
                "rendered": rendered,
            }
        )

    return {
        "shard": data["shard"],
        "page": page_int,
        "page_size": size_int,
        "total": total,
        "total_pages": total_pages,
        "total_in_shard": data["total_in_shard"],
        "standard_in_shard": data["standard_in_shard"],
        "query_in_shard": data["query_in_shard"],
        "items": items,
    }


# ---------------------------------------------------------------------------
# 3D rendering & cache
# ---------------------------------------------------------------------------
def _model_cache_dir(model_id: str, state_dir: Path) -> Path:
    return Path(state_dir) / "cache" / "futurecad" / _safe_id(model_id)


def _extract_geometry_summary(report: Dict[str, Any]) -> Dict[str, Any]:
    shape = report.get("shape") or {}
    topology = report.get("topology") or {}
    return {
        "is_valid": shape.get("is_valid"),
        "is_null": shape.get("is_null"),
        "solid_count": shape.get("solid_count"),
        "bbox_size": shape.get("bbox_size"),
        "volume": shape.get("volume"),
        "area": shape.get("area"),
        "faces": topology.get("faces"),
        "edges": topology.get("edges"),
        "cylinders": len(topology.get("cylinders") or []),
    }


def _execute_and_cache(
    rec: Dict[str, Any],
    state_dir: Path,
    *,
    allow_query_noop: bool,
    timeout_s: float = 45.0,
    build_stl: bool = True,
) -> Dict[str, Any]:
    """Transpile, execute in sandbox subprocess, optionally export STL, and cache."""
    model_id = _safe_id(rec["id"])
    code = rec["code"]
    code_hash = _sha256(code)
    cache_dir = _model_cache_dir(model_id, state_dir)
    meta_path = cache_dir / "meta.json"
    step_path = cache_dir / "model.step"
    stl_path = cache_dir / "model.stl"
    program_path = cache_dir / "program.py"
    original_path = cache_dir / "original.py"
    report_path = cache_dir / "geometry_report.json"

    with _id_lock(model_id):
        meta = _load_json(meta_path)
        cache_hit = (
            isinstance(meta, dict)
            and meta.get("code_sha256") == code_hash
            and bool(meta.get("allow_query_noop")) == bool(allow_query_noop)
        )
        if cache_hit:
            if (
                build_stl
                and meta.get("status") == "success"
                and step_path.is_file()
                and not stl_path.is_file()
            ):
                from app.pipeline import export_stl

                export_stl(step_path, stl_path)
            return {
                "meta": meta,
                "cache_dir": cache_dir,
                "transpiled_code": (
                    program_path.read_text(encoding="utf-8", errors="replace")
                    if program_path.is_file()
                    else ""
                ),
                "report": _load_json(report_path, {}) or {},
            }

        cache_dir.mkdir(parents=True, exist_ok=True)
        original_path.write_text(code, encoding="utf-8")

        # Remove stale artifacts when re-running under a different mode
        for stale in (step_path, stl_path, report_path):
            if stale.is_file():
                try:
                    stale.unlink()
                except OSError:
                    pass

        try:
            transpiled_code, warnings = transpile_futurecad_code(
                code, allow_query_noop=allow_query_noop
            )
        except Exception as exc:  # noqa: BLE001
            meta = {
                "id": model_id,
                "code_sha256": code_hash,
                "allow_query_noop": bool(allow_query_noop),
                "has_query": rec["has_query"],
                "status": "transpile_error",
                "failure_type": "transpile_error",
                "error": f"{type(exc).__name__}: {exc}",
                "warnings": [],
                "geometry": {},
            }
            meta_path.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return {
                "meta": meta,
                "cache_dir": cache_dir,
                "transpiled_code": "",
                "report": {},
            }

        program_path.write_text(transpiled_code, encoding="utf-8")
        violations = check_program_source(transpiled_code)
        if violations:
            meta = {
                "id": model_id,
                "code_sha256": code_hash,
                "allow_query_noop": bool(allow_query_noop),
                "has_query": rec["has_query"],
                "status": "policy_rejected",
                "failure_type": "policy_rejected",
                "error": "; ".join(violations[:5]),
                "warnings": warnings,
                "geometry": {},
            }
            meta_path.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return {
                "meta": meta,
                "cache_dir": cache_dir,
                "transpiled_code": transpiled_code,
                "report": {},
            }

        task = CadTask(
            task_id=f"fc-{model_id}",
            instruction=rec["detail_description"] or rec["overall_description"] or model_id,
            units="mm",
            coordinate_system={"origin": "as_built", "axes": {"x": "x", "y": "y", "z": "z"}},
            constraints={},
            output_format="step",
        )
        with _RENDER_SEMAPHORE:
            exec_res = execute_program(
                transpiled_code,
                task=task,
                workdir=cache_dir,
                timeout_s=timeout_s,
                verify_roundtrip=False,
            )

        status = exec_res.get("status") or "unknown"
        report = exec_res.get("report") or _load_json(report_path, {}) or {}
        error_msg = None
        if status != "success":
            exc = exec_res.get("exception") or {}
            if isinstance(exc, dict) and (exc.get("type") or exc.get("message") or exc.get("violations")):
                detail = exc.get("message") or "; ".join(exc.get("violations") or [])
                error_msg = f"{exc.get('type', '')}: {detail}".strip(": ")
            else:
                error_msg = str(status)

        if status == "success" and build_stl and step_path.is_file():
            from app.pipeline import export_stl

            try:
                export_stl(step_path, stl_path)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"STL export failed: {exc}")

        meta = {
            "id": model_id,
            "code_sha256": code_hash,
            "transpiled_sha256": _sha256(transpiled_code),
            "allow_query_noop": bool(allow_query_noop),
            "has_query": rec["has_query"],
            "status": status,
            "failure_type": exec_res.get("failure_type"),
            "error": error_msg,
            "warnings": warnings,
            "geometry": _extract_geometry_summary(report),
        }
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "meta": meta,
            "cache_dir": cache_dir,
            "transpiled_code": transpiled_code,
            "report": report,
        }


def render_model(
    shard: str,
    model_id: str,
    state_dir: Path,
    *,
    allow_query_noop: bool = True,
    timeout_s: float = 45.0,
) -> Dict[str, Any]:
    """Return full model detail including 3D STL URL, geometry, descriptions, and code."""
    safe_id = _safe_id(model_id)
    data = _load_shard(shard)
    rec = data["by_id"].get(safe_id)
    if rec is None:
        raise KeyError(f"model {safe_id} not found in {data['shard']}")

    res = _execute_and_cache(
        rec,
        Path(state_dir),
        allow_query_noop=allow_query_noop,
        timeout_s=timeout_s,
        build_stl=True,
    )
    meta = res["meta"]
    cache_dir: Path = res["cache_dir"]
    has_stl = (cache_dir / "model.stl").is_file()
    has_step = (cache_dir / "model.step").is_file()
    has_prog = (cache_dir / "program.py").is_file()

    return {
        "id": rec["id"],
        "shard": rec["shard"],
        "status": meta.get("status"),
        "failure_type": meta.get("failure_type"),
        "error": meta.get("error"),
        "warnings": meta.get("warnings") or [],
        "has_query": rec["has_query"],
        "ops": rec["ops"],
        "code_lines": rec["code_lines"],
        "overall_description": rec["overall_description"],
        "detail_description": rec["detail_description"],
        "original_code": rec["code"],
        "transpiled_code": res["transpiled_code"],
        "geometry": meta.get("geometry") or {},
        "stl_url": f"/api/futurecad/file?id={safe_id}&name=model.stl" if has_stl else None,
        "step_url": f"/api/futurecad/file?id={safe_id}&name=model.step" if has_step else None,
        "code_url": f"/api/futurecad/file?id={safe_id}&name=program.py" if has_prog else None,
    }


def model_file_path(model_id: str, filename: str, state_dir: Path) -> Optional[Path]:
    """Safely resolve a cached model artifact file."""
    if filename not in MODEL_FILES:
        return None
    cache_dir = _model_cache_dir(model_id, Path(state_dir)).resolve()
    target = (cache_dir / filename).resolve()
    if cache_dir not in target.parents or not target.is_file():
        return None
    return target


# ---------------------------------------------------------------------------
# dataset export
# ---------------------------------------------------------------------------
def _rel_display(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def export_dataset(
    items: Sequence[Dict[str, str]],
    *,
    name: str,
    description_level: str = "detail",
    split_mode: str = "eval_only",
    area_rel_tolerance: float = 0.01,
    skip_query: bool = True,
    id_prefix: str = "fc-",
    state_dir: Path,
    out_dir: Path = CURATED_DIR,
    progress: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """Validate and export selected FutureCAD models into ACE4CAD experiment files."""
    dataset_name = _safe_dataset_name(name)
    if description_level not in ("detail", "overall"):
        raise ValueError("description_level must be 'detail' or 'overall'")
    if split_mode not in ("eval_only", "train_val_test"):
        raise ValueError("split_mode must be 'eval_only' or 'train_val_test'")

    # Deduplicate by id preserving user selection order
    deduped: List[Tuple[str, str]] = []
    seen_ids = set()
    for entry in items or []:
        if not isinstance(entry, dict):
            continue
        mid = _safe_id(entry.get("id") or "")
        shard = str(entry.get("shard") or "").strip()
        if not shard or mid in seen_ids:
            continue
        seen_ids.add(mid)
        deduped.append((shard, mid))

    if not deduped:
        raise ValueError("请至少选择一个有效模型")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    desc_field = f"{description_level}_description"

    kept: List[Dict[str, Any]] = []
    report_rows: List[Dict[str, Any]] = []
    rejected_items: List[Dict[str, str]] = []

    total = len(deduped)
    for idx, (shard, model_id) in enumerate(deduped):
        if progress:
            progress("export", f"正在验证与推导约束 {idx + 1}/{total}：{model_id}")
        try:
            shard_data = _load_shard(shard)
            rec = shard_data["by_id"].get(model_id)
            if rec is None:
                raise KeyError(f"model {model_id} not in {shard}")
        except Exception as exc:  # noqa: BLE001
            reason = f"load_error:{exc}"
            rejected_items.append({"id": model_id, "reason": reason})
            report_rows.append({"id": model_id, "shard": shard, "status": "rejected", "reason": reason})
            continue

        if rec["has_query"] and skip_query:
            reason = "uses_cq_query_requires_brepground"
            rejected_items.append({"id": model_id, "reason": reason})
            report_rows.append({"id": model_id, "shard": shard, "status": "rejected", "reason": reason})
            continue

        instruction = (rec.get(desc_field) or "").strip()
        if not instruction:
            reason = f"missing_{desc_field}"
            rejected_items.append({"id": model_id, "reason": reason})
            report_rows.append({"id": model_id, "shard": shard, "status": "rejected", "reason": reason})
            continue

        res = _execute_and_cache(
            rec,
            Path(state_dir),
            allow_query_noop=not skip_query,
            timeout_s=60.0,
            build_stl=False,
        )
        meta = res["meta"]
        if meta.get("status") != "success":
            reason = f"execution:{meta.get('status')}:{meta.get('error') or ''}".rstrip(":")
            rejected_items.append({"id": model_id, "reason": reason})
            report_rows.append({"id": model_id, "shard": shard, "status": "rejected", "reason": reason})
            continue

        report = res["report"] or {}
        shape = report.get("shape") or {}
        if shape.get("is_null") or not shape.get("is_valid"):
            reason = "invalid_shape"
            rejected_items.append({"id": model_id, "reason": reason})
            report_rows.append({"id": model_id, "shard": shard, "status": "rejected", "reason": reason})
            continue

        bbox = shape.get("bbox_size") or []
        if len(bbox) != 3 or max(bbox) > MAX_BBOX_DIM or min(bbox) < MIN_BBOX_DIM:
            reason = f"implausible_bbox:{bbox}"
            rejected_items.append({"id": model_id, "reason": reason})
            report_rows.append({"id": model_id, "shard": shard, "status": "rejected", "reason": reason})
            continue

        derived = derive_constraints_from_report(report)
        if "area" in derived and area_rel_tolerance and float(area_rel_tolerance) > 0:
            derived["area"]["rel_tolerance"] = float(area_rel_tolerance)

        constraints: Dict[str, Any] = {
            "expected_solid_count": shape.get("solid_count", 1),
            "bbox_size": {
                "x": round(float(bbox[0]), 6),
                "y": round(float(bbox[1]), 6),
                "z": round(float(bbox[2]), 6),
            },
            "volume": {"target": round(float(shape["volume"]), 6)},
        }
        constraints.update(derived)

        transpiled = res["transpiled_code"]
        task_id = f"{id_prefix}{model_id}"
        task_record = {
            "task_id": task_id,
            "instruction": instruction,
            "units": "mm",
            "coordinate_system": {"origin": "as_built", "axes": {"x": "x", "y": "y", "z": "z"}},
            "constraints": constraints,
            "tolerances": {"length": 0.05, "volume_rel": 0.002},
            "output_format": "step",
            "metadata": {
                "family": "futurecad",
                "difficulty": "external",
                "split": "unassigned",
                "tags": ["external", "FutureCAD"],
                "source": "FutureCAD (Li et al., 2026), web-curated subset",
                "license": "CC BY 4.0",
                "futurecad_id": model_id,
                "futurecad_shard": rec["shard"],
                "description_level": description_level,
                "constraints_derived": sorted(derived),
                "reference_program_sha256": _sha256(transpiled),
                "ground_truth_method": "reference CadQuery program executed; constraints derived by cadkit.features",
                "_reference_program": transpiled,
                "_unit_note": "numbers in the description/code are used literally as mm (source says 'units'/'mm')",
            },
        }
        kept.append(task_record)
        report_rows.append(
            {
                "id": model_id,
                "task_id": task_id,
                "shard": rec["shard"],
                "status": "ok",
                "constraints": sorted(constraints),
            }
        )

    if not kept:
        raise ValueError(
            f"所选 {total} 个模型均未能通过校验（可能都包含 cq.Query 或执行失败）"
        )

    written_files: List[str] = []
    config_payload: Dict[str, Dict[str, str]] = {}

    def _write_jsonl(file_path: Path, records: List[Dict[str, Any]]) -> None:
        content = (
            "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in records)
            + "\n"
        )
        file_path.write_text(content, encoding="utf-8")
        written_files.append(_rel_display(file_path))

    primary_jsonl: Optional[Path] = None
    if split_mode == "train_val_test" and len(kept) >= 3:
        rng = random.Random(42)
        shuffled = list(kept)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(round(n * 0.6)))
        n_val = max(1, int(round(n * 0.2)))
        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
        train_rows = shuffled[:n_train]
        val_rows = shuffled[n_train : n_train + n_val]
        test_rows = shuffled[n_train + n_val :]
        for r in train_rows:
            r["metadata"]["split"] = "train"
        for r in val_rows:
            r["metadata"]["split"] = "val"
        for r in test_rows:
            r["metadata"]["split"] = "test"

        p_train = out_path / f"{dataset_name}_train.jsonl"
        p_val = out_path / f"{dataset_name}_val.jsonl"
        p_test = out_path / f"{dataset_name}_test.jsonl"
        _write_jsonl(p_train, train_rows)
        _write_jsonl(p_val, val_rows)
        _write_jsonl(p_test, test_rows)
        primary_jsonl = p_test
        config_payload = {
            dataset_name: {
                "train_data": _rel_display(p_train),
                "val_data": _rel_display(p_val),
                "test_data": _rel_display(p_test),
            }
        }
        split_counts = {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        }
    else:
        for r in kept:
            r["metadata"]["split"] = "test"
        p_test = out_path / f"{dataset_name}.jsonl"
        _write_jsonl(p_test, kept)
        primary_jsonl = p_test
        config_payload = {dataset_name: {"test_data": _rel_display(p_test)}}
        split_counts = {"test": len(kept)}

    config_path = out_path / f"{dataset_name}_config.json"
    config_path.write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    written_files.append(_rel_display(config_path))

    report_path = out_path / f"{dataset_name}_import_report.json"
    report_path.write_text(
        json.dumps(
            {
                "name": dataset_name,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "description_level": description_level,
                "split_mode": split_mode,
                "area_rel_tolerance": area_rel_tolerance,
                "skip_query": skip_query,
                "requested": total,
                "kept": len(kept),
                "rejected": len(rejected_items),
                "split_counts": split_counts,
                "per_record": report_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    written_files.append(_rel_display(report_path))

    rel_cfg = _rel_display(config_path)
    command = (
        f"E:\\Anaconda\\envs\\cad_agent\\python.exe -u -m eval.cad.run "
        f"--task_name {dataset_name} "
        f"--data_config {rel_cfg} "
        f"--mode eval_only "
        f"--llm_profile configs/llm/deepseek_flash_high_32k.json "
        f"--initial_playbook_path app/seed/playbook.txt "
        f"--playbook-mode evolved --playbook-top-k 12 --playbook-always-on 4 "
        f"--test_workers 3 "
        f"--save_path results/{dataset_name}/B4_topk/r1/eval"
    )

    return {
        "name": dataset_name,
        "requested": total,
        "kept": len(kept),
        "rejected": len(rejected_items),
        "rejected_items": rejected_items,
        "split_mode": split_mode,
        "split_counts": split_counts,
        "description_level": description_level,
        "area_rel_tolerance": area_rel_tolerance,
        "files": written_files,
        "config_path": rel_cfg,
        "jsonl_path": _rel_display(primary_jsonl) if primary_jsonl else None,
        "command": command,
    }


def list_exports(out_dir: Path = CURATED_DIR) -> List[Dict[str, Any]]:
    """List exported experiment dataset configs under ``data/curated/``."""
    target = Path(out_dir)
    if not target.is_dir():
        return []
    exports: List[Dict[str, Any]] = []
    for cfg_path in sorted(target.glob("*_config.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        cfg = _load_json(cfg_path, {})
        if not isinstance(cfg, dict):
            continue
        for task_name, splits in cfg.items():
            if not isinstance(splits, dict):
                continue
            counts: Dict[str, int] = {}
            for split_key, rel_file in splits.items():
                fp = Path(str(rel_file).replace("\\", "/"))
                if not fp.is_absolute():
                    fp = ROOT / fp
                if fp.is_file():
                    try:
                        counts[split_key] = sum(
                            1
                            for ln in fp.read_text(encoding="utf-8-sig").splitlines()
                            if ln.strip()
                        )
                    except OSError:
                        counts[split_key] = 0
            exports.append(
                {
                    "name": task_name,
                    "config_path": _rel_display(cfg_path),
                    "splits": counts,
                    "total": sum(counts.values()),
                    "mtime": datetime.fromtimestamp(
                        cfg_path.stat().st_mtime, tz=timezone.utc
                    ).isoformat(timespec="seconds"),
                }
            )
    return exports
