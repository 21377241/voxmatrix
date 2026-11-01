#!/usr/bin/env python3
"""CPU-only native-suite preflight.

Loads the catalog, checks each capability, writes a runtime suite that only
includes datasets that actually loaded, and records blocked capabilities.
Does not load Qwen3-Omni.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "VOXMATRIX_FULL_EVAL_ROOT",
    "/mnt/afs/users/wangyl/vocal_bench/work/full_eval",
)
os.environ.setdefault("MESH_FULL_EVAL_ROOT", os.environ["VOXMATRIX_FULL_EVAL_ROOT"])
os.environ.setdefault(
    "VOXMATRIX_SUBSET_MANIFEST",
    str(ROOT / "annotation" / "benchmark_subset_manifest.jsonl"),
)

from audio_evals.main import preload_dataset  # noqa: E402
from audio_evals.registry import Registry  # noqa: E402
from mesh_eval.core.subset_manifest import (  # noqa: E402
    default_subset_manifest_path,
    load_annotation_baseline,
)

MODEL_PATH = Path("/mnt/afs/models/Qwen3-Omni-30B-A3B-Instruct")
MODEL_ENV = Path("/mnt/afs/users/wangyl/VoxMatrix/envs/qwen3-omni")
if not os.environ.get("NATIVE_OUTPUT_DIR"):
    from datetime import datetime

    os.environ["NATIVE_OUTPUT_DIR"] = str(
        Path(os.environ.get("NATIVE_RUNS_ROOT") or ROOT / "outputs" / "native_runs")
        / f"{datetime.now():%Y%m%d_%H%M%S}_{os.uname().nodename}_{os.getpid()}"
    )
OUTPUT = Path(os.environ["NATIVE_OUTPUT_DIR"]).resolve()
RUNTIME_REGISTRY = OUTPUT / "registry" / "eval_task"
# NATIVE_DATA=full: clip slots read their Full index (slot_map.yaml), all slots run unlimited.
FULL_MODE = str(os.environ.get("NATIVE_DATA") or "native").strip().lower() == "full"
SLOT_MAP = ROOT / "mesh_eval" / "data" / "full" / "slot_map.yaml"
FULL_DATASET_SUFFIX = "--full"
# edge_eval tracks: audio s0|s1 ; text s0|s2 (optional normalized gold)
# S4_FILTER=keep: ASR uses s2 text after LLM KEEP filter (full_s2_s4keep)
AUDIO_TRACK = str(
    os.environ.get("EDGE_EVAL_AUDIO_TRACK")
    or os.environ.get("NATIVE_AUDIO_TRACK")
    or "s0"
).strip().lower()
TEXT_TRACK = str(
    os.environ.get("EDGE_EVAL_TEXT_TRACK")
    or os.environ.get("NATIVE_TEXT_TRACK")
    or "s0"
).strip().lower()
S4_FILTER = str(
    os.environ.get("EDGE_EVAL_S4_FILTER")
    or os.environ.get("NATIVE_S4_FILTER")
    or ""
).strip().lower()
if AUDIO_TRACK not in {"s0", "s1"}:
    raise ValueError(
        f"EDGE_EVAL_AUDIO_TRACK/NATIVE_AUDIO_TRACK must be s0 or s1, got {AUDIO_TRACK!r}"
    )
if TEXT_TRACK not in {"s0", "s2"}:
    raise ValueError(
        f"EDGE_EVAL_TEXT_TRACK/NATIVE_TEXT_TRACK must be s0 or s2, got {TEXT_TRACK!r}"
    )
if S4_FILTER not in {"", "keep"}:
    raise ValueError(
        f"EDGE_EVAL_S4_FILTER/NATIVE_S4_FILTER must be empty or keep, got {S4_FILTER!r}"
    )
if S4_FILTER == "keep" and TEXT_TRACK != "s2":
    raise ValueError("EDGE_EVAL_S4_FILTER=keep requires EDGE_EVAL_TEXT_TRACK=s2")
# s2 = post-text-norm views; s3 = basic QC filtered view (s3_qc_basic)
QC_STAGE = str(
    os.environ.get("EDGE_EVAL_QC_STAGE")
    or os.environ.get("NATIVE_QC_STAGE")
    or "s2"
).strip().lower()
if QC_STAGE not in {"s2", "s3"}:
    raise ValueError(
        f"EDGE_EVAL_QC_STAGE/NATIVE_QC_STAGE must be s2 or s3, got {QC_STAGE!r}"
    )


def _slot_map_index_key(
    audio_track: str = AUDIO_TRACK,
    text_track: str = TEXT_TRACK,
    qc_stage: str = QC_STAGE,
    s4_filter: str = S4_FILTER,
    *,
    prefer_s4keep: bool = False,
) -> str:
    """Which slot_map field the Full index uses for this track combo."""
    if qc_stage == "s3":
        return "full_s3"
    if prefer_s4keep and s4_filter == "keep" and text_track == "s2":
        return "full_s2_s4keep"
    if text_track == "s2" and audio_track == "s1":
        return "full_s1_s2"
    if text_track == "s2":
        return "full_s2"
    if audio_track == "s1":
        return "full_s1"
    return "full"


def _edge_eval_meta() -> dict:
    """Mandatory track tags for preflight / suite / score reports."""
    return {
        "audio_track": AUDIO_TRACK,
        "text_track": TEXT_TRACK,
        "qc_stage": QC_STAGE,
        "s4_filter": S4_FILTER or None,
        "slot_map_index_key": _slot_map_index_key(),
        "native_data": "full" if FULL_MODE else "native",
        "env": {
            "EDGE_EVAL_AUDIO_TRACK": AUDIO_TRACK,
            "EDGE_EVAL_TEXT_TRACK": TEXT_TRACK,
            "EDGE_EVAL_QC_STAGE": QC_STAGE,
            "EDGE_EVAL_S4_FILTER": S4_FILTER,
        },
    }


# Catalog capability may be renamed while annotation still uses the historical
# capability id (spoken_slu ← instruction_following for FSC/SLURP).
ANNOTATION_CAPABILITY_ALIASES: dict[str, tuple[str, ...]] = {
    "spoken_slu": ("spoken_slu", "instruction_following"),
}


def _audio_path(row: dict) -> str:
    input_obj = row.get("input") or {}
    return str(
        row.get("WavPath")
        or input_obj.get("audio_path")
        or input_obj.get("audio")
        or ""
    )


def _load_catalog() -> dict:
    return yaml.safe_load((HERE / "catalog.yaml").read_text())


def _slot_id(item: dict) -> str:
    return str(item.get("id") or item.get("capability") or "").strip()


def _capability_id(item: dict) -> str:
    return str(item.get("capability") or item.get("id") or "").strip()


def _slot_limit(item: dict, limit: int) -> int:
    """Round down to whole units (e.g. 4 rows = one S/M/L/XL family)."""
    step = int(item.get("limit_step") or 1)
    if step <= 1 or limit <= 0:
        return limit
    return max(step, limit - limit % step)


def _task_name(item: dict) -> str:
    return f"native-task-{_slot_id(item).replace('_', '-')}"


def _benchmark_id(item: dict) -> str:
    return f"native-{_slot_id(item).replace('_', '-')}"


def _load_slot_map() -> dict:
    return yaml.safe_load(SLOT_MAP.read_text(encoding="utf-8")) or {}


def _write_full_datasets(catalog: dict) -> tuple[dict[str, str], set[str]]:
    """Register ``<dataset>--full`` copies whose f_name is the slot's Full index.

    Returns ``(rename_map, asr_slots_skipped_without_s4keep)``.
    """
    slot_map = _load_slot_map()
    specs: dict = {}
    for path in sorted((ROOT / "mesh_eval" / "registry" / "dataset").glob("*.yaml")):
        specs.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    renamed: dict[str, str] = {}
    full_registry: dict = {}
    missing: list[str] = []
    skipped_s4: set[str] = set()
    for item in catalog["capabilities"]:
        if item.get("status") not in ("ok", "diagnostic") or item.get("suite") == "none":
            continue
        if not item.get("dataset"):
            continue
        slot_id = _slot_id(item)
        entry = slot_map.get(slot_id)
        if not entry:
            missing.append(slot_id)
            continue
        spec = specs.get(item.get("dataset"))
        if not spec:
            raise ValueError(f"{slot_id}: dataset not registered: {item.get('dataset')}")
        args = dict(spec.get("args") or {})
        if args.get("f_name") != entry["native"]:
            raise ValueError(
                f"{slot_id}: registry f_name {args.get('f_name')} != slot_map native {entry['native']}"
            )
        class_name = str(spec.get("class") or "")
        if "NativeClipDataset" not in class_name:
            raise ValueError(
                f"{slot_id}: Full Index requires NativeClipDataset, got {class_name}"
            )
        # Prefer QC stage s3 filtered view when requested.
        capability = str(item.get("capability") or "")
        if QC_STAGE == "s3":
            if not entry.get("full_s3"):
                raise ValueError(
                    f"{slot_id}: QC_STAGE=s3 but slot_map missing full_s3"
                )
            full_path = entry["full_s3"]
        elif (
            S4_FILTER == "keep"
            and TEXT_TRACK == "s2"
            and capability == "asr"
            and entry.get("full_s2_s4keep")
        ):
            full_path = entry["full_s2_s4keep"]
        elif S4_FILTER == "keep" and TEXT_TRACK == "s2" and capability == "asr":
            # ASR without LLM KEEP view cannot be scored under s4 filter.
            skipped_s4.add(slot_id)
            continue
        elif TEXT_TRACK == "s2" and AUDIO_TRACK == "s1":
            if entry.get("full_s1_s2"):
                full_path = entry["full_s1_s2"]
            else:
                raise ValueError(
                    f"{slot_id}: AUDIO_TRACK=s1 + TEXT_TRACK=s2 needs full_s1_s2 "
                    "(s2_views currently keep s0 audio; use one axis at a time)"
                )
        elif TEXT_TRACK == "s2":
            if not entry.get("full_s2"):
                raise ValueError(
                    f"{slot_id}: TEXT_TRACK=s2 but slot_map missing full_s2"
                )
            full_path = entry["full_s2"]
        elif AUDIO_TRACK == "s1":
            if not entry.get("full_s1"):
                raise ValueError(
                    f"{slot_id}: AUDIO_TRACK=s1 but slot_map missing full_s1"
                )
            full_path = entry["full_s1"]
        else:
            full_path = entry["full"]
        args["f_name"] = full_path
        name = f"{item['dataset']}{FULL_DATASET_SUFFIX}"
        full_registry[name] = {"class": spec["class"], "args": args}
        renamed[item["dataset"]] = name
    if skipped_s4:
        print(
            "[preflight] skip ASR slots without s4 KEEP view: "
            + ", ".join(sorted(skipped_s4)),
            flush=True,
        )
    if missing:
        raise ValueError(
            "NATIVE_DATA=full requires every runnable catalog slot in "
            f"slot_map.yaml; missing: {', '.join(sorted(missing))}"
        )
    _dump_yaml(OUTPUT / "registry" / "dataset" / "native_full.yaml", full_registry)
    return renamed, skipped_s4


def _write_concurrent_model(model_name: str, concurrency: int) -> str:
    """Register ``<model>--c<N>``: same args, engine and wrapper serve N requests at once."""
    specs: dict = {}
    for root in (ROOT / "mesh_eval" / "registry" / "model", HERE / "registry" / "model"):
        for path in sorted(root.rglob("*.yaml")):
            specs.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    spec = specs.get(model_name)
    if not spec or not str(spec.get("class", "")).endswith("Qwen3OmniVLLMOmni"):
        raise ValueError(f"NATIVE_CONCURRENCY needs a Qwen3OmniVLLMOmni model, got {model_name}")
    if (spec.get("args") or {}).get("speech"):
        raise ValueError(f"NATIVE_CONCURRENCY only applies to text models, got {model_name}")
    name = f"{model_name}--c{concurrency}"
    args = dict(spec.get("args") or {}, max_num_seqs=concurrency)
    _dump_yaml(
        OUTPUT / "registry" / "model" / "native_concurrency.yaml",
        {name: {"class": spec["class"], "args": args}},
    )
    return name


def _dump_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _make_task_yaml(item: dict, model_name: str) -> dict:
    args = {
        "dataset": item["dataset"],
        "prompt": item["prompt"],
        "model": item.get("model") or model_name,
        "post_process": item.get("post_process") or [],
        "evaluator": item["evaluator"],
        "agg": item["agg"],
    }
    return {"class": "audio_evals.base.EvalTaskCfg", "args": args}


def _make_suite(
    *,
    run_id: str,
    model_name: str,
    output_root: Path,
    registry_paths: list[str],
    rows: list[dict],
    limit: int,
    replicas: int = 1,
    concurrency: int = 1,
) -> dict:
    slots = replicas * concurrency
    benchmarks = []
    for item in rows:
        spec = {
            "benchmark_id": _benchmark_id(item),
            "dataset": item["dataset"],
            "task": _task_name(item),
            "prompt": item["prompt"],
            "evaluator": item["evaluator"],
            "agg": item["agg"],
            "limit": _slot_limit(item, limit),
            "evaluation_workers": 1,
        }
        if item.get("two_phase"):
            spec["two_phase"] = True
        if item.get("subset_record_id"):
            spec["subset_record_id"] = item["subset_record_id"]
        benchmarks.append(spec)
    return {
        "schema_version": "evaluation-suite-config/1.0",
        "run_id": run_id,
        "model": model_name,
        "output_root": str(output_root),
        "registry_paths": registry_paths,
        # Forced onto suite-overall / session via audio_evals.session.run_suite.
        "edge_eval": _edge_eval_meta(),
        "subset_manifest": {
            "path": str(default_subset_manifest_path()),
            "exclude_capabilities": ["meeting_summary", "todo_extraction"],
            "allow_unmatched": True,
        },
        "model_pool": {
            "use_model_pool": "on" if slots > 1 else "off",
            "replicas": replicas,
            "gpus_per_replica": 1,
            "inference_workers": slots,
            "allow_gpu_sharing": False,
            "model_ready_policy": "required" if slots > 1 else "auto",
        },
        "suite_aggregation": {
            "enabled": True,
            "report_format": "both",
            "min_slice_size": 1,
            "exclude_capabilities": ["meeting_summary", "todo_extraction"],
        },
        "benchmarks": benchmarks,
    }


def main() -> int:
    catalog = _load_catalog()
    limit = int(os.environ.get("NATIVE_LIMIT") or os.environ.get("W1_LIMIT") or catalog.get("limit") or 10)
    full_datasets: dict[str, str] = {}
    skipped_s4_slots: set[str] = set()
    if FULL_MODE:
        # NATIVE_FULL_LIMIT is only for timing probes; 0 = every row.
        limit = int(os.environ.get("NATIVE_FULL_LIMIT") or 0)
        full_datasets, skipped_s4_slots = _write_full_datasets(catalog)
    # Comma-separated capability ids, e.g. long_form_asr. Empty = all catalog slots.
    capability_filter = {
        part.strip()
        for part in str(os.environ.get("NATIVE_CAPABILITY_FILTER") or "").split(",")
        if part.strip()
    }
    # Comma-separated catalog slot ids, e.g. acoustic_scene__mmsu. Empty = all slots.
    slot_filter = {
        part.strip()
        for part in str(os.environ.get("NATIVE_SLOT_FILTER") or "").split(",")
        if part.strip()
    }
    default_model = str(
        os.environ.get("NATIVE_MODEL") or catalog["model"]
    )
    speech_model = str(
        os.environ.get("NATIVE_SPEECH_MODEL") or catalog["speech_model"]
    )
    concurrency = max(1, int(os.environ.get("NATIVE_CONCURRENCY") or 1))
    if concurrency > 1:
        default_model = _write_concurrent_model(default_model, concurrency)
    baseline = load_annotation_baseline()
    errors: list[str] = []
    edge_eval = _edge_eval_meta()
    report = {
        "catalog": str(HERE / "catalog.yaml"),
        "data_mode": "full" if FULL_MODE else "native",
        "limit": limit,
        "model": default_model,
        "concurrency": concurrency,
        "capability_filter": sorted(capability_filter),
        "slot_filter": sorted(slot_filter),
        "annotation_baseline": baseline.path,
        "annotation_baseline_sha256": baseline.sha256,
        "annotation_baseline_records": len(baseline),
        "full_eval_root": os.environ.get("VOXMATRIX_FULL_EVAL_ROOT"),
        "model_path": str(MODEL_PATH),
        "model_env": str(MODEL_ENV),
        "audio_track": edge_eval["audio_track"],
        "text_track": edge_eval["text_track"],
        "qc_stage": edge_eval["qc_stage"],
        "edge_eval": edge_eval,
        "capabilities": {},
        "runnable_main": [],
        "runnable_tts": [],
        "blocked": [],
    }

    if not MODEL_PATH.is_dir():
        errors.append(f"missing checkpoint: {MODEL_PATH}")
    if not MODEL_ENV.is_dir():
        errors.append(f"missing isolated env: {MODEL_ENV}")

    registry = Registry()
    registry.add_registry_paths(
        [
            ROOT / "mesh_eval" / "registry",
            HERE / "registry",
        ]
        + ([OUTPUT / "registry"] if FULL_MODE or concurrency > 1 else [])
    )
    for name in (default_model, speech_model):
        if name not in registry._model:
            errors.append(f"model not registered: {name}")

    runnable = {"main": [], "tts": []}
    task_registry: dict = {}
    slot_map_cache = _load_slot_map()

    for item in catalog["capabilities"]:
        if item.get("dataset") in full_datasets:
            item = dict(item, dataset=full_datasets[item["dataset"]])
        slot_id = _slot_id(item)
        cap_id = _capability_id(item)
        bench_id = str(item.get("benchmark") or "")
        entry = {
            "id": slot_id,
            "capability": cap_id,
            "benchmark": bench_id,
            "catalog_status": item.get("status"),
            "suite": item.get("suite"),
            "dataset": item.get("dataset"),
            "note": item.get("note") or item.get("reason") or "",
        }
        if capability_filter and cap_id not in capability_filter:
            continue
        if slot_filter and slot_id not in slot_filter:
            continue
        coverage = []
        for ann_cap in ANNOTATION_CAPABILITY_ALIASES.get(cap_id, (cap_id,)):
            coverage.extend(baseline.executable_records(ann_cap) if ann_cap else [])
        if bench_id:
            coverage = [
                row
                for row in coverage
                if str((row.get("benchmark") or {}).get("id") or "") == bench_id
            ]
        entry["annotation_records"] = len(coverage)
        entry["annotation_benchmarks"] = sorted(
            {row["benchmark"]["id"] for row in coverage}
        )
        if item.get("subset_record_id"):
            entry["subset_record_id"] = item["subset_record_id"]
        if item.get("suite") == "none" or item.get("status") == "blocked":
            entry["runtime_status"] = "blocked"
            entry["reason"] = item.get("reason") or "catalog blocked"
            report["blocked"].append(slot_id)
            report["capabilities"][slot_id] = entry
            continue
        if slot_id in skipped_s4_slots:
            entry.update(
                {
                    "runtime_status": "blocked",
                    "reason": (
                        "EDGE_EVAL_S4_FILTER=keep requires full_s2_s4keep "
                        "(LLM KEEP view not built yet)"
                    ),
                }
            )
            report["blocked"].append(slot_id)
            report["capabilities"][slot_id] = entry
            continue
        if not coverage:
            entry.update(
                {
                    "runtime_status": "blocked",
                    "reason": (
                        f"annotation baseline has no executable {cap_id} records"
                    ),
                }
            )
            report["blocked"].append(slot_id)
            report["capabilities"][slot_id] = entry
            continue
        if bench_id and bench_id not in entry["annotation_benchmarks"]:
            entry.update(
                {
                    "runtime_status": "blocked",
                    "reason": (
                        f"annotation baseline has no executable {cap_id}/{bench_id}"
                    ),
                }
            )
            report["blocked"].append(slot_id)
            report["capabilities"][slot_id] = entry
            continue

        dataset_name = item["dataset"]
        dataset = registry.get_dataset(dataset_name)
        if dataset is None:
            entry.update(
                {
                    "runtime_status": "blocked",
                    "reason": f"dataset not registered: {dataset_name}",
                }
            )
            report["blocked"].append(slot_id)
            report["capabilities"][slot_id] = entry
            continue

        # slot_map slots must stay on NativeClipDataset jsonl (never re-open
        # retired t4-* / external live loaders for IF / multi_turn / SLU).
        map_entry = slot_map_cache.get(slot_id)
        if map_entry is not None:
            class_name = type(dataset).__name__
            f_name = str(getattr(dataset, "f_name", "") or "")
            if FULL_MODE:
                prefer_s4 = (
                    S4_FILTER == "keep"
                    and TEXT_TRACK == "s2"
                    and str(item.get("capability") or "") == "asr"
                    and bool(map_entry.get("full_s2_s4keep"))
                )
                index_key = _slot_map_index_key(prefer_s4keep=prefer_s4)
                expect = map_entry.get(index_key) or map_entry.get("full")
                expect_label = index_key
            else:
                expect = map_entry["native"]
                expect_label = "native"
            expect_path = (
                Path(expect)
                if Path(expect).is_absolute()
                else (ROOT / expect)
            ).resolve()
            if class_name != "NativeClipDataset":
                errors.append(
                    f"{slot_id}: must use NativeClipDataset Full/Native index, got {class_name}"
                )
            elif Path(f_name).resolve() != expect_path:
                errors.append(
                    f"{slot_id}: dataset f_name {f_name} != slot_map "
                    f"{expect_label} {expect}"
                )

        for kind, key in (
            ("prompt", item["prompt"]),
            ("evaluator", item["evaluator"]),
            ("agg", item["agg"]),
        ):
            registered = getattr(registry, f"_{kind}")
            if key not in registered:
                errors.append(f"{slot_id}: {kind} not registered: {key}")

        try:
            loaded = preload_dataset(dataset, limit=_slot_limit(item, limit))
            rows = loaded.rows
        except Exception as exc:
            entry.update(
                {
                    "runtime_status": "blocked",
                    "reason": f"load failed: {type(exc).__name__}: {exc}",
                    "loaded": 0,
                }
            )
            report["blocked"].append(slot_id)
            report["capabilities"][slot_id] = entry
            continue

        missing_audio = []
        for row in rows:
            audio = _audio_path(row)
            if audio and not Path(audio).is_file():
                missing_audio.append(audio)
        entry.update(
            {
                "runtime_status": "runnable",
                "loaded": len(rows),
                "sample0_id": rows[0].get("sample_id") if rows else None,
                "sample0_audio": _audio_path(rows[0]) if rows else None,
                "missing_audio": len(missing_audio),
            }
        )
        if not rows:
            entry["runtime_status"] = "blocked"
            entry["reason"] = "loaded 0 rows"
            report["blocked"].append(slot_id)
            report["capabilities"][slot_id] = entry
            continue
        if missing_audio:
            errors.append(
                f"{slot_id}: {len(missing_audio)}/{len(rows)} audio files missing"
            )
        suite_name = item.get("suite") or "main"
        model_name = item.get("model") or (
            speech_model if suite_name == "tts" else default_model
        )
        # Catalog pins speech-output slots to the catalog speech model;
        # NATIVE_SPEECH_MODEL must still swap the model under test.
        if model_name == catalog["speech_model"]:
            model_name = speech_model
        task_registry[_task_name(item)] = _make_task_yaml(
            dict(item, model=model_name), model_name
        )
        runnable[suite_name].append(item)
        report["runnable_" + suite_name].append(slot_id)
        report["capabilities"][slot_id] = entry

    OUTPUT.mkdir(parents=True, exist_ok=True)
    RUNTIME_REGISTRY.mkdir(parents=True, exist_ok=True)
    _dump_yaml(RUNTIME_REGISTRY / "native_runtime.yaml", task_registry)

    registry_paths = [
        str(ROOT / "mesh_eval" / "registry"),
        str(HERE / "registry"),
        str(OUTPUT / "registry"),
    ]
    suite_main = OUTPUT / "suite.runtime.yaml"
    suite_tts = OUTPUT / "suite_tts.runtime.yaml"
    # Drop stale suites so a filtered preflight cannot accidentally re-run old slots.
    for stale in (suite_main, suite_tts):
        if stale.is_file():
            stale.unlink()
    suite_dir = str(os.environ.get("NATIVE_SUITE_DIR") or "main").strip() or "main"
    if runnable["main"]:
        _dump_yaml(
            suite_main,
            _make_suite(
                run_id=f"native-{suite_dir}",
                model_name=default_model,
                output_root=OUTPUT / suite_dir,
                registry_paths=registry_paths,
                rows=runnable["main"],
                limit=limit,
                replicas=int(os.environ.get("NATIVE_REPLICAS") or 1),
                concurrency=concurrency,
            ),
        )
    if runnable["tts"]:
        _dump_yaml(
            suite_tts,
            _make_suite(
                run_id="native-tts",
                model_name=speech_model,
                output_root=OUTPUT / "tts",
                registry_paths=registry_paths,
                rows=runnable["tts"],
                limit=limit,
                replicas=int(os.environ.get("NATIVE_TTS_REPLICAS") or 1),
            ),
        )

    fatal = [err for err in errors if not err.endswith("audio files missing")]
    audio_errors = [err for err in errors if err.endswith("audio files missing")]
    report["ok"] = not fatal and not audio_errors
    report["errors"] = errors
    report["runnable_count"] = len(report["runnable_main"]) + len(report["runnable_tts"])
    report["blocked_count"] = len(report["blocked"])
    out_path = OUTPUT / "preflight.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    tracks_path = OUTPUT / "edge_eval_tracks.json"
    tracks_path.write_text(
        json.dumps(edge_eval, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "ok": report["ok"],
        "runnable_count": report["runnable_count"],
        "blocked_count": report["blocked_count"],
        "runnable_main": report["runnable_main"],
        "runnable_tts": report["runnable_tts"],
        "blocked": report["blocked"],
        "errors": errors,
        "audio_track": edge_eval["audio_track"],
        "text_track": edge_eval["text_track"],
        "qc_stage": edge_eval["qc_stage"],
        "edge_eval": edge_eval,
        "output_dir": str(OUTPUT),
        "preflight": str(out_path),
        "edge_eval_tracks": str(tracks_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if fatal or audio_errors:
        print(
            f"\npreflight FAILED ({len(errors)} issues) -> {out_path}",
            file=sys.stderr,
        )
        return 1
    print(
        f"\npreflight OK runnable={report['runnable_count']} "
        f"blocked={report['blocked_count']} -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
