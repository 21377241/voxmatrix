#!/usr/bin/env python3
"""Judge text-only multi-turn dialogue preds with VoxMatrix official protocols.

Joins Omni / edge_eval pred jsonl to full-index ``reference_obj``, routes via
``resolve_dialogue_protocol(..., answer_type=text)``, and scores with
``MultiTurnDialogueEvaluator``. Intended to run right after SUT inference so a
separate judge job is not required.

Usage (GPU node, after SUT released the GPU)::

  cd /mnt/afs/wangyl/VoxMatrix-clean
  python scripts/judge_dialogue_preds.py \\
    --preds /path/to/shard_0043.jsonl \\
    --out /path/to/judge/shard_0043.jsonl
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mesh_eval.evaluator.dialogue import (  # noqa: E402
    MultiTurnDialogueEvaluator,
    resolve_dialogue_protocol,
)

DEFAULT_REF_DIR = ROOT / "mesh_eval" / "data" / "full" / "multi_turn_dialogue"
PRIMARY_METRICS = {
    "vocalbench_multi_round": "multi_round_acc",
    "voicebench_mtbench": "mtbench_score",
    "audioagentbench": "turn_pass",
    "mtalk_text_rubric": "rubric_score",
    "mtalk_rubric": "rubric_score",
}


def _load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    for row in _load_jsonl(path):
        uid = row.get("unit_id") or row.get("sample_id")
        if uid and row.get("judge_ok") is not False and row.get("status") != "error":
            # resume only completed judge attempts (including not_evaluated)
            if "status" in row or "judge_protocol" in row:
                done.add(str(uid))
    return done


def load_reference_index(ref_dir: Path) -> Dict[Tuple[str, str], dict]:
    index: Dict[Tuple[str, str], dict] = {}
    paths = sorted(ref_dir.glob("multi_turn_dialogue_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"no multi_turn_dialogue_*.jsonl under {ref_dir}")
    for path in paths:
        for row in _load_jsonl(path):
            ds = str(row.get("dataset") or row.get("dataset_id") or "")
            sid = str(row.get("sample_id") or "")
            if ds and sid:
                index[(ds, sid)] = row
    return index


def _user_turns_from_ref(ref: Mapping[str, Any]) -> List[str]:
    turns = ref.get("user_turns") or ref.get("turns") or []
    out: List[str] = []
    for item in turns:
        if isinstance(item, Mapping):
            if item.get("role") and item.get("role") != "user":
                continue
            out.append(str(item.get("content") or item.get("value") or ""))
        else:
            out.append(str(item))
    return [t for t in out if t.strip()]


def build_reference(record: Mapping[str, Any], protocol: str) -> Dict[str, Any]:
    ref = dict(record.get("reference_obj") or {})
    lang = (
        ref.get("language")
        or record.get("language")
        or (record.get("metadata") or {}).get("language")
        or "en"
    )
    ref.setdefault("language", lang)
    if protocol == "mtalk_text_rubric":
        ref["user_turns"] = _user_turns_from_ref(ref)
        # drop audio fields so the text path never accidentally looks for wavs
        ref.pop("user_audio", None)
    elif protocol == "vocalbench_multi_round":
        ref.setdefault("language", "zh" if "zh" in str(record.get("dataset") or "") else "en")
    return ref


def dialogue_preds(rows: Iterable[Mapping[str, Any]]) -> List[dict]:
    out: List[dict] = []
    for row in rows:
        task = str(row.get("task") or "").lower()
        if task and task not in {"dialogue", "multi_turn_dialogue"}:
            continue
        if row.get("ok") is False:
            continue
        pred = row.get("pred")
        if pred is None or (isinstance(pred, str) and not pred.strip()):
            continue
        ds = str(row.get("dataset") or "")
        sid = str(row.get("sample_id") or "")
        if not ds or not sid:
            continue
        out.append(dict(row))
    return out


def primary_score(protocol: str, score: Mapping[str, Any]) -> Optional[float]:
    key = PRIMARY_METRICS.get(protocol)
    if not key:
        return None
    val = score.get(key)
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _default_workers() -> int:
    raw = os.environ.get("OMNI25_DIALOGUE_JUDGE_WORKERS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    # Prefer multi-job sharding for parallelism; in-process engine conc is opt-in.
    return 1


def _judge_one(
    row: Mapping[str, Any],
    *,
    answer_type: str,
    dry_run: bool,
    index: Mapping[Tuple[str, str], dict],
    evaluators: Dict[str, MultiTurnDialogueEvaluator],
    eval_lock: threading.Lock,
) -> Dict[str, Any]:
    ds = str(row["dataset"])
    sid = str(row["sample_id"])
    uid = str(row.get("unit_id") or f"{ds}:{sid}")
    item: Dict[str, Any] = {
        "unit_id": uid,
        "sample_id": sid,
        "dataset": ds,
        "task": "dialogue",
        "pred": row.get("pred"),
        "judge_ok": False,
    }
    try:
        protocol = resolve_dialogue_protocol(ds, answer_type=answer_type)
        item["judge_protocol"] = protocol
        record = index.get((ds, sid))
        if record is None:
            item["status"] = "not_evaluated"
            item["not_evaluated"] = 1
            item["not_evaluated_reason"] = f"no reference_obj for {ds}:{sid}"
            return item
        if dry_run:
            item["status"] = "dry_run"
            item["judge_ok"] = True
            return item
        with eval_lock:
            ev = evaluators.get(protocol)
            if ev is None:
                raise KeyError(f"no evaluator for protocol={protocol}")
        reference = build_reference(record, protocol)
        score = ev(row.get("pred"), reference)
        item.update(score)
        item["judge_ok"] = score.get("status") in {
            "evaluated",
            "not_evaluated",
            "judge_parse_failed",
        }
    except Exception as exc:  # noqa: BLE001 — keep shard going
        item["status"] = "error"
        item["error"] = f"{type(exc).__name__}: {exc}"
    return item


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", type=Path, required=True, help="SUT pred jsonl (shard or merged)")
    ap.add_argument("--out", type=Path, required=True, help="Judge result jsonl")
    ap.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="also skip unit_ids already present in this jsonl (e.g. merged target)",
    )
    ap.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    ap.add_argument("--answer-type", default="text", choices=["text", "audio"])
    ap.add_argument("--judge-model", default="qwen3-omni-thinking")
    ap.add_argument("--limit", type=int, default=0, help="0 = all dialogue rows")
    ap.add_argument(
        "--datasets",
        default="",
        help="comma-separated dataset filter, e.g. voicebench",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=_default_workers(),
        help="concurrent in-flight samples (also sets QWEN3_OMNI_MAX_NUM_SEQS if unset)",
    )
    ap.add_argument("--num-shards", type=int, default=1, help="split pending across N jobs")
    ap.add_argument("--shard-id", type=int, default=0, help="this job's shard in [0, num-shards)")
    ap.add_argument("--force", action="store_true", help="re-judge even if out has the unit")
    ap.add_argument("--dry-run", action="store_true", help="route only; do not load judge")
    args = ap.parse_args()
    workers = max(1, int(args.workers))
    num_shards = max(1, int(args.num_shards))
    shard_id = int(args.shard_id)
    if shard_id < 0 or shard_id >= num_shards:
        print(f"[dlg-judge] bad shard-id={shard_id} for num-shards={num_shards}", flush=True)
        return 2

    preds = dialogue_preds(_load_jsonl(args.preds))
    if args.datasets.strip():
        allow = {x.strip() for x in args.datasets.split(",") if x.strip()}
        preds = [r for r in preds if str(r.get("dataset") or "") in allow]
    if args.limit > 0:
        preds = preds[: args.limit]
    if not preds:
        print(f"[dlg-judge] no dialogue preds in {args.preds}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.touch(exist_ok=True)
        return 0

    index = load_reference_index(args.ref_dir)
    done: set[str] = set()
    if not args.force:
        done |= _done_ids(args.out)
        if args.resume_from is not None:
            done |= _done_ids(args.resume_from)
    pending = [r for r in preds if str(r.get("unit_id") or r["sample_id"]) not in done]
    if num_shards > 1:
        def _shard_of(uid: str) -> int:
            digest = hashlib.md5(uid.encode("utf-8")).hexdigest()
            return int(digest, 16) % num_shards

        pending = [
            r
            for r in pending
            if _shard_of(str(r.get("unit_id") or r["sample_id"])) == shard_id
        ]
    print(
        f"[dlg-judge] preds={len(preds)} pending={len(pending)} done={len(done)} "
        f"answer_type={args.answer_type} model={args.judge_model} "
        f"workers={workers} shard={shard_id}/{num_shards}",
        flush=True,
    )
    if not pending:
        return 0

    # In-process engine concurrency. Default off unless explicitly requested:
    # AsyncOmni max_num_seqs>1 has been flaky to start on some 1-GPU nodes.
    enable_engine_conc = workers > 1 and os.environ.get(
        "OMNI25_DIALOGUE_ENGINE_CONCURRENT", ""
    ).strip().lower() in {"1", "true", "yes"}
    if enable_engine_conc and not os.environ.get("QWEN3_OMNI_MAX_NUM_SEQS", "").strip():
        os.environ["QWEN3_OMNI_MAX_NUM_SEQS"] = str(workers)
    elif not enable_engine_conc:
        # Keep proven serial engine; multi-job sharding provides parallelism.
        os.environ["QWEN3_OMNI_MAX_NUM_SEQS"] = "1"
        workers = 1

    evaluators: Dict[str, MultiTurnDialogueEvaluator] = {}
    eval_lock = threading.Lock()
    if not args.dry_run:
        from audio_evals.evaluator.voice_bench import get_judge_model

        print(f"[dlg-judge] loading judge model={args.judge_model} ...", flush=True)
        model = get_judge_model(args.judge_model)
        wait = getattr(model, "wait_until_ready", None)
        if callable(wait):
            wait()
        print(f"[dlg-judge] judge model ready", flush=True)
        judge_fn = lambda payload, **options: model.inference(payload, **options)
        # Pre-build one evaluator per protocol used by pending rows.
        protocols = {
            resolve_dialogue_protocol(str(r["dataset"]), answer_type=args.answer_type)
            for r in pending
        }
        for protocol in sorted(protocols):
            evaluators[protocol] = MultiTurnDialogueEvaluator(
                protocol,
                model_name=args.judge_model,
                judge=judge_fn,
                strict_output_rules=True,
                force_close_thinking_tokens=512,
                work_dir=str(args.out.parent / "work" / protocol),
            )
        print(
            f"[dlg-judge] warmed model={args.judge_model} "
            f"max_num_seqs={os.environ.get('QWEN3_OMNI_MAX_NUM_SEQS', '1')} "
            f"protocols={sorted(protocols)}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_fail = n_skip = 0
    metric_sums: Dict[str, List[float]] = defaultdict(list)
    write_lock = threading.Lock()
    t0 = time.time()
    finished = 0

    def _consume(item: Dict[str, Any]) -> None:
        nonlocal n_ok, n_fail, n_skip, finished
        status = item.get("status")
        if status == "evaluated":
            n_ok += 1
            protocol = str(item.get("judge_protocol") or "")
            ds = str(item.get("dataset") or "")
            ps = primary_score(protocol, item)
            if ps is not None and protocol in PRIMARY_METRICS:
                metric_sums[f"{ds}:{PRIMARY_METRICS[protocol]}"].append(ps)
        elif status in {"not_evaluated"}:
            n_skip += 1
        elif status == "dry_run":
            n_ok += 1
        else:
            n_fail += 1
            if item.get("error"):
                print(f"[dlg-judge] FAIL {item.get('unit_id')}: {item['error']}", flush=True)
        finished += 1
        if finished % 10 == 0 or finished == 1 or finished == len(pending):
            elapsed = max(time.time() - t0, 1e-6)
            rate = finished / elapsed * 3600
            print(
                f"[dlg-judge] {finished}/{len(pending)} last={item.get('unit_id')} "
                f"status={item.get('status')} rate≈{rate:.0f}/h",
                flush=True,
            )

    def _append_item(fout, item: Dict[str, Any]) -> None:
        """Append one jsonl row; flock so multi-shard jobs can share --out."""
        line = json.dumps(item, ensure_ascii=False) + "\n"
        with write_lock:
            fcntl.flock(fout.fileno(), fcntl.LOCK_EX)
            try:
                fout.write(line)
                fout.flush()
            finally:
                fcntl.flock(fout.fileno(), fcntl.LOCK_UN)
            _consume(item)

    with args.out.open("a", encoding="utf-8") as fout:
        if workers <= 1:
            for row in pending:
                item = _judge_one(
                    row,
                    answer_type=args.answer_type,
                    dry_run=args.dry_run,
                    index=index,
                    evaluators=evaluators,
                    eval_lock=eval_lock,
                )
                _append_item(fout, item)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        _judge_one,
                        row,
                        answer_type=args.answer_type,
                        dry_run=args.dry_run,
                        index=index,
                        evaluators=evaluators,
                        eval_lock=eval_lock,
                    )
                    for row in pending
                ]
                for fut in as_completed(futures):
                    _append_item(fout, fut.result())

    summary = {
        "preds": str(args.preds),
        "out": str(args.out),
        "n_pending": len(pending),
        "n_evaluated": n_ok,
        "n_not_evaluated": n_skip,
        "n_fail": n_fail,
        "workers": workers,
        "seconds": round(time.time() - t0, 1),
        "by_metric_mean": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(metric_sums.items()) if v
        },
        "by_metric_n": {k: len(v) for k, v in sorted(metric_sums.items())},
    }
    summary_path = args.out.with_suffix(args.out.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if n_ok == 0 and n_skip == 0 and n_fail > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
