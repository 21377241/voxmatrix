#!/usr/bin/env python3
"""Build full speech-translation indexes for CoVoST2, MuST-C, and open MMSU."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COVOST = Path("/mnt/afs/oss_data/datasets/07_speech_translation/CoVoST_2_zh_en_bidirectional")
MUSTC = Path("/mnt/afs/oss_data/datasets/07_speech_translation/MuST-C")
GIGAST = Path("/mnt/afs/oss_data/datasets/07_speech_translation/GigaST_all")
FLEURS = Path("/mnt/afs/oss_data/datasets/06_english_spoken_accent/FLEURS/raw")
MMSU_ROOT = Path("/mnt/afs/eval_data/benchmarks/MMSU")
OUT = ROOT / "mesh_eval/data/full/speech_translation"


def build_covost(source_lang, target_lang, filename, output_name):
    source = COVOST / filename
    rows = []
    seen = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        if doc.get("split") != "test":
            continue
        rel = (doc.get("audios") or [None])[0]
        wav = COVOST / rel if rel else None
        messages = doc.get("messages") or []
        ref = str(messages[1].get("content") if len(messages) > 1 else "").strip()
        sid = str(doc.get("id") or "")
        if not sid or sid in seen or not wav or not wav.is_file() or not ref:
            continue
        seen.add(sid)
        rows.append({
            "schema_version": "full-index/1.0",
            "sample_id": sid,
            "dataset": "covost2",
            "benchmark": "covost2",
            "capability": "speech_translation",
            "protocol": "speech_translation",
            "subset": f"{source_lang}_{target_lang}_test",
            "split": "test",
            "source_lang": source_lang,
            "target_lang": target_lang,
            "WavPath": str(wav),
            "question": f"Translate the {source_lang} speech into {target_lang}. Output only the translation.",
            "text": ref,
            "answer": ref,
            "source_index": str(source),
        })
    path = OUT / output_name
    from mesh_eval.data.full_index_meta import write_index_jsonl

    slot_id = (
        "speech_translation__covost2_en_zh"
        if source_lang == "en"
        else "speech_translation__covost2"
    )
    n = write_index_jsonl(path, rows, slot_id)
    return n, path


def build_mustc():
    """MuST-C en→zh from segmented v1 clips (tst-COMMON + tst-HE)."""
    sources = [
        (
            "tst-COMMON",
            MUSTC
            / "speech_to_text_translation_converted"
            / "mustc_speech_to_text_translation_en-zh_tst-COMMON_v1.jsonl",
        ),
        (
            "tst-HE",
            MUSTC
            / "speech_to_text_translation_converted"
            / "mustc_speech_to_text_translation_en-zh_tst-HE_v1.jsonl",
        ),
    ]
    rows = []
    seen = set()
    for subset, source in sources:
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            doc = json.loads(line)
            rel = (doc.get("audios") or [None])[0]
            wav = MUSTC / rel if rel else None
            messages = doc.get("messages") or []
            ref = str(messages[1].get("content") if len(messages) > 1 else "").strip()
            stem = Path(rel).stem if rel else ""
            sid = f"mustc_{subset}_{stem}"
            if not sid or sid in seen or not wav or not wav.is_file() or not ref:
                continue
            seen.add(sid)
            rows.append(
                {
                    "schema_version": "full-index/1.0",
                    "sample_id": sid,
                    "dataset": "must_c",
                    "benchmark": "must_c",
                    "capability": "speech_translation",
                    "protocol": "speech_translation",
                    "subset": f"en_zh_{subset}",
                    "split": "test",
                    "source_lang": "en",
                    "target_lang": "zh-CN",
                    "WavPath": str(wav),
                    "question": (
                        "Translate the en speech into zh-CN. "
                        "Output only the translation."
                    ),
                    "text": ref,
                    "answer": ref,
                    "source_index": str(source),
                }
            )
    path = OUT / "speech_translation_must_c.jsonl"
    from mesh_eval.data.full_index_meta import write_index_jsonl

    n = write_index_jsonl(path, rows, "speech_translation__must_c")
    return n, path


def build_gigast():
    """GigaST en→zh test_v3 (professional human translation + GigaSpeech audio)."""
    conv = (
        GIGAST
        / "speech_to_text_translation_converted"
        / "gigast_speech_to_text_translation_test_v3.jsonl"
    )
    meta = (
        GIGAST
        / "output"
        / "speech_to_text_translation"
        / "metadata_gigast_speech_to_text_translation_test_v3.jsonl"
    )
    rows = []
    seen = set()
    with conv.open(encoding="utf-8") as cf, meta.open(encoding="utf-8") as mf:
        for cline, mline in zip(cf, mf):
            if not cline.strip() or not mline.strip():
                continue
            doc = json.loads(cline)
            mdoc = json.loads(mline)
            audios = doc.get("audios") or []
            wav_s = str(audios[0]) if audios else ""
            wav = Path(wav_s) if wav_s else None
            messages = doc.get("messages") or []
            ref = str(messages[1].get("content") if len(messages) > 1 else "").strip()
            sid_raw = str(mdoc.get("sample_id") or (wav.stem if wav else "")).strip()
            sid = f"gigast_{sid_raw}" if sid_raw else ""
            if not sid or sid in seen or not wav or not wav.is_file() or not ref:
                continue
            seen.add(sid)
            rows.append(
                {
                    "schema_version": "full-index/1.0",
                    "sample_id": sid,
                    "dataset": "gigast",
                    "benchmark": "gigast",
                    "capability": "speech_translation",
                    "protocol": "speech_translation",
                    "subset": "en_zh_test_v3",
                    "split": "test",
                    "source_lang": "en",
                    "target_lang": "zh-CN",
                    "WavPath": str(wav),
                    "question": (
                        "Translate the en speech into zh-CN. "
                        "Output only the translation."
                    ),
                    "text": ref,
                    "answer": ref,
                    "source_index": str(conv),
                }
            )
    path = OUT / "speech_translation_gigast.jsonl"
    from mesh_eval.data.full_index_meta import write_index_jsonl

    n = write_index_jsonl(path, rows, "speech_translation__gigast")
    return n, path


def build_mmsu():
    source = MMSU_ROOT / "mmsu_audioqa.jsonl"
    rows = []
    seen = set()
    for line in source.read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        if not str(doc.get("id", "")).startswith("MMSU_speech_translation_"):
            continue
        messages = doc.get("messages") or []
        user = messages[0].get("content") if messages else []
        assistant = messages[1].get("content") if len(messages) > 1 else []
        user = user[0] if user else {}
        assistant = assistant[0] if assistant else {}
        raw_question = str(user.get("text") or "")
        match = re.search(r"translates the (\w+) audio", raw_question, flags=re.I)
        source_lang = match.group(1).lower() if match else "unknown"
        wav = MMSU_ROOT / str(user.get("audio_path") or "")
        sid = str(doc.get("id") or "")
        ref = str(assistant.get("text") or "").strip()
        if not sid or sid in seen or not wav.is_file() or not ref:
            continue
        seen.add(sid)
        rows.append({
            "schema_version": "full-index/1.0",
            "sample_id": sid,
            "dataset": "mmsu",
            "benchmark": "mmsu",
            "capability": "speech_translation",
            "protocol": "speech_translation",
            "subset": "speech_translation",
            "split": "test",
            "source_lang": source_lang,
            "target_lang": "en",
            "WavPath": str(wav),
            "question": f"Listen to the {source_lang} audio and output its translation in English. Output only the translation.",
            "text": ref,
            "answer": ref,
            "source_index": str(source),
        })
    path = OUT / "speech_translation_mmsu.jsonl"
    from mesh_eval.data.full_index_meta import write_index_jsonl

    n = write_index_jsonl(path, rows, "speech_translation__mmsu")
    return n, path


def _load_fleurs_tsv(locale: str) -> list[dict]:
    tsv = FLEURS / locale / "test.tsv"
    audio_dir = FLEURS / locale / "audio" / "test"
    rows = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        sid, fn = parts[0], parts[1]
        raw = parts[2] if len(parts) > 2 else ""
        wav = audio_dir / fn
        if not wav.is_file() or not raw.strip():
            continue
        rows.append({"id": sid, "fn": fn, "text": raw.strip(), "wav": wav})
    return rows


def build_fleurs(direction: str):
    """FLEURS n-way parallel S2TT on official test split (en_us ↔ cmn_hans_cn)."""
    en = _load_fleurs_tsv("en_us")
    cmn = _load_fleurs_tsv("cmn_hans_cn")
    en_text = {}
    for r in en:
        en_text.setdefault(r["id"], r["text"])
    cmn_text = {}
    for r in cmn:
        cmn_text.setdefault(r["id"], r["text"])

    if direction == "en_zh":
        src_rows, tgt_map = en, cmn_text
        source_lang, target_lang = "en", "zh-CN"
        subset = "en_zh_test"
        bench = "fleurs_en_zh"
        slot = "speech_translation__fleurs_en_zh"
        out_name = "speech_translation_fleurs_en_zh.jsonl"
        question = "Translate the en speech into zh-CN. Output only the translation."
        src_tsv = FLEURS / "en_us" / "test.tsv"
    elif direction == "zh_en":
        src_rows, tgt_map = cmn, en_text
        source_lang, target_lang = "zh-CN", "en"
        subset = "zh_en_test"
        bench = "fleurs_zh_en"
        slot = "speech_translation__fleurs_zh_en"
        out_name = "speech_translation_fleurs_zh_en.jsonl"
        question = "Translate the zh-CN speech into en. Output only the translation."
        src_tsv = FLEURS / "cmn_hans_cn" / "test.tsv"
    else:
        raise ValueError(direction)

    rows = []
    seen = set()
    for r in src_rows:
        ref = (tgt_map.get(r["id"]) or "").strip()
        sid = f"fleurs_{direction}_{r['id']}_{Path(r['fn']).stem}"
        if not ref or sid in seen:
            continue
        seen.add(sid)
        rows.append(
            {
                "schema_version": "full-index/1.0",
                "sample_id": sid,
                "dataset": bench,
                "benchmark": bench,
                "capability": "speech_translation",
                "protocol": "speech_translation",
                "subset": subset,
                "split": "test",
                "source_lang": source_lang,
                "target_lang": target_lang,
                "WavPath": str(r["wav"]),
                "question": question,
                "text": ref,
                "answer": ref,
                "source_index": str(src_tsv),
                "fleurs_sentence_id": r["id"],
            }
        )
    path = OUT / out_name
    from mesh_eval.data.full_index_meta import write_index_jsonl

    n = write_index_jsonl(path, rows, slot)
    return n, path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, args in {
        "covost2_zh_en": ("zh-CN", "en", "CoVoST_zh-CN_en_test_msswift_norm.jsonl", "speech_translation_covost2_zh_en.jsonl"),
        "covost2_en_zh": ("en", "zh-CN", "CoVoST_en_zh-CN_test_msswift_norm.jsonl", "speech_translation_covost2_en_zh.jsonl"),
    }.items():
        n, path = build_covost(*args)
        summary[key] = {"records": n, "output": str(path)}
    n, path = build_mustc()
    summary["must_c"] = {"records": n, "output": str(path)}
    n, path = build_gigast()
    summary["gigast"] = {"records": n, "output": str(path)}
    for direction in ("en_zh", "zh_en"):
        n, path = build_fleurs(direction)
        summary[f"fleurs_{direction}"] = {"records": n, "output": str(path)}
    n, path = build_mmsu()
    summary["mmsu"] = {"records": n, "output": str(path)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
