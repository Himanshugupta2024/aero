"""AeroBench Voice Evaluation Harness (Hindi / Hinglish / Indian-English).

Computes exact:
- WER (word error rate via Levenshtein edit distance)
- CER (character error rate via Levenshtein edit distance)
- Script-normalized Hinglish accuracy (uses `local_agent.hinglish.romanize`)
- Wake-word FAR (false accept rate) & FRR (false reject rate)
- SNR noise-bucket breakdowns (`clean`, `moderate_noise`, `noisy`, `extreme_noise`)

Usage:
  python -m bench.voice_eval --self-test
  python -m bench.voice_eval --manifest bench/voice_eval_manifest.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import wave
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_agent.hinglish import romanize  # noqa: E402

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "voice_eval_manifest.json"
_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097f]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str, *, romanize_script: bool = False) -> str:
    """Lowercase, strip punctuation, collapse spaces, and optionally romanize Devanagari."""
    raw = str(text or "")
    if romanize_script:
        raw = romanize(raw)
    cleaned = _PUNCT_RE.sub(" ", raw.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer(reference: str, hypothesis: str, *, romanize_script: bool = False) -> float:
    """Exact Word Error Rate (edit_distance / len(ref_words))."""
    ref_tokens = normalize_text(reference, romanize_script=romanize_script).split()
    hyp_tokens = normalize_text(hypothesis, romanize_script=romanize_script).split()
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return round(_levenshtein(ref_tokens, hyp_tokens) / len(ref_tokens), 4)


def compute_cer(reference: str, hypothesis: str, *, romanize_script: bool = False) -> float:
    """Exact Character Error Rate (edit_distance / len(ref_chars), spaces normalized)."""
    ref_chars = normalize_text(reference, romanize_script=romanize_script)
    hyp_chars = normalize_text(hypothesis, romanize_script=romanize_script)
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return round(_levenshtein(ref_chars, hyp_chars) / len(ref_chars), 4)


def compute_script_normalized_accuracy(reference: str, hypothesis: str) -> float:
    """Token-level accuracy after Devanagari->Romanized Hinglish normalization (1.0 - clamped WER)."""
    wer_norm = compute_wer(reference, hypothesis, romanize_script=True)
    return round(max(0.0, 1.0 - wer_norm), 4)


def compute_wake_rates(labels: list[bool], preds: list[bool]) -> dict[str, Any]:
    """Compute exact False Accept Rate (FAR) and False Reject Rate (FRR)."""
    if len(labels) != len(preds):
        raise ValueError("labels and preds must have equal length")
    tp = fp = tn = fn = 0
    for truth, pred in zip(labels, preds):
        if truth and pred:
            tp += 1
        elif truth and not pred:
            fn += 1
        elif (not truth) and pred:
            fp += 1
        else:
            tn += 1
    neg = fp + tn
    pos = tp + fn
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "far": round(fp / neg, 4) if neg else None,
        "frr": round(fn / pos, 4) if pos else None,
    }


def snr_bucket(snr_db: float | None) -> str:
    if snr_db is None:
        return "unknown"
    v = float(snr_db)
    if v >= 20.0:
        return "clean"
    if v >= 10.0:
        return "moderate_noise"
    if v >= 0.0:
        return "noisy"
    return "extreme_noise"


def inspect_wav(path: Path) -> dict[str, Any]:
    """Read WAV header metadata without modifying audio."""
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return {
            "channels": wf.getnchannels(),
            "sample_width_bytes": wf.getsampwidth(),
            "sample_rate_hz": rate,
            "duration_s": round(frames / max(1, rate), 3),
        }


def run_self_test() -> dict[str, Any]:
    """Verify WER, CER, Hinglish normalization accuracy, wake FAR/FRR, and SNR bucketing."""
    wer_exact = compute_wer("open chrome browser", "open chrome browser")
    wer_one_sub = compute_wer("open chrome browser", "open firefox browser")
    cer_one_sub = compute_cer("cat", "car")
    hinglish_acc = compute_script_normalized_accuracy("नोटपैड बंद करो", "notpaid band karo")
    hinglish_acc_en = compute_script_normalized_accuracy(
        "मेरे स्क्रीन पर क्या चल रहा है बताओ",
        "mere screen par kya chal raha hai batao",
    )
    wake = compute_wake_rates(
        labels=[True, True, True, True, False, False, False, False],
        preds=[True, True, True, False, True, False, False, False],
    )
    buckets = {
        "25": snr_bucket(25.0),
        "12": snr_bucket(12.0),
        "5": snr_bucket(5.0),
        "-3": snr_bucket(-3.0),
    }
    checks = {
        "wer_exact_zero": wer_exact == 0.0,
        "wer_one_of_three": abs(wer_one_sub - round(1 / 3, 4)) < 1e-6,
        "cer_one_of_three": abs(cer_one_sub - round(1 / 3, 4)) < 1e-6,
        "hinglish_norm_notepad": hinglish_acc == 1.0,
        "hinglish_norm_screen": hinglish_acc_en == 1.0,
        "wake_far_quarter": wake["far"] == 0.25,
        "wake_frr_quarter": wake["frr"] == 0.25,
        "snr_buckets_ok": buckets == {"25": "clean", "12": "moderate_noise", "5": "noisy", "-3": "extreme_noise"},
    }
    return {
        "mode": "self_test",
        "all_passed": all(checks.values()),
        "checks": checks,
        "sample_metrics": {
            "wer_exact": wer_exact,
            "wer_one_sub": wer_one_sub,
            "cer_one_sub": cer_one_sub,
            "hinglish_norm_notepad_acc": hinglish_acc,
            "hinglish_norm_screen_acc": hinglish_acc_en,
            "wake": wake,
            "buckets": buckets,
        },
    }


def evaluate_manifest(manifest_path: Path) -> dict[str, Any]:
    """Evaluate manifest entries honestly; report audio_files_present=0 when WAVs are absent."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = list(data.get("entries") or [])
    base_dir = manifest_path.parent
    present = 0
    consented_present = 0
    by_bucket: dict[str, dict[str, Any]] = {}
    wer_vals: list[float] = []
    cer_vals: list[float] = []
    norm_acc_vals: list[float] = []
    wake_labels: list[bool] = []
    wake_preds: list[bool] = []
    skipped_unconsented = 0

    for entry in entries:
        bname = entry.get("noise_bucket") or snr_bucket(entry.get("snr_db"))
        bstat = by_bucket.setdefault(
            bname,
            {"entries": 0, "audio_present": 0, "wer_avg": None, "cer_avg": None, "_wers": [], "_cers": []},
        )
        bstat["entries"] += 1
        rel = str(entry.get("audio_path") or "").strip()
        if not rel:
            continue
        wav_path = Path(rel) if Path(rel).is_absolute() else (base_dir / rel)
        if not wav_path.is_file():
            continue
        present += 1
        if not bool(entry.get("consented")):
            skipped_unconsented += 1
            continue
        consented_present += 1
        bstat["audio_present"] += 1
        ref = str(entry.get("reference_text") or "")
        hyp = entry.get("hypothesis_text")
        if isinstance(hyp, str):
            w = compute_wer(ref, hyp)
            c = compute_cer(ref, hyp)
            wer_vals.append(w)
            cer_vals.append(c)
            norm_acc_vals.append(compute_script_normalized_accuracy(ref, hyp))
            bstat["_wers"].append(w)
            bstat["_cers"].append(c)
        if "wake_detected" in entry and isinstance(entry.get("is_wake_positive"), bool):
            wake_labels.append(bool(entry["is_wake_positive"]))
            wake_preds.append(bool(entry["wake_detected"]))

    for bstat in by_bucket.values():
        ws = bstat.pop("_wers")
        cs = bstat.pop("_cers")
        if ws:
            bstat["wer_avg"] = round(sum(ws) / len(ws), 4)
        if cs:
            bstat["cer_avg"] = round(sum(cs) / len(cs), 4)

    return {
        "mode": "manifest",
        "manifest": str(manifest_path),
        "total_entries": len(entries),
        "audio_files_present": present,
        "consented_audio_evaluated": consented_present,
        "skipped_unconsented": skipped_unconsented,
        "wer_avg": round(sum(wer_vals) / len(wer_vals), 4) if wer_vals else "untested",
        "cer_avg": round(sum(cer_vals) / len(cer_vals), 4) if cer_vals else "untested",
        "script_normalized_hinglish_acc_avg": (
            round(sum(norm_acc_vals) / len(norm_acc_vals), 4) if norm_acc_vals else "untested"
        ),
        "wake_rates": compute_wake_rates(wake_labels, wake_preds) if wake_labels else "untested",
        "snr_buckets": by_bucket,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AeroBench voice evaluation harness")
    ap.add_argument("--self-test", action="store_true", help="Verify WER/CER/Hinglish/FAR/FRR math")
    ap.add_argument("--manifest", default="", help="Path to voice_eval_manifest.json")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["all_passed"] else 1

    mpath = Path(args.manifest) if args.manifest else DEFAULT_MANIFEST
    res = evaluate_manifest(mpath)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
