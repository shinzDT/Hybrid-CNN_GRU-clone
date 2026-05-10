"""
extract_features.py — Extract API Call Sequences from APK Files
================================================================
Pipeline:
  1. Scan ALL APKs (benign + malware) → extract API call sequences
  2. Save EACH result individually for resume support
  3. After all done → build vocabulary, encode, produce X.npy / Y.npy

Features:
  ★ RESUME: Tracks processed files → restart picks up where it left off
  ★ SPEED: Aggressive multiprocessing, optimized Androguard usage
  ★ CHECKPOINT: Vocab saved every 50 APKs

Usage:
    python extract_features.py          # Run full pipeline
    python extract_features.py --build  # Skip extraction, just build X/Y from cache

Output:
    output/vocabulary.pkl      — {api_string: int_index}
    output/X.npy               — (n_samples, 500) int32 matrix
    output/Y.npy               — (n_samples,) int32 labels
    cache/                     — per-APK cached sequences (for resume)
"""

import os
import re
import gc
import sys
import time
import pickle
import logging
import argparse
import numpy as np
from multiprocessing import Pool, cpu_count

# ── Suppress androguard verbose output ──────────────────────────────
logging.getLogger("androguard").setLevel(logging.ERROR)
logging.getLogger("androguard.core").setLevel(logging.ERROR)

# ════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ════════════════════════════════════════════════════════════════════
MAX_SEQ_LEN = 500       # Maximum API calls per APK
CHECKPOINT_EVERY = 50   # Save vocab checkpoint every N APKs

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BENIGN_DIR = os.path.join(SCRIPT_DIR, "Dataset", "Benign")
MALWARE_DIR = os.path.join(SCRIPT_DIR, "Dataset", "Malware")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
CACHE_DIR = os.path.join(SCRIPT_DIR, "cache")

# Files for resume tracking
PROCESSED_FILE = os.path.join(CACHE_DIR, "processed.txt")
ERROR_FILE = os.path.join(CACHE_DIR, "errors.txt")

# Compiled regex (faster than re-compiling each time)
API_RE = re.compile(r'(L[^;]*;)->[^\(]*\([^\)]*\).*')


# ════════════════════════════════════════════════════════════════════
#  WORKER: Extract API calls from a single APK (runs in child process)
# ════════════════════════════════════════════════════════════════════
def _extract_one(apk_path: str):
    """Extract ordered API call sequence from a single APK file.
    OPTIMIZATION: Stops early once MAX_SEQ_LEN calls are collected.
    """
    try:
        from androguard.misc import AnalyzeAPK

        # Read raw bytes (faster than letting androguard open the file)
        with open(apk_path, "rb") as f:
            raw = f.read()

        a, d, dx = AnalyzeAPK(raw, raw=True)

        # Collect internal class names to exclude internal calls
        internal = set()
        for dex in d:
            for cls in dex.get_classes():
                internal.add(cls.get_name())

        # Extract API call sequence — STOP EARLY at MAX_SEQ_LEN
        seq = []
        limit = MAX_SEQ_LEN  # 500 — no need to extract more
        done = False
        for method in dx.get_methods():
            if done:
                break
            if method.is_external() or method.get_basic_blocks() is None:
                continue
            for bb in method.get_basic_blocks():
                if done:
                    break
                for ins in bb.get_instructions():
                    m = API_RE.search(ins.get_output())
                    if m and m.group(1) not in internal:
                        seq.append(m.group())
                        if len(seq) >= limit:
                            done = True
                            break

        # Aggressive cleanup
        del a, d, dx, raw, internal
        gc.collect()

        return (apk_path, seq, None)

    except Exception as e:
        gc.collect()
        return (apk_path, [], str(e))


# ════════════════════════════════════════════════════════════════════
#  RESUME HELPERS
# ════════════════════════════════════════════════════════════════════
def load_processed_set():
    """Load set of already-processed APK paths."""
    if os.path.exists(PROCESSED_FILE):
        with open(PROCESSED_FILE, "r", encoding="utf-8") as f:
            return set(line.strip() for line in f if line.strip())
    return set()


def load_error_set():
    """Load set of APKs that failed previously."""
    if os.path.exists(ERROR_FILE):
        with open(ERROR_FILE, "r", encoding="utf-8") as f:
            return set(line.strip() for line in f if line.strip())
    return set()


def save_cached_sequence(apk_path: str, seq: list):
    """Save one APK's API sequence to cache (for resume)."""
    safe_name = os.path.basename(apk_path) + ".pkl"
    cache_path = os.path.join(CACHE_DIR, safe_name)
    with open(cache_path, "wb") as f:
        pickle.dump(seq, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_cached_sequence(apk_path: str):
    """Load a cached API sequence."""
    safe_name = os.path.basename(apk_path) + ".pkl"
    cache_path = os.path.join(CACHE_DIR, safe_name)
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    return None


# ════════════════════════════════════════════════════════════════════
#  PHASE 1: Extract API sequences from all APKs (with resume)
# ════════════════════════════════════════════════════════════════════
def extract_all(apk_paths: list, num_workers: int):
    """Extract API sequences with resume support."""
    print(f"\n{'='*60}")
    print(f"  PHASE 1: Extracting API Call Sequences")
    print(f"{'='*60}")

    processed = load_processed_set()
    errors = load_error_set()

    # Filter out already-processed APKs
    remaining = [p for p in apk_paths if p not in processed and p not in errors]

    print(f"  Total APKs:       {len(apk_paths)}")
    print(f"  Already processed: {len(processed)}")
    print(f"  Previous errors:   {len(errors)}")
    print(f"  Remaining:         {len(remaining)}")
    print(f"  Workers:           {num_workers}")

    if not remaining:
        print("  ✅ All APKs already processed! Skipping extraction.")
        return

    # Open log files for appending
    proc_log = open(PROCESSED_FILE, "a", encoding="utf-8")
    err_log = open(ERROR_FILE, "a", encoding="utf-8")

    t0 = time.time()
    done = 0
    total = len(remaining)
    new_errors = 0

    with Pool(processes=num_workers) as pool:
        for apk_path, seq, err in pool.imap_unordered(
            _extract_one, remaining, chunksize=1
        ):
            done += 1
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            eta = (total - done) / rate if rate > 0 else 0

            if err:
                new_errors += 1
                err_log.write(apk_path + "\n")
                err_log.flush()
                print(f"  ✘ [{done}/{total}] {os.path.basename(apk_path)}: {err}")
            else:
                # Cache individual result
                save_cached_sequence(apk_path, seq)
                proc_log.write(apk_path + "\n")
                proc_log.flush()
                print(f"  ✔ [{done}/{total}] {os.path.basename(apk_path)} "
                      f"— {len(seq)} APIs  "
                      f"[{rate:.1f}/s, ETA {eta/60:.0f}m]")

    proc_log.close()
    err_log.close()

    elapsed_total = time.time() - t0
    print(f"\n  Extraction done in {elapsed_total/60:.1f} minutes")
    print(f"  Processed: {done - new_errors}, Errors: {new_errors}")


# ════════════════════════════════════════════════════════════════════
#  PHASE 2: Build vocab + encode → X.npy, Y.npy
# ════════════════════════════════════════════════════════════════════
def build_dataset(apk_paths: list, labels: dict):
    """Build vocabulary from cached sequences, encode, and save."""
    print(f"\n{'='*60}")
    print(f"  PHASE 2: Building Vocabulary & Encoding")
    print(f"{'='*60}")

    processed = load_processed_set()

    # Load all cached sequences
    all_sequences = {}  # apk_path → [api_string, ...]
    api_counter = {}    # api_string → frequency

    print("  Loading cached sequences...")
    loaded = 0
    for apk_path in apk_paths:
        if apk_path not in processed:
            continue
        seq = load_cached_sequence(apk_path)
        if seq is not None:
            all_sequences[apk_path] = seq
            for api in seq:
                api_counter[api] = api_counter.get(api, 0) + 1
            loaded += 1

    print(f"  Loaded {loaded} sequences")
    print(f"  Total unique APIs: {len(api_counter)}")

    # Build vocabulary (index 0 = padding)
    vocab = {}
    idx = 1
    for api in sorted(api_counter.keys()):
        vocab[api] = idx
        idx += 1

    print(f"  Vocabulary size: {len(vocab)}")

    # Encode sequences
    X_list = []
    Y_list = []
    for apk_path, seq in all_sequences.items():
        encoded = [vocab.get(api, 0) for api in seq]

        # Truncate or pad
        if len(encoded) > MAX_SEQ_LEN:
            encoded = encoded[:MAX_SEQ_LEN]
        else:
            encoded += [0] * (MAX_SEQ_LEN - len(encoded))

        X_list.append(encoded)
        Y_list.append(labels[apk_path])

    X = np.array(X_list, dtype=np.int32)
    Y = np.array(Y_list, dtype=np.int32)

    # Sequence length stats
    lengths = [len(s) for s in all_sequences.values()]
    print(f"\n  X shape: {X.shape}")
    print(f"  Y shape: {Y.shape}")
    print(f"  Benign: {np.sum(Y == 0)}, Malware: {np.sum(Y == 1)}")
    print(f"  Seq lengths: min={min(lengths)}, max={max(lengths)}, "
          f"mean={np.mean(lengths):.0f}, median={np.median(lengths):.0f}")

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    np.save(os.path.join(OUTPUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUTPUT_DIR, "Y.npy"), Y)
    with open(os.path.join(OUTPUT_DIR, "vocabulary.pkl"), "wb") as f:
        pickle.dump(vocab, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(OUTPUT_DIR, "metadata.pkl"), "wb") as f:
        pickle.dump({
            "vocab_size": len(vocab),
            "seq_length": MAX_SEQ_LEN,
            "n_benign": int(np.sum(Y == 0)),
            "n_malware": int(np.sum(Y == 1)),
            "n_total": len(Y),
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\n  Saved to {OUTPUT_DIR}/")
    print(f"    X.npy            ({X.nbytes / 1e6:.1f} MB)")
    print(f"    Y.npy            ({Y.nbytes / 1e3:.1f} KB)")
    print(f"    vocabulary.pkl")
    print(f"    metadata.pkl")


# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Extract API call sequences from Android APKs")
    parser.add_argument("--build", action="store_true",
                        help="Skip extraction, only build X/Y from cached data")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of worker processes (0 = auto)")
    args = parser.parse_args()

    print("=" * 60)
    print("  HYBRID CNN-GRU — Feature Extraction Pipeline")
    print("=" * 60)

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Gather APK paths + labels ──────────────────────────────────
    benign_apks = []
    malware_apks = []
    labels = {}

    if os.path.exists(BENIGN_DIR):
        for f in os.listdir(BENIGN_DIR):
            if f.lower().endswith('.apk'):
                p = os.path.join(BENIGN_DIR, f)
                benign_apks.append(p)
                labels[p] = 0

    if os.path.exists(MALWARE_DIR):
        for f in os.listdir(MALWARE_DIR):
            if f.lower().endswith('.apk'):
                p = os.path.join(MALWARE_DIR, f)
                malware_apks.append(p)
                labels[p] = 1

    all_apks = benign_apks + malware_apks
    print(f"  Benign:  {len(benign_apks)}")
    print(f"  Malware: {len(malware_apks)}")
    print(f"  Total:   {len(all_apks)}")

    if not all_apks:
        print("ERROR: No APK files found in Dataset/Benign or Dataset/Malware!")
        return

    # ── Determine worker count ─────────────────────────────────────
    if args.workers > 0:
        num_workers = args.workers
    else:
        # Use all cores minus 1 (leave 1 for OS), minimum 2
        num_workers = max(2, cpu_count() - 1)

    # ── Phase 1: Extract (skip if --build) ─────────────────────────
    if not args.build:
        extract_all(all_apks, num_workers)

    # ── Phase 2: Build dataset ────────────────────────────────────
    build_dataset(all_apks, labels)

    print(f"\n{'='*60}")
    print(f"  ALL DONE!")
    print(f"  Next step: python train.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
