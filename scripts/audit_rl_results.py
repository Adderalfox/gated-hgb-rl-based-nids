"""Summarise RL result JSONs and flag validation-to-test ranking gaps.

Usage: uv run python scripts/audit_rl_results.py experiments/runs
This is a diagnostic report, not a causal diagnosis or a substitute for per-run data audits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _auc(pair: dict[str, Any]) -> float | None:
    value = pair.get("ranking", {}).get("roc_auc")
    return None if value is None else float(value)


def inspect(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    meta = data.get("meta", {})
    pairs = data.get("pairs", [])
    source = meta.get("source")
    source_test = next((p for p in pairs if p.get("target") == source), None)
    val_auc = data.get("val", {}).get("ranking", {}).get("roc_auc")
    if val_auc is None and data.get("history"):
        vals = [h.get("val", {}).get("roc_auc") for h in data["history"] if h.get("val")]
        val_auc = vals[-1] if vals else None
    test_auc = _auc(source_test) if source_test else None
    gap = None if val_auc is None or test_auc is None else float(val_auc) - test_auc
    return {
        "path": str(path), "model": meta.get("model", "?"),
        "variant": meta.get("variant", ""), "source": source,
        "seed": meta.get("seed", "?"), "threshold": meta.get("threshold"),
        "val_auc": val_auc, "source_test_auc": test_auc, "val_minus_test_auc": gap,
        "transfer_auc": {p.get("target"): _auc(p) for p in pairs},
        "history": data.get("history", []),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path, help="run directory or a results.json file")
    ap.add_argument("--output", type=Path, default=None, help="optional JSON report path")
    args = ap.parse_args()
    files = [args.results] if args.results.is_file() else sorted(args.results.rglob("results.json"))
    reports = [r for p in files if (r := inspect(p)) is not None]
    if not reports:
        ap.error(f"No readable results.json files found under {args.results}")
    reports.sort(key=lambda r: (str(r["source"]), str(r["model"]), str(r["seed"])))
    for r in reports:
        gap = r["val_minus_test_auc"]
        flag = "  [CHECK: val/test AUC gap > 0.15]" if gap is not None and gap > 0.15 else ""
        print(f"{r['source']} seed={r['seed']} {r['model']} {r['variant']} "
              f"val_auc={r['val_auc']} source_test_auc={r['source_test_auc']} gap={gap}{flag}")
        if r["transfer_auc"]:
            print("  transfer AUC: " + ", ".join(f"{k}={v}" for k, v in r["transfer_auc"].items()))
        for h in r["history"]:
            if "eps" in h:
                print(f"  epoch {h.get('epoch')}: updates={h.get('updates')} eps={h['eps']:.4f} "
                      f"train_action_share={h.get('train_action_share')}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"\nSaved diagnostic JSON: {args.output}")
    print("\nInterpretation: a large validation/test AUC gap is a flag to investigate split composition, "
          "score orientation, and evaluation consistency; it does not identify the cause.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
