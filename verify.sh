#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FLINT_NUM_THREADS=1

# 1. Confirm -O and PYTHONOPTIMIZE=1 are refused with literal exit 2.
set +e
python3 -B -O scripts/prove_theorem_1.py >/dev/null 2>&1
rc_o=$?
PYTHONOPTIMIZE=1 python3 -B scripts/prove_theorem_1.py >/dev/null 2>&1
rc_env=$?
set -e
if [[ "$rc_o" -ne 2 || "$rc_env" -ne 2 ]]; then
  echo "FAIL: -O rc=$rc_o, PYTHONOPTIMIZE=1 rc=$rc_env (expected 2 and 2)" >&2
  exit 1
fi
echo "GUARD_OPT_EXIT2: OK (rc_O=$rc_o, rc_PYTHONOPTIMIZE=$rc_env)"

# 2. Execute full pipeline (zero bytecode).
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py
python3 -B scripts/audit_literature.py
python3 -B scripts/tamper_tests.py

# 3. Verify SHA-256 manifest if present.
if [[ -f manifest.json ]]; then
  python3 -B scripts/gen_manifest.py verify
fi

# 4. Hygiene checks: zero .pyc / __pycache__, zero leak hits.
pyc_count=$(python3 -B -c '
from pathlib import Path
root = Path(".")
hits = [p for p in root.rglob("*") if (p.suffix == ".pyc" or p.name == "__pycache__") and ".git" not in p.parts]
print(len(hits))
')
echo "PYC_COUNT=$pyc_count"
test "$pyc_count" -eq 0

leak_hits=$(python3 -B -c '
import re
from pathlib import Path
terms = [
    "/" + "psc" + "ratch/",
    "/" + "glo" + "bal/homes/",
    "answer" + "_keys",
    "openphysics" + ".support",
    "xhu" + "ang6",
    "@" + "nersc",
    "ghp" + "_[A-Za-z0-9]{20,}",
    "github" + "_pat_",
]
pat = re.compile("(" + "|".join(terms) + ")")
root = Path(".")
hits = 0
for p in sorted(root.rglob("*")):
    if not p.is_file() or ".git" in p.parts:
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except Exception:
        continue
    if pat.search(txt):
        print(f"LEAK: {p}", flush=True)
        hits += 1
print(hits)
')
leak_num=$(echo "$leak_hits" | tail -n 1)
echo "LEAK_HITS=$leak_num"
test "$leak_num" -eq 0

echo "VERIFY_SH=PASS"
