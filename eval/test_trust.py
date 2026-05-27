#!/usr/bin/env python3
"""
Unit tests for mcp/trust.py — no external deps, no vault needed.
Run: python3 eval/test_trust.py
"""
import sys
import time
from pathlib import Path

# Add mcp/ to path so trust.py is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "mcp"))
from trust import (
    CardGrain,
    TrustScore,
    _bar,
    build_grains,
    compute_trust_score,
    format_trust_report,
    score_grain,
    score_grip,
    score_vein,
)

PASS = "✓"
FAIL = "✗"
_results: list[tuple[bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    icon = PASS if condition else FAIL
    msg = f"  {icon} {name}"
    if detail:
        msg += f"  [{detail}]"
    print(msg)
    _results.append((condition, name))


# ── Helpers ────────────────────────────────────────────────────────────────
def make_grain(card_type="decision", confidence="high", content="context reasoning conclusion formula", age_days=10):
    mtime = time.time() - age_days * 86400
    return CardGrain(
        card_id="P001",
        card_type=card_type,
        confidence=confidence,
        content=content,
        mtime=mtime,
    )


# ══ CardGrain ══════════════════════════════════════════════════════════════
print("\n── CardGrain ──")

g_decision = make_grain("decision", "high")
check("decision+high root_strength ~1.0", 0.95 <= g_decision.root_strength <= 1.0, f"{g_decision.root_strength:.2f}")

g_oq = make_grain("open_question", "low")
check("open_question+low is diseased", g_oq.is_diseased)
check("open_question+low root_strength < 0.5", g_oq.root_strength < 0.5, f"{g_oq.root_strength:.2f}")

g_fresh = make_grain(age_days=1)
g_old = make_grain(age_days=365)
check("fresh grain > old grain freshness", g_fresh.freshness > g_old.freshness,
      f"{g_fresh.freshness:.2f} vs {g_old.freshness:.2f}")
check("1-day freshness > 0.99", g_fresh.freshness > 0.99)
check("365-day freshness ≈ 0.5", 0.45 < g_old.freshness < 0.55, f"{g_old.freshness:.3f}")

# ══ GRAIN scoring ══════════════════════════════════════════════════════════
print("\n── GRAIN ──")

grains_good = [make_grain("decision", "high"), make_grain("principle", "high"), make_grain("vision", "medium")]
score, detail = score_grain(grains_good)
check("3 healthy high-confidence cards → GRAIN > 0.7", score > 0.70, f"{score:.3f}")

grains_diseased = [make_grain("open_question", "low"), make_grain("assumption", "low")]
score_d, _ = score_grain(grains_diseased)
check("diseased cards → GRAIN < healthy cards", score_d < score, f"{score_d:.3f} vs {score:.3f}")

score_empty, detail_empty = score_grain([])
check("empty grains → 0.5 fallback", score_empty == 0.50, f"{score_empty}")
check("empty grains → 'no cited cards' detail", "no cited" in detail_empty)

# ══ GRIP scoring ══════════════════════════════════════════════════════════
print("\n── GRIP ──")

confident = "The C+R=C formula [P003] defines context plus reasoning equals conclusion [P003]. This is settled. Angel confirmed it explicitly [D012]."
grip_c, detail_c = score_grip(confident)
check("specific, no hedging → GRIP > 0.75", grip_c > 0.75, f"{grip_c:.3f}: {detail_c}")

hedgy = "I think this might possibly be the formula, but I'm not sure. It perhaps represents something."
grip_h, detail_h = score_grip(hedgy)
check("heavy hedging → GRIP < 0.60", grip_h < 0.60, f"{grip_h:.3f}: {detail_h}")

check("confident > hedgy GRIP", grip_c > grip_h)

empty_grip, _ = score_grip("")
check("empty response → 0.5 fallback", empty_grip == 0.50)

# ══ VEIN scoring ══════════════════════════════════════════════════════════
print("\n── VEIN ──")

card_content = (
    "context plus reasoning equals conclusion formula agent retrieval memory "
    "every concept instance strategy specific harness"
)
grains_for_vein = [make_grain(content=card_content)]

# Response that strongly overlaps card vocabulary
grounded_response = (
    "The formula context plus reasoning equals conclusion is Angel's core framework. "
    "Every concept in strategy — memory, retrieval, agents — is an instance of this formula. "
    "The harness implements C+R=C in practice."
)
vein_g, detail_g = score_vein(grounded_response, grains_for_vein)
check("grounded response → VEIN > 0.5", vein_g > 0.50, f"{vein_g:.3f}: {detail_g}")

# Response with no overlap
ungrounded_response = (
    "The weather in Barcelona is beautiful today. "
    "Marketing campaigns should target enterprise customers. "
    "This recommendation concerns financial projections only."
)
vein_u, detail_u = score_vein(ungrounded_response, grains_for_vein)
check("ungrounded response → VEIN < grounded", vein_u < vein_g, f"{vein_u:.3f} < {vein_g:.3f}")

check("empty response → 0.5 fallback", score_vein("", grains_for_vein)[0] == 0.50)
check("no grains → 0.5 fallback", score_vein("some text", [])[0] == 0.50)

# ══ TrustScore overall & level ════════════════════════════════════════════
print("\n── TrustScore ──")

ts_high = TrustScore(grain=0.85, grip=0.80, vein=0.82, knot=None)
check("high scores → overall > 0.8", ts_high.overall > 0.80, f"{ts_high.overall:.3f}")
check("high overall → VERIFIED level", ts_high.level == "VERIFIED")

ts_low = TrustScore(grain=0.30, grip=0.25, vein=0.28, knot=None)
check("low scores → overall < 0.4", ts_low.overall < 0.40, f"{ts_low.overall:.3f}")
check("low overall → LOW or UNTRUSTED level", ts_low.level in ("LOW", "UNTRUSTED"))

ts_mid = TrustScore(grain=0.55, grip=0.60, vein=0.50, knot=None)
check("mid scores → MODERATE level", ts_mid.level == "MODERATE", f"{ts_mid.overall:.3f}")

# KNOT excluded from overall
ts_knot = TrustScore(grain=0.70, grip=0.70, vein=0.70, knot=1.0)
ts_no_knot = TrustScore(grain=0.70, grip=0.70, vein=0.70, knot=None)
check("KNOT excluded from overall (same when knot=1.0 vs None)", ts_knot.overall == ts_no_knot.overall)

# ══ _bar helper ════════════════════════════════════════════════════════════
print("\n── _bar ──")
check("0.0 → all empty", _bar(0.0) == "░░░░░")
check("1.0 → all filled", _bar(1.0) == "▓▓▓▓▓")
check("0.5 → half filled", _bar(0.5) in ("▓▓▓░░", "▓▓░░░"))
check("bar always 5 chars", all(len(_bar(s/10)) == 5 for s in range(11)))

# ══ compute_trust_score + format ══════════════════════════════════════════
print("\n── compute_trust_score + format_trust_report ──")

# Build a minimal CARD_INDEX
now = time.time()
fake_card_index = {
    "P003": {
        "id": "P003",
        "type": "principle",
        "confidence": "high",
        "body": "context plus reasoning equals conclusion formula instance strategy every agent",
        "path": "/nonexistent/P003.md",  # will fallback to time.time() for mtime
    },
    "D020": {
        "id": "D020",
        "type": "decision",
        "confidence": "high",
        "body": "zartis harness provider model compete differentiate AI strategy",
        "path": "/nonexistent/D020.md",
    },
}

# Monkey-patch Path.stat() isn't practical; build_grains falls back on missing path
# Let's verify the function completes without error and returns a TrustScore
response_sample = (
    "The C+R=C formula [P003] — context plus reasoning equals conclusion — "
    "is the foundational strategy framework. Every AI concept is an instance of this formula. "
    "Zartis must build harnesses [D020], not compete on model quality."
)

ts = compute_trust_score(response_sample, ["P003", "D020"], fake_card_index)
check("compute_trust_score returns TrustScore", isinstance(ts, TrustScore))
check("GRAIN computed (no error)", 0.0 < ts.grain <= 1.0, f"{ts.grain:.3f}")
check("GRIP computed (citations boost)", ts.grip > 0.60, f"{ts.grip:.3f}")
check("VEIN computed (grounded response)", ts.vein > 0.0, f"{ts.vein:.3f}")
check("KNOT is None (single sample)", ts.knot is None)
check("overall in [0, 1]", 0.0 <= ts.overall <= 1.0, f"{ts.overall:.3f}")

report = format_trust_report(ts)
check("report contains GRAIN", "GRAIN" in report)
check("report contains GRIP", "GRIP" in report)
check("report contains KNOT", "KNOT" in report)
check("report contains VEIN", "VEIN" in report)
check("report contains Overall", "Overall" in report)
check("report contains trust level", ts.level in report)
check("report starts with ## Trust Score", report.startswith("## Trust Score"))
print()
print("Sample report output:")
for line in report.splitlines():
    print(f"  {line}")

# ══ build_grains fallback ══════════════════════════════════════════════════
print("\n── build_grains ──")
grains_built = build_grains(["P003", "MISSING"], fake_card_index)
check("build_grains skips missing IDs", len(grains_built) == 1)
check("build_grains uppercase normalizes", grains_built[0].card_id == "P003")
check("build_grains uses fallback mtime for missing path", grains_built[0].mtime > 0)

# ══ Summary ════════════════════════════════════════════════════════════════
print()
passed = sum(1 for ok, _ in _results if ok)
total = len(_results)
failed = [(name, ) for ok, name in _results if not ok]
print(f"{'='*50}")
print(f"Trust module: {passed}/{total} checks passed")
if failed:
    print("FAILED:")
    for (name,) in failed:
        print(f"  ✗ {name}")
print(f"{'='*50}")
sys.exit(0 if passed == total else 1)
