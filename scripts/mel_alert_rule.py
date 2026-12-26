"""NB82: select a melanoma alert rule on validation, then evaluate on test."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "inputs"
OUT = BASE / "reproduced" / "82_ham10000_mel_alert_rule"
OUT.mkdir(parents=True, exist_ok=True)
NB69 = ROOT / "69_ham10000_dinov2b_448_llrd_ema_tta/mohan_448px_full_seed42"
MANIFEST = (
    ROOT
    / "experiment41_mohan_ham10000_split_seed42/ham10000_mohan_candidate_split_seed42.csv"
)
CLS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
AK, BCC, MEL = 0, 1, 4
BENIGN = [2, 3, 5, 6]
GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.12, 0.15]
LOW = 0.5  # nguong 'chua chac chan' cua may chu (khong doi)


def levels(P, rule):
    """0 = tham khao, 1 = nen di kham som, 2 = chua chac chan (uu tien cao nhat)."""
    kind, p = rule["kind"], rule.get("params", {})
    order = np.argsort(-P, axis=1)[:, :3]
    top3 = np.zeros_like(P, dtype=bool)
    np.put_along_axis(top3, order, True, axis=1)
    old_bcc_ak = (top3[:, BCC] & (P[:, BCC] >= 0.15)) | (
        top3[:, AK] & (P[:, AK] >= 0.15)
    )
    if kind == "A":
        alert = old_bcc_ak | (top3[:, MEL] & (P[:, MEL] >= 0.15))
    elif kind == "B":
        alert = old_bcc_ak | (top3[:, MEL] & (P[:, MEL] >= p["t_mel"]))
    elif kind == "C":
        alert = old_bcc_ak | (P[:, MEL] >= p["t_mel"])
    elif kind == "D":
        alert = (
            (P[:, MEL] >= p["t_mel"])
            | (P[:, BCC] >= p["t_bcc"])
            | (P[:, AK] >= p["t_akiec"])
        )
    elif kind == "E":
        alert = P[:, [AK, BCC, MEL]].sum(1) >= p["t"]
    else:
        raise ValueError(kind)
    lev = np.where(alert, 1, 0)
    lev[P.max(1) < LOW] = 2
    return lev


def metrics(P, y, lev, lesion=None):
    mel, ben = y == MEL, np.isin(y, BENIGN)
    mal = np.isin(y, [AK, BCC, MEL])
    al = lev > 0
    r = {
        "images": len(y),
        "mel_total": int(mel.sum()),
        "mel_soon": int((mel & (lev == 1)).sum()),
        "mel_uncertain": int((mel & (lev == 2)).sum()),
        "mel_reference": int((mel & (lev == 0)).sum()),
        "mel_alert_recall": float(al[mel].mean()),
        "mel_FNR": float(1 - al[mel].mean()),
        "bcc_akiec_reference": int((np.isin(y, [AK, BCC]) & (lev == 0)).sum()),
        "malignant_alert_recall": float(al[mal].mean()),
        "benign_total": int(ben.sum()),
        "benign_alert": int((ben & al).sum()),
        "benign_alert_rate_FPR": float(al[ben].mean()),
        "benign_specificity": float(1 - al[ben].mean()),
        "alert_precision_malignant": float(mal[al].mean())
        if al.any()
        else float("nan"),
        "alert_precision_mel": float(mel[al].mean()) if al.any() else float("nan"),
        "total_alert": int(al.sum()),
        "total_alert_rate": float(al.mean()),
        "soon_total": int((lev == 1).sum()),
        "uncertain_total": int((lev == 2).sum()),
        "per_class_alert_rate": {
            c: float(al[y == i].mean()) for i, c in enumerate(CLS)
        },
    }
    return r


def candidates():
    yield {"kind": "A", "params": {}}
    for t in GRID:
        yield {"kind": "B", "params": {"t_mel": t}}
        yield {"kind": "C", "params": {"t_mel": t}}
        yield {"kind": "E", "params": {"t": t}}
    for a, b, c in itertools.product(GRID, GRID, GRID):
        yield {"kind": "D", "params": {"t_mel": a, "t_bcc": b, "t_akiec": c}}


def name(rule):
    return rule["kind"] + "".join(f" {k}={v}" for k, v in rule["params"].items())


def load(split):
    m = pd.read_csv(MANIFEST)
    s = m[m.split == split].reset_index(drop=True)
    P = np.load(NB69 / f"{split}_proba_hflip.npy")
    y = s.dx.map({c: i for i, c in enumerate(CLS)}).values
    assert len(P) == len(y)
    return P, y, s


COMPLEXITY = {"A": 0, "B": 1, "C": 1, "E": 2, "D": 3}


def select():
    P, y, s = load("validation")
    assert abs((P.argmax(1) == y).mean() - 0.9313358302122348) < 1e-9
    base = metrics(P, y, levels(P, {"kind": "A"}))
    rows = []
    for rule in candidates():
        r = metrics(P, y, levels(P, rule))
        r.pop("per_class_alert_rate")
        rows.append({"rule": name(rule), "kind": rule["kind"], **rule["params"], **r})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "validation_sweep.csv", index=False)
    ok = df[
        (df.benign_alert_rate_FPR <= base["benign_alert_rate_FPR"] + 0.05 + 1e-12)
        & (df.bcc_akiec_reference <= base["bcc_akiec_reference"])
    ].copy()
    ok["cx"] = ok.kind.map(COMPLEXITY)
    ok["thr"] = (
        ok[["t_mel", "t", "t_bcc", "t_akiec"]].min(axis=1, skipna=True).fillna(1)
    )
    ok = ok.sort_values(
        ["mel_reference", "benign_alert_rate_FPR", "cx", "thr"],
        ascending=[True, True, True, False],
    )
    best = ok.iloc[0]
    if best.mel_reference >= base["mel_reference"]:
        best = df[df.kind == "A"].iloc[0]
    rule = next(r for r in candidates() if name(r) == best.rule)
    # bootstrap theo ton thuong
    rng = np.random.default_rng(42)
    les = s.lesion_id.values
    uniq = np.unique(les)
    idx_by = {l: np.where(les == l)[0] for l in uniq}
    lv_new, lv_old = levels(P, rule), levels(P, {"kind": "A"})
    boots = []
    for _ in range(2000):
        pick = np.concatenate([idx_by[l] for l in rng.choice(uniq, len(uniq))])
        yy = y[pick]
        mel = yy == MEL
        ben = np.isin(yy, BENIGN)
        boots.append(
            [
                ((lv_new[pick] == 0) & mel).sum() - ((lv_old[pick] == 0) & mel).sum(),
                (lv_new[pick] > 0)[ben].mean() - (lv_old[pick] > 0)[ben].mean(),
            ]
        )
    boots = np.array(boots)
    out = {
        "selected_on": "validation (801 anh)",
        "test_opened": False,
        "rule": rule,
        "rule_name": name(rule),
        "candidates_total": len(df),
        "candidates_passing_constraints": len(ok),
        "validation_baseline_A": base,
        "validation_selected": metrics(P, y, lv_new),
        "bootstrap_lesion_2000": {
            "delta_mel_reference_CI95": np.percentile(
                boots[:, 0], [2.5, 97.5]
            ).tolist(),
            "delta_benign_alert_rate_CI95": np.percentile(
                boots[:, 1], [2.5, 97.5]
            ).tolist(),
        },
        "top10_passing": ok.head(10)[
            [
                "rule",
                "mel_reference",
                "benign_alert_rate_FPR",
                "total_alert_rate",
                "bcc_akiec_reference",
            ]
        ].to_dict("records"),
    }
    (OUT / "selected_rule.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


def test():
    sel = json.loads((OUT / "selected_rule.json").read_text(encoding="utf8"))
    rule = sel["rule"]
    P, y, s = load("test")
    t = pd.read_csv(NB69 / "test_predictions.csv")
    assert (t.image_id.values == s.image_id.values).all()
    pred = P.argmax(1)
    assert (pred == t.predicted_id.values).all()
    res = {}
    for key, r in [("old_A", {"kind": "A"}), ("new", rule)]:
        lv = levels(P, r)
        res[key] = metrics(P, y, lv)
        new = t.lesion_new.values
        res[key]["new_lesions"] = metrics(P[new], y[new], lv[new])
        res[key]["new_lesions"].pop("per_class_alert_rate")
    res["classification_unchanged"] = {"accuracy": float((pred == y).mean())}
    (OUT / "test_before_after.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False)
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    {"select": select, "test": test}[sys.argv[1]]()
