"""Paired errors and sensitivity to lesion overlap or duplicate fingerprints."""

import json
from math import comb

import numpy as np
import pandas as pd
from ensemble import BASE, DATASETS, ROOT, metrics


def subset(y, p, mask):
    scores, cm = metrics(y[mask], p[mask], p.shape[1])
    out = {k: scores[k] for k in ("images", "correct", "accuracy", "macro_f1")}
    if p.shape[1] == 7:
        out.update(mel_correct=int(cm[4, 4]), mel_total=int(cm[4].sum()))
    return out


def compute():
    report = {}
    for key, reference in (("ham", "NB69"), ("derm", "NB70")):
        spec = DATASETS[key]
        frame = pd.read_csv(ROOT / spec["runs"][reference] / "test_predictions.csv")
        y = frame.target.to_numpy()
        pred = frame.predicted_id.to_numpy()
        scores = np.load(
            BASE / "reproduced" / spec["output"] / "test_proba_val_chosen.npy"
        )
        if key == "ham":
            mask = frame.lesion_new.to_numpy()
            model = np.load(ROOT / spec["runs"][reference] / "test_proba_hflip.npy")
            np.testing.assert_array_equal(pred, model.argmax(1))
            wins = int(((pred != y) & (scores.argmax(1) == y)).sum())
            losses = int(((pred == y) & (scores.argmax(1) != y)).sum())
            n = wins + losses
            p = min(
                1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
            )
            report["HAM10000"] = {
                "lesion_groups": int(frame.lesion_id.nunique()),
                "test_images_seen_lesion_train": int(frame.lesion_seen_in_train.sum()),
                "test_images_seen_lesion_validation_only": int(
                    frame.lesion_seen_only_in_validation.sum()
                ),
                "NB80_only_correct": wins,
                "NB69_only_correct": losses,
                "mcnemar_exact_two_sided_image_level": p,
                "NB69_new_lesions": subset(y, model, mask),
                "NB80_new_lesions": subset(y, scores, mask),
            }
        else:
            mask = frame.no_exact_or_phash_duplicate.to_numpy()
            report["DermNet"] = {
                "test_images_flagged": int((~mask).sum()),
                "test_images_exact": int(
                    frame.duplicate_sha256_in_train_or_validation.sum()
                ),
                "NB70_linear_accuracy_unflagged": float((pred[mask] == y[mask]).mean()),
                "NB81_unflagged": subset(y, scores, mask),
            }
    return report


if __name__ == "__main__":
    stats = compute()
    text = json.dumps(stats, indent=2, ensure_ascii=False)
    (BASE / "reproduced" / "sensitivity.json").write_text(text + "\n", encoding="utf-8")
    print(text)
