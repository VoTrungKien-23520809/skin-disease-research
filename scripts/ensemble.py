"""NB80 and NB81: validation-weighted softmax ensembles."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "inputs"
DATASETS = {
    "ham": {
        "manifest": "experiment41_mohan_ham10000_split_seed42/ham10000_mohan_candidate_split_seed42.csv",
        "id": "image_id",
        "label": "dx",
        "sort": None,
        "runs": {
            "NB69": "69_ham10000_dinov2b_448_llrd_ema_tta/mohan_448px_full_seed42",
            "NB73": "73_ham10000_aug4x_dinov2b_cbam/mohan_448px_full_seed42",
            "NB74": "74_ham10000_aug4x_b2_cbam_from_nb60/mohan_260px_full_seed42",
            "NB76": "76_ham10000_nb69_continue/mohan_448px_full_seed42",
            "NB77": "77_ham10000_dinov2b_518_seed43/mohan_518px_full_seed43",
        },
        "output": "80_ensemble_ham10000",
    },
    "derm": {
        "manifest": "70_dermnet23_mohan_random_split_dinov2b_392/dermnet23_mohan_random_split_seed42.csv",
        "id": "relative_path",
        "label": "class_name",
        "sort": "relative_path",
        "runs": {
            "NB70": "70_dermnet23_mohan_random_split_dinov2b_392/random_split_392px_full_seed42",
            "NB78": "78_dermnet23_aug4x_b2_cbam/random_split_300px_full_seed42",
            "NB79": "79_dermnet23_dinov2b_448_seed43/random_split_448px_full_seed43",
        },
        "output": "81_ensemble_dermnet23",
    },
}


def metrics(y, scores, n):
    pred = scores.argmax(1)
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y, pred), 1)
    diag, true, made = (
        np.diag(cm).astype(float),
        cm.sum(1).astype(float),
        cm.sum(0).astype(float),
    )
    total, correct = true.sum(), diag.sum()
    precision = np.divide(diag, made, out=np.zeros(n), where=made > 0)
    recall = np.divide(diag, true, out=np.zeros(n), where=true > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(n),
        where=(precision + recall) > 0,
    )
    pe = (true * made).sum() / total**2
    mcc = (correct * total - (made * true).sum()) / np.sqrt(
        (total**2 - (made**2).sum()) * (total**2 - (true**2).sum())
    )
    top3 = (np.argsort(-scores, 1)[:, :3] == y[:, None]).any(1).mean()
    return {
        "images": int(total),
        "correct": int(correct),
        "accuracy": correct / total,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "weighted_f1": (true / total * f1).sum(),
        "cohen_kappa": (correct / total - pe) / (1 - pe),
        "mcc": mcc,
        "top3_accuracy": top3,
    }, cm


def main(name):
    spec = DATASETS[name]
    manifest = pd.read_csv(ROOT / spec["manifest"], dtype=str, keep_default_na=False)
    if spec["sort"]:
        manifest = manifest.sort_values(spec["sort"]).reset_index(drop=True)
    labels = sorted(manifest[spec["label"]].unique())
    manifest["target"] = manifest[spec["label"]].map(
        {label: i for i, label in enumerate(labels)}
    )
    parts = {
        split: group.reset_index(drop=True)
        for split, group in manifest.groupby("split")
    }
    y_val, y_test = (
        parts["validation"]["target"].to_numpy(),
        parts["test"]["target"].to_numpy(),
    )

    val, test, info = {}, {}, {}
    for model, folder in spec["runs"].items():
        run = ROOT / folder
        if not (run / "test_predictions.csv").is_file():
            raise FileNotFoundError(f"{model}: missing inputs in {run}")
        ids = pd.read_csv(
            run / "test_predictions.csv", dtype=str, keep_default_na=False
        )[spec["id"]].to_numpy()
        if not np.array_equal(ids, parts["test"][spec["id"]].to_numpy()):
            raise ValueError(f"{model}: thứ tự ảnh test khác manifest")
        tta = json.loads((run / "selection_lock.json").read_text(encoding="utf-8"))[
            "tta"
        ]
        val[model], test[model] = (
            np.load(run / f"validation_proba_{tta}.npy"),
            np.load(run / f"test_proba_{tta}.npy"),
        )
        if len(val[model]) != len(y_val):
            raise ValueError(f"{model}: số ảnh validation khác")
        single_val, _ = metrics(y_val, val[model], len(labels))
        single_test, _ = metrics(y_test, test[model], len(labels))
        info[model] = {
            "tta": tta,
            "val_accuracy": single_val["accuracy"],
            "test_accuracy": single_test["accuracy"],
            "test_macro_f1": single_test["macro_f1"],
        }
        print(
            f"{model}: TTA {tta} | val {single_val['accuracy']:.4f} | test {single_test['accuracy']:.4f}"
        )
    models = list(val)
    if len(models) < 2:
        raise SystemExit("Cần ít nhất 2 model đã chạy xong.")

    levels = (0, 0.5, 1, 1.5, 2) if len(models) <= 3 else (0, 1, 2)
    rows = []
    for weights in itertools.product(levels, repeat=len(models)):
        if sum(weights) == 0:
            continue
        pv = sum(w * val[m] for w, m in zip(weights, models))
        v, _ = metrics(y_val, pv, len(labels))
        rows.append(
            {
                "weights": dict(zip(models, weights)),
                "val_accuracy": v["accuracy"],
                "val_macro_f1": v["macro_f1"],
            }
        )
    rows.sort(key=lambda r: (r["val_accuracy"], r["val_macro_f1"]), reverse=True)
    chosen = rows[0]["weights"]
    equal = dict.fromkeys(models, 1)

    out = BASE / "reproduced" / spec["output"]
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "method": "trung bình xác suất softmax, trọng số chọn trên validation; test mở sau khi chọn",
        "models": info,
        "chosen_weights": chosen,
        "validation_top10": rows[:10],
    }
    for tag, weights in (("val_chosen", chosen), ("equal", equal)):
        pt = sum(w * test[m] for m, w in weights.items())
        summary, cm = metrics(y_test, pt, len(labels))
        report[f"test_{tag}"] = summary
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(
            out / f"test_confusion_{tag}.csv"
        )
        np.save(out / f"test_proba_{tag}.npy", pt / sum(weights.values()))
        if name == "derm":
            preds = pd.read_csv(ROOT / spec["runs"]["NB70"] / "test_predictions.csv")
            mask = (
                preds["no_exact_or_phash_duplicate"].astype(str).eq("True").to_numpy()
            )
            report[f"test_{tag}"]["accuracy_no_duplicate"] = float(
                (pt.argmax(1)[mask] == y_test[mask]).mean()
            )
            report[f"test_{tag}"]["images_no_duplicate"] = int(mask.sum())
    (out / "ensemble_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    print(
        "Trọng số chọn trên validation:", chosen, f"| val {rows[0]['val_accuracy']:.4f}"
    )
    for tag in ("val_chosen", "equal"):
        s = report[f"test_{tag}"]
        print(
            f"Test ({tag}): acc {s['accuracy']:.4f} | macro-F1 {s['macro_f1']:.4f} | top-3 {s['top3_accuracy']:.4f}"
        )
    print("Đã lưu:", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ham")
