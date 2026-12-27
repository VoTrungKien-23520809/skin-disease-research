"""Check the thesis tables from aggregate files, optionally replay NB80–82."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
RUNS = {
    45: "DermNet-source",
    60: "HAM10000",
    69: "HAM10000",
    70: "DermNet",
    71: "HAM10000",
    72: "DermNet",
    73: "HAM10000",
    74: "HAM10000",
    76: "HAM10000",
    77: "HAM10000",
    78: "DermNet",
    79: "DermNet",
    80: "HAM10000",
    81: "DermNet",
}
METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_matrix(path, row, count):
    frame = pd.read_csv(path, index_col=0)
    assert list(frame.index) == list(frame.columns), path
    cm = frame.to_numpy()
    assert cm.sum() == count and (cm >= 0).all(), path
    tp = cm.diagonal()
    predicted, actual = cm.sum(0), cm.sum(1)
    scores = [
        tp.sum() / count,
        (tp / predicted.clip(min=1)).mean(),
        (tp / actual).mean(),
        (2 * tp / (predicted + actual)).mean(),
    ]
    np.testing.assert_allclose(
        scores, [row[m] for m in METRICS], rtol=0, atol=1e-10, err_msg=str(path)
    )


def run_rows(i, dataset):
    rows = []
    folder = RESULTS / f"NB{i}"
    count = {"HAM10000": 2003, "DermNet": 4000, "DermNet-source": 4002}[dataset]

    def add(head, row, matrix=None):
        if matrix:
            check_matrix(folder / matrix, row, count)
        rows.append(
            dict(
                run=f"NB{i}",
                dataset=dataset,
                head=head,
                test_images=count,
                **{k: row[k] for k in METRICS},
            )
        )

    if i == 45:
        add(
            "linear",
            load(folder / "test_summary.json")["metrics"]["source"],
            "test_source_confusion_matrix.csv",
        )
    elif i == 60:
        row = (
            pd.read_csv(folder / "test_comparison.csv")
            .query("head=='rbf_svm' and subset=='candidate_all'")
            .iloc[0]
        )
        add("rbf_svm", row, "rbf_svm_candidate_all_confusion.csv")
    elif i in (69, 70):
        add(
            "linear",
            load(folder / "test_summary.json")["test_selected"],
            "test_confusion_matrix.csv",
        )
    elif i in (71, 72):
        row = (
            pd.read_csv(folder / "heads_test_comparison.csv")
            .query("head=='rbf_svm'")
            .iloc[0]
        )
        report = pd.read_csv(folder / "heads_test_report_rbf_svm.csv", index_col=0)
        assert report.loc["macro avg", "support"] == count
        np.testing.assert_allclose(
            report.loc["macro avg", ["precision", "recall", "f1-score"]].to_numpy(
                float
            ),
            [row[k] for k in METRICS[1:]],
        )
        np.testing.assert_allclose(report.loc["accuracy", "precision"], row["accuracy"])
        add("rbf_svm", row)
    elif i in (80, 81):
        add(
            "ensemble",
            load(folder / "ensemble_summary.json")["test_val_chosen"],
            "test_confusion_val_chosen.csv",
        )
    else:
        best = load(folder / "heads_selection_lock.json")["best_family_by_validation"]
        scores = pd.read_csv(folder / "test_metrics_paper_style.csv")
        for head in ("finetuned_head", best):
            add(
                head,
                scores[scores["head"] == head].iloc[0],
                f"test_confusion_{head}.csv",
            )
        if i in (73, 74, 78):
            a = pd.read_csv(folder / "augmentation_counts.csv")
            assert (a.train_sau_tang_cuong == 4 * a.train_goc).all()
            assert a.iloc[-1].lop == "Tổng"
            assert (a.iloc[:-1, 1:6].sum() == a.iloc[-1, 1:6]).all()
            a = a.iloc[:-1]
            assert a.validation_giu_nguyen.sum() == (1550 if i == 78 else 801)
            assert a.train_goc.sum() == (14009 if i == 78 else 7211)
            assert a.test_giu_nguyen.sum() == count
    return rows


def summary():
    rows = [row for i, dataset in RUNS.items() for row in run_rows(i, dataset)]
    return pd.DataFrame(rows)


def check_split_comparison():
    """NB41 (image split) and NB44 (lesion split) agree with their confusion matrices."""
    image = load(RESULTS / "NB41/test_summary.json")
    lesion = load(RESULTS / "NB44/test_summary.json")
    scores = {k: image["test_metrics"][f"test_{k}"] for k in METRICS}
    check_matrix(RESULTS / "NB41/test_confusion_matrix.csv", scores, image["test_images"])
    check_matrix(
        RESULTS / "NB44/test_confusion_matrix.csv",
        lesion["models"]["dinov2_base"],
        lesion["test_images"],
    )


def check_gate():
    """Aggregate files of the input gate agree with each other."""
    report = load(RESULTS / "input_gate/gate_report.json")
    alerts = load(RESULTS / "input_gate/alerts_on_rejected.json")
    for mode, a in alerts.items():
        rates = report[mode]
        for r in [*rates["false_reject"].values(), *rates["detected"].values()]:
            assert r["pct"] == round(100 * r["k"] / r["n"], 2)
        coco = rates["detected"]["coco"]
        assert (a["test_images"], a["rejected"]) == (coco["n"], coco["k"])
        assert a["pct_of_rejected"] == round(100 * a["cancer_alert"] / a["rejected"], 2)


def replay_gate():
    """Refit the input gate from the saved features and compare it with the deployed one."""
    source, out = BASE / "inputs/input_gate", BASE / "reproduced/input_gate"
    out.mkdir(parents=True, exist_ok=True)
    script = BASE / "scripts/input_gate/5_train_gate.py"
    env = {**os.environ, "DERMA_DATA": str(BASE / "inputs"), "GATE_INPUTS": str(source)}
    subprocess.run(
        [sys.executable, "-X", "utf8", str(script), "input_gate.npz"], cwd=out, env=env, check=True
    )
    new, old = np.load(out / "input_gate.npz"), np.load(source / "input_gate.npz")
    for mode in ("clinical", "dermoscopy"):
        for part in ("weight", "bias"):
            np.testing.assert_allclose(new[f"{mode}_{part}"], old[f"{mode}_{part}"], atol=1e-6)
    got, expected = (
        load(folder / "gate_report.json") for folder in (out, RESULTS / "input_gate")
    )
    for report in (got, expected):
        for mode in ("clinical", "dermoscopy"):
            report[mode]["threshold_on_logit"] = round(report[mode]["threshold_on_logit"], 6)
    assert got == expected
    assert load(out / "coco_test.json") == load(source / "coco_test.json")
    print("The refitted input gate matched the deployed weights and the archived report.")


def replay():
    for name, digest in load(BASE / "input_hashes.json").items():
        path = BASE / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise SystemExit(f"Missing or modified private input: {name}")
    for script, arg in [
        ("ensemble", "ham"),
        ("ensemble", "derm"),
        ("mel_alert_rule", "select"),
        ("mel_alert_rule", "test"),
    ]:
        subprocess.run(
            [sys.executable, "-X", "utf8", str(BASE / "scripts" / f"{script}.py"), arg],
            check=True,
        )
    for n, files in [
        (80, ["ensemble_summary"]),
        (81, ["ensemble_summary"]),
        (82, ["selected_rule", "test_before_after"]),
    ]:
        run = next((BASE / "reproduced").glob(f"{n}_*"))
        for stem in files:
            name = stem + ".json"
            assert load(run / name) == load(RESULTS / f"NB{n}" / name), name
        if n in (80, 81):
            for tag in ("equal", "val_chosen"):
                file = f"test_confusion_{tag}.csv"
                pd.testing.assert_frame_equal(
                    pd.read_csv(run / file), pd.read_csv(RESULTS / f"NB{n}" / file)
                )
    subprocess.run(
        [sys.executable, "-X", "utf8", str(BASE / "scripts/sensitivity.py")], check=True
    )
    assert load(BASE / "reproduced/sensitivity.json") == load(
        RESULTS / "sensitivity.json"
    )
    replay_gate()
    print("NB80, NB81 and NB82 matched the archived summaries and ensemble matrices.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="Requires the private inputs folder"
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run verification without Python optimization.")
    expected = summary()
    pd.testing.assert_frame_equal(
        expected, pd.read_csv(RESULTS / "comparison.csv"), atol=1e-10, rtol=0
    )
    alerts = load(RESULTS / "NB82/test_before_after.json")
    assert [alerts[k]["mel_reference"] for k in ("old_A", "new")] == [23, 14]
    assert [alerts[k]["benign_alert"] for k in ("old_A", "new")] == [100, 138]
    check_gate()
    check_split_comparison()
    print(
        f"Verified {len(expected)} classification rows, augmentation counts, NB82 alert counts, input gate rates and the NB41/NB44 split comparison."
    )
    if args.replay:
        replay()
