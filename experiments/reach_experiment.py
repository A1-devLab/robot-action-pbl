"""Experiment 2: compact REACH-phase summary features added to the team's phase features.

What changed after experiment 1 (RESULTS.md):
  - raw trajectories (120+ values) do not work with 48 episodes  -> a few summary numbers
  - the reach phase (before the grasp) carried most of the usable signal (AUC 0.72)
    -> describe the reach phase with 6 interpretable numbers

DESIGN FIXED BEFORE RUNNING (definitions use no labels):
  reach = frames [0, close_start); arm = 7 left-arm joints; v = joint velocity after a
  5-frame moving average (src.features_phase.velocity); speed = |v|_2 over the 7 joints
    reach_straightness  |S_end - S_start|_2 / sum_t |S_t+1 - S_t|_2  (1 = perfectly direct path)
    reach_pauses        runs of speed < 0.12 rad/s lasting >= 0.2 s (same rule as pauses_hold)
    reach_reversals     velocity sign changes (9-frame average) summed over the 7 arm joints
    reach_jerk          log mean squared change of acceleration of the arm (smoothness)
    approach_speed      mean speed in the last 0.5 s before close_start (slow, careful approach?)
    thumb_preshape      fraction of the reach elapsed when thumb yaw first exceeds 0.75 rad
                        (half of fully open ~1.5 rad); 1.0 if it never does

  Models (all compared on the team's splits: A = 5-fold x seeds 0-9, B = 6 recording blocks)
    E2-main   team 4th rule (equal-weight score >= 50, 4 inputs chosen INSIDE each training
              fold by |AUC-0.5| with |r| < 0.9) on pool = team 13 + reach 6
    E2-logreg 10 phase features + 6 reach features -> StandardScaler -> LogReg C=0.1 (no selection)
    E2-reach  6 reach features only -> LogReg C=0.1
  references: team 4th (pool 13), 10 phase features + LogReg C=0.1, raw reach trajectory (exp1 d3)

Honesty notes
  - "Look at the reach phase" came from experiment 1 results, so E2 numbers are mildly optimistic.
  - Reach behaviour may track the operator's practice (recording order) rather than task quality;
    the Spearman correlation of each reach feature with the episode number is reported (no labels).
  - Recording-order check: out-of-fold decisions of the team 4th model and the raw reach
    trajectory are compared inside episodes 1-24 and 25-48 separately (reach_order_check.json).

Run from the repo root: python -m experiments.reach_experiment
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.classify import EqualWeightClassifier
from src.data import load_dataset
from src.features_phase import (PAUSE_FRAMES, PAUSE_SPEED, count_runs,
                                extract_phase_features, moving_average, velocity)
from src.phases import ARM, FPS, segment, state_series
from experiments.fourth_model_score_classifier import (
    POOL, protocol_a, protocol_b, sklearn_model)
from experiments.phase_joint_diagnostics import piece
from experiments.phase_joint_experiment import OUT, ROOT, logistic

REACH = ("reach_straightness", "reach_pauses", "reach_reversals", "reach_jerk",
         "approach_speed", "thumb_preshape")
THUMB_OPEN = 0.75


def reach_features(e):
    p = segment(e)
    end = max(p.close_start, 2)
    S = np.stack([state_series(e, j) for j in ARM])                # (7, T)
    V = np.stack([velocity(s) for s in S])                         # rad/s
    speed = np.sqrt((V ** 2).sum(axis=0))
    Sr, Vr = S[:, :end], V[:, :end]
    path = np.linalg.norm(np.diff(Sr, axis=1), axis=0).sum()
    net = np.linalg.norm(Sr[:, -1] - Sr[:, 0])
    rev = 0
    for s in Sr:
        v = np.gradient(moving_average(s, 9))
        sg = np.sign(v[v != 0])
        rev += int((sg[1:] != sg[:-1]).sum())
    acc = np.gradient(Vr, axis=1) * FPS
    jerk = np.gradient(acc, axis=1) * FPS
    last = speed[max(0, end - int(0.5 * FPS)):end]
    thumb = state_series(e, "l_hand_thumb_y")[:end]
    above = np.where(thumb > THUMB_OPEN)[0]
    return {
        "reach_straightness": float(net / path) if path > 0 else 1.0,
        "reach_pauses": float(count_runs(speed[:end] < PAUSE_SPEED, PAUSE_FRAMES)),
        "reach_reversals": float(rev),
        "reach_jerk": float(np.log((jerk ** 2).sum(axis=0).mean() + 1e-12)),
        "approach_speed": float(last.mean()),
        "thumb_preshape": float(above[0] / end) if len(above) else 1.0,
    }


def score_rule_logged(F, log):
    """Team 4th rule; records which inputs each training fold chose."""
    def fit_predict(tr, te, y):
        model = EqualWeightClassifier().fit(F.iloc[tr], y[tr])
        log.append(dict(model.directions_))
        return model.decision_function(F.iloc[te]).to_numpy(), model.predict(F.iloc[te])
    return fit_predict


def main():
    episodes = load_dataset(ROOT / "data")
    X10, ys, meta = extract_phase_features(episodes)
    y = ys.to_numpy()
    number = meta["episode_id"].str.extract(r"(\d+)")[0].astype(int).to_numpy()
    team13 = pd.concat([X10, meta[["t_reach", "t_hold", "t_retract"]]], axis=1)[POOL]
    Rf = pd.DataFrame([reach_features(e) for e in episodes])[list(REACH)]
    Rf.insert(0, "episode", number)
    Rf.round(4).to_csv(OUT / "reach_features.csv", index=False)
    Rf = Rf.drop(columns="episode")
    pool19 = pd.concat([team13, Rf], axis=1)

    logs = {"E2-main": [], "team 4th": []}
    raw_reach = np.array([piece(e, 0, segment(e).close_start + 1) for e in episodes])
    models = {
        "E2-main   4th rule, pool = team 13 + reach 6 (in-fold selection)": score_rule_logged(pool19, logs["E2-main"]),
        "E2-logreg phase 10 + reach 6 -> LogReg C=0.1": sklearn_model(logistic(), pd.concat([X10, Rf], axis=1)),
        "E2-reach  reach 6 only -> LogReg C=0.1": sklearn_model(logistic(), Rf),
        "ref team 4th (pool 13, in-fold selection)": score_rule_logged(team13, logs["team 4th"]),
        "ref phase 10 -> LogReg C=0.1": sklearn_model(logistic(), X10),
        "ref raw reach trajectory (exp1 d3)": sklearn_model(logistic(), raw_reach),
    }
    rows = []
    for name, fp in models.items():
        a, _, _ = protocol_a(fp, y)
        b = protocol_b(fp, y, number)
        rows.append({"model": name, "A_acc": a["accuracy_mean"], "A_acc_std": a["accuracy_std"],
                     "A_auc": a["roc_auc_mean"], "B_acc": b["accuracy"], "B_auc": b["roc_auc"]})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / "reach_experiment_results.csv", index=False)

    # label-free check: does each reach feature just follow the recording order?
    order = {c: round(float(spearmanr(Rf[c], number)[0]), 2) for c in REACH}
    # post-hoc (labels): single-feature AUC on all 48, for explanation only
    single = {c: round(float(roc_auc_score(y, Rf[c])), 2) for c in REACH}
    picks = {k: (pd.Series([c for d in v for c in d]).value_counts() / len(v)).round(2).to_dict()
             for k, v in logs.items()}

    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print("\nSpearman with episode number (recording order):", order)
    print("single-feature AUC on all 48 (post-hoc):", single)
    print("\ninput chosen per training fold (share of 60 fits):")
    for k, v in picks.items():
        print(" ", k, v)
    # recording-order check: does a model only follow the episode number?
    # (out-of-fold decisions of protocol A, AUC inside each half of the recording order)
    first, second = number <= 24, number > 24
    order_check = {"episode_number_alone_auc": round(float(roc_auc_score(y, number)), 3)}
    for name, fp in {"team 4th": score_rule_logged(team13, []),
                     "raw reach trajectory": sklearn_model(logistic(), raw_reach)}.items():
        _, _, d = protocol_a(fp, y)
        order_check[name] = {"oof_auc": round(float(roc_auc_score(y, d)), 3),
                             "auc_within_1_24": round(float(roc_auc_score(y[first], d[first])), 3),
                             "auc_within_25_48": round(float(roc_auc_score(y[second], d[second])), 3),
                             "spearman_with_episode_number": round(float(spearmanr(d, number)[0]), 2)}
    print("\nrecording-order check:", json.dumps(order_check, indent=2))
    (OUT / "reach_order_check.json").write_text(json.dumps(order_check, indent=2), encoding="utf-8")

    (OUT / "reach_experiment_summary.json").write_text(json.dumps(
        {"design": __doc__, "results": rows, "spearman_episode_number": order,
         "single_auc_posthoc": single, "fold_picks": picks}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
