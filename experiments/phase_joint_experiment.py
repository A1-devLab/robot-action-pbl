"""Phase-aligned joint trajectories -> simple models, compared with the team's models.

DESIGN FIXED BEFORE LOOKING AT ANY RESULT (labels are not used to choose inputs):
  joints were chosen from fig2_phase_activity.png (movement only, no success/fail colouring)

  block H  hold phase [close_end, open_start) stretched to 0-1, 20 points
           joints l_sh_p, l_sh_r, l_el_p, l_wr_p, l_wr_r, l_hand_thumb_p      -> 120 values
  block R  fixed window around the release start open_start: -0.5 s .. +0.5 s,
           every 3rd frame (11 points); grasp is ~1 frame long so it is NOT stretched
           channels g (mean of 4 fingers), l_hand_thumb_y, l_el_p, l_sh_p    -> 44 values
  block G  arm pose (7 joints) at the grasp moment close_start                 -> 7 values
  retract is excluded (after the bottle is released, cannot cause the fall);
  episode number / durations are excluded (recording order).

  MAIN     H+R+G -> StandardScaler -> LogisticRegression(L2, C=0.1)
  others   ablations (H, R, G, H+R), PCA(90%) variant, DTW + 5-NN,
           and the team's models re-run on the very same splits.

Validation = the team's protocols (experiments/fourth_model_score_classifier.py):
  A  StratifiedKFold(5, shuffle) x seeds 0-9      B  6 recording blocks, leave one out
Everything that is fitted (scaler, PCA, logistic, DTW channel scaling, 4th-model input
selection) is fitted on the training fold only.

Caveat: that the release moment matters was already known from the team's PR #6 (which
used the videos). The window here is generic (+-0.5 s, no tuning), but this prior knowledge
is not zero.

Outputs: reports/phase_joint/
Run from the repo root: python -m experiments.phase_joint_experiment
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase_joint"

from src.data import load_dataset                     
from src.features_phase import extract_phase_features 
from src.phases import ARM, grip_signal, segment, state_series
from experiments.fourth_model_score_classifier import (
    POOL, protocol_a, protocol_b, score_rule, sklearn_model, trajectories)

HOLD_JOINTS = ("l_sh_p", "l_sh_r", "l_el_p", "l_wr_p", "l_wr_r", "l_hand_thumb_p")
REL_CHANNELS = ("g", "l_hand_thumb_y", "l_el_p", "l_sh_p")
N_HOLD = 20
REL_OFFSETS = np.arange(-15, 16, 3)      # frames around open_start (30 fps -> +-0.5 s)
SEED_NOTE = "seeds 0-9 (protocol A), 6 blocks (protocol B)"


def resample(x, n):
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x) if len(x) > 1 else np.full(n, x[0])


def episode_blocks(e):
    p = segment(e)
    S = {j: state_series(e, j) for j in set(HOLD_JOINTS) | set(ARM) | {"l_hand_thumb_y"}}
    S["g"] = grip_signal(e)
    hold = np.stack([resample(S[j][p.close_end:p.open_start], N_HOLD) for j in HOLD_JOINTS])  # (6, 20)
    idx = np.clip(p.open_start + REL_OFFSETS, 0, p.n_frames - 1)
    rel = np.stack([S[c][idx] for c in REL_CHANNELS])                                          # (4, 11)
    grasp = np.array([S[j][p.close_start] for j in ARM])                                       # (7,)
    return hold, rel, grasp


def whole_episode(e, n=40):
    """Same joints as H and R, but the WHOLE episode stretched to 0-1 (no phase alignment)."""
    chans = [state_series(e, j) for j in HOLD_JOINTS] + [grip_signal(e), state_series(e, "l_hand_thumb_y")]
    return np.concatenate([resample(c, n) for c in chans])


# ------------------------------------------------------------------ DTW + kNN
def dtw(a, b, band):
    """Multichannel DTW (a: (C, n), b: (C, m)), squared Euclidean cost, Sakoe-Chiba band."""
    n, m = a.shape[1], b.shape[1]
    cost = ((a[:, :, None] - b[:, None, :]) ** 2).sum(axis=0)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]


def dtw_knn(H, R, k=5):
    H, R = np.asarray(H), np.asarray(R)

    def fit_predict(tr, te, y):
        out = []
        # channel scaling from the training fold only
        hm, hs = H[tr].mean(axis=(0, 2), keepdims=True)[0], H[tr].std(axis=(0, 2), keepdims=True)[0]
        rm, rs = R[tr].mean(axis=(0, 2), keepdims=True)[0], R[tr].std(axis=(0, 2), keepdims=True)[0]
        Hz, Rz = (H - hm) / hs, (R - rm) / rs
        for t in te:
            d = np.array([dtw(Hz[t], Hz[s], 3) + dtw(Rz[t], Rz[s], 2) for s in tr])
            nearest = tr[np.argsort(d)[:k]]
            out.append(y[nearest].mean())
        decision = np.array(out)
        return decision, (decision >= 0.5).astype(int)
    return fit_predict


def logistic(C=0.1, pca=None):
    steps = [StandardScaler()] + ([PCA(pca, random_state=0)] if pca else []) + [LogisticRegression(C=C, max_iter=5000)]
    return lambda: make_pipeline(*steps)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    episodes = load_dataset(ROOT / "data")
    X10, y_series, meta = extract_phase_features(episodes)
    y = y_series.to_numpy()
    number = meta["episode_id"].str.extract(r"(\d+)")[0].astype(int).to_numpy()
    F_pool = pd.concat([X10, meta[["t_reach", "t_hold", "t_retract"]]], axis=1)[POOL]

    blocks = [episode_blocks(e) for e in episodes]
    H = np.array([b[0] for b in blocks])
    R = np.array([b[1] for b in blocks])
    G = np.array([b[2] for b in blocks])
    flat = {"H": H.reshape(len(y), -1), "R": R.reshape(len(y), -1), "G": G}
    HRG = np.hstack([flat["H"], flat["R"], flat["G"]])
    W = np.array([whole_episode(e) for e in episodes])

    models = {
        # --- mine
        "MAIN  phase-aligned H+R+G + LogReg C=0.1": sklearn_model(logistic(), HRG),
        "ablation H only (hold trajectory)": sklearn_model(logistic(), flat["H"]),
        "ablation R only (release window)": sklearn_model(logistic(), flat["R"]),
        "ablation G only (grasp pose)": sklearn_model(logistic(), flat["G"]),
        "ablation H+R": sklearn_model(logistic(), np.hstack([flat["H"], flat["R"]])),
        "variant H+R+G + PCA90% + LogReg C=0.1": sklearn_model(logistic(pca=0.9), HRG),
        "variant DTW(H,R) + 5-NN": dtw_knn(H, R),
        "control: same joints, WHOLE episode 0-1 (no phase alignment)": sklearn_model(logistic(), W),
        # --- team (re-run on identical splits)
        "team 4th: score>=50, inputs re-chosen in fold (honest)": score_rule(F_pool),
        "team trajectory 8x40 + LogReg C=0.1": sklearn_model(logistic(), trajectories(episodes)),
    }

    rows, wrong = [], {}
    for name, fp in models.items():
        a, w, _ = protocol_a(fp, y)
        b = protocol_b(fp, y, number)
        wrong[name] = w
        rows.append({"model": name, "A_acc": a["accuracy_mean"], "A_acc_std": a["accuracy_std"],
                     "A_bal": a["balanced_accuracy_mean"], "A_auc": a["roc_auc_mean"],
                     "B_acc": b["accuracy"], "B_auc": b["roc_auc"]})
        print(f"done: {name}", flush=True)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / "experiment_results.csv", index=False)

    # which episodes are missed (>= 50% of seeds) and their video failure type (post-hoc only)
    ann = pd.read_csv(ROOT / "reports/video_evidence/video_annotations.csv").set_index("ep")
    miss = pd.DataFrame(wrong)
    miss.insert(0, "episode", number)
    miss.insert(1, "label", y)
    miss.insert(2, "fail_type", ann.loc[number, "fail_type"].fillna("").to_numpy())
    miss.round(2).to_csv(OUT / "experiment_wrong_rates.csv", index=False)

    # interpretation: main model on all 48 (for reading the weights only, not for evaluation)
    model = logistic()().fit(HRG, y)
    coef = model[-1].coef_[0]
    nH, nR = flat["H"].shape[1], flat["R"].shape[1]
    cH = coef[:nH].reshape(len(HOLD_JOINTS), N_HOLD)
    cR = coef[nH:nH + nR].reshape(len(REL_CHANNELS), len(REL_OFFSETS))
    cG = coef[nH + nR:]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw={"width_ratios": [3, 2, 1]})
    for j, name in enumerate(HOLD_JOINTS):
        axes[0].plot(np.linspace(0, 1, N_HOLD), cH[j], label=name)
    axes[0].set_title("hold phase (0 = grasp done, 1 = release starts)")
    for c, name in enumerate(REL_CHANNELS):
        axes[1].plot(REL_OFFSETS / 30, cR[c], marker="o", ms=3, label=name)
    axes[1].axvline(0, color="k", lw=0.8, ls="--")
    axes[1].set_title("release window (0 = fingers start opening)")
    axes[1].set_xlabel("seconds")
    axes[2].barh(list(ARM), cG)
    axes[2].set_title("grasp pose")
    for ax in axes[:2]:
        ax.axhline(0, color="0.5", lw=0.6)
        ax.legend(fontsize=7)
        ax.set_ylabel("logistic weight (standardised input)")
    fig.suptitle("MAIN model weights, fit on all 48 for interpretation (+ = more success-like when the value is higher)")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_main_model_weights.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    blocks_abs = {"hold": np.abs(cH).sum(), "release": np.abs(cR).sum(), "grasp": np.abs(cG).sum()}
    (OUT / "experiment_summary.json").write_text(json.dumps(
        {"design": __doc__, "results": rows, "abs_weight_by_block": blocks_abs, "protocols": SEED_NOTE},
        indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print("\nsum |weight| by block:", {k: round(v, 2) for k, v in blocks_abs.items()})
    print("\nepisodes missed in >=50% of seeds by MAIN:")
    m = miss[miss["MAIN  phase-aligned H+R+G + LogReg C=0.1"] >= 0.5]
    print(m[["episode", "label", "fail_type", "MAIN  phase-aligned H+R+G + LogReg C=0.1",
             "team 4th: score>=50, inputs re-chosen in fold (honest)"]].to_string(index=False))


if __name__ == "__main__":
    main()
