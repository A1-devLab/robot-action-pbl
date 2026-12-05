"""Validate saved predictions and produce the task 7/8 report and figure."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/domain_evaluation'


def main():
    cfg = json.loads((OUT/'run_config.json').read_text())
    meta = pd.read_csv(OUT/'dataset_manifest.csv')
    preds = pd.read_csv(OUT/'task7_predictions.csv')
    rows = json.loads((OUT/'task7_metrics.json').read_text())
    df = pd.DataFrame(rows)
    folds = json.loads((OUT/'task7_folds.json').read_text())
    curves = json.loads((OUT/'task7_learning_curves.json').read_text())
    assert len(meta) == 91 and meta.uid.nunique() == 91
    assert len(preds) == len(cfg['seeds'])*4*2*len(meta)
    upstream = json.loads((OUT/'upstream_data_hashes.json').read_text())
    for entry in upstream:
        content = (ROOT/entry['path']).read_bytes().replace(b'\r\n', b'\n')
        actual = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        assert actual == entry['sha'], entry['path']
    for row in rows:
        part = preds[(preds.seed == row['seed']) & (preds.scenario == row['scenario']) & (preds.model == row['model'])]
        if row['subset'] != 'all':part = part[part.environment == row['subset']]
        assert len(part) == row['n'] and part.uid.nunique() == row['n']
        assert np.isclose(accuracy_score(part.label, part.prediction), row['accuracy'])
        assert np.isclose(balanced_accuracy_score(part.label, part.prediction), row['balanced_accuracy'])
        assert np.isclose(roc_auc_score(part.label, part.value), row['auc'])
    for fold in folds:
        assert not set(fold['train']) & set(fold['test'])
    for c in curves:
        f = next(f for f in folds if all(f[k] == c[k] for k in ('seed','scenario','fold')) and f['model'] == 'lstm')
        if c['inner_split']:
            train = set(meta.uid.iloc[c['inner_split']['train']])
            val = set(meta.uid.iloc[c['inner_split']['validation']])
            assert not train & val and train | val == set(f['train'])
            assert not (train | val) & set(f['test'])
    audit = dict(episodes=91, prediction_rows=len(preds), outer_model_fits=len(folds),
                 lstm_fits=len(curves), metrics_recomputed=True, outer_splits_disjoint=True,
                 inner_splits_disjoint=True, source_csvs_match_preprocess_branch=True)
    (OUT/'result_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    stats = df[df.subset == 'all'].groupby(['scenario','model'])[['accuracy','balanced_accuracy','auc']].agg(['mean','std'])
    stats.to_csv(OUT/'task7_summary.csv')
    scenario_names = {'real_to_sim':'real → sim', 'sim_to_real':'sim → real', 'mixed_cv':'real+sim 혼합 5-fold'}
    model_names = {'logistic_phase':'단계 특징 10개 + 로지스틱', 'v2_score':'기존 v2 점수',
                   'score_no_thumb':'엄지 제외 점수(보조)', 'lstm':'LSTM (NumPy CPU)'}
    lines = ['# 7·8번 실험 결과', '',
        '7번 학습·검증과 8번 점수·군집 적용을 로컬에서 실행했다. 기존 점수 방식이 이번 LSTM보다 높은 혼합 CV 정확도를 보였다. 그러나 real 기준을 sim에 옮기면 성공/실패 구분이 무너지며, 환경별 표준화만으로 해결되지 않았다.', '',
        '## 데이터와 적용한 코드', '',
        '- real 48개: 성공 27 / 실패 21. sim 43개: 성공 17 / 실패 26. 총 91개.',
        '- 데이터 91개 모두 전처리 브랜치의 Git blob 해시와 일치한다. 원본 CSV와 라벨을 바꾸지 않았다.',
        '- main: `77338214ba70de622f33333f8811d68ce7eb6d54`.',
        '- 4·6번 전처리: `feat/domain-preprocess`, `0da15b25c89f0e5295a50acffb7cf0a55d1148e9`를 로컬에 반영했다. 아직 main에 병합된 코드가 아니다.',
        '- LSTM 원본: PR #7, `abe01beb4f3f9f82b137a756ae1e0804239bfa4c`의 `src/lstm.py`를 함께 보존했다.',
        '- **5번 라벨 검토 완료 여부는 이 실험으로 확인하지 못했다. 현재 폴더 라벨을 정답으로 사용한 잠정 결과이며, 팀에서 라벨을 고치면 다시 실행해야 한다.**', '',
        '## 7번: 평가 방법', '',
        '- 입력 `(91, 40, 8)`: 일하는 팔 7관절 + grip 비율. 환경별 좌우·부호·시간 보정은 팀 전처리를 사용했다. 엄지는 LSTM 입력에서 제외했다.',
        '- grip은 상위 10%의 쥔 수준 대비 비율이므로 1을 초과할 수 있다. 엄밀한 [0,1] 클리핑을 추가하지 않았다.',
        '- real→sim: real 48개로 학습, sim 43개로 평가. sim→real은 반대다.',
        '- 혼합 CV: 환경×라벨로 층화한 5-fold. 같은 분할로 네 모델을 비교했다. seed 42, 43, 44를 모두 보고한다.',
        '- 표준화·점수 기준은 외부 학습 fold에서만 맞췄다. LSTM은 그 안에서 다시 클래스별 20%를 검증용으로 분리하고, 나머지만 표준화·증강에 사용했다. 평가 환경의 통계는 사용하지 않았다.',
        '- LSTM: hidden 8, mean pooling, dropout 0.3, L2 0.01, Adam lr 0.01, 150 epochs, 학습 데이터 증강 2배 추가. 내부 검증 손실이 가장 낮은 epoch를 선택했다.',
        '- **PyTorch 설치·다운로드가 불가능해 NumPy CPU LSTM을 구현해 실행했다. 실제 LSTM 게이트·BPTT·Adam을 사용하며 수치 미분으로 기울기를 검증했다. PyTorch PR 결과의 재현 수치가 아니다.** 같은 하이퍼파라미터라도 초기화·구현 차이로 결과는 달라질 수 있다.',
        '- 결과를 보고 하이퍼파라미터를 다시 조정하지 않았다. score/100은 성공 확률이 아닌 상대 점수다. 분류 기준은 50점으로 고정했다.', '',
        '### 평균 결과 (3개 seed)', '',
        '| 평가 | 모델 | 정확도 | 균형 정확도 | AUC |', '|---|---|---:|---:|---:|']
    for scenario in scenario_names:
        for model in model_names:
            s = stats.loc[(scenario, model)]
            lines.append(f"| {scenario_names[scenario]} | {model_names[model]} | {s['accuracy']['mean']:.1%} | {s['balanced_accuracy']['mean']:.1%} | {s['auc']['mean']:.3f} |")
    lines += ['', '혼합 CV의 seed 간 정확도 표준편차: ' + ', '.join(f"{model_names[m]} {stats.loc[('mixed_cv',m),('accuracy','std')]*100:.2f}%p" for m in model_names)+'. 이는 신뢰구간이 아니다.', '',
        'real→sim에서 기존 점수는 43개 모두 실패로 예측한다. sim에 실패가 26개라 정확도가 60.5%로 보이지만 균형 정확도는 50%다. sim→real의 LSTM도 세 seed 모두 실패만 예측해 정확도 43.8%, 균형 정확도 50%다. 정확도만 보고 전이 성능이 좋다고 해석하면 안 된다.', '',
        '![모델 비교](task7_comparison.png)', '',
        '## 8번: 점수·군집 적용', '',
        'real 기준 / sim 기준 / 두 환경을 합친 기준을 각각 만들고, 두 환경 모두에 점수와 군집을 부여했다. 각 경우 **점수 표준화와 KMeans 중심을 반드시 같은 참조 데이터로 학습**했다. sim 표준화 좌표를 real 기준 군집에 넣는 식으로 좌표계를 섞지 않는다.', '',
        '기존 v2의 carry·smooth·release 3축과 엄지를 제외한 carry·smooth 2축을 비교했다. 군집은 KMeans(k=3, n_init=50, seed=42). 군집 번호는 각 기준 내부의 ID라 서로 다른 기준 사이에서 같은 번호가 같은 유형을 의미하지 않는다. sim 영상으로 확인하지 않은 실패 원인 이름을 붙이지 않았다.', '',
        '| 점수 기준 | 평가 환경 | 평가 성격 | 기존 v2 정확도 | 균형 정확도 | AUC |', '|---|---|---|---:|---:|---:|']
    t8 = json.loads((OUT/'task8_metrics.json').read_text())
    for r in t8:
        if r['variant'] == 'v2_score':
            meaning = '미사용 환경 평가' if r['evaluation']=='held_out_domain' else '기준 데이터 포함: 기술 통계'
            lines.append(f"| {r['reference']} | {r['target']} | {meaning} | {r['accuracy']:.1%} | {r['balanced_accuracy']:.1%} | {r['auc']:.3f} |")
    lines += ['',
        '- real 데이터에 real 기준을 적용한 83.3%는 재적용 수치이며 일반화 성능이 아니다. 7번의 CV와 구분해야 한다.',
        '- sim 기준으로 다시 맞춰도 sim 자체 정확도는 48.8%, AUC 0.525다. 평균과 표준편차를 바꾸는 것만으로 성공/실패 분리가 좋아지지 않았다.',
        '- pooled v2 군집에서 sim 43개 중 42개가 한 군집에 몰리고, 해당 군집에는 real이 0개다. 군집과 환경의 ARI는 약 0.689로, 동작 품질보다 환경 차이를 강하게 반영한다.',
        '- 엄지 제외 보조 점수도 sim 기준에서 sim AUC 약 0.550에 그쳤다. 불확실한 엄지를 제외하는 것만으로 환경 차이가 해결되지는 않았다.',
        '- 결론: **두 환경 적용·분석은 완료했지만, 공통 점수나 실패 유형 군집의 타당성은 확보하지 못했다.** sim 라벨 확인과 영상 기반 특징 검토가 후속 과제다.', '',
        '## 해석 범위', '',
        '- 기존 점수의 특징·방향은 과거 real 영상과 라벨을 보고 선택했다. fold 안에서 평균·표준편차를 맞춰도 과거 특징 선택의 낙관성은 남는다.',
        '- 이번 데이터는 환경당 수십 개뿐이다. 혼합 CV의 높은 점수가 새로운 환경에서의 성능을 보장하지 않는다.',
        '- 30fps 보간은 시간 단위를 맞추는 처리이며, 낮은 fps sim에 없던 짧은 동작 정보를 복원하지는 못한다.', '',
        '## 재실행', '', '저장소 루트에서:', '', '```powershell',
        'python -m experiments.domain_evaluation --backend numpy --seeds 42 43 44 --epochs 150',
        'python -m experiments.report_domain_evaluation', '```', '',
        'NumPy/pandas/scikit-learn/matplotlib가 필요하다. PyTorch가 있는 환경에서는 `--backend torch --output reports/domain_evaluation_torch`로 팀 PR 모델을 별도로 실행할 수 있다(별도 결과로 비교). 현재 보고서 생성기는 기본 NumPy 결과 폴더를 읽는다.', '',
        '## 산출물', '',
        '- `dataset_manifest.csv`: 환경을 붙인 고유 ID, 라벨, 경로, SHA256.',
        '- `task7_predictions.csv`, `task7_metrics.json`, `task7_summary.csv`: 에피소드별 예측과 seed별/환경별 성능.',
        '- `task7_folds.json`, `task7_learning_curves.json`: 외부 분할, 내부 학습·검증 분할, 손실 곡선, 선택 epoch.',
        '- `task8_episodes.csv`, `task8_metrics.json`, `task8_cluster_profiles.csv`: 점수·군집·중심과 교차표.',
        '- `*_score_params.json`, `*_cluster_params.json`: 기준별 점수 통계·군집 중심과 참조 ID.',
        '- `result_audit.json`, `test_validation.json`: 결과 재계산·분할 검사·테스트 기록.', '',
        '외부 84회 모델 학습(그중 LSTM 21회), 예측 2,184행을 검증했다. 예측에서 정확도·균형 정확도·AUC를 다시 계산해 저장 지표와 일치하는지 확인했고, 외부/내부 분할 중복이 없음을 검사했다.', '',
        'unittest 46개 통과. PyTorch/pytest 미설치로 기존 pytest 전용 모듈 3개(test_lstm, test_data_domains, test_eda_real_vs_sim)는 실행하지 못했다. NumPy LSTM 수치 미분 검사, 학습·검증 분리, 외부 fold 중복/coverage, 군집·점수 좌표 일치 검사는 별도로 통과했다.', '']
    (OUT/'README.md').write_text('\n'.join(lines), encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    short = ['Real to sim', 'Sim to real', 'Mixed 5-fold CV']
    colors = ['#315d88','#27a17d','#d49e36','#9c669b']
    for ax, metric, title in zip(axes, ['accuracy','balanced_accuracy'], ['Accuracy', 'Balanced accuracy']):
        for j, (model, label) in enumerate(zip(model_names, ['Logistic (10 features)','Existing score v2','Score without thumb','LSTM (NumPy)'])):
            means = [stats.loc[(s,model),(metric,'mean')]*100 for s in scenario_names]
            errors = [stats.loc[(s,model),(metric,'std')]*100 for s in scenario_names]
            ax.bar(np.arange(3)+(j-1.5)*.19, means, .19, label=label, yerr=errors, capsize=2, color=colors[j])
        ax.set(xticks=np.arange(3), xticklabels=short, ylim=(0,100), ylabel='Percent', title=title)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes[1].axhline(50, color='gray', linestyle='--', linewidth=1)
    axes[0].legend(loc='lower left', fontsize=8)
    fig.suptitle('91 episodes | three seeds | error bars: seed standard deviation')
    fig.savefig(OUT/'task7_comparison.png', dpi=160)
    plt.close(fig)
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
