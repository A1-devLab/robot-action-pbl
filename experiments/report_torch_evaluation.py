"""Audit the PyTorch rerun and write its Korean comparison report."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/domain_evaluation_torch'
PREV = ROOT/'reports/domain_evaluation'


def main():
    cfg = json.loads((OUT/'run_config.json').read_text())
    cfg['torch'] = torch.__version__
    cfg['caveats'] = [s for s in cfg['caveats'] if not s.startswith('NumPy backend')]
    (OUT/'run_config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    rows = json.loads((OUT/'task7_metrics.json').read_text())
    preds = pd.read_csv(OUT/'task7_predictions.csv')
    old = pd.read_csv(PREV/'task7_predictions.csv')
    assert len(preds) == 2184 and len(rows) == 60
    for r in rows:
        p = preds[(preds.seed == r['seed']) & (preds.scenario == r['scenario']) & (preds.model == r['model'])]
        if r['subset'] != 'all':p = p[p.environment == r['subset']]
        assert len(p) == r['n'] and p.uid.nunique() == len(p)
        assert np.isfinite(p.value).all()
        for key, value in [('accuracy',accuracy_score(p.label,p.prediction)),
                           ('balanced_accuracy',balanced_accuracy_score(p.label,p.prediction)),
                           ('auc',roc_auc_score(p.label,p.value))]:
            assert np.isclose(value,r[key])
    pd.testing.assert_frame_equal(preds[preds.model != 'lstm'].reset_index(drop=True),
                                  old[old.model != 'lstm'].reset_index(drop=True))
    for file in ('dataset_manifest.csv','task7_folds.json','task8_metrics.json','task8_episodes.csv'):
        assert (OUT/file).read_bytes() == (PREV/file).read_bytes(), file
    folds = json.loads((OUT/'task7_folds.json').read_text())
    for f in folds:assert not set(f['train']) & set(f['test'])
    df = pd.DataFrame(rows)
    summary = df[df.subset == 'all'].groupby(['scenario','model'])[['accuracy','balanced_accuracy','auc']].agg(['mean','std'])
    summary.to_csv(OUT/'task7_summary.csv')
    validation = json.loads((OUT/'test_validation.json').read_text())
    failed = [k for k,v in validation['checks'].items() if v != 'passed']
    audit = dict(torch=torch.__version__, predictions=len(preds), fits=len(folds),
                 metrics_recomputed=True, identical_data_and_splits=True,
                 non_lstm_predictions_unchanged=True, task8_unchanged=True,
                 tests_passed=len(validation['checks'])-len(failed), tests_failed=failed)
    (OUT/'result_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    names={'real_to_sim':'real → sim','sim_to_real':'sim → real','mixed_cv':'혼합 5-fold CV'}
    models={'v2_score':'기존 v2 점수','logistic_phase':'로지스틱 회귀','lstm':'팀 PyTorch LSTM'}
    lines=['# 7·8번 PyTorch 재실행 결과','',
        f'PyTorch {torch.__version__} 설치 후 팀 PR #7의 `src/lstm.py`를 수정 없이 사용해 재실행했다. 이후 발표·보고에는 이전 NumPy LSTM 수치와 구분해 이 결과를 사용한다.','',
        '## 조건','',
        '- real 48개 + sim 43개 = 91개. 기존 실행과 CSV 해시, 라벨, 외부 분할이 동일함을 검증했다.',
        '- real→sim, sim→real, 환경×라벨 층화 혼합 5-fold. seed 42, 43, 44.',
        '- 40시점 × 8채널, hidden=8, mean pooling, dropout=0.3, L2=0.01, lr=0.01, 150 epochs, 증강 복사 2개.',
        '- 학습 fold 내부의 20%를 검증용으로 분리하고, 학습 부분만 표준화·증강. 내부 검증 손실 최저 epoch 사용.',
        '- 팀 모델 코드를 사용했지만 데이터·전처리가 달라 과거 real 전용 PR 성능의 재현은 아니다.','',
        '## 평균 결과 (3개 seed)','',
        '| 조건 | 모델 | 정확도 | 균형 정확도 | AUC |','|---|---|---:|---:|---:|']
    for scenario, label in names.items():
        for model, name in models.items():
            s=summary.loc[(scenario,model)]
            lines.append(f"| {label} | {name} | {s['accuracy']['mean']:.1%} | {s['balanced_accuracy']['mean']:.1%} | {s['auc']['mean']:.3f} |")
    lines += ['',
        '혼합 CV에서 PyTorch LSTM은 61.2%로, 앞선 NumPy 구현의 55.3%보다 높았다. 다만 기존 점수 70.3%, 로지스틱 68.9%보다 낮다. 같은 구조·하이퍼파라미터라도 초기화와 구현 차이가 있어 두 구현의 수치가 같을 필요는 없다.',
        '교차 환경 LSTM의 균형 정확도는 real→sim 49.7%, sim→real 48.4%다. 이번 설정에서는 환경 간 일반화가 부족하다. 모델 전체의 가능성을 배제하는 결론은 아니다.','',
        '## 8번 재확인','',
        '점수·군집 결과는 이전 실행과 완전히 동일하다. real 기준 점수는 sim 43개 모두 실패로 예측한다(정확도 60.5%, 균형 정확도 50%). pooled 군집은 sim 43개 중 42개를 한 군집에 넣어 환경 차이를 강하게 반영한다. 환경별 점수 재보정만으로 이 문제는 해결되지 않았다.',
        '환경별 기준을 해당 환경 자체에 재적용한 정확도는 기술 통계이며 일반화 평가가 아니다. 원래 v2 엄지 대응과 과거 real 라벨 기반 특징 선택의 한계도 남는다.','',
        '## 검사와 남은 조건','',
        '- 총 84회 모델 학습(그중 LSTM 21회), 예측 2,184행의 지표를 재계산해 일치를 확인했다.',
        '- 모델 간 외부 분할 동일, 학습/평가 중복 없음, 비-LSTM 예측값과 8번 결과가 이전 실행과 같음을 확인했다.',
        '- pytest가 없어 기존 LSTM 테스트 함수의 assertion을 직접 실행했다. pytest의 import/skip/parametrize만 메모리에서 제거하고 테스트 파일은 수정하지 않았다.',
        f"- 검사 {len(validation['checks'])}개 중 {len(validation['checks'])-len(failed)}개 통과, {len(failed)}개 실패. 상세: `test_validation.json`."]
    for pooling, d in validation['synthetic_diagnostics'].items():
        lines.append(f"- 원래 합성 데이터 학습 테스트({pooling} pooling): 정확도 {d['accuracy']:.0%}, 요구 기준 90%. 손실 {d['loss_start']:.4f} → {d['loss_end']:.4f}.")
    if failed:
        lines.append('- 위 합성 테스트 실패 원인은 아직 확정하지 않았다. 팀 원본 모델이나 통과 기준을 바꾸지 않았으며, 이번 실험 지표와 함께 확인할 제한 사항으로 남긴다.')
    lines += ['- 5번 sim 라벨 검토 완료 여부는 미확인. 현재 저장소 라벨 기준이며 라벨 수정 시 재실행해야 한다.','',
        '## 재실행','', '```powershell',
        'python -m experiments.domain_evaluation --backend torch --seeds 42 43 44 --output reports/domain_evaluation_torch',
        'python -m experiments.report_torch_evaluation','```','',
        '학습 결과·외부 분할·손실 곡선·점수와 군집 파라미터는 이 폴더에 저장했다. 상세 전처리·8번 해석은 [이전 통합 보고서](../domain_evaluation/README.md)를 참고한다.','']
    (OUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    previous=PREV/'README.md'
    text=previous.read_text(encoding='utf-8')
    notice='> **후속 PyTorch 실행 완료:** 팀 원본 LSTM 결과는 [PyTorch 재실행 보고서](../domain_evaluation_torch/README.md)를 참고한다. 아래 LSTM 수치는 이전 NumPy 구현의 결과다.\n\n'
    if not text.startswith('> **후속 PyTorch'):
        previous.write_text(notice+text,encoding='utf-8')
    print(json.dumps(audit,indent=2))


if __name__ == '__main__':
    main()
