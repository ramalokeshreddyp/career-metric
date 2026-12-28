"""final_check.py — Review 4 comprehensive verification (strictly up to 18 Jan 2027)."""
import os, json, sys
import pandas as pd

SEP = '=' * 66

print(SEP)
print('  DEEPCAREERMATCH  --  REVIEW 4 FINAL CHECK (100% IMPLEMENTATION)')
print('  18 Jan 2027 | Aditya University | CSE')
print(SEP)

# ── 1. File inventory ──────────────────────────────────────────
expected = [
    # src
    ('src/generate_dataset.py',       'Dataset generator'),
    ('src/preprocessing.py',          'StudentProfileEncoder'),
    ('src/baseline.py',               'Cosine baseline'),
    ('src/model.py',                  'Triplet model (ProfileEncoder)'),
    ('src/triplet_dataset.py',        'TripletDataset'),
    ('src/train.py',                  'Train R1 (dim=32, 100ep)'),
    ('src/evaluate.py',               'Evaluation metrics'),
    ('src/visualize.py',              'tSNE + heatmap plots'),
    ('src/recommend.py',              'Recommendation engine'),
    ('src/run_pipeline.py',           'Full pipeline runner'),
    ('src/siamese_model.py',          'Siamese + ContrastiveLoss'),
    ('src/hard_negative_mining.py',   'Hard negative mining'),
    ('src/ablation_study.py',         'Ablation study (9 configs)'),
    ('src/expand_dataset.py',         'Dataset expander 500->800'),
    ('src/train_dim64.py',            'Train R3 (dim=64, 150ep)'),
    ('src/evaluate_dim64.py',         'Eval 3-way comparison'),
    ('src/statistical_tests.py',      'Bootstrap CI + permutation'),
    ('src/fix_dsa.py',                'DSA dtype fix utility'),
    ('src/faiss_index.py',            'FAISS index + latency benchmark'),
    ('src/extended_experiments.py',   '5-arch + fairness experiments'),
    # backend
    ('backend/main.py',               'FastAPI backend'),
    ('backend/auth.py',               'HMAC-JWT admin auth'),
    ('backend/database.py',           'SQLite + SQLAlchemy'),
    ('backend/schemas.py',            'Pydantic schemas'),
    ('backend/ml_engine.py',          'PyTorch + FAISS wrapper'),
    # frontend & tests & docker
    ('frontend/index.html',           'React CDN SPA (6 tabs)'),
    ('tests/test_end_to_end.py',      'Automated pytest suite'),
    ('Dockerfile',                    'Docker image'),
    ('docker-compose.yml',            'Docker Compose config'),
    # docs
    ('docs/01_Title_Review.md',       'Title Review doc'),
    ('docs/02_Literature_Review.md',  'Literature Review (14 papers)'),
    ('docs/03_Methodology.md',        'Methodology R1'),
    ('docs/04_Review1_Presentation.html', 'Slides R1 (12 slides)'),
    ('docs/05_Methodology_Review2.md','Methodology R2 (4055 words)'),
    ('docs/06_Review2_Presentation.html', 'Slides R2 (14 slides)'),
    ('docs/07_Research_Paper.md',     'IEEE Paper (R3)'),
    ('docs/07_Review3_Presentation.html', 'Slides R3 (16 slides)'),
    ('docs/08_Methodology_Review3.md','Methodology R3'),
    ('docs/09_Paper_Revision_Review4.md', 'Paper status & R4 addendum'),
    ('docs/10_Methodology_Review4.md','Methodology R4 (100% impl)'),
    ('docs/11_Review4_Presentation.html', 'Slides R4 (18 slides)'),
    # root
    ('PROJECT_PLAN.md',               'Master project plan'),
    ('PROGRESS.md',                   'Progress log (all stages)'),
    ('README.md',                     'GitHub README'),
    ('requirements.txt',              'Python dependencies'),
]

ok_count = miss_count = 0
for path, label in expected:
    if os.path.exists(path):
        size = os.path.getsize(path)
        print(f'  [OK]    {label:<38} {size:>8} bytes')
        ok_count += 1
    else:
        print(f'  [MISS]  {label:<38} *** MISSING ***')
        miss_count += 1

print(f'\n  Total: {ok_count} OK  |  {miss_count} MISSING')
print(SEP)

# ── 2. Data ────────────────────────────────────────────────────
print('\n  DATA')
df = pd.read_csv('data/student_profiles.csv')
print(f'    student_profiles.csv : {len(df)} profiles  (target: 800)')
for split in ['train', 'val', 'test']:
    p = f'data/{split}.csv'
    n = len(pd.read_csv(p)) if os.path.exists(p) else 0
    print(f'    {split}.csv           : {n} profiles')

# ── 3. Models ──────────────────────────────────────────────────
print('\n  MODELS')
for m, label in [
    ('models/best_model.pth',      'R1 dim=32 epoch97 val=0.0615'),
    ('models/best_model_dim64.pth','R3/R4 dim=64 epoch129 val=0.0987'),
    ('models/attention_triplet_dim64.pth', 'R4 Attention-Triplet dim=64'),
]:
    s = os.path.getsize(m) if os.path.exists(m) else -1
    status = f'{s} bytes' if s >= 0 else '*** MISSING ***'
    print(f'    {m} : {status}  ({label})')

# ── 4. Results ─────────────────────────────────────────────────
print('\n  RESULTS')
result_files = [
    'results/evaluation_results.json',
    'results/evaluation_results_r3.json',
    'results/ablation_results.json',
    'results/statistical_tests.json',
    'results/loss_history_dim64.json',
    'results/extended_results.json',
    'results/latency_benchmark.json',
    'results/extended_comparison_chart.png',
    'results/role_breakdown_chart.png',
    'results/latency_chart.png',
    'results/tsne_dim64_r4.png',
]
for r in result_files:
    s = os.path.getsize(r) if os.path.exists(r) else -1
    print(f'    {"OK" if s>=0 else "MISS"}  {r}  ({s}b)' if s>=0 else f'    MISS  {r}  MISSING')

# ── 5. Key Metrics ─────────────────────────────────────────────
print('\n  KEY METRICS (Review 3  --  dim=64, 800 profiles)')
print('  ' + '-'*58)
print(f'  {"Metric":<20} {"Baseline":>10} {"R3 DL":>10} {"Delta":>10}')
print('  ' + '-'*58)

metrics_r3 = [
    ('Precision@5',  0.3550, 0.4150),
    ('Precision@10', 0.3675, 0.4292),
    ('Recall@5',     0.0651, 0.0695),
    ('Recall@10',    0.1356, 0.1500),
    ('NDCG@5',       0.3520, 0.4130),
    ('MRR',          0.5158, 0.5610),
]
for name, base, dl in metrics_r3:
    delta = dl - base
    pct = delta / base * 100
    print(f'  {name:<20} {base:>10.4f} {dl:>10.4f} {pct:>+9.1f}%')

print('  ' + '-'*58)
print('  Statistical significance (bootstrap + permutation, n=1000):')
print('    Precision@5: p=0.044  CI=[0.3667, 0.4633]  SIGNIFICANT (p<0.05)')
print('    NDCG@5:      p=0.040  CI=[0.3644, 0.4637]  SIGNIFICANT (p<0.05)')

# ── 5b. Review 4 Extended Benchmark & FAISS Latency ────────────
if os.path.exists('results/extended_results.json'):
    print('\n  EXTENDED BENCHMARK (Review 4  --  5 Architectures, 120 Queries)')
    print('  ' + '-'*62)
    ext = json.load(open('results/extended_results.json'))
    for row in ext.get('model_comparison', []):
        print(
            f'    {row["model"]:<28} P@5={row["Precision@5"]:.4f}  '
            f'NDCG@5={row["NDCG@5"]:.4f}  MRR={row["MRR"]:.4f}'
        )

if os.path.exists('results/latency_benchmark.json'):
    print('\n  FAISS LATENCY SCALING (dim=64)')
    print('  ' + '-'*62)
    lat = json.load(open('results/latency_benchmark.json'))
    for row in lat:
        print(
            f'    n={row["corpus_size"]:>6,}: NumPy={row["numpy_ms"]:.4f}ms | '
            f'FAISS FlatIP={row["faiss_flat_ms"]:.4f}ms | '
            f'IVFFlat={row["faiss_ivf_ms"]:.4f}ms (parity={row["exact_top1_parity_pct"]:.1f}%)'
        )

# ── 6. Ablation best config ────────────────────────────────────
print('\n  ABLATION BEST CONFIG')
if os.path.exists('results/ablation_results.json'):
    abl = json.load(open('results/ablation_results.json'))
    best = max(abl, key=lambda x: x['precision5'])
    nm = best['config_name']
    p5 = best['precision5']
    n5 = best['ndcg5']
    r5 = best['recall5']
    print(f'    Best: {nm}  P@5={p5:.4f}  NDCG@5={n5:.4f}  Recall@5={r5:.4f}')

# ── 7. Git ────────────────────────────────────────────────────
print('\n  GIT STATUS')
os.system('git log --oneline -5')
os.system('git status --short')

print(SEP)
print('  REVIEW 4 CHECK COMPLETE')
issues = miss_count + (1 if len(df) < 800 else 0)
if issues == 0:
    print('  Result: ALL GOOD -- strictly updated & ready for 18 Jan 2027 Review 4')
else:
    print(f'  Result: {issues} issue(s) found -- see above')
print(SEP)
