"""Train and evaluate the input gate: skin photo (clinical) / dermoscopy image (dermoscopy).

python 5_train_gate.py out.npz
Independence rules:
- The classifiers' test sets are never used for fitting or for the threshold. The 100 benchmark HAM images carry
  test IDs, so they are not used at all.
- Images are linked by lesion, patient or case, by SHA-256 and by pHash distance <= 4. Linked images stay together.
- Test images linked to validation are removed. "strict" also removes those linked to classifier training images.
- Every feature is computed as in the app: one view for clinical photos, mean of two mirrored views for dermoscopy.
- Fit 50%, threshold 25%, test 25% for all other sources. The threshold uses only the 25% part.
"""
import csv, hashlib, json, os, pickle, re, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = os.environ['DERMA_DATA'].rstrip('/\\') + '/'  # folder with the datasets, the NB69-NB72 outputs and the backend
IN = os.environ.get('GATE_INPUTS', '.') + '/'  # folder with the outputs of steps 1-4. Results go to the current folder
F, C, H, T = (pickle.load(open(IN + n, 'rb')) for n in ('feat.pkl', 'coco_feat.pkl', 'hashes.pkl', 'feat_derm_tta.pkl'))
# T:  # mean of original and mirrored view, as in NB71 and in the app
PATHS = {**{k: v for k, v in F['paths'].items() if k not in ('ham_img', 'oos')}, 'coco': C['paths']['coco']}
FEAT = lambda m, k: T[k] if m == 'dermoscopy' else (C if k == 'coco' else F)[m, k]
EXCLUDED = set(json.load(open(IN + 'coco_excluded.json', encoding='utf8')))
OWN = {
 'clinical': (R + '70_dermnet23_mohan_random_split_dinov2b_392/dermnet23_mohan_random_split_seed42.csv', R + '72_dermnet23_nb70_gradcam_svm/random_split_392px_full_seed42', None),
 'dermoscopy': (R + 'experiment41_mohan_ham10000_split_seed42/ham10000_mohan_candidate_split_seed42.csv', R + '71_ham10000_nb69_gradcam_svm/mohan_448px_full_seed42', 'lesion_id')}
base = lambda p: re.split(r'[\\/]', p)[-1]
CASE = {base(v): r['case_id'] for r in csv.DictReader(open(R + 'scin_raw/scin_cases.csv', encoding='utf8')) for k, v in r.items() if re.fullmatch(r'image_\d_path', k) and v}

def key(k, p):
    n = base(p)
    if k == 'pad': return '_'.join(n.split('_')[:2])
    if k == 'scin': return CASE[n]
    if k == 'wallpaper': return re.split(r'[\\/]', p)[-2] + n.split('_')[0]
    return n
bits = lambda s: np.array([int(x, 16) for x in s], np.uint64)
near = lambda a, b: np.concatenate([np.bitwise_count(a[i:i + 512, None] ^ b[None]) <= 4 for i in range(0, len(a), 512)])
def linked(a, b, group):
    """For each row of a: does any row of b share a group, a SHA-256 or a close pHash?"""
    m = a.sha256.isin(b.sha256).to_numpy() | near(bits(a.phash), bits(b.phash)).any(1)
    return m | a[group].isin(b[group]).to_numpy() if group else m
def components(items):
    par = list(range(len(items)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    seen = {}
    for i, (g, s, _) in enumerate(items):
        for t in (('g', g), ('s', s)): par[find(i)] = find(seen.setdefault(t, i))
    for i, j in zip(*np.nonzero(near(*[bits([x[2] for x in items])] * 2))):
        if i < j: par[find(i)] = find(j)
    return np.array([find(i) for i in range(len(items))])

def rate(s, t, below): n = len(s); k = int((s < t).sum() if below else (s >= t).sum()); return {'n': n, 'k': k, 'pct': round(100 * k / n, 2) if n else None, 'ci95': wilson(k, n)}
def wilson(k, n, z=1.96):
    if not n: return None
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5
    return [round(100 * max(0, (c - h) / d), 2), round(100 * (c + h) / d, 2)]

out, coco_test, report = {}, {}, {'coco_excluded': len(EXCLUDED)}
for mode, (man, fdir, group) in OWN.items():
    d = pd.read_csv(man); S = {s: d[d.split == s].reset_index(drop=True) for s in ('train', 'validation', 'test')}
    xv, xt = (np.load(f'{fdir}/features_{s}.npy') for s in ('validation', 'test')); assert len(xv) == len(S['validation']) and len(xt) == len(S['test'])
    good = ['own', 'pad', 'scin'] if mode == 'clinical' else ['own']
    bad = [k for k in PATHS if k not in good and not (mode == 'clinical' and k == 'dermnet_img')]
    X, src, items, exc = [xv], ['own'] * len(xv), [(f"own:{r[group] if group else r.sha256}", r.sha256, r.phash) for _, r in S['validation'].iterrows()], [False] * len(xv)
    for k in good[1:] + bad:
        x, idx = FEAT(mode, k); X.append(x); src += [k] * len(x)
        for i in idx: p = PATHS[k][i]; items.append((f'{k}:{key(k, p)}', *H[p][:2])); exc.append(k == 'coco' and base(p) in EXCLUDED)
    X = np.concatenate(X).astype(np.float64); src = np.array(src); exc = np.array(exc); comp = components(items)
    name = {c: min(items[i][0] for i in np.flatnonzero(comp == c)) for c in np.unique(comp)}
    part = np.array([('fit', 'fit', 'cal', 'test')[hashlib.md5(name[c].encode()).digest()[0] % 4] for c in comp])
    # Images linked to a classifier test image may not be used for fitting or for the threshold.
    it = pd.DataFrame(items, columns=['g', 'sha256', 'phash']); touch = linked(it, S['test'], None)
    if group: touch[:len(xv)] |= S['validation'][group].isin(S['test'][group]).to_numpy()
    touch = np.isin(comp, comp[touch])  # whole component
    use = ~exc & ~touch
    fit = use & (part == 'fit'); cal = use & (part == 'cal')
    if fit[src == 'own'].sum() == 0: raise SystemExit('no own images left')
    y = np.isin(src, good).astype(int); w = np.zeros(len(X))
    for g in (good, bad):
        for k in g: q = fit & (src == k); w[q] = 1 / (q.sum() * len(g))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=3000)).fit(X[fit], y[fit], logisticregression__sample_weight=w[fit] * fit.sum() / 2)
    W = m[1].coef_[0] / m[0].scale_; b = m[1].intercept_[0] - (m[0].mean_ * W).sum(); s = X @ W + b
    t = min(0., *(np.quantile(s[cal & (src == k)], .005) for k in good))
    out[f'{mode}_weight'], out[f'{mode}_bias'] = W, b - t
    st = xt.astype(np.float64) @ W + b; lv = linked(S['test'], S['validation'], group); lt = linked(S['test'], S['train'], group)
    rep = {'threshold_on_logit': t, 'largest_component': int(np.bincount(comp).max()), 'dropped_linked_to_test': int(touch.sum()), 'fit': {k: int((fit & (src == k)).sum()) for k in good + bad}, 'cal': {k: int((cal & (src == k)).sum()) for k in good + bad},
        'false_reject': {'own_test_independent': rate(st[~lv], t, True), 'own_test_strict': rate(st[~lv & ~lt], t, True), **{k: rate(s[(src == k) & (part == 'test')], t, True) for k in good[1:]}},
        'detected': {k: rate(s[(src == k) & (part == 'test') & ~exc], t, True) for k in bad}, 'detected_coco_with_skin_closeups': rate(s[(src == 'coco') & (part == 'test')], t, True)}
    report[mode] = rep; print('==', mode, {k: v for k, v in rep.items() if k not in ('false_reject', 'detected', 'detected_coco_with_skin_closeups')})
    for a in ('false_reject', 'detected'):
        for k, v in rep[a].items(): print(f"  {a:12} {k:22} {v['k']:5}/{v['n']:<5} {v['pct']}%  CI {v['ci95']}")
    print('   coco incl. close-ups', rep['detected_coco_with_skin_closeups'])
    coco_test[mode] = sorted(base(p) for p, a, e in zip([PATHS[k][i] for k in good[1:] + bad for i in FEAT(mode, k)[1]], part[len(xv):], (exc | (src != 'coco'))[len(xv):]) if a == 'test' and not e)
    P = np.array([p for k in good[1:] + bad for p in [PATHS[k][i] for i in FEAT(mode, k)[1]]]); q = (src[len(xv):] == 'coco') & (s[len(xv):] >= t)
    pickle.dump([(p, a) for p, a in zip(P[q], part[len(xv):][q])], open(f'coco_accepted_{mode}.pkl', 'wb'))
mf = json.load(open(R + 'skin-disease-backend/model_manifest.json'))
sha = {'clinical': mf['checkpoints/dermnet/best_model.pt'], 'dermoscopy': mf['checkpoints/ham/best_model.pt']}
np.savez(sys.argv[1], metadata=json.dumps({'backbone_sha256': sha, 'report': report}), **out)
json.dump(report, open('gate_report.json', 'w', encoding='utf8'), indent=1); json.dump(coco_test, open('coco_test.json', 'w')); print('saved')
