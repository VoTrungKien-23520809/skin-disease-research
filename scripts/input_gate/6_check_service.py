"""python 6_check_service.py gate.npz

Service (exact app path) on original HAM10000 files against the archived NB69/NB71 outputs; then the ISIC copies."""
import glob, os, pickle, sys, re, csv, numpy as np
R = os.environ['DERMA_DATA'].rstrip('/\\') + '/'
sys.path.insert(0, R + 'skin-disease-backend/src')
from pathlib import Path
from PIL import Image, ImageOps
from skin_disease.api.dinov2_service import DinoV2SkinService, default_mode_specs
from skin_disease.api.alert_rule import malignant_in_top3
man = [r for r in csv.DictReader(open(R + 'experiment41_mohan_ham10000_split_seed42/ham10000_mohan_candidate_split_seed42.csv', encoding='utf8')) if r['split'] == 'test']
pos = {r['image_id']: (i, r['dx']) for i, r in enumerate(man)}
x = np.load(R + '71_ham10000_nb69_gradcam_svm/mohan_448px_full_seed42/features_test.npy').astype(float); g = np.load(sys.argv[1]); s = x @ g['dermoscopy_weight'] + g['dermoscopy_bias']
prob = np.load(R + '69_ham10000_dinov2b_448_llrd_ema_tta/mohan_448px_full_seed42/test_proba_hflip.npy')
sv = DinoV2SkinService(default_mode_specs(), 'cuda', Path(sys.argv[1])); sv.load(); order = sv.get('dermoscopy').class_order
def run(p):
    r = sv.predict(ImageOps.exif_transpose(Image.open(p)).convert('RGB'), 'dermoscopy'); return r['top_predictions'][0]['target_name'], r['model_confidence'], r['input_check']['score'], malignant_in_top3('dermoscopy', r['top_predictions'])
K = {Path(p).stem: run(p) for p in glob.glob(R + 'ham10000_kaggle_subset/*.jpg')}
ref = {i: (order[int(prob[pos[i][0]].argmax())], float(prob[pos[i][0]].max()), float(s[pos[i][0]])) for i in K}
n = len(K)
print('originals', n, 'same class as NB69', sum(K[i][0] == ref[i][0] for i in K), 'max confidence gap', round(max(abs(K[i][1] - ref[i][1]) for i in K), 4), 'same gate decision', sum((K[i][2] >= 0) == (ref[i][2] >= 0) for i in K), 'max score gap', round(max(abs(K[i][2] - ref[i][2]) for i in K), 4))
for i in K:
    if K[i][2] < 0 and pos[i][1] in ('mel', 'bcc', 'akiec'): print('  rejected, true', pos[i][1], 'pred', K[i][0], round(K[i][1], 4), 'score', round(K[i][2], 3), 'cancer alert', K[i][3])
P = {Path(p).stem: p for p in pickle.load(open('feat.pkl', 'rb'))['paths']['ham_img']}; I = {i: run(p) for i, p in P.items() if i in K}
acc = lambda D: sum(D[i][0] == pos[i][1] for i in I)
print('same images, ISIC files (about 26 KB) vs originals (about 300 KB):', len(I), 'same class', sum(I[i][0] == K[i][0] for i in I), 'correct originals', acc(K), 'correct ISIC', acc(I), 'rejected originals', sum(K[i][2] < 0 for i in I), 'rejected ISIC', sum(I[i][2] < 0 for i in I))

# How often a rejected unrelated photo would also show the cancer alert.
L = np.random.default_rng(3).choice(sorted(glob.glob(R + 'coco_val2017/val2017/*.jpg')), 600, replace=False)
for mode in ('clinical', 'dermoscopy'):
    n = a = 0
    for p in L:
        r = sv.predict(ImageOps.exif_transpose(Image.open(p)).convert('RGB'), mode)
        if not r['input_check']['accepted']: n += 1; a += malignant_in_top3(mode, r['top_predictions'])
    print(mode, 'rejected', n, 'with cancer alert', a)
