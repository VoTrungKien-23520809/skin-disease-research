"""Dermoscopy features as the app computes them: mean of the original and the mirrored view (NB69/NB71, TTA hflip).

python 3_features_dermoscopy_two_views.py feat_derm_tta.pkl
Earlier versions used only the original view for the non-HAM images, while the HAM features from NB71 were already
averaged. That mixed two kinds of features in one classifier.
"""
import os, sys, pickle, time, numpy as np, torch
from torch.utils.data import DataLoader, Dataset
sys.path.insert(0, os.environ['DERMA_DATA'].rstrip('/\\') + '/skin-disease-backend/src')
from PIL import Image, ImageOps

class D(Dataset):
    def __init__(s, l, t, big): s.l, s.t, s.big = l, t, big
    def __len__(s): return len(s.l)
    def __getitem__(s, i):
        im = ImageOps.exif_transpose(Image.open(s.l[i])).convert('RGB')
        if not s.big: im.thumbnail((1600, 1600))
        return s.t(im)

if __name__ == '__main__':
    from skin_disease.api.dinov2_service import DinoV2SkinService, default_mode_specs
    from skin_disease.api.rbf_head import pool_tokens
    F = pickle.load(open('feat.pkl', 'rb')); C = pickle.load(open('coco_feat.pkl', 'rb'))
    sv = DinoV2SkinService(default_mode_specs(), 'cuda'); sv.load(); m = sv.get('dermoscopy'); assert m.spec and m.tta == 'hflip'
    out = {}
    for k in [k for (mode, k) in [q for q in F if isinstance(q, tuple)] if mode == 'dermoscopy'] + ['coco']:
        P, idx = (C['paths'][k], C['dermoscopy', k][1]) if k == 'coco' else (F['paths'][k], F['dermoscopy', k][1])
        t = time.time(); a, b = [], []
        # Same image size limit as in steps 1 and 2.
        for x in DataLoader(D([P[i] for i in idx], m.eval_transform, k == 'coco'), batch_size=16, num_workers=6 if len(idx) > 60 else 0):
            x = x.cuda()
            with torch.inference_mode(), torch.autocast('cuda', torch.float16):
                f = [pool_tokens(m.model.dinov2(pixel_values=v).last_hidden_state).float().cpu().numpy() for v in (x, x.flip(-1))]
            a.append(f[0]); b.append((f[0] + f[1]) / 2)
        out[k] = (np.concatenate(b), idx); old = (C if k == 'coco' else F)['dermoscopy', k][0]
        print(k, out[k][0].shape, 'single view vs saved', round(float(np.abs(np.concatenate(a) - old).max()), 3), round(time.time() - t, 1), 's', flush=True)
    pickle.dump(out, open(sys.argv[1], 'wb'))
