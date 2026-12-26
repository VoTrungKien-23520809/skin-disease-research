"""Pooled features of COCO val2017 for both backbones. python 2_features_coco.py coco_feat.pkl"""
import os,sys,glob,pickle,time,numpy as np,torch
from torch.utils.data import DataLoader
R=os.environ['DERMA_DATA'].rstrip('/\\')+'/'
sys.path.insert(0,R+'skin-disease-backend/src')
from PIL import Image,ImageOps
L=sorted(glob.glob(R+'coco_val2017/val2017/*.jpg'))
class D(torch.utils.data.Dataset):
    def __init__(s,t): s.t=t
    def __len__(s): return len(L)
    def __getitem__(s,i): return s.t(ImageOps.exif_transpose(Image.open(L[i])).convert('RGB')),i
if __name__=='__main__':
    from skin_disease.api.dinov2_service import DinoV2SkinService,default_mode_specs
    from skin_disease.api.rbf_head import pool_tokens
    sv=DinoV2SkinService(default_mode_specs(),'cuda');sv.load();F={'paths':{'coco':L}};print(len(L))
    for mode in ('clinical','dermoscopy'):
        m=sv.get(mode);t=time.time();o=[]
        for x,_ in DataLoader(D(m.eval_transform),batch_size=16,num_workers=6):
            with torch.inference_mode(),torch.autocast('cuda',torch.float16): h=m.model.dinov2(pixel_values=x.cuda()).last_hidden_state
            o.append(pool_tokens(h).cpu().numpy())
        F[mode,'coco']=(np.concatenate(o),list(range(len(L))));print(mode,F[mode,'coco'][0].shape,round(time.time()-t,1),flush=True)
    pickle.dump(F,open(sys.argv[1],'wb'))
