"""Pooled features (one view) of every non-COCO source, for both backbones. python 1_features_local.py feat.pkl"""
import sys,glob,random,os,time,numpy as np,torch,pickle
R=os.environ['DERMA_DATA'].rstrip('/\\')+'/'  # folder with the datasets and the backend repository
sys.path.insert(0,R+'skin-disease-backend/src')
from PIL import Image,ImageOps
from torch.utils.data import Dataset,DataLoader
OUT=sys.argv[1]
def samp(l,n): l=sorted(set(l));random.Random(7).shuffle(l);return l[:n]
def g(p): return glob.glob(R+p,recursive=True)
S={'pad':samp(g('pad_ufes20_raw/images/**/*.png'),600),'scin':g('scin_raw/eligible_images/*.png'),
'ham_img':g('ham10000_benchmark_images/**/*.jpg'),
'dermnet_img':samp(g('kagglehub_cache/datasets/shubhamgoel27/dermnet/versions/1/test/**/*.jpg'),400),
'wallpaper':glob.glob('C:/Windows/Web/**/*.jpg',recursive=True),
'libphoto':[p for v in ('skin-disease-kltn','skin-disease-backend') for pat in ('sklearn/datasets/images/*.jpg','matplotlib/mpl-data/sample_data/*.jpg','skimage/data/*.*') for p in glob.glob(R+v+'/.venv/Lib/site-packages/'+pat)],
'docs':samp([p for d in ('figures_paper1','figures_paper3','slide_assets','docx_render_report_2026-10-28','proposal_qa_final_pages','sample_template_qa') for p in g(d+'/**/*.png')],200),
'screens':samp(g('Derma_Home_QA/*.png')+g('mobile_e2e_test_results/**/*.png'),100),
'oos':g('mobile_test_images/03_out_of_scope/*')}
def coll(b): return [x for x in b if x[1]>=0]
class D(Dataset):
    def __init__(s,l,t): s.l,s.t=l,t
    def __len__(s): return len(s.l)
    def __getitem__(s,i):
        try:
            im=ImageOps.exif_transpose(Image.open(s.l[i])).convert('RGB'); im.thumbnail((1600,1600)); return s.t(im),i
        except Exception: return torch.zeros(3,14,14),-1
if __name__=='__main__':
    from skin_disease.api.dinov2_service import DinoV2SkinService,default_mode_specs
    from skin_disease.api.rbf_head import pool_tokens
    sv=DinoV2SkinService(default_mode_specs(),'cuda'); sv.load(); F={'paths':S}
    print({k:len(v) for k,v in S.items()},flush=True)
    for mode in ('clinical','dermoscopy'):
        m=sv.get(mode)
        for k,l in S.items():
            t=time.time();out=[];idx=[]
            dl=DataLoader(D(l,m.eval_transform),batch_size=16,num_workers=4 if len(l)>60 else 0,collate_fn=lambda b:[x for x in b if x[1]>=0]) if len(l)<=60 else DataLoader(D(l,m.eval_transform),batch_size=16,num_workers=4,collate_fn=coll)
            for b in dl:
                if not b: continue
                x=torch.stack([a for a,_ in b]).cuda(); idx+=[i for _,i in b]
                with torch.inference_mode(),torch.autocast('cuda',torch.float16): h=m.model.dinov2(pixel_values=x).last_hidden_state
                out.append(pool_tokens(h).cpu().numpy())
            F[mode,k]=(np.concatenate(out) if out else np.zeros((0,1536),np.float32),idx); print(mode,k,F[mode,k][0].shape,round(time.time()-t,1),flush=True)
    pickle.dump(F,open(OUT,'wb'))
