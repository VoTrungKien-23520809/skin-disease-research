"""SHA-256 and pHash (same method as the split manifests) for every image used by the gate, plus skin-colour area."""
import os,sys,glob,hashlib,pickle,io
import numpy as np,cv2
from PIL import Image,ImageOps
from scipy.fftpack import dct
from multiprocessing import Pool
R=os.environ['DERMA_DATA'].rstrip('/\\')+'/'
def one(p):
    b=open(p,'rb').read()
    try:
        im=Image.open(io.BytesIO(b)); g=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),float)
        c=dct(dct(g,axis=0),axis=1)[:8,:8]; h=(c>np.median(c)).flatten(); ph=int(''.join('1' if v else '0' for v in h),2)
        r=ImageOps.exif_transpose(im).convert('RGB');s=min(r.size);r=ImageOps.fit(r,(128,128))
        y=cv2.cvtColor(np.asarray(r),cv2.COLOR_RGB2YCrCb).astype(int)
        skin=((y[...,1]>=135)&(y[...,1]<=180)&(y[...,2]>=85)&(y[...,2]<=135)&(y[...,0]>50)).mean()
        return p,hashlib.sha256(b).hexdigest(),f'{ph:016x}',float(skin)
    except Exception as e: return p,hashlib.sha256(b).hexdigest(),None,0.
if __name__=='__main__':
    F=pickle.load(open('feat.pkl','rb'));L=[p for k,l in F['paths'].items() for p in l]+sorted(glob.glob(R+'coco_val2017/val2017/*.jpg'))
    with Pool(10) as q: r=q.map(one,L,chunksize=16)
    pickle.dump({a:(b,c,d) for a,b,c,d in r},open('hashes.pkl','wb'));print(len(r),'unreadable',sum(c is None for _,_,c,_ in r))
    import pandas as pd
    d=pd.read_csv(R+'70_dermnet23_mohan_random_split_dinov2b_392/dermnet23_mohan_random_split_seed42.csv').set_index('sha256').phash
    d=d[~d.index.duplicated()]; m=[(c,d[b]) for _,b,c,_ in r if b in d.index]; print('pHash agrees with manifest',sum(a==b for a,b in m),'/',len(m))
