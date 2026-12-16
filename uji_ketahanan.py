import json, io, sys, pandas as pd, numpy as np, torch, torch.nn as nn
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter, ImageEnhance, ImageDraw
from torchvision import models, transforms
torch.set_num_threads(4)
import argparse
ap=argparse.ArgumentParser(description='Uji shortcut dan ketahanan pada data uji (model beku, inferensi saja)')
ap.add_argument('--dataset', required=True, help='folder dataset COCO Roboflow v3 (berisi train/valid/test)')
ap.add_argument('--model-dir', default='hasil_model_cengkih')
args=ap.parse_args()
M=Path(args.model_dir); DS=Path(args.dataset)
meta=json.loads((M/'meta.json').read_text()); C=meta['class_names']; FILL=tuple(meta['pad_fill'])
TF=transforms.Compose([transforms.Lambda(lambda im: ImageOps.pad(im,(224,224),method=Image.Resampling.BILINEAR,color=FILL)),transforms.ToTensor(),transforms.Normalize(meta['mean'],meta['std'])])
def build(n):
    m=models.mobilenet_v3_small(weights=None) if n=='mobilenet_v3_small' else models.resnet18(weights=None)
    if n=='mobilenet_v3_small': m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,3)
    else: m.fc=nn.Linear(m.fc.in_features,3)
    m.load_state_dict(torch.load(M/f'{n}.pth',map_location='cpu')); return m.eval()
boxes={}; paths={}
for sp in ['train','valid','test']:
    co=json.loads((DS/sp/'_annotations.coco.json').read_text())
    for im in co['images']: paths[im['file_name']]=DS/sp/im['file_name']; boxes.setdefault(im['file_name'],[])
    idn={im['id']:im['file_name'] for im in co['images']}
    for a in co['annotations']: boxes[idn[a['image_id']]].append(a['bbox'])
sa=pd.read_csv(M/'split_assignment.csv'); te=sa[sa.split_new=='test'].reset_index(drop=True)
print(len(te), te.label_name.value_counts().to_dict())
def mask(im,bb,keep_obj):
    w,h=im.size; mk=Image.new('L',(w,h),0); d=ImageDraw.Draw(mk)
    for x,y,bw,bh in bb: d.rectangle([x,y,x+bw,y+bh],fill=255)
    gray=Image.new('RGB',(w,h),FILL)
    return Image.composite(im,gray,mk) if keep_obj else Image.composite(gray,im,mk)
def jpg(im,q=20):
    b=io.BytesIO(); im.save(b,'JPEG',quality=q); b.seek(0); return Image.open(b).convert('RGB')
def lowres(im,f=4):
    w,h=im.size; return im.resize((w//f,h//f),Image.BILINEAR).resize((w,h),Image.BILINEAR)
V={'asli':lambda im,bb:im,'latar_abu(objek_saja)':lambda im,bb:mask(im,bb,True),'objek_ditutup(latar_saja)':lambda im,bb:mask(im,bb,False),
 'gelap_0.5x':lambda im,bb:ImageEnhance.Brightness(im).enhance(0.5),'terang_1.5x':lambda im,bb:ImageEnhance.Brightness(im).enhance(1.5),
 'blur_r3':lambda im,bb:im.filter(ImageFilter.GaussianBlur(3)),'jpeg_q20':lambda im,bb:jpg(im),'resolusi_1/4':lambda im,bb:lowres(im)}
rows=[]
for n in ['mobilenet_v3_small','resnet18']:
    m=build(n)
    for v,f in V.items():
        X=[];y=[]
        for _,r in te.iterrows():
            im=Image.open(paths[r.file_name]).convert('RGB'); bb=boxes[r.file_name]
            if v.startswith(('latar','objek')) and not bb: continue
            X.append(TF(f(im,bb))); y.append(C.index(r.label_name))
        with torch.no_grad(): p=torch.cat([m(torch.stack(X[i:i+32])) for i in range(0,len(X),32)]).argmax(1).numpy()
        acc=float((p==np.array(y)).mean()); rows.append(dict(model=n,varian=v,n=len(y),akurasi=round(acc,3))); print(n,v,len(y),round(acc,3),flush=True)
pd.DataFrame(rows).to_csv(M/'uji_shortcut_ketahanan.csv',index=False); print('tersimpan', M/'uji_shortcut_ketahanan.csv')
