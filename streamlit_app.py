"""Aplikasi Streamlit: Klasifikasi Penyakit Daun Cengkih + Rekomendasi Penanganan (Forward Chaining & Certainty Factor).

Jalankan lokal:  streamlit run streamlit_app.py
Deploy:          Streamlit Community Cloud, main file = streamlit_app.py
"""
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps, ImageStat
from torchvision import models, transforms

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / 'hasil_model_cengkih'
RULES_PATH = ROOT / 'rules.json'
CF_THRESHOLD = 0.2                 # konvensi MYCIN, sama dengan notebook bagian 9
SKALA = {'Tidak': 0.0, 'Tidak tahu': 0.2, 'Sedikit yakin': 0.4,
         'Cukup yakin': 0.6, 'Yakin': 0.8, 'Sangat yakin': 1.0}

st.set_page_config(page_title='Diagnosis Daun Cengkih', page_icon=None, layout='centered')


# ---------------------------------------------------------------- model
@st.cache_resource
def load_models():
    meta = json.loads((MODEL_DIR / 'meta.json').read_text(encoding='utf-8'))
    n_cls = len(meta['class_names'])
    out = {}
    for name in meta['temperature']:
        if name == 'mobilenet_v3_small':
            m = models.mobilenet_v3_small(weights=None)
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
        else:
            m = models.resnet18(weights=None)
            m.fc = nn.Linear(m.fc.in_features, n_cls)
        m.load_state_dict(torch.load(MODEL_DIR / f'{name}.pth', map_location='cpu'))
        out[name] = dict(model=m.eval(), T=meta['temperature'][name], reliability=meta['reliability'][name])
    return meta, out


META, MODELS = load_models()
CLASS_NAMES = META['class_names']
NON_LEAF = META['non_leaf_class']
FILL = tuple(META['pad_fill'])
IMG_SIZE = META['img_size']
EVAL_TF = transforms.Compose([
    transforms.Lambda(lambda im: ImageOps.pad(im, (IMG_SIZE, IMG_SIZE),
                                              method=Image.Resampling.BILINEAR, color=FILL)),
    transforms.ToTensor(),
    transforms.Normalize(tuple(META['mean']), tuple(META['std'])),
])


@torch.no_grad()
def cnn_probs(img, name):
    f = MODELS[name]
    x = EVAL_TF(img.convert('RGB')).unsqueeze(0)
    return F.softmax(f['model'](x).float() / f['T'], dim=1)[0].numpy()


def cek_kualitas(img):
    g = img.convert('L')
    g.thumbnail((512, 512))
    terang = ImageStat.Stat(g).mean[0]
    tajam = ImageStat.Stat(g.filter(ImageFilter.FIND_EDGES)).var[0]
    pesan = []
    if terang < 60:
        pesan.append(f'Foto terlalu gelap (kecerahan {terang:.0f}/255). Ambil ulang di tempat terang.')
    if tajam < 100:
        pesan.append(f'Foto kemungkinan buram (skor ketajaman {tajam:.0f}). Tahan kamera lebih stabil.')
    return pesan


# ---------------------------------------------------------------- rule base (identik dengan notebook bagian 9)
def validate_rules(data):
    ids = set(data['gejala']) | set(data['hipotesis'])
    for h, v in data['hipotesis'].items():
        assert v.get('kelas_cnn') in CLASS_NAMES + [None], f'{h}: kelas_cnn tidak dikenal'
    for r in data['rules']:
        assert 0 <= r['cf_pakar'] <= 1, f"{r['id']}: cf_pakar harus 0..1"
        assert r['maka'] in data['hipotesis'], f"{r['id']}: hipotesis tidak ada"
        assert all(p in ids for p in r['jika']), f"{r['id']}: premis tidak dikenal"


def combine_cf(values):
    r = 0.0
    for v in values:
        r = r + v * (1 - r)
    return r


def infer(data, user_cf, cnn_evidence=None, threshold=CF_THRESHOLD, max_iter=20):
    base = {k: float(v) for k, v in user_cf.items() if v > threshold}
    cnn_evidence = {h: c for h, c in (cnn_evidence or {}).items() if c > 0}
    facts, fired = dict(base), []
    for _ in range(max_iter):
        ev = {h: [c] for h, c in cnn_evidence.items()}
        fired = []
        for r in data['rules']:
            prem = [facts.get(p, 0.0) for p in r['jika']]
            if all(c > threshold for c in prem):
                cf_r = r['cf_pakar'] * min(prem)
                ev.setdefault(r['maka'], []).append(cf_r)
                fired.append(dict(rule=r['id'], jika=r['jika'], maka=r['maka'], cf=cf_r, sumber=r.get('sumber')))
        derived = {h: combine_cf(v) for h, v in ev.items()}
        new_facts = {**base, **{h: c for h, c in derived.items() if c > 0}}
        if new_facts == facts:
            break
        facts = new_facts
    ranking = sorted(
        [dict(hipotesis=h, nama=data['hipotesis'][h]['nama'], cf=facts[h],
              rekomendasi=data['hipotesis'][h]['rekomendasi'], sumber=data['hipotesis'][h].get('sumber'))
         for h in data['hipotesis'] if h in facts],
        key=lambda d: d['cf'], reverse=True)
    return dict(ranking=ranking, rules_fired=fired, fakta=facts)


if 'rules_text' not in st.session_state:
    st.session_state.rules_text = RULES_PATH.read_text(encoding='utf-8')
RULES = json.loads(st.session_state.rules_text)

def jalankan_diagnosa(up, model_name, tau, jawaban):
    if up is None:
        st.warning('Unggah foto daun dulu.')
        return
    img = Image.open(up)
    t0 = time.perf_counter()
    probs = cnn_probs(img, model_name)
    k = int(probs.argmax())
    st.subheader('Hasil Klasifikasi')
    st.write(f'Kelas: **{CLASS_NAMES[k]}** ({probs[k]*100:.1f}%)')
    st.table([{'Kelas': n, 'Probabilitas': f'{p*100:.1f}%'} for n, p in zip(CLASS_NAMES, probs)])
    for p in cek_kualitas(img):
        st.warning(p)

    if CLASS_NAMES[k] == NON_LEAF or probs[k] < tau:
        st.error('Gambar tidak dikenali sebagai daun cengkih atau tingkat keyakinan terlalu rendah. Silakan foto ulang.')
        return

    rel = MODELS[model_name]['reliability']
    cnn_ev = {h: float(probs[CLASS_NAMES.index(v['kelas_cnn'])]) * rel[v['kelas_cnn']]
              for h, v in RULES['hipotesis'].items() if v.get('kelas_cnn') in CLASS_NAMES}
    user_cf = {g: SKALA[v] for g, v in jawaban.items()}
    hasil = infer(RULES, user_cf, cnn_ev)
    waktu = (time.perf_counter() - t0) * 1000

    st.subheader('Diagnosis dan Rekomendasi')
    if not hasil['ranking']:
        st.write('Tidak ada diagnosis yang terpenuhi.')
    for i, r in enumerate(hasil['ranking']):
        st.write(f"**{i + 1}. {r['nama']}** ({r['hipotesis']}), CF = {r['cf']:.2f}")
        for t in r['rekomendasi']:
            st.write(f'- {t}')
        st.write(f"Sumber: {r['sumber']}")

    st.subheader('Proses Penalaran')
    rows = []
    for h, c in cnn_ev.items():
        if c > 0:
            kls = RULES['hipotesis'][h]['kelas_cnn']
            rows.append({'Aturan': 'CNN', 'Jika': f'kelas = {kls}', 'Maka': h,
                         'CF': f'{probs[CLASS_NAMES.index(kls)]:.3f} x {rel[kls]:.3f} = {c:.3f}'})
    for f in hasil['rules_fired']:
        rows.append({'Aturan': f['rule'], 'Jika': ' DAN '.join(f['jika']), 'Maka': f['maka'], 'CF': f"{f['cf']:.3f}"})
    st.table(rows)
    st.write('Fakta akhir: ' + ', '.join(f'{k} = {v:.2f}' for k, v in hasil['fakta'].items()))
    st.write(f'Waktu proses: {waktu:.0f} ms')


# ---------------------------------------------------------------- antarmuka
st.title('Diagnosis Penyakit Daun Cengkih')
st.write('Unggah foto daun cengkih, isi gejala yang terlihat, lalu tekan tombol Diagnosa.')

with st.sidebar:
    st.header('Pengaturan')
    model_name = st.selectbox('Model', list(MODELS), index=list(MODELS).index(META['selected']))
    tau = st.slider('Ambang penolakan', 0.0, 1.0, float(META['reject_below']), 0.05)
    st.divider()
    st.header('Keterangan')
    st.markdown(
        '| Tahap | Metode |\n|---|---|\n'
        '| Klasifikasi citra | MobileNetV3 / ResNet-18 |\n'
        '| Penalaran | Forward Chaining |\n'
        '| Ketidakpastian | Certainty Factor |')
    st.markdown('**CF aturan**')
    st.latex(r'CF = CF_{pakar} \times \min(CF_{premis})')
    st.markdown('**CF gabungan**')
    st.latex(r'CF_{gab} = CF_1 + CF_2\,(1 - CF_1)')
    st.markdown('**Bukti dari CNN**')
    st.latex(r'CF_{cnn} = p \times presisi_{kelas}')
    with st.expander('Skala jawaban gejala'):
        st.table([{'Jawaban': k, 'CF': v} for k, v in SKALA.items()])
    c1, c2 = st.columns(2)
    c1.metric('Aturan', len(RULES['rules']))
    c2.metric('Gejala', len(RULES['gejala']))

tab_diag, tab_rules = st.tabs(['Diagnosis', 'Basis Aturan'])

with tab_diag:
    up = st.file_uploader('Foto daun', type=['jpg', 'jpeg', 'png'])
    if up is not None:
        st.image(up, width=300)
    st.subheader('Gejala')
    jawaban = {}
    for gid, teks in RULES['gejala'].items():
        jawaban[gid] = st.selectbox(f'{gid}. {teks}', list(SKALA), index=0, key=f'g_{gid}')

    if st.button('Diagnosa'):
        jalankan_diagnosa(up, model_name, tau, jawaban)

with tab_rules:
    st.write('Aturan dapat diubah di bawah ini. Perubahan hanya berlaku selama aplikasi dibuka.')
    teks = st.text_area('rules.json', st.session_state.rules_text, height=500)
    c1, c2 = st.columns(2)
    if c1.button('Simpan'):
        try:
            data = json.loads(teks)
            validate_rules(data)
            st.session_state.rules_text = json.dumps(data, indent=2, ensure_ascii=False)
            st.rerun()
        except Exception as e:
            st.error(f'Gagal: {type(e).__name__}: {e}')
    if c2.button('Reset'):
        st.session_state.rules_text = RULES_PATH.read_text(encoding='utf-8')
        st.rerun()
