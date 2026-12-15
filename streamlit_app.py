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

st.set_page_config(page_title='Diagnosis Daun Cengkih', layout='wide')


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
    st.subheader(f'CNN: {CLASS_NAMES[k]} (keyakinan terkalibrasi {probs[k]:.1%})')
    st.bar_chart({'probabilitas': {n: float(p) for n, p in zip(CLASS_NAMES, probs)}}, horizontal=True)
    for p in cek_kualitas(img):
        st.warning(p)

    if CLASS_NAMES[k] == NON_LEAF or probs[k] < tau:
        st.error(f'Ditolak: gambar bukan daun cengkih atau keyakinan model di bawah ambang {tau:.2f}. Ambil ulang foto.')
        return

    rel = MODELS[model_name]['reliability']
    cnn_ev = {h: float(probs[CLASS_NAMES.index(v['kelas_cnn'])]) * rel[v['kelas_cnn']]
              for h, v in RULES['hipotesis'].items() if v.get('kelas_cnn') in CLASS_NAMES}
    user_cf = {g: SKALA[v] for g, v in jawaban.items()}
    hasil = infer(RULES, user_cf, cnn_ev)
    st.caption(f'Waktu CNN + inferensi pakar: {(time.perf_counter() - t0) * 1000:.0f} ms')

    st.markdown('### Hasil dan rekomendasi')
    if not hasil['ranking']:
        st.info('Tidak ada hipotesis yang terbukti.')
    for i, r in enumerate(hasil['ranking']):
        with st.expander(f"{r['hipotesis']} {r['nama']}: CF {r['cf']:.1%}", expanded=i == 0):
            for t in r['rekomendasi']:
                st.markdown(f'- {t}')
            st.caption(f"Sumber: {r['sumber']}")

    st.markdown('### Jejak penalaran')
    rows = []
    for h, c in cnn_ev.items():
        if c > 0:
            kls = RULES['hipotesis'][h]['kelas_cnn']
            rows.append(dict(langkah='CNN', bukti=f'{kls} → {h}',
                             isi=f'p × reliabilitas = {probs[CLASS_NAMES.index(kls)]:.3f} × {rel[kls]:.3f}', cf=round(c, 3)))
    for f in hasil['rules_fired']:
        rows.append(dict(langkah=f['rule'], bukti='IF ' + ' AND '.join(f['jika']), isi=f"THEN {f['maka']}", cf=round(f['cf'], 3)))
    st.table(rows)
    st.markdown('**Fakta akhir:** ' + ', '.join(f'{k}={v:.2f}' for k, v in hasil['fakta'].items()))
    st.caption('CF rule = cf_pakar × min(CF premis); bukti untuk hipotesis sama: CF₁ + CF₂(1 − CF₁)')


# ---------------------------------------------------------------- antarmuka
st.title('Klasifikasi Penyakit Daun Cengkih + Rekomendasi Penanganan')
st.caption('CNN (MobileNetV3 / ResNet-18) + Forward Chaining + Certainty Factor. '
           'Tips foto: tempat terang, kamera stabil, jarak dekat.')

tab_diag, tab_rules = st.tabs(['Diagnosis', 'Basis aturan (bisa diedit)'])

with tab_diag:
    kiri, kanan = st.columns(2)
    with kiri:
        up = st.file_uploader('Foto daun (satu daun atau banyak daun)', type=['jpg', 'jpeg', 'png'])
        if up is not None:
            st.image(up, use_container_width=True)
        model_name = st.selectbox('Model CNN', list(MODELS), index=list(MODELS).index(META['selected']))
        tau = st.slider('Ambang penolakan (REJECT_BELOW)', 0.0, 1.0, float(META['reject_below']), 0.05)
    with kanan:
        st.markdown('**Jawab gejala yang terlihat** (skala keyakinan = CF user)')
        jawaban = {}
        for gid, teks in RULES['gejala'].items():
            jawaban[gid] = st.select_slider(f'{gid}. {teks}', options=list(SKALA), value='Tidak', key=f'g_{gid}')

    if st.button('Diagnosa', type='primary'):
        jalankan_diagnosa(up, model_name, tau, jawaban)

with tab_rules:
    st.markdown('Ubah aturan atau `cf_pakar`, lalu klik **Simpan & muat ulang**. '
                'Perubahan berlaku untuk sesi ini (file di repositori tidak berubah).')
    teks = st.text_area('rules.json', st.session_state.rules_text, height=500)
    c1, c2 = st.columns(2)
    if c1.button('Simpan & muat ulang', type='primary'):
        try:
            data = json.loads(teks)
            validate_rules(data)
            st.session_state.rules_text = json.dumps(data, indent=2, ensure_ascii=False)
            st.success(f"Dimuat: {len(data['rules'])} aturan, {len(data['gejala'])} gejala, {len(data['hipotesis'])} hipotesis.")
            st.rerun()
        except Exception as e:
            st.error(f'Gagal: {type(e).__name__}: {e}')
    if c2.button('Kembalikan ke rules.json asli'):
        st.session_state.rules_text = RULES_PATH.read_text(encoding='utf-8')
        st.rerun()
