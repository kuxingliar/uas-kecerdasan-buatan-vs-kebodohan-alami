"""Aplikasi demo: Klasifikasi Penyakit Daun Cengkih + Rekomendasi Penanganan (Forward Chaining & Certainty Factor).

Cara pakai
  Lokal :  pip install torch torchvision gradio pillow numpy
           python app.py --model-dir hasil_model_cengkih
  Colab :  !pip -q install gradio
           !python app.py --model-dir /content/drive/MyDrive/hasil_model_cengkih --share

Folder model berisi: meta.json, resnet18.pth, mobilenet_v3_small.pth, rules.json
(semua hasil notebook Kaggle, rules.json dari draf pedoman OPT).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps, ImageStat
from torchvision import models, transforms
import gradio as gr

ap = argparse.ArgumentParser()
ap.add_argument('--model-dir', default='hasil_model_cengkih')
ap.add_argument('--share', action='store_true', help='buat tautan publik sementara (untuk Colab)')
ap.add_argument('--port', type=int, default=7860)
ARGS, _ = ap.parse_known_args()

MODEL_DIR = Path(ARGS.model_dir)
RULES_PATH = MODEL_DIR / 'rules.json'
if not RULES_PATH.exists():                      # di repositori, rules.json ada di folder akar
    RULES_PATH = Path(__file__).parent / 'rules.json'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CF_THRESHOLD = 0.2                 # konvensi MYCIN, sama dengan notebook
MAX_GEJALA = 15                    # jumlah maksimal kotak gejala di antarmuka
SKALA = {'Tidak': 0.0, 'Tidak tahu': 0.2, 'Sedikit yakin': 0.4,
         'Cukup yakin': 0.6, 'Yakin': 0.8, 'Sangat yakin': 1.0}

# ---------------------------------------------------------------- model
meta = json.loads((MODEL_DIR / 'meta.json').read_text(encoding='utf-8'))
CLASS_NAMES = meta['class_names']
NON_LEAF = meta['non_leaf_class']
IMG_SIZE = meta['img_size']
FILL = tuple(meta['pad_fill'])
EVAL_TF = transforms.Compose([
    transforms.Lambda(lambda im: ImageOps.pad(im, (IMG_SIZE, IMG_SIZE),
                                              method=Image.Resampling.BILINEAR, color=FILL)),
    transforms.ToTensor(),
    transforms.Normalize(tuple(meta['mean']), tuple(meta['std'])),
])


def build_model(name):
    if name == 'mobilenet_v3_small':
        m = models.mobilenet_v3_small(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(CLASS_NAMES))
    elif name == 'resnet18':
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(CLASS_NAMES))
    else:
        raise ValueError(name)
    m.load_state_dict(torch.load(MODEL_DIR / f'{name}.pth', map_location=DEVICE))
    return m.to(DEVICE).eval()


MODELS = {n: dict(model=build_model(n), T=meta['temperature'][n], reliability=meta['reliability'][n])
          for n in meta['temperature']}
print('Model dimuat:', list(MODELS), '| terpilih:', meta['selected'], '| device:', DEVICE)


@torch.no_grad()
def cnn_probs(img, name):
    f = MODELS[name]
    x = EVAL_TF(img.convert('RGB')).unsqueeze(0).to(DEVICE)
    return F.softmax(f['model'](x).float() / f['T'], dim=1)[0].cpu().numpy()


def cek_kualitas(img):
    """Peringatan foto gelap/buram (mitigasi hasil uji ketahanan)."""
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


# ---------------------------------------------------------------- rule base (sama dengan notebook bagian 9)
def validate_rules(data):
    ids = set(data['gejala']) | set(data['hipotesis'])
    for h, v in data['hipotesis'].items():
        assert v.get('kelas_cnn') in CLASS_NAMES + [None], f'{h}: kelas_cnn tidak dikenal'
    for r in data['rules']:
        assert 0 <= r['cf_pakar'] <= 1, f"{r['id']}: cf_pakar harus 0..1"
        assert r['maka'] in data['hipotesis'], f"{r['id']}: hipotesis tidak ada"
        assert all(p in ids for p in r['jika']), f"{r['id']}: premis tidak dikenal"
    assert len(data['gejala']) <= MAX_GEJALA, f'gejala maksimal {MAX_GEJALA}'


def load_rules():
    data = json.loads(RULES_PATH.read_text(encoding='utf-8'))
    validate_rules(data)
    return data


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


RULES = load_rules()


# ---------------------------------------------------------------- alur diagnosis
def diagnosa(img, model_name, reject_below, *jawaban):
    if img is None:
        return {}, '**Unggah foto daun dulu.**', '', ''
    t0 = time.perf_counter()
    data = RULES
    probs = cnn_probs(img, model_name)
    k = int(probs.argmax())
    label_probs = {n: float(p) for n, p in zip(CLASS_NAMES, probs)}
    gids = list(data['gejala'])
    user_cf = {g: SKALA.get(jawaban[i], 0.0) for i, g in enumerate(gids)}

    kualitas = cek_kualitas(img)
    md = [f"**Model:** {model_name} | **CNN:** {CLASS_NAMES[k]} (keyakinan terkalibrasi {probs[k]:.1%})"]
    md += [f'⚠️ {p}' for p in kualitas]

    if CLASS_NAMES[k] == NON_LEAF or probs[k] < reject_below:
        md.append(f'### ❌ Ditolak\nGambar bukan daun cengkih atau keyakinan model di bawah ambang {reject_below:.2f}. Ambil ulang foto.')
        return label_probs, '\n\n'.join(md), '', ''

    rel = MODELS[model_name]['reliability']
    cnn_ev = {h: float(probs[CLASS_NAMES.index(v['kelas_cnn'])]) * rel[v['kelas_cnn']]
              for h, v in data['hipotesis'].items() if v.get('kelas_cnn') in CLASS_NAMES}
    hasil = infer(data, user_cf, cnn_ev)
    ms = (time.perf_counter() - t0) * 1000

    md.append(f'_Waktu CNN + inferensi pakar: {ms:.0f} ms_')
    if not hasil['ranking']:
        md.append('Tidak ada hipotesis yang terbukti.')
    for i, r in enumerate(hasil['ranking']):
        judul = '### ' if i == 0 else '#### '
        md.append(f"{judul}{r['hipotesis']} {r['nama']}: CF {r['cf']:.1%}")
        md += [f'- {t}' for t in r['rekomendasi']]
        md.append(f"<sub>Sumber: {r['sumber']}</sub>")

    jejak = ['| Langkah | Bukti | Isi | CF |', '|---|---|---|---|']
    for h, c in cnn_ev.items():
        if c > 0:
            jejak.append(f"| CNN | {CLASS_NAMES[CLASS_NAMES.index(data['hipotesis'][h]['kelas_cnn'])]} → {h} | "
                         f"p × reliabilitas = {probs[CLASS_NAMES.index(data['hipotesis'][h]['kelas_cnn'])]:.3f} × "
                         f"{rel[data['hipotesis'][h]['kelas_cnn']]:.3f} | {c:.3f} |")
    for f in hasil['rules_fired']:
        jejak.append(f"| {f['rule']} | IF {' AND '.join(f['jika'])} | THEN {f['maka']} | {f['cf']:.3f} |")
    fakta = ', '.join(f'{k}={v:.2f}' for k, v in hasil['fakta'].items())
    jejak.append(f'\n**Fakta akhir:** {fakta}')
    jejak.append('\nCF rule = cf_pakar × min(CF premis); bukti untuk hipotesis sama: CF₁ + CF₂(1 − CF₁)')
    return label_probs, '\n\n'.join(md), '\n'.join(jejak), json.dumps(hasil, indent=2, ensure_ascii=False)


def gejala_updates(data):
    gids = list(data['gejala'])
    ups = []
    for i in range(MAX_GEJALA):
        if i < len(gids):
            ups.append(gr.update(visible=True, label=f"{gids[i]}. {data['gejala'][gids[i]]}", value='Tidak'))
        else:
            ups.append(gr.update(visible=False, value='Tidak'))
    return ups


def simpan_dan_muat(teks):
    global RULES
    try:
        data = json.loads(teks)
        validate_rules(data)
    except Exception as e:  # tampilkan error ke penguji, jangan crash
        return [f'❌ Gagal: {type(e).__name__}: {e}'] + [gr.update() for _ in range(MAX_GEJALA)]
    RULES_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    RULES = data
    return [f"✅ Tersimpan & dimuat ulang: {len(data['rules'])} aturan, {len(data['gejala'])} gejala, "
            f"{len(data['hipotesis'])} hipotesis."] + gejala_updates(data)


# ---------------------------------------------------------------- antarmuka
with gr.Blocks(title='Diagnosis Daun Cengkih') as demo:
    gr.Markdown('# Klasifikasi Penyakit Daun Cengkih + Rekomendasi Penanganan\n'
                'CNN (MobileNetV3 / ResNet-18) + Forward Chaining + Certainty Factor. '
                'Tips foto: tempat terang, kamera stabil, jarak dekat.')
    with gr.Tab('Diagnosis'):
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type='pil', label='Foto daun (satu daun atau banyak daun)')
                model_dd = gr.Dropdown(list(MODELS), value=meta['selected'], label='Model CNN')
                tau = gr.Slider(0.0, 1.0, value=float(meta['reject_below']), step=0.05,
                                label='Ambang penolakan (REJECT_BELOW)')
                btn = gr.Button('Diagnosa', variant='primary')
            with gr.Column(scale=1):
                gr.Markdown('**Jawab gejala yang terlihat** (skala keyakinan = CF user)')
                gids = list(RULES['gejala'])
                radios = [gr.Radio(list(SKALA), value='Tidak',
                                   label=(f'{gids[i]}. {RULES["gejala"][gids[i]]}' if i < len(gids) else ''),
                                   visible=i < len(gids))
                          for i in range(MAX_GEJALA)]
        with gr.Row():
            probs_out = gr.Label(label='Probabilitas CNN (terkalibrasi)', num_top_classes=3)
            hasil_md = gr.Markdown()
        jejak_md = gr.Markdown(label='Jejak penalaran')
        with gr.Accordion('Hasil mentah (JSON)', open=False):
            raw = gr.Code(language='json')
        btn.click(diagnosa, [img, model_dd, tau] + radios, [probs_out, hasil_md, jejak_md, raw])

    with gr.Tab('Basis aturan (bisa diedit)'):
        gr.Markdown('Ubah aturan atau cf_pakar di sini lalu klik **Simpan & muat ulang**. Tidak perlu restart.')
        editor = gr.Code(value=RULES_PATH.read_text(encoding='utf-8'), language='json', lines=30)
        btn_save = gr.Button('Simpan & muat ulang', variant='primary')
        status = gr.Markdown()
        btn_save.click(simpan_dan_muat, [editor], [status] + radios)

if __name__ == '__main__':
    demo.launch(share=ARGS.share, server_port=ARGS.port)
