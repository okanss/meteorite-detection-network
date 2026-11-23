from __future__ import annotations

import io
import json
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent / "patch_swin"))
from patch_swin_pipeline.data import load_dataset  # noqa: E402
import logging
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import streamlit as st
import pandas as pd
from PIL import Image, ImageDraw
from streamlit_autorefresh import st_autorefresh

from gallery import load_gallery_items, unique_values
from inference import load_model_bundle, predict_image


logging.getLogger("streamlit.runtime.caching").setLevel(logging.ERROR)
logging.getLogger("streamlit.runtime.caching.legacy_cache_api").setLevel(logging.ERROR)


SESSION_DURATION_SECONDS = 120
SESSION_COOKIE_KEY = "antmet_session"


@st.cache_resource(show_spinner=False)
def _get_session_store() -> dict:
  return {"active": None, "revoked": set(), "results": {}}


def _get_request_headers() -> dict:
  try:
    headers = getattr(getattr(st, "context", None), "headers", None)
    if headers:
      return dict(headers)
  except Exception:
    pass

  try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    ctx = get_script_run_ctx()
    if ctx is not None and getattr(ctx, "request", None) is not None:
      return dict(ctx.request.headers)
  except Exception:
    pass

  try:
    from streamlit.web.server.websocket_headers import get_websocket_headers

    return dict(get_websocket_headers() or {})
  except Exception:
    return {}


def _get_client_ip() -> str | None:
  headers = _get_request_headers()
  forwarded = headers.get("X-Forwarded-For") or headers.get("x-forwarded-for")
  if forwarded:
    return forwarded.split(",")[0].strip()
  return headers.get("X-Real-IP") or headers.get("x-real-ip") or headers.get("Remote-Addr")


def _is_local_request() -> bool:
  headers = _get_request_headers()
  host = headers.get("Host") or headers.get("host") or ""
  origin = headers.get("Origin") or headers.get("origin") or ""
  if "localhost" in host:
    return True
  if "localhost" in origin:
    return True
  return False


def _load_cookies():
  try:
    from streamlit_cookies_manager import CookieManager
  except Exception:
    st.error(t("missing_cookies"))
    st.stop()

  cookies = CookieManager()
  if not cookies.ready():
    st.stop()
  return cookies


def _register_session(store: dict, token: str, now: float) -> dict:
  session = {
    "token": token,
    "start_time": now,
    "expires_at": now + SESSION_DURATION_SECONDS,
  }
  store["active"] = session
  return session


if "language" not in st.session_state:
  st.session_state["language"] = "tr"

page_title = "Antarktika Patch Swin Demo" if st.session_state["language"] == "tr" else "Antarctic Patch Swin Demo"
st.set_page_config(page_title=page_title, layout="wide")

DEFAULT_DATA_DIR = Path(__file__).parent / "Data"
DEFAULT_IMAGES_DIR = DEFAULT_DATA_DIR / "Images"
DEFAULT_DATASET_JSON = Path(__file__).resolve().parent.parent / "data" / "antarctic_ts_dataset.json.gz"
DEFAULT_CHECKPOINT = DEFAULT_DATA_DIR / "best_model.pth"
DEFAULT_IMAGE_CSV = DEFAULT_DATA_DIR / "image_level_predictions.csv"
DEFAULT_PATCH_CSV = DEFAULT_DATA_DIR / "patch_level_predictions.csv"


def _norm_label(value: str | None) -> str:
  if value is None:
    return ""
  return str(value).strip().lower()


def _format_remaining(seconds: int) -> str:
  minutes = max(0, seconds) // 60
  secs = max(0, seconds) % 60
  return f"{minutes:02d}:{secs:02d}"


def _sliding_positions(length: int, patch_size: int, stride: int) -> list[int]:
  if length <= patch_size:
    return [0]
  positions = list(range(0, max(length - patch_size, 0) + 1, stride))
  last = max(length - patch_size, 0)
  if positions[-1] != last:
    positions.append(last)
  return sorted(set(positions))


def _enumerate_boxes(width: int, height: int, patch_size: int, stride: int) -> list[tuple[int, int, int, int]]:
  xs = _sliding_positions(width, patch_size, stride)
  ys = _sliding_positions(height, patch_size, stride)
  boxes: list[tuple[int, int, int, int]] = []
  for top in ys:
    for left in xs:
      w = min(patch_size, width - left)
      h = min(patch_size, height - top)
      boxes.append((left, top, w, h))
  return boxes


def _limit_boxes(boxes: list[tuple[int, int, int, int]], max_patches: int) -> list[tuple[int, int, int, int]]:
  if max_patches <= 0 or len(boxes) <= max_patches:
    return boxes
  step = len(boxes) / max_patches
  return [boxes[min(int(round(i * step)), len(boxes) - 1)] for i in range(max_patches)]


def _overlay_patch_grid(image: Image.Image, patch_size: int, stride: int, max_patches: int) -> Image.Image:
  base = image.convert("RGB").copy()
  draw = ImageDraw.Draw(base)
  boxes = _enumerate_boxes(base.width, base.height, patch_size, stride)
  boxes = _limit_boxes(boxes, max_patches)
  for left, top, w, h in boxes:
    draw.rectangle([left, top, left + w, top + h], outline=(242, 192, 120), width=2)
  return base


def _build_patch_montage(image: Image.Image, patch_size: int, stride: int, max_patches: int, grid: int = 3) -> Image.Image:
    image = image.convert("RGB")
    boxes = _enumerate_boxes(image.width, image.height, patch_size, stride)
    boxes = _limit_boxes(boxes, max_patches)
    sample = boxes[: grid * grid]
    if not sample:
        return image
    canvas = Image.new("RGB", (patch_size * grid, patch_size * grid), (10, 12, 11))
    for idx, (left, top, w, h) in enumerate(sample):
        patch = image.crop((left, top, left + w, top + h)).resize((patch_size, patch_size))
        row = idx // grid
        col = idx % grid
        canvas.paste(patch, (col * patch_size, row * patch_size))
    return canvas


def _patch_heatmaps(
  image: Image.Image,
  patch_predictions: list[dict],
  fine_labels: list[str],
  target_label: str | None,
  alpha: float = 0.55,
) -> tuple[Image.Image, Image.Image] | None:
  """Per-pixel maps over overlapping patches for the target label.

  Returns (probability map, hit-rate map), or None if the target is unknown.
  Pixels not covered by any patch keep the original image.
  """
  if target_label is None or not patch_predictions or not fine_labels:
    return None
  norm = [_norm_label(l) for l in fine_labels]
  if _norm_label(target_label) not in norm:
    return None
  target_idx = norm.index(_norm_label(target_label))

  base = image.convert("RGB")
  w, h = base.size
  prob_sum = np.zeros((h, w), dtype=np.float32)
  hit_sum = np.zeros((h, w), dtype=np.float32)
  weight_sum = np.zeros((h, w), dtype=np.float32)
  for pred in patch_predictions:
    probs = pred.get("fine_probs")
    if not probs or target_idx >= len(probs):
      continue
    l, t_, pw, ph = int(pred["left"]), int(pred["top"]), int(pred["width"]), int(pred["height"])
    # Round window: weight fades radially from the patch centre, so overlapping patches blend into soft blobs.
    yy = (np.arange(ph, dtype=np.float32) + 0.5) / ph * 2 - 1
    xx = (np.arange(pw, dtype=np.float32) + 0.5) / pw * 2 - 1
    window = np.exp(-(yy[:, None] ** 2 + xx[None, :] ** 2) / (2 * 0.5**2))
    sl = (slice(t_, t_ + ph), slice(l, l + pw))
    hit = 1.0 if _norm_label(pred.get("fine_label")) == _norm_label(target_label) else 0.0
    prob_sum[sl] += window * float(probs[target_idx])
    hit_sum[sl] += window * hit
    weight_sum[sl] += window
  if not weight_sum.any():
    return None

  safe = np.maximum(weight_sum, 1e-6)
  coverage = np.clip(weight_sum / 0.5, 0.0, 1.0)[..., None]  # soft fade where few patches reach
  stops = np.array([[0.88, 0.37, 0.37], [0.95, 0.75, 0.47], [0.32, 0.78, 0.62]])  # red -> amber -> green

  def render(values: np.ndarray) -> Image.Image:
    v = np.clip(values, 0.0, 1.0) * 2.0
    lo = np.clip(np.floor(v).astype(int), 0, 1)
    frac = (v - lo)[..., None]
    color = stops[lo] * (1 - frac) + stops[lo + 1] * frac
    arr = np.asarray(base, dtype=np.float32) / 255.0
    mix = arr * (1 - alpha * coverage) + color * (alpha * coverage)
    return Image.fromarray((mix * 255).astype(np.uint8))

  return render(prob_sum / safe), render(hit_sum / safe)


def _overlay_patch_predictions(
  image: Image.Image,
  patch_predictions: list[dict],
  target_label: str | None,
) -> Image.Image:
  base = image.convert("RGB").copy()
  draw = ImageDraw.Draw(base)
  for pred in patch_predictions:
    left = int(pred["left"])
    top = int(pred["top"])
    width = int(pred["width"])
    height = int(pred["height"])
    fine_label = str(pred.get("fine_label", ""))
    is_correct = target_label is not None and _norm_label(fine_label) == _norm_label(target_label)
    outline = (81, 198, 158) if is_correct else (225, 95, 95)
    if target_label is None:
      outline = (242, 192, 120)
    draw.rectangle([left, top, left + width, top + height], outline=outline, width=2)

    status = t("status_ok") if is_correct else t("status_bad")
    if target_label is None:
      status = t("status_unknown")
    label_text = f"{fine_label[:10]} {status}"
    text_box = draw.textbbox((left, top), label_text)
    pad = 2
    draw.rectangle(
      [
        text_box[0] - pad,
        text_box[1] - pad,
        text_box[2] + pad,
        text_box[3] + pad,
      ],
      fill=(10, 12, 11),
    )
    draw.text((left, top), label_text, fill=(240, 240, 240))
  return base


CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Fraunces:wght@300;500;700;900&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap");

:root {
  --bg-1: #0f1412;
  --bg-2: #1e2a25;
  --accent: #f2c078;
  --accent-2: #b7e4c7;
  --panel: rgba(20, 27, 24, 0.78);
  --panel-border: rgba(255, 255, 255, 0.06);
  --text-main: #f4f0ea;
  --text-muted: rgba(244, 240, 234, 0.6);
  --shadow: 0 20px 40px rgba(0, 0, 0, 0.35);
}

html, body, [class*="css"]  {
  font-family: "IBM Plex Sans", sans-serif;
  color: var(--text-main);
}

.stApp {
  background: radial-gradient(circle at 20% 10%, rgba(242, 192, 120, 0.25), transparent 40%),
              radial-gradient(circle at 90% 20%, rgba(183, 228, 199, 0.2), transparent 35%),
              linear-gradient(160deg, var(--bg-1), var(--bg-2));
}

.hero {
  padding: 2.5rem 3rem;
  border-radius: 24px;
  background: var(--panel);
  border: 1px solid var(--panel-border);
  box-shadow: var(--shadow);
  backdrop-filter: blur(12px);
}

.hero h1 {
  font-family: "Fraunces", serif;
  font-size: 2.6rem;
  margin-bottom: 0.4rem;
}

.hero p {
  color: var(--text-muted);
  font-size: 1.05rem;
  max-width: 60ch;
}

.section-title {
  font-family: "Fraunces", serif;
  font-size: 1.4rem;
  margin-bottom: 0.4rem;
}

.panel {
  background: var(--panel);
  border: 1px solid var(--panel-border);
  border-radius: 18px;
  padding: 1.5rem;
  box-shadow: var(--shadow);
}

.metric-card {
  background: rgba(18, 24, 22, 0.85);
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 14px;
  padding: 1rem 1.2rem;
}

.metric-title {
  font-size: 0.9rem;
  color: var(--text-muted);
}

.metric-value {
  font-family: "Fraunces", serif;
  font-size: 1.4rem;
}

.stButton > button {
  background: var(--accent);
  color: #1a1a1a;
  border: none;
  border-radius: 999px;
  padding: 0.6rem 1.4rem;
  font-weight: 600;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.stButton > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 10px 20px rgba(242, 192, 120, 0.35);
}

.stTabs [data-baseweb="tab"] {
  font-weight: 600;
  color: var(--text-muted);
}

.stTabs [aria-selected="true"] {
  color: var(--accent);
}

.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div,
.stTextArea > div > textarea {
  background: rgba(12, 16, 14, 0.8);
  color: var(--text-main);
  border-radius: 12px;
  border: 1px solid rgba(255, 255, 255, 0.08);
}
</style>
"""

TEXT = {
  "tr": {
    "page_title": "Antarktika Patch Swin Demo",
    "admin_panel": "Yönetici paneli",
    "admin_mode": "Localhost yönetici modu aktif. Kullanıcı arayüzü gizlendi.",
    "token_label": "Token",
    "start_time_label": "Başlangıç zamanı",
    "remaining_seconds_label": "Kalan saniye",
    "expires_in_label": "Bitişe kalan",
    "no_active_session": "Aktif oturum yok.",
    "terminate_session": "Aktif oturumu sonlandır",
    "session_terminated": "Aktif oturum sonlandırıldı.",
    "session_expired": "Oturum süresi doldu. Yeniden doğrulamak için yenileyin.",
    "session_interrupted": "Oturum başka bir giriş tarafından kesildi. Yeniden doğrulamak için yenileyin.",
    "reauthenticate": "Yeniden doğrula",
    "session_expires_in": "Oturum bitişine kalan süre: {time}",
    "missing_cookies": "Eksik bağımlılık: streamlit-cookies-manager. WebApp gereksinimlerini kurun ve yeniden başlatın.",
    "demo_settings": "### Demo ayarları",
    "language_label": "Language/Dil:",
    "all": "Tüm",
    "patch_size": "Yama boyutu",
    "patch_stride": "Yama kaydırma",
    "max_patches": "Maksimum yama",
    "top_k": "En iyi k tahmin",
    "next_best": "Sonraki en iyi sayısı",
    "primary_strategy": "Birincil strateji",
    "mean": "Ortalama",
    "confidence": "Güven",
    "show_patch_visuals": "Yama görsellerini göster",
    "show_patch_table": "Yama tahmin tablosunu göster",
    "show_dataset_summary": "Veri kümesi özetini göster",
    "show_csv_preview": "CSV önizleme",
    "loading_bundle": "Model paketi yükleniyor...",
    "hero_title": "Antarktika Meteoriti Sınıflandırıcı",
    "hero_text": "İnce kesit görüntüleri için yama tabanlı Swin Transformer demo. Bir örnek yükleyin veya galeriden seçerek ince ve kaba taksonomi tahminlerini iki farklı birleştirme stratejisiyle görün.",
    "method_overview": "Yöntem özeti",
    "pipeline": "**Boru hattı**: Görüntü -> yamalar -> yama logitleri -> birleştirme (ortalama + güven) -> görüntü düzeyi tahmin.",
    "model": "**Model**: Kaba ve ince etiketler için ikili başlıklara sahip Swin Transformer omurgası.",
    "aggregation": "**Birleştirme**:\n- Ortalama havuzlama: yama logitlerinin ortalaması.\n- Güven havuzlama: yamalar maksimum softmax olasılığına göre ağırlıklandırılır.",
    "output": "**Çıktı**: ince etiket, isteğe bağlı kaba etiket, en iyi k tahmin, yama sayısı.",
    "tab_upload": "Yükle",
    "tab_gallery": "Galeri",
    "tab_feedback": "Geri bildirim",
    "upload_panel": "Resim yükle",
    "upload_image": "Resim yükle",
    "uploaded_image": "Yüklenen resim",
    "gallery_panel": "Galeriden seç",
    "gallery_empty": "Galeri resmi bulunamadı. Resim dizinini veya veri JSON'unu kontrol edin.",
    "coarse_class": "Kaba sınıf",
    "fine_class": "İnce sınıf",
    "search_filename": "Dosya adında ara",
    "no_match": "Seçilen filtrelerle eşleşen resim yok.",
    "gallery_items": "Galeri öğeleri",
    "unlabeled": "Etiketsiz",
    "run_inference": "Çıkarım çalıştır",
    "run_prediction": "Tahmin çalıştır",
    "missing_checkpoint": "Lütfen bir model checkpoint yolu sağlayın.",
    "missing_image": "Lütfen bir resim yükleyin veya galeriden seçin.",
    "running_model": "Model yamalar üzerinde çalışıyor...",
    "bundle_missing": "Model paketi yüklü değil. Checkpoint yolunu kontrol edin.",
    "results": "Sonuçlar",
    "fine_mean": "İnce (Ortalama)",
    "fine_conf": "İnce (Güven)",
    "confidence_value": "Güven: {value}",
    "status_ok": "OK",
    "status_bad": "X",
    "status_unknown": "?",
    "correct": "Doğru",
    "incorrect": "Yanlış (doğru: {truth})",
    "coarse": "Kaba",
    "coarse_unavailable": "Kullanılamaz",
    "next_predictions": "Sonraki tahminler",
    "no_additional": "Ek tahmin yok.",
    "next_label": "Sonraki etiket",
    "score": "Skor: {value}",
    "top_predictions": "En iyi tahminler",
    "mean_pooling": "Ortalama havuzlama",
    "confidence_pooling": "Güven havuzlama",
    "download_results": "Sonuç JSON indir",
    "patch_visuals": "Yama görselleri",
    "heatmap_title": "Isı haritası: doğru etiketlenen bölgeler",
    "heatmap_prob": "Hedef sınıf olasılığı (ortalama)",
    "heatmap_hit": "Doğru yama oranı",
    "heatmap_help": "Hedef etiket: {label}. Yeşil = bölge hedef sınıfı destekliyor, kırmızı = desteklemiyor. Her yama kenarlarına doğru yumuşakça solar, örtüşen yamalar akıcı biçimde karışır; hiçbir yamanın ulaşmadığı alanlar renklendirilmez.",
    "patch_mean": "Yama tahminleri (Ortalama)",
    "patch_conf": "Yama tahminleri (Güven)",
    "patch_final": "Yama tahminleri (Nihai düzeltilmiş)",
    "download_report": "Rapor indir (Markdown)",
    "dataset_summary": "Veri kümesi özeti",
    "csv_preview": "CSV önizleme",
    "image_level_predictions": "Görüntü düzeyi tahminler",
    "patch_level_predictions": "Yama düzeyi tahminler",
    "select_csv": "CSV seç",
    "csv_path": "CSV yolu",
    "csv_read_error": "CSV okunamadı: {error}",
    "csv_not_found": "CSV bulunamadı. Geçerli bir CSV yolu sağlayın.",
    "share_feedback": "Geri bildirim paylaş",
    "feedback_prompt": "Bu demoyu daha kullanışlı yapmak için ne eklenmeli?",
    "overall_experience": "Genel deneyim",
    "save_feedback": "Geri bildirimi kaydet",
    "feedback_saved": "Geri bildirim yerel olarak kaydedildi.",
    "timestamp_label": "Zaman damgası: {value}",
    "samples_label": "Örnekler",
    "images_label": "Resimler",
    "categories_label": "Kategoriler",
    "report_title": "# Antarktika Patch Swin Demo Raporu",
    "report_config": "## Yapılandırma",
    "report_prediction": "## Tahmin",
    "report_summary": "## Veri kümesi özeti",
    "report_notes": "## Notlar",
    "report_model_name": "- Model adı: {model}",
    "report_patch_size": "- Yama boyutu: {value}",
    "report_patch_stride": "- Yama kaydırma: {value}",
    "report_max_patches": "- Maksimum yama: {value}",
    "report_primary_strategy": "- Birincil strateji: {value}",
    "report_fine_mean": "- İnce (ortalama): {label} ({value})",
    "report_fine_conf": "- İnce (güven): {label} ({value})",
    "report_coarse": "- Kaba: {label} ({value})",
    "report_coarse_unavailable": "- Kaba: kullanılamaz",
    "report_patch_count": "- Yama sayısı: {value}",
    "report_truth": "- Doğru etiket: {value}",
    "report_truth_unknown": "- Doğru etiket: bilinmiyor",
    "report_mean_correct": "- Ortalama doğru: {value}",
    "report_mean_na": "- Ortalama doğru: yok",
    "report_conf_correct": "- Güven doğru: {value}",
    "report_conf_na": "- Güven doğru: yok",
    "report_samples": "- Örnekler: {value}",
    "report_images": "- Resimler: {value}",
    "report_categories": "- Kategoriler: {value}",
    "report_note_mean": "- Ortalama havuzlama yama logitlerini ortalar.",
    "report_note_conf": "- Güven havuzlama yamaları maksimum softmax olasılığına göre ağırlıklandırır.",
  },
  "en": {
    "page_title": "Antarctic Patch Swin Demo",
    "admin_panel": "Admin panel",
    "admin_mode": "Localhost admin mode is active. User UI is hidden.",
    "token_label": "Token",
    "start_time_label": "Start time",
    "remaining_seconds_label": "Remaining seconds",
    "expires_in_label": "Expires in",
    "no_active_session": "No active session.",
    "terminate_session": "Terminate active session",
    "session_terminated": "Active session terminated.",
    "session_expired": "Session expired. Refresh to re-authenticate.",
    "session_interrupted": "Session interrupted by another login. Refresh to re-authenticate.",
    "reauthenticate": "Re-authenticate",
    "session_expires_in": "Session expires in {time}",
    "missing_cookies": "Missing dependency: streamlit-cookies-manager. Install WebApp requirements and restart.",
    "demo_settings": "### Demo settings",
    "language_label": "Language/Dil:",
    "all": "All",
    "patch_size": "Patch size",
    "patch_stride": "Patch stride",
    "max_patches": "Max patches",
    "top_k": "Top-k predictions",
    "next_best": "Next-best count",
    "primary_strategy": "Primary strategy",
    "mean": "Mean",
    "confidence": "Confidence",
    "show_patch_visuals": "Show patch visuals",
    "show_patch_table": "Show patch prediction table",
    "show_dataset_summary": "Show dataset summary",
    "show_csv_preview": "Preview metrics CSV",
    "loading_bundle": "Loading model bundle...",
    "hero_title": "Antarctic Meteorite Classifier",
    "hero_text": "Patch-based Swin Transformer demo for thin-section imagery. Upload a sample or select from the gallery to see fine-grained and coarse taxonomy predictions with dual aggregation strategies.",
    "method_overview": "Method overview",
    "pipeline": "**Pipeline**: Image -> patches -> patch logits -> aggregation (mean + confidence) -> image-level prediction.",
    "model": "**Model**: Swin Transformer backbone with dual heads for coarse and fine labels.",
    "aggregation": "**Aggregation**:\n- Mean pooling: average patch logits.\n- Confidence pooling: weight patches by max softmax probability.",
    "output": "**Output**: fine-grained label, optional coarse label, top-k predictions, patch count.",
    "tab_upload": "Upload",
    "tab_gallery": "Gallery",
    "tab_feedback": "Feedback",
    "upload_panel": "Upload an image",
    "upload_image": "Upload image",
    "uploaded_image": "Uploaded image",
    "gallery_panel": "Select from gallery",
    "gallery_empty": "No gallery images found. Check the images directory or dataset JSON.",
    "coarse_class": "Coarse class",
    "fine_class": "Fine class",
    "search_filename": "Search filename",
    "no_match": "No images match the selected filters.",
    "gallery_items": "Gallery items",
    "unlabeled": "Unlabeled",
    "run_inference": "Run inference",
    "run_prediction": "Run prediction",
    "missing_checkpoint": "Please provide a model checkpoint path.",
    "missing_image": "Please upload an image or pick one from the gallery.",
    "running_model": "Running model on image patches...",
    "bundle_missing": "Model bundle is not loaded. Check the checkpoint path.",
    "results": "Results",
    "fine_mean": "Fine (Mean)",
    "fine_conf": "Fine (Confidence)",
    "confidence_value": "Confidence: {value}",
    "status_ok": "OK",
    "status_bad": "X",
    "status_unknown": "?",
    "correct": "Correct",
    "incorrect": "Incorrect (truth: {truth})",
    "coarse": "Coarse",
    "coarse_unavailable": "Unavailable",
    "next_predictions": "Next predictions",
    "no_additional": "No additional predictions available.",
    "next_label": "Next label",
    "score": "Score: {value}",
    "top_predictions": "Top predictions",
    "mean_pooling": "Mean pooling",
    "confidence_pooling": "Confidence pooling",
    "download_results": "Download results JSON",
    "patch_visuals": "Patch visuals",
    "heatmap_title": "Heatmap: correctly labeled regions",
    "heatmap_prob": "Target-class probability (averaged)",
    "heatmap_hit": "Correct-patch rate",
    "heatmap_help": "Target label: {label}. Green = region supports the target class, red = it does not. Each patch fades out toward its edges and overlapping patches blend smoothly; areas no patch reaches are left uncolored.",
    "patch_mean": "Patch predictions (Mean)",
    "patch_conf": "Patch predictions (Confidence)",
    "patch_final": "Patch predictions (Final Corrected)",
    "download_report": "Download report (Markdown)",
    "dataset_summary": "Dataset summary",
    "csv_preview": "CSV Preview",
    "image_level_predictions": "Image-level predictions",
    "patch_level_predictions": "Patch-level predictions",
    "select_csv": "Select CSV",
    "csv_path": "CSV path",
    "csv_read_error": "Unable to read CSV: {error}",
    "csv_not_found": "CSV not found. Provide a valid CSV path.",
    "share_feedback": "Share feedback",
    "feedback_prompt": "What could make this demo more useful?",
    "overall_experience": "Overall experience",
    "save_feedback": "Save feedback",
    "feedback_saved": "Feedback saved locally.",
    "timestamp_label": "Timestamp: {value}",
    "samples_label": "Samples",
    "images_label": "Images",
    "categories_label": "Categories",
    "report_title": "# Antarctic Patch Swin Demo Report",
    "report_config": "## Configuration",
    "report_prediction": "## Prediction",
    "report_summary": "## Dataset summary",
    "report_notes": "## Notes",
    "report_model_name": "- Model name: {model}",
    "report_patch_size": "- Patch size: {value}",
    "report_patch_stride": "- Patch stride: {value}",
    "report_max_patches": "- Max patches: {value}",
    "report_primary_strategy": "- Primary strategy: {value}",
    "report_fine_mean": "- Fine (mean): {label} ({value})",
    "report_fine_conf": "- Fine (confidence): {label} ({value})",
    "report_coarse": "- Coarse: {label} ({value})",
    "report_coarse_unavailable": "- Coarse: unavailable",
    "report_patch_count": "- Patch count: {value}",
    "report_truth": "- Ground truth: {value}",
    "report_truth_unknown": "- Ground truth: unknown",
    "report_mean_correct": "- Mean correct: {value}",
    "report_mean_na": "- Mean correct: n/a",
    "report_conf_correct": "- Confidence correct: {value}",
    "report_conf_na": "- Confidence correct: n/a",
    "report_samples": "- Samples: {value}",
    "report_images": "- Images: {value}",
    "report_categories": "- Categories: {value}",
    "report_note_mean": "- Mean pooling averages patch logits.",
    "report_note_conf": "- Confidence pooling weights patches by max softmax probability.",
  },
}

def t(key: str, **kwargs) -> str:
  lang = st.session_state.get("language", "tr")
  text = TEXT.get(lang, TEXT["tr"]).get(key, key)
  return text.format(**kwargs)

st.markdown(CSS, unsafe_allow_html=True)

cookies = _load_cookies()
session_store = _get_session_store()
session_store.setdefault("results", {})
_auth_is_local = _is_local_request()

if _auth_is_local:
  st_autorefresh(interval=1000, key="admin_refresh")
  st.markdown(f"""<div class=\"panel\"><div class=\"section-title\">{t("admin_panel")}</div></div>""", unsafe_allow_html=True)
  st.write(t("admin_mode"))
  active_session = session_store.get("active")
  revoked_tokens = session_store.get("revoked")
  if active_session:
    remaining_seconds = int(max(0, active_session.get("expires_at", time.time()) - time.time()))
    st.write(
      {
        t("token_label"): active_session.get("token"),
        t("start_time_label"): datetime.fromtimestamp(active_session.get("start_time", time.time())).isoformat(),
        t("remaining_seconds_label"): remaining_seconds,
        t("expires_in_label"): _format_remaining(remaining_seconds),
      }
    )
  else:
    st.info(t("no_active_session"))
  if st.button(t("terminate_session")):
    if active_session and isinstance(revoked_tokens, set):
      revoked_tokens.add(active_session.get("token", ""))
    session_store["active"] = None
    cookies[SESSION_COOKIE_KEY] = ""
    cookies.save()
    st.success(t("session_terminated"))
  st.stop()

now = time.time()
token = cookies.get(SESSION_COOKIE_KEY, "")
active_session = session_store.get("active")
revoked_tokens = session_store.get("revoked")
session_expired = False
session_interrupted = False

if not token:
  token = secrets.token_urlsafe(16)
  cookies[SESSION_COOKIE_KEY] = token
  cookies.save()
  active_session = _register_session(session_store, token, now)
elif active_session is None:
  if isinstance(revoked_tokens, set) and token in revoked_tokens:
    session_interrupted = True
  else:
    active_session = _register_session(session_store, token, now)
elif active_session.get("token") != token:
  session_interrupted = True
else:
  if now >= active_session.get("expires_at", 0):
    session_store["active"] = None
    cookies[SESSION_COOKIE_KEY] = ""
    cookies.save()
    session_expired = True

remaining_seconds = int(max(0, active_session.get("expires_at", now) - now)) if active_session else 0

if session_expired:
  st.error(t("session_expired"))
  if st.button(t("reauthenticate")):
    cookies[SESSION_COOKIE_KEY] = ""
    cookies.save()
    st.rerun()
  st.stop()

if session_interrupted:
  st.error(t("session_interrupted"))
  if st.button(t("reauthenticate")):
    cookies[SESSION_COOKIE_KEY] = ""
    cookies.save()
    st.rerun()
  st.stop()
import streamlit.components.v1 as components

expires_at_ms = int((active_session.get("expires_at", now) if active_session else 0) * 1000)
template_str = t("session_expires_in", time="MM:SS")
expired_str = t("session_expired")

html_code = f"""
<!DOCTYPE html>
<html>
<head>
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&display=swap');
  body {{
    margin: 0;
    padding: 0;
    font-family: "IBM Plex Sans", sans-serif;
    background-color: transparent;
  }}
  .info-box {{
    background-color: rgba(28, 131, 225, 0.1);
    color: #c9e8ff;
    padding: 1rem;
    border-radius: 0.5rem;
    font-size: 1rem;
    display: flex;
    align-items: center;
  }}
</style>
</head>
<body>
  <div class="info-box" id="timer"></div>
  <script>
    var expiresAt = {expires_at_ms};
    var template = `{template_str}`;
    var expiredText = `{expired_str}`;
    var timerEl = document.getElementById('timer');
    
    function update() {{
      var now = new Date().getTime();
      var diff = Math.floor((expiresAt - now) / 1000);
      if (diff <= 0) {{
        timerEl.innerText = expiredText;
        if (window.top) window.top.location.reload();
        return;
      }}
      var m = Math.floor(diff / 60);
      var s = diff % 60;
      var mStr = m < 10 ? '0' + m : m;
      var sStr = s < 10 ? '0' + s : s;
      timerEl.innerText = template.replace('MM:SS', mStr + ':' + sStr);
    }}
    update();
    setInterval(update, 1000);
  </script>
</body>
</html>
"""
components.html(html_code, height=56)


@st.cache_resource(show_spinner=False)
def _load_bundle_cached(checkpoint_path: str, model_name: str, dataset_json: str, patch_size: int, stride: int, max_patches: int):
    return load_model_bundle(
        checkpoint_path=Path(checkpoint_path),
        model_name=model_name,
        dataset_json=Path(dataset_json) if dataset_json else None,
        patch_size=patch_size,
        stride=stride,
        max_patches=max_patches,
    )


@st.cache_data(show_spinner=False)
def _load_gallery_cached(images_dir: str, dataset_json: str):
    return load_gallery_items(
        images_dir=Path(images_dir),
        dataset_json=Path(dataset_json) if dataset_json else None,
    )


@st.cache_data(show_spinner=False)
def _load_dataset_summary(dataset_json: str) -> dict:
    if not dataset_json:
        return {}
    path = Path(dataset_json)
    if not path.exists():
        return {}
    payload = load_dataset(path)
    samples = payload.get("samples", [])
    image_count = 0
    image_categories = {}
    for sample in samples:
        for image in sample.get("images", []):
            image_count += 1
            category = str(image.get("image_category") or "unknown").strip().lower()
            image_categories[category] = image_categories.get(category, 0) + 1
    return {
        "sample_count": len(samples),
        "image_count": image_count,
        "image_categories": image_categories,
    }


checkpoint_path = str(DEFAULT_CHECKPOINT) if DEFAULT_CHECKPOINT.exists() else ""
dataset_json = str(DEFAULT_DATASET_JSON) if DEFAULT_DATASET_JSON.exists() else ""
images_dir = str(DEFAULT_IMAGES_DIR) if DEFAULT_IMAGES_DIR.exists() else "Images"
model_name = "swin_tiny_patch4_window7_224"

with st.sidebar:
  st.markdown(t("demo_settings"))
  language_options = ["Turkish (TR)", "English (EN)"]
  current_language = "Turkish (TR)" if st.session_state.get("language") == "tr" else "English (EN)"
  language_choice = st.selectbox(t("language_label"), options=language_options, index=language_options.index(current_language))
  st.session_state["language"] = "tr" if language_choice.startswith("Turkish") else "en"
  patch_size = st.number_input(t("patch_size"), min_value=64, max_value=512, value=224, step=8)
  stride = st.number_input(t("patch_stride"), min_value=32, max_value=512, value=112, step=8)
  max_patches = st.number_input(t("max_patches"), min_value=8, max_value=512, value=64, step=8)
  top_k_count = st.slider(t("top_k"), min_value=1, max_value=10, value=5)
  next_best_count = st.slider(t("next_best"), min_value=1, max_value=5, value=2)
  primary_strategy = st.selectbox(
    t("primary_strategy"),
    options=["Mean", "Confidence"],
    index=0,
    format_func=lambda value: t("mean") if value == "Mean" else t("confidence"),
  )
  show_patch_visuals = st.checkbox(t("show_patch_visuals"), value=True)
  show_patch_table = st.checkbox(t("show_patch_table"), value=False)
  show_dataset_summary = st.checkbox(t("show_dataset_summary"), value=True)
  show_csv_preview = st.checkbox(t("show_csv_preview"), value=False)

bundle = None
if checkpoint_path:
  with st.spinner(t("loading_bundle")):
        bundle = _load_bundle_cached(
            checkpoint_path=checkpoint_path,
            model_name=model_name,
            dataset_json=dataset_json,
            patch_size=int(patch_size),
            stride=int(stride),
            max_patches=int(max_patches),
        )


st.markdown(
    f"""
<div class="hero">
  <h1>{t("hero_title")}</h1>
  <p>{t("hero_text")}</p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown("""<div style="height: 1.5rem"></div>""", unsafe_allow_html=True)

with st.expander(t("method_overview"), expanded=True):
    st.markdown(
    "\n\n".join([t("pipeline"), t("model"), t("aggregation"), t("output")])
    )


def _on_upload_change():
    st.session_state["active_tab"] = "upload"
    st.session_state["clear_results"] = True

def _on_gallery_change():
    st.session_state["active_tab"] = "gallery"
    st.session_state["clear_results"] = True

# tab_upload, tab_gallery, tab_feedback = st.tabs([t("tab_upload"), t("tab_gallery"), t("tab_feedback")])
tab_upload, tab_gallery = st.tabs([t("tab_upload"), t("tab_gallery")])

selected_image = None
selected_label = None
selected_coarse_label = None

with tab_upload:
    st.markdown(f"<div class=\"panel\"><div class=\"section-title\">{t('upload_panel')}</div></div>", unsafe_allow_html=True)
    uploader = st.file_uploader(
      t("upload_image"),
      type=["png", "jpg", "jpeg", "tif", "tiff", "webp"],
      label_visibility="collapsed",
      on_change=_on_upload_change,
    )
    if uploader is not None and st.session_state.get("active_tab", "gallery") == "upload":
        image = Image.open(io.BytesIO(uploader.read()))
        st.image(image, caption=t("uploaded_image"), width="stretch")
        selected_image = image
        selected_coarse_label = None

with tab_gallery:
    st.markdown(f"<div class=\"panel\"><div class=\"section-title\">{t('gallery_panel')}</div></div>", unsafe_allow_html=True)
    gallery_items = _load_gallery_cached(images_dir, dataset_json) if images_dir else []

    if not gallery_items:
        st.info(t("gallery_empty"))
    else:
        coarse_values = unique_values([item.coarse_label for item in gallery_items])
        coarse_filter = st.selectbox(
            t("coarse_class"),
            options=["All"] + coarse_values,
            format_func=lambda value: t("all") if value == "All" else value,
            on_change=_on_gallery_change,
        )
        if coarse_filter == "All":
            fine_values = unique_values([item.fine_label for item in gallery_items])
        else:
            fine_values = unique_values(
                [item.fine_label for item in gallery_items if item.coarse_label == coarse_filter]
            )
            
        fine_filter = st.selectbox(
            t("fine_class"),
            options=["All"] + fine_values,
            format_func=lambda value: t("all") if value == "All" else value,
            on_change=_on_gallery_change,
        )
        text_filter = st.text_input(
            t("search_filename"), 
            value="",
            on_change=_on_gallery_change,
        )

        def _match(item):
            if coarse_filter != "All" and item.coarse_label != coarse_filter:
                return False
            if fine_filter != "All" and item.fine_label != fine_filter:
                return False
            if text_filter and text_filter.lower() not in item.image_file.lower():
                return False
            return True

        filtered = [item for item in gallery_items if _match(item)]
        labels = [
            f"{item.image_file} | {item.fine_label or t('unlabeled')}"
            for item in filtered
        ]
        
        if not filtered:
            st.warning(t("no_match"))
        else:
            choice = st.selectbox(
                t("gallery_items"), 
                options=list(range(len(filtered))), 
                format_func=lambda i: labels[i],
                on_change=_on_gallery_change,
            )
            picked = filtered[choice]
            st.image(Image.open(picked.image_path), caption=picked.image_file, width="stretch")
            if st.session_state.get("active_tab", "gallery") == "gallery":
                selected_image = Image.open(picked.image_path)
                selected_label = picked.fine_label
                selected_coarse_label = picked.coarse_label


st.markdown("""<div style=\"height: 1.5rem\"></div>""", unsafe_allow_html=True)


st.markdown(f"<div class=\"panel\"><div class=\"section-title\">{t("run_inference")}</div></div>", unsafe_allow_html=True)

if st.session_state.get("clear_results"):
    st.session_state.pop("last_result", None)
    st.session_state.pop("last_image_bytes", None)
    if token in session_store.get("results", {}):
        del session_store["results"][token]
    st.session_state["clear_results"] = False

run_clicked = st.button(t("run_prediction"))
if run_clicked:
    if not checkpoint_path:
        st.error(t("missing_checkpoint"))
    elif selected_image is None:
        st.error(t("missing_image"))
    else:
        with st.spinner(t("running_model")):
            if bundle is None:
                st.error(t("bundle_missing"))
                st.stop()
            result = predict_image(bundle, selected_image, top_k_count=top_k_count)

        buffer = io.BytesIO()
        selected_image.save(buffer, format="PNG")
        st.session_state["last_image_bytes"] = buffer.getvalue()
        st.session_state["last_result"] = result
        st.session_state["last_truth_label"] = selected_label
        st.session_state["last_truth_coarse"] = selected_coarse_label
        st.session_state["last_primary_strategy"] = primary_strategy
        st.session_state["last_next_best_count"] = next_best_count
        st.session_state["last_top_k_count"] = top_k_count
        
        session_store["results"][token] = {
            "result": result,
            "image_bytes": buffer.getvalue(),
            "truth_label": selected_label,
            "truth_coarse": selected_coarse_label,
            "primary_strategy": primary_strategy,
            "next_best_count": next_best_count,
            "top_k_count": top_k_count,
        }

    cached_result = session_store.get("results", {}).get(token)
    if cached_result and "last_result" not in st.session_state:
      st.session_state["last_result"] = cached_result.get("result")
      st.session_state["last_image_bytes"] = cached_result.get("image_bytes")
      st.session_state["last_truth_label"] = cached_result.get("truth_label")
      st.session_state["last_truth_coarse"] = cached_result.get("truth_coarse")
      st.session_state["last_primary_strategy"] = cached_result.get("primary_strategy")
      st.session_state["last_next_best_count"] = cached_result.get("next_best_count")
      st.session_state["last_top_k_count"] = cached_result.get("top_k_count")

if st.session_state.get("last_result"):
    result = st.session_state.get("last_result")
    truth_label = st.session_state.get("last_truth_label")
    truth_coarse = st.session_state.get("last_truth_coarse")
    primary_strategy = st.session_state.get("last_primary_strategy", primary_strategy)
    next_best_count = st.session_state.get("last_next_best_count", next_best_count)
    image_bytes = st.session_state.get("last_image_bytes")
    if image_bytes:
        selected_image = Image.open(io.BytesIO(image_bytes))

    st.markdown(f"""<div class=\"panel\"><div class=\"section-title\">{t("results")}</div></div>""", unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns(3)
    fine_mean = result["fine"]["mean"]
    fine_conf = result["fine"]["confidence"]
    mean_correct = truth_label is not None and _norm_label(fine_mean["label"]) == _norm_label(truth_label)
    conf_correct = truth_label is not None and _norm_label(fine_conf["label"]) == _norm_label(truth_label)
    with col_a:
        st.markdown(
            f"""
<div class="metric-card">
  <div class="metric-title">{t("fine_mean")}</div>
  <div class="metric-value">{fine_mean['label']}</div>
  <div class="metric-title">{t("confidence_value", value=f"{fine_mean['confidence']*100:.1f}%")}</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if truth_label is not None:
            (st.success if mean_correct else st.error)(
                t("correct") if mean_correct else t("incorrect", truth=truth_label)
            )
    with col_b:
        st.markdown(
            f"""
<div class="metric-card">
  <div class="metric-title">{t("fine_conf")}</div>
  <div class="metric-value">{fine_conf['label']}</div>
  <div class="metric-title">{t("confidence_value", value=f"{fine_conf['confidence']*100:.1f}%")}</div>
</div>
""",
            unsafe_allow_html=True,
        )
        if truth_label is not None:
            (st.success if conf_correct else st.error)(
                t("correct") if conf_correct else t("incorrect", truth=truth_label)
            )
    with col_c:
        if result["coarse"]:
            coarse = result["coarse"]
            st.markdown(
                f"""
<div class="metric-card">
  <div class="metric-title">{t("coarse")}</div>
  <div class="metric-value">{coarse['label']}</div>
  <div class="metric-title">{t("confidence_value", value=f"{coarse['confidence']*100:.1f}%")}</div>
</div>
""",
                unsafe_allow_html=True,
            )
            if truth_coarse is not None:
                coarse_correct = _norm_label(coarse["label"]) == _norm_label(truth_coarse)
                (st.success if coarse_correct else st.error)(
                    t("correct") if coarse_correct else t("incorrect", truth=truth_coarse)
                )
        else:
            st.markdown(
                f"""
<div class=\"metric-card\">
  <div class=\"metric-title\">{t("coarse")}</div>
  <div class=\"metric-value\">{t("coarse_unavailable")}</div>
</div>
""",
                unsafe_allow_html=True,
            )

    st.markdown("""<div style=\"height: 1rem\"></div>""", unsafe_allow_html=True)
    base_list = fine_mean["top_k"] if primary_strategy == "Mean" else fine_conf["top_k"]
    if truth_label is not None and isinstance(base_list, list) and base_list:
        top1_label = base_list[0].get("label")
        top1_correct = _norm_label(top1_label) == _norm_label(truth_label)
        if not top1_correct:
            st.markdown(f"""<div class=\"panel\"><div class=\"section-title\">{t("next_predictions")}</div></div>""", unsafe_allow_html=True)
            other_preds = base_list[1:]
            trimmed = []
            for item in other_preds:
                trimmed.append(item)
                label = item.get("label")
                if _norm_label(label) == _norm_label(truth_label):
                    break
                if len(trimmed) >= next_best_count:
                    break
            if not trimmed:
              st.info(t("no_additional"))
            else:
                cols = st.columns(len(trimmed))
                for col, item in zip(cols, trimmed):
                    label = item.get("label")
                    score = item.get("score")
                    is_correct = _norm_label(label) == _norm_label(truth_label)
                    with col:
                        st.markdown(
                            f"""
<div class="metric-card">
  <div class="metric-title">{t("next_label")}</div>
  <div class="metric-value">{label}</div>
  <div class="metric-title">{t("score", value=f"{float(score)*100:.1f}%")}</div>
</div>
""",
                            unsafe_allow_html=True,
                        )
                        (st.success if is_correct else st.error)(
                            t("correct") if is_correct else t("incorrect", truth=truth_label)
                        )

    st.markdown("""<div style=\"height: 1rem\"></div>""", unsafe_allow_html=True)
    st.markdown(f"#### {t('top_predictions')}")
    col1, col2 = st.columns(2)
    if primary_strategy == "Mean":
      with col1:
        st.write(t("mean_pooling"), fine_mean["top_k"])
      with col2:
        st.write(t("confidence_pooling"), fine_conf["top_k"])
    else:
      with col1:
        st.write(t("confidence_pooling"), fine_conf["top_k"])
      with col2:
        st.write(t("mean_pooling"), fine_mean["top_k"])

    payload = {
      "timestamp": datetime.now(timezone.utc).isoformat(),
        "fine_mean": fine_mean,
        "fine_confidence": fine_conf,
        "coarse": result["coarse"],
        "num_patches": result["num_patches"],
        "patch_size": result["patch_size"],
        "stride": result["stride"],
        "gallery_label": truth_label,
        "primary_strategy": primary_strategy,
        "fine_mean_correct": mean_correct if truth_label is not None else None,
        "fine_confidence_correct": conf_correct if truth_label is not None else None,
    }
    st.download_button(
      label=t("download_results"),
        data=json.dumps(payload, indent=2).encode("utf-8"),
        file_name="prediction_results.json",
        mime="application/json",
    )

    if show_patch_visuals and selected_image is not None:
        st.markdown(f"""<div class=\"panel\"><div class=\"section-title\">{t("patch_visuals")}</div></div>""", unsafe_allow_html=True)
        patch_preds = result.get("patch_predictions", [])
        mean_label = fine_mean["label"]
        conf_label = fine_conf["label"]
        mean_target = truth_label if truth_label is not None else mean_label
        conf_target = truth_label if truth_label is not None else conf_label
        final_label = truth_label if truth_label is not None else (mean_label if primary_strategy == "Mean" else conf_label)
        mean_overlay = _overlay_patch_predictions(selected_image, patch_preds, mean_target)
        conf_overlay = _overlay_patch_predictions(selected_image, patch_preds, conf_target)
        final_overlay = _overlay_patch_predictions(selected_image, patch_preds, final_label)
        col_patch1, col_patch2, col_patch3 = st.columns(3)
        with col_patch1:
            st.image(mean_overlay, caption=t("patch_mean"), width="stretch")
        with col_patch2:
            st.image(conf_overlay, caption=t("patch_conf"), width="stretch")
        with col_patch3:
            st.image(final_overlay, caption=t("patch_final"), width="stretch")
        heatmaps = _patch_heatmaps(selected_image, patch_preds, result.get("fine_labels", []), final_label)
        if heatmaps is not None:
            st.markdown(f"##### {t('heatmap_title')}")
            col_heat1, col_heat2 = st.columns(2)
            with col_heat1:
                st.image(heatmaps[0], caption=t("heatmap_prob"), width="stretch")
            with col_heat2:
                st.image(heatmaps[1], caption=t("heatmap_hit"), width="stretch")
            st.caption(t("heatmap_help", label=final_label))
        if show_patch_table and result.get("patch_predictions"):
            rows = []
            for idx, pred in enumerate(result["patch_predictions"]):
                fine_label = pred.get("fine_label")
                coarse_label = pred.get("coarse_label")
                fine_correct = truth_label is not None and _norm_label(fine_label) == _norm_label(truth_label)
                coarse_correct = truth_coarse is not None and _norm_label(coarse_label) == _norm_label(truth_coarse)
                rows.append(
                    {
                        "patch_idx": idx,
                        "fine_label": fine_label,
                        "fine_confidence": pred.get("fine_confidence"),
                        "fine_correct": fine_correct if truth_label is not None else None,
                        "coarse_label": coarse_label,
                        "coarse_confidence": pred.get("coarse_confidence"),
                        "coarse_correct": coarse_correct if truth_coarse is not None else None,
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch")

    summary = _load_dataset_summary(dataset_json) if dataset_json else {}
    report_md = "\n".join(
        [
        t("report_title"),
            "",
            t("timestamp_label", value=payload["timestamp"]),
            "",
        t("report_config"),
        t("report_model_name", model=model_name),
        t("report_patch_size", value=int(patch_size)),
        t("report_patch_stride", value=int(stride)),
        t("report_max_patches", value=int(max_patches)),
        t("report_primary_strategy", value=t("mean") if primary_strategy == "Mean" else t("confidence")),
            "",
        t("report_prediction"),
        t("report_fine_mean", label=fine_mean["label"], value=f"{fine_mean['confidence']:.3f}"),
        t("report_fine_conf", label=fine_conf["label"], value=f"{fine_conf['confidence']:.3f}"),
        t("report_coarse", label=payload["coarse"]["label"], value=f"{payload['coarse']['confidence']:.3f}") if payload["coarse"] else t("report_coarse_unavailable"),
        t("report_patch_count", value=payload["num_patches"]),
        t("report_truth", value=truth_label) if truth_label is not None else t("report_truth_unknown"),
        t("report_mean_correct", value=mean_correct) if truth_label is not None else t("report_mean_na"),
        t("report_conf_correct", value=conf_correct) if truth_label is not None else t("report_conf_na"),
            "",
        t("report_summary"),
        t("report_samples", value=summary.get("sample_count", 0)),
        t("report_images", value=summary.get("image_count", 0)),
        t("report_categories", value=summary.get("image_categories", {})),
            "",
        t("report_notes"),
        t("report_note_mean"),
        t("report_note_conf"),
        ]
    )
    st.download_button(
      label=t("download_report"),
        data=report_md.encode("utf-8"),
        file_name="demo_report.md",
        mime="text/markdown",
    )


if show_dataset_summary and dataset_json:
    summary = _load_dataset_summary(dataset_json)
    if summary:
        st.markdown(f"<div class=\"panel\"><div class=\"section-title\">{t('dataset_summary')}</div></div>", unsafe_allow_html=True)
        st.write(
            {
                t("samples_label"): summary.get("sample_count", 0),
                t("images_label"): summary.get("image_count", 0),
                t("categories_label"): summary.get("image_categories", {}),
            }
        )

if show_csv_preview:
    st.markdown(f"<div class=\"panel\"><div class=\"section-title\">{t('csv_preview')}</div></div>", unsafe_allow_html=True)
    candidates = [
        (t("image_level_predictions"), DEFAULT_IMAGE_CSV),
        (t("patch_level_predictions"), DEFAULT_PATCH_CSV),
    ]
    existing = [(label, path) for label, path in candidates if path.exists()]
    options = existing or candidates
    option_labels = [label for label, _ in options]
    selection = st.selectbox(t("select_csv"), options=option_labels)
    selected_path = dict(options)[selection]
    # csv_path = st.text_input(t("csv_path"), value=str(selected_path))
    csv_path = str(selected_path) if selected_path.exists() else ""
    if csv_path:
        path = Path(csv_path)
        if path.exists():
            try:
                df = pd.read_csv(path)
                st.dataframe(df, width="stretch")
            except Exception as exc:
                st.error(t("csv_read_error", error=exc))
        else:
            st.info(t("csv_not_found"))

# Add a little spacing before the feedback section
st.markdown("""<div style="height: 3rem"></div>""", unsafe_allow_html=True)

# Use an expander instead of a tab
with st.expander(t("share_feedback")):
    st.markdown(f"<div class=\"panel\"><div class=\"section-title\">{t('share_feedback')}</div></div>", unsafe_allow_html=True)
    feedback = st.text_area(t("feedback_prompt"))
    rating = st.select_slider(t("overall_experience"), options=[1, 2, 3, 4, 5], value=4)
    if st.button(t("save_feedback")):
        feedback_dir = Path(__file__).parent / "feedback"
        feedback_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "rating": rating,
            "feedback": feedback.strip(),
        }
        feedback_path = feedback_dir / "feedback.jsonl"
        with feedback_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        st.success(t("feedback_saved"))