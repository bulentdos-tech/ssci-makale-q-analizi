import streamlit as st
import pandas as pd
import numpy as np
import requests
import hashlib
import time
import json
import os
import tempfile
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field
from typing import Literal, List
from google import genai
from google.genai import types
from fpdf import FPDF
from pypdf import PdfReader

st.set_page_config(page_title="SSCI Q1-Q4 Makale & Trend Analizi", page_icon="🎓", layout="wide")
st.title("🎓 SSCI Makale Çeyreklik (Q1–Q4) Tahmini ve Dergi Trend Analizi")

# =========================================================
# HERKES İÇİN ADIM ADIM KULLANIM REHBERİ (SELF-SERVİS)
# =========================================================
with st.expander("📖 NASIL KULLANILIR? (Kendi API Anahtarınızı ve SCImago Dosyanızı 1 Dakikada Oluşturun)", expanded=True):
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("""
        **1️⃣ Ücretsiz Gemini API Anahtarı Alın**
        * [Google AI Studio](https://aistudio.google.com/app/apikey) adresine Google hesabınızla giriş yapın.
        * **"Create API key"** butonuna tıklayın ve `AIza...` ile başlayan anahtarı kopyalayın.
        * *Anahtarınız kaydedilmez, yalnızca anlık analizinizde kullanılır.*
        """)
    with g2:
        st.markdown("""
        **2️⃣ Alanınıza Ait SCImago Dergi Listesini İndirin**
        * [SCImago Journal Rank (SJR)](https://www.scimagojr.com/journalrank.php) sayfasına gidin.
        * Üst menüden kendi alanınızı seçin (Örn: *Social Sciences -> Education*).
        * Sağ üstteki **"Download data"** (CSV) butonuna basarak dosyayı indirin.
        """)
    with g3:
        st.markdown("""
        **3️⃣ Deterministik ve Kanıta Dayalı Q1–Q4 Analizi**
        * Sistem sabit çapa rubriği (`seed=42`, `temperature=0`) ve matematiksel eşik formülü ile aynı makaleye her seferinde tutarlı puan ve Q kararı üretir.
        """)

# =========================================================
# VERİ ŞEMALARI
# =========================================================
class TopicExtraction(BaseModel):
    search_query: str = Field(description="OpenAlex aramasi icin 2-3 kelimelik en temel Ingilizce akademik konu ifadesi")
    journal_keywords: List[str] = Field(description="SCImago dergi isimleriyle eslestirilecek 3-5 Ingilizce alan kelimesi")

class SingleArticleResult(BaseModel):
    article_id: int
    research_method: Literal["Nicel", "Nitel", "Karma Yöntem", "Sistematik Derleme / Meta-Analiz", "Bibliyometrik / Hesaplamalı", "Kuramsal / Kavramsal"]
    research_design: Literal["Deneysel / Yarı-Deneysel", "Boylamsal (Longitudinal)", "Kesitsel İlişkisel / Tarama", "Durum Çalışması / Fenomenoloji", "Ölçek Geliştirme / Doğrulama", "Derleme / Meta-Analiz", "Belirtilmemiş / Diğer"]
    rq_cognitive_level: Literal["Betimsel (Ne düzeyde / Görüş nedir?)", "İlişkisel (X ile Y ilişkili mi?)", "Yordayıcı (X, Y'yi yorduyor mu?)", "Nedensel / Mekanizma (Aracılık, Düzenleyicilik, Etki)", "Sentez / Kuram İnşası"]
    sample_scope: Literal["Tek Kurum / Yerel Küçük Örneklem", "Orta Ölçekli / Çoklu Kurum", "Büyük Ölçekli / Uluslararası / İkincil Veri (PISA vb.)", "Doküman / Literatür / Belirtilmemiş"]
    extracted_aim_summary: str

class BatchAnalysisResponse(BaseModel):
    results: List[SingleArticleResult]

class CriterionAnchorScore(BaseModel):
    criterion_name: str
    rubric_level: Literal[1, 2, 3, 4] = Field(description="1=Zayif/Yerel (5 puan), 2=Standart/Kesitsel (10 puan), 3=Guclu/Coklu-Aracilik (15 puan), 4=Zirve/Nedensel-Uluslararasi (20 puan)")
    fine_adjustment: Literal[-1, 0, 1] = Field(description="Seviye ici ince ayar: -1, 0 veya +1 puan")
    evidence_from_text: str = Field(description="Makale metninden dogrudan tespit edilen somut kanit")
    justification: str = Field(description="Yalnizca bu kanita dayanan gerekce")

class DeterministicManuscriptEval(BaseModel):
    confidence_level: Literal["Yüksek", "Orta", "Sınırda"]
    decision_summary: str
    detected_profile: str
    benchmark_comparison_note: str
    criteria_scores: List[CriterionAnchorScore] = Field(description="Tam olarak 5 kriterin her biri icin seviye bazli puanlama")
    strengths: List[str]
    bottlenecks: List[str]
    upgrade_roadmap: List[str]

# =========================================================
# YARDIMCI FONKSİYONLAR
# =========================================================
def get_turkish_font_path() -> str:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    try:
        import matplotlib
        mpl_font = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
        if os.path.exists(mpl_font):
            return mpl_font
    except Exception:
        pass
    for root, _, files in os.walk("/usr/share/fonts"):
        for f in files:
            if f.endswith(".ttf"):
                return os.path.join(root, f)
    return ""

def compute_deterministic_quartiles(raw_eval: dict) -> dict:
    """Kriter seviyelerinden matematiksel olarak kesin toplam puan, Q karari ve olasilik dagilimi uretir."""
    level_base = {1: 5, 2: 10, 3: 15, 4: 19}
    processed_criteria = []
    total_score = 0

    for c in raw_eval.get("criteria_scores", [])[:5]:
        lvl = int(c["rubric_level"])
        adj = int(c["fine_adjustment"])
        sc = max(1, min(20, level_base.get(lvl, 10) + adj))
        total_score += sc
        processed_criteria.append({
            "criterion_name": c["criterion_name"],
            "score": sc,
            "evidence_from_text": c["evidence_from_text"],
            "justification": c["justification"]
        })

    # Kesin Q esikleri
    if total_score >= 82:
        pub_q = "Q1"
    elif total_score >= 65:
        pub_q = "Q2"
    elif total_score >= 48:
        pub_q = "Q3"
    else:
        pub_q = "Q4"

    # Gaussian benzeri mesafe tabanli deterministik olasilik dagilimi (toplam = 100)
    centers = {"Q1": 90.0, "Q2": 73.0, "Q3": 56.0, "Q4": 35.0}
    weights = {q: np.exp(-((total_score - c) ** 2) / (2 * (11.0 ** 2))) for q, c in centers.items()}
    w_sum = sum(weights.values())
    probs = {q: int(round((w / w_sum) * 100)) for q, w in weights.items()}
    diff = 100 - sum(probs.values())
    probs[pub_q] += diff

    return {
        **raw_eval,
        "overall_score": total_score,
        "publishable_quartile": pub_q,
        "q1_prob": probs["Q1"],
        "q2_prob": probs["Q2"],
        "q3_prob": probs["Q3"],
        "q4_prob": probs["Q4"],
        "criteria_scores": processed_criteria
    }

def parse_scimago_csv(uploaded_file) -> pd.DataFrame:
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, sep=";", on_bad_lines="skip")
        if len(df.columns) < 3:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, sep=",", on_bad_lines="skip")
    except Exception as e:
        st.error(f"CSV okuma hatası: {e}")
        return pd.DataFrame()

    cols = {c.strip(): c for c in df.columns}
    title_col = next((cols[c] for c in cols if "Title" in c), None)
    issn_col = next((cols[c] for c in cols if "Issn" in c or "ISSN" in c), None)
    q_col = next((cols[c] for c in cols if "Quartile" in c), None)
    sjr_col = next((cols[c] for c in cols if c == "SJR"), None)
    h_col = next((cols[c] for c in cols if "H index" in c), None)

    if not all([title_col, issn_col, q_col]):
        st.error("Yüklenen CSV dosyasında SCImago sütunları ('Title', 'Issn', 'SJR Best Quartile') bulunamadı.")
        return pd.DataFrame()

    selected_cols = [title_col, issn_col, q_col] + ([sjr_col] if sjr_col else []) + ([h_col] if h_col else [])
    clean_df = df[selected_cols].copy()
    new_names = ["Journal", "Raw_ISSN", "Quartile"] + (["SJR"] if sjr_col else []) + (["H_Index"] if h_col else [])
    clean_df.columns = new_names
    clean_df = clean_df[clean_df["Quartile"].isin(["Q1", "Q2", "Q3", "Q4"])].copy()

    clean_df["ISSN"] = clean_df["Raw_ISSN"].apply(
        lambda r: f"{str(r).split(',')[0].strip().replace('-', '')[:4]}-{str(r).split(',')[0].strip().replace('-', '')[4:]}"
        if pd.notna(r) and len(str(r).split(',')[0].strip().replace('-', '')) == 8 else None
    )
    return clean_df.dropna(subset=["ISSN"]).drop_duplicates(subset=["ISSN"]).sort_values("Journal").reset_index(drop=True)

def match_journals_strictly_from_csv(scimago_df: pd.DataFrame, target_q: str, keywords: list) -> pd.DataFrame:
    q_df = scimago_df[scimago_df["Quartile"] == target_q].copy()
    if q_df.empty:
        return pd.DataFrame()
    clean_kws = [k.strip().lower() for k in keywords if len(k.strip()) > 2]
    pattern = "|".join(clean_kws)
    matched = q_df[q_df["Journal"].str.lower().str.contains(pattern, na=False, regex=True)] if pattern else pd.DataFrame()
    if matched.empty:
        matched = q_df.head(10)
    cols_to_show = ["Journal", "Quartile", "ISSN"] + [c for c in ["SJR", "H_Index"] if c in matched.columns]
    return matched[cols_to_show].head(10)

def extract_text_from_pdf(uploaded_pdf) -> str:
    uploaded_pdf.seek(0)
    reader = PdfReader(uploaded_pdf)
    pages = [f"--- Sayfa {i+1} ---\n{page.extract_text() or ''}" for i, page in enumerate(reader.pages)]
    return "\n".join(pages)[:35000]

def reconstruct_abstract(inv: dict) -> str:
    if not inv:
        return ""
    wp = sorted([(pos, w) for w, ps in inv.items() for pos in ps], key=lambda x: x[0])
    return " ".join([w for _, w in wp])

def fetch_openalex_articles(issn_list: list, year_from: int, keyword: str, max_per_q: int, q_label: str) -> list:
    articles = []
    chunks = [issn_list[i:i + 20] for i in range(0, len(issn_list), 20)]
    headers = {"User-Agent": "mailto:researcher@university.edu.tr"}
    for chunk in chunks:
        if len(articles) >= max_per_q:
            break
        filters = [f"primary_location.source.issn:{'|'.join(chunk)}", f"from_publication_date:{year_from}-01-01", "has_abstract:true", "type:article"]
        params = {"filter": ",".join(filters), "per-page": min(50, max_per_q - len(articles)), "sort": "cited_by_count:desc" if not keyword else "relevance_score:desc"}
        if keyword.strip():
            params["search"] = keyword.strip()
        try:
            resp = requests.get("https://api.openalex.org/works", params=params, headers=headers, timeout=15)
            if resp.status_code == 200:
                for item in resp.json().get("results", []):
                    abs_txt = reconstruct_abstract(item.get("abstract_inverted_index"))
                    if len(abs_txt.split()) < 40:
                        continue
                    src = (item.get("primary_location") or {}).get("source", {}).get("display_name", "Bilinmiyor")
                    articles.append({"Quartile": q_label, "Journal": src, "Year": item.get("publication_year"), "Title": item.get("title", ""), "Abstract": abs_txt, "Citations": item.get("cited_by_count", 0)})
                    if len(articles) >= max_per_q:
                        break
            time.sleep(0.2)
        except Exception:
            pass
    return articles

def analyze_batch_with_gemini(client: genai.Client, batch: list, start_id: int) -> list:
    items_text = "".join([f"\n--- ID: {start_id + i} ---\nBaşlık: {a['Title']}\nÖzet: {a['Abstract']}\n" for i, a in enumerate(batch)])
    prompt = f"Aşağıdaki {len(batch)} makaleyi yalnızca verilen başlık ve özet metnine sadık kalarak ID numarasını koruyup sınıflandır:\n{items_text}"
    config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=BatchAnalysisResponse, temperature=0.0, seed=42)
    for attempt in range(3):
        try:
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt, config=config)
            rmap = {item["article_id"]: item for item in json.loads(resp.text).get("results", [])}
            merged = []
            for i, art in enumerate(batch):
                if (start_id + i) in rmap:
                    r = rmap[start_id + i]
                    r.pop("article_id", None)
                    merged.append({**art, **r})
            return merged
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                time.sleep(15)
            else:
                raise e
    return []

def run_auto_benchmark_from_manuscript(client: genai.Client, manuscript_text: str, scimago_df: pd.DataFrame) -> tuple[pd.DataFrame, TopicExtraction]:
    topic_prompt = (
        "Asagidaki akademik makalenin ilk bolumunden (baslik ve ozet) OpenAlex veritabaninda "
        "emsal makaleler aramak icin 2-3 kelimelik en temel Ingilizce konu ifadesini ve "
        "SCImago dergi isimleriyle eslestirilecek 3-5 Ingilizce alan kelimesini cikar:\n\n"
        f"{manuscript_text[:3500]}"
    )
    topic_resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=topic_prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=TopicExtraction, temperature=0.0, seed=42)
    )
    topic_info = TopicExtraction(**json.loads(topic_resp.text))

    all_bench_articles = []
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        q_pool = scimago_df[scimago_df["Quartile"] == q]
        if q_pool.empty:
            continue
        sampled_issns = q_pool.sample(n=min(15, len(q_pool)), random_state=42)["ISSN"].tolist()
        fetched = fetch_openalex_articles(sampled_issns, 2023, topic_info.search_query, 5, q)
        if len(fetched) < 3:
            extra = fetch_openalex_articles(sampled_issns, 2024, "", 5 - len(fetched), q)
            fetched.extend(extra)
        all_bench_articles.extend(fetched)

    if not all_bench_articles:
        return pd.DataFrame(), topic_info

    batches = [all_bench_articles[i:i + 10] for i in range(0, len(all_bench_articles), 10)]
    coded_bench = []
    for idx, b in enumerate(batches):
        coded_bench.extend(analyze_batch_with_gemini(client, b, idx * 10))
        if idx < len(batches) - 1:
            time.sleep(2)

    df_bench = pd.DataFrame(coded_bench)
    if not df_bench.empty:
        df_bench["Quartile"] = pd.Categorical(df_bench["Quartile"], categories=["Q1", "Q2", "Q3", "Q4"], ordered=True)
        df_bench = df_bench.sort_values("Quartile")
    return df_bench, topic_info

def evaluate_manuscript_publishability(client: genai.Client, manuscript_text: str, scimago_stats: str, benchmark_summary: str) -> dict:
    prompt = (
        "Sen deterministik ve kanıta dayalı çalışan kıdemli bir SSCI baş editörüsün. "
        "KATI KURAL: Yalnızca aşağıda verilen MAKALE METNİ ve SCImago/OpenAlex gerçek emsal verilerine dayanarak analiz yap. "
        "Metinde yer almayan hiçbir bilgiyi, örneklemi, istatistiği veya dergi adını KAFANDAN EKLEME.\n\n"
        "ÇAPA RUBRİK SEVİYELERİ (Her kriter için 1, 2, 3 veya 4 seç ve -1/0/+1 ince ayar ver):\n"
        "- Seviye 1 (5 puan): Betimsel/yüzeysel RQ; tek kurum/yerel küçük örneklem (<150); basit betimsel/korelasyonel istatistik.\n"
        "- Seviye 2 (10 puan): İlişkisel/yordayıcı RQ; orta ölçekli kesitsel tarama veya tekli ölçek uyarlama; standart regresyon/ANOVA.\n"
        "- Seviye 3 (15 puan): Aracılık/düzenleyicilik veya deneysel/karma desen; çoklu kurum veya güçlü örneklem (>300); YEM/HLM/çok değişkenli analiz.\n"
        "- Seviye 4 (19 puan): Nedensel mekanizma/boylamsal/kuram inşası; uluslararası/büyük ölçekli ikincil veri (PISA vb.) veya çok merkezli deney; ileri ekonometrik/psikometrik modelleme.\n\n"
        "5 Değerlendirme Ölçütü:\n"
        "1. Araştırma Sorusu (RQ) Derinliği ve Özgünlüğü\n"
        "2. Metodoloji, Desen ve Analiz Titizliği\n"
        "3. Örneklem Kapsamı ve Genellenebilirlik\n"
        "4. Kuramsal Çerçeve ve Literatüre Katkı\n"
        "5. Akademik Sunum, Tartışma Derinliği ve Dil Kalitesi\n\n"
        f"1. KULLANICININ YÜKLEDİĞİ SCIMAGO CSV HAVUZU:\n{scimago_stats}\n\n"
        f"2. OTOMATİK ÇEKİLEN GERÇEK Q1–Q4 EMSAL MAKALE İSTATİSTİKLERİ:\n{benchmark_summary}\n\n"
        f"MAKALE METNİ:\n{manuscript_text}"
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=DeterministicManuscriptEval,
        temperature=0.0,
        seed=42
    )
    for attempt in range(3):
        try:
            response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt, config=config)
            raw_dict = json.loads(response.text)
            return compute_deterministic_quartiles(raw_dict)
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                time.sleep(15)
            else:
                raise e
    return {}

def build_manuscript_pdf_report(ev: dict, file_name: str, matched_df: pd.DataFrame, bench_df: pd.DataFrame, fig_radar, fig_prob) -> bytes:
    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    font_path = get_turkish_font_path()
    if font_path:
        pdf.add_font("TrFont", "", font_path)
        pdf.add_font("TrFont", "B", font_path)
        ff = "TrFont"
    else:
        ff = "Helvetica"

    pdf.add_page()
    w_full = pdf.epw

    def safe_mcell(h: float, text: str, style: str = "", size: int = 10):
        pdf.set_x(pdf.l_margin)
        pdf.set_font(ff, style, size)
        clean_txt = str(text).replace("**", "").replace("###", "").replace("##", "")
        pdf.multi_cell(w_full, h, clean_txt, wrapmode="CHAR")

    safe_mcell(8, "Taslak Makale SSCI Yayınlanabilirlik (Q1–Q4) ve Emsal Kıyaslama Raporu", style="B", size=14)
    safe_mcell(6, f"Dosya: {file_name}", style="", size=10)
    pdf.ln(3)

    safe_mcell(7, f"Karar: {ev['publishable_quartile']} (Güven: {ev['confidence_level']} | Puan: {ev['overall_score']}/100)", style="B", size=12)
    safe_mcell(5.5, ev.get("decision_summary", ""), style="", size=10)
    pdf.ln(3)

    safe_mcell(6, "Tespit Edilen Metodolojik Profil", style="B", size=11)
    safe_mcell(5.5, ev.get("detected_profile", ""), style="", size=10)
    pdf.ln(2)

    safe_mcell(6, "SCImago / OpenAlex Emsal Makalelerle Kıyaslama", style="B", size=11)
    safe_mcell(5.5, ev.get("benchmark_comparison_note", ""), style="", size=10)
    pdf.ln(4)

    safe_mcell(6, "Tablo 1. SSCI Hakem Ölçütleri Puan Dağılımı ve Metin Kanıtları", style="B", size=11)
    pdf.ln(1)

    pdf.set_x(pdf.l_margin)
    pdf.set_font(ff, "B", 8)
    pdf.cell(55, 6, "Ölçüt", border=1)
    pdf.cell(18, 6, "Puan", border=1)
    pdf.cell(107, 6, "Metin Kanıtı & Gerekçe", border=1)
    pdf.ln()

    pdf.set_font(ff, "", 8)
    for item in ev.get("criteria_scores", []):
        pdf.set_x(pdf.l_margin)
        pdf.cell(55, 6, str(item["criterion_name"])[:28], border=1)
        pdf.cell(18, 6, f"{item['score']}/20", border=1)
        comb = f"{item.get('evidence_from_text', '')} - {item['justification']}".replace("\n", " ")[:58]
        pdf.cell(107, 6, comb, border=1)
        pdf.ln()
    pdf.ln(4)

    for fig, cap in [(fig_prob, "Şekil 1. Çeyreklik Olasılık Dağılımı (%)"), (fig_radar, "Şekil 2. Kalite Profili")]:
        try:
            tmp_img = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            fig.write_image(tmp_img.name, width=850, height=400, scale=2)
            safe_mcell(5, cap, style="B", size=9)
            pdf.set_x(pdf.l_margin)
            pdf.image(tmp_img.name, w=175)
            pdf.ln(3)
            os.unlink(tmp_img.name)
        except Exception:
            pass

    for title, items in [
        ("Güçlü Yönler (Metne Dayalı)", ev.get("strengths", [])),
        ("Üst Çeyrekliğe Çıkışı Engelleyen Darboğazlar", ev.get("bottlenecks", [])),
        ("Bir Üst Çeyrekliğe Yükseltme Yol Haritası", ev.get("upgrade_roadmap", []))
    ]:
        safe_mcell(6, title, style="B", size=11)
        for it in items:
            safe_mcell(5.5, f"- {it}", style="", size=9.5)
        pdf.ln(3)

    if matched_df is not None and not matched_df.empty:
        safe_mcell(6, f"SCImago CSV Dosyanızdan Eşleşen {ev['publishable_quartile']} Dergileri", style="B", size=11)
        for _, r in matched_df.iterrows():
            sjr_info = f" | SJR: {r['SJR']}" if "SJR" in matched_df.columns else ""
            safe_mcell(5.5, f"- {r['Journal']} ({r['Quartile']} | ISSN: {r['ISSN']}{sjr_info})", style="", size=9.5)

    return bytes(pdf.output())

def generate_narrative_sections(client: genai.Client, df: pd.DataFrame, selected_qs: list, keyword: str) -> dict:
    ct_m = (pd.crosstab(df["Quartile"], df["research_method"], normalize="index") * 100).round(1).to_string()
    ct_rq = (pd.crosstab(df["Quartile"], df["rq_cognitive_level"], normalize="index") * 100).round(1).to_string()
    prompt = (
        f"KATI KURAL: Yalnızca aşağıdaki SCImago ve OpenAlex gerçek tablo yüzdelerini yorumla, dışarıdan sayı veya bilgi ekleme.\n"
        f"Seçilen çeyreklikler ({', '.join(selected_qs)}) için {len(df)} makalenin verileri (Konu: {keyword or 'Genel Alan'}):\n"
        f"Yöntem (%):\n{ct_m}\n\nRQ Derinliği (%):\n{ct_rq}\n\n"
        'Sadece şu JSON formatında yanıt ver: {"giris_ozet": "...", "yontem_desen_yorumu": "...", "rq_derinlik_yorumu": "...", "stratejik_recete": "..."}'
    )
    config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0, seed=42)
    for attempt in range(3):
        try:
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt, config=config)
            return json.loads(resp.text)
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                time.sleep(15)
            else:
                return {"giris_ozet": f"Hata: {e}", "yontem_desen_yorumu": "", "rq_derinlik_yorumu": "", "stratejik_recete": ""}
    return {}

# =========================================================
# ANA ARAYÜZ SEKMELERİ
# =========================================================
tab_ms, tab_trend = st.tabs([
    "📝 1. Taslak Makale Hangi Q'da Yayınlanır? (Deterministik Emsal Kıyaslamalı)",
    "📊 2. Özel Dergi Kabul Trendleri Analizi (Q1–Q4)"
])

with tab_ms:
    st.subheader("Taslak Makalenizi ve SCImago CSV Dosyanızı Yükleyin")
    with st.form("manuscript_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            uploaded_pdf = st.file_uploader("1. Taslak Makale (PDF) *", type=["pdf"])
        with c2:
            ms_scimago_csv = st.file_uploader("2. SCImago CSV Dosyanız *", type=["csv"], key="ms_csv")
        with c3:
            ms_api_key = st.text_input("3. Kendi Gemini API Anahtarınız *", type="password", placeholder="AIza...", key="ms_key")

        ms_sub = st.form_submit_button("🚀 DETERMINİSTİK ANALİZİ BAŞLAT", type="primary", use_container_width=True)

    if ms_sub:
        if not uploaded_pdf or not ms_scimago_csv or not ms_api_key.strip():
            st.error("❌ Lütfen PDF makalenizi, SCImago CSV dosyanızı ve Gemini API Anahtarınızı eksiksiz girin.")
            st.stop()

        scimago_parsed = parse_scimago_csv(ms_scimago_csv)
        if scimago_parsed.empty:
            st.stop()

        txt = extract_text_from_pdf(uploaded_pdf)
        if len(txt.strip()) < 200:
            st.error("PDF dosyasından metin okunamadı (taranmış resim olabilir).")
            st.stop()

        # Dosya icerigi + SCImago hash'i ile ayni girdi icin birebir ayni sonucu koru
        input_hash = hashlib.sha256((txt + str(len(scimago_parsed))).encode("utf-8")).hexdigest()
        if "eval_cache" not in st.session_state:
            st.session_state["eval_cache"] = {}

        if input_hash in st.session_state["eval_cache"]:
            cached = st.session_state["eval_cache"][input_hash]
            st.session_state["ms_eval_result"] = cached["eval"]
            st.session_state["ms_file_name"] = uploaded_pdf.name
            st.session_state["ms_scimago_df"] = scimago_parsed
            st.session_state["ms_topic_keywords"] = cached["kws"]
            st.session_state["ms_auto_bench_df"] = cached["bench_df"]
            st.info("⚡ Aynı makale ve veri seti tespit edildi; önbellekten tutarlı sonuç yüklendi.")
        else:
            client_ms = genai.Client(api_key=ms_api_key.strip())
            with st.status("1/2: Makale konusu tespit ediliyor ve SCImago Q1–Q4 dergilerden emsal makaleler çekiliyor...", expanded=True) as status:
                df_auto_bench, topic_data = run_auto_benchmark_from_manuscript(client_ms, txt, scimago_parsed)
                st.write(f"Tespit edilen arama konusu: **{topic_data.search_query}** | Dergi kelimeleri: **{', '.join(topic_data.journal_keywords)}**")
                if not df_auto_bench.empty:
                    st.write(f"SCImago CSV havuzundan toplam **{len(df_auto_bench)} emsal makale** çekildi.")
                    st.session_state["analysis_results"] = df_auto_bench
                status.update(label="Emsal veri seti hazırlandı!", state="complete")

            with st.spinner("2/2: Çapa rubriği ve matematiksel eşik formülü ile değerlendiriliyor..."):
                q_counts = scimago_parsed["Quartile"].value_counts().to_dict()
                scimago_info = f"Yüklenen SCImago CSV toplam {len(scimago_parsed)} dergi içeriyor. Dağılım: {q_counts}"

                if not df_auto_bench.empty:
                    bench_m = (pd.crosstab(df_auto_bench["Quartile"], df_auto_bench["research_method"], normalize="index") * 100).round(1).to_string()
                    bench_rq = (pd.crosstab(df_auto_bench["Quartile"], df_auto_bench["rq_cognitive_level"], normalize="index") * 100).round(1).to_string()
                    bench_s = (pd.crosstab(df_auto_bench["Quartile"], df_auto_bench["sample_scope"], normalize="index") * 100).round(1).to_string()
                    bench_summary = f"Yöntem (%):\n{bench_m}\n\nRQ Derinliği (%):\n{bench_rq}\n\nÖrneklem Kapsamı (%):\n{bench_s}"
                else:
                    bench_summary = "Emsal makale çekilemedi; yalnızca SCImago dergi dağılımı ve makale metni kullanıldı."

                eval_res = evaluate_manuscript_publishability(client_ms, txt, scimago_info, bench_summary)
                st.session_state["eval_cache"][input_hash] = {
                    "eval": eval_res,
                    "kws": topic_data.journal_keywords,
                    "bench_df": df_auto_bench
                }
                st.session_state["ms_eval_result"] = eval_res
                st.session_state["ms_file_name"] = uploaded_pdf.name
                st.session_state["ms_scimago_df"] = scimago_parsed
                st.session_state["ms_topic_keywords"] = topic_data.journal_keywords
                st.session_state["ms_auto_bench_df"] = df_auto_bench

    if "ms_eval_result" in st.session_state:
        ev = st.session_state["ms_eval_result"]
        fname = st.session_state.get("ms_file_name", "Taslak_Makale.pdf")
        sc_df = st.session_state.get("ms_scimago_df", pd.DataFrame())
        j_kws = st.session_state.get("ms_topic_keywords", [])
        auto_bdf = st.session_state.get("ms_auto_bench_df", pd.DataFrame())

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Yayınlanabilir Çeyreklik", ev["publishable_quartile"], f"Güven: {ev['confidence_level']}")
        m2.metric("SSCI Kalite Puanı", f"{ev['overall_score']} / 100")
        m3.metric("Metodolojik Profil", ev["detected_profile"][:32])

        st.info(f"**Editör Kararı:** {ev['decision_summary']}")
        st.success(f"**Gerçek Q1–Q4 Emsal Kıyaslaması:** {ev.get('benchmark_comparison_note', '')}")
        st.markdown(f"**Detaylı Profil:** {ev['detected_profile']}")

        g1, g2 = st.columns(2)
        with g1:
            df_prob = pd.DataFrame({
                "Çeyreklik": ["Q1", "Q2", "Q3", "Q4"],
                "Olasılık (%)": [ev["q1_prob"], ev["q2_prob"], ev["q3_prob"], ev["q4_prob"]]
            })
            fig_prob = px.bar(df_prob, x="Çeyreklik", y="Olasılık (%)", color="Çeyreklik", text_auto=True, title="Şekil 1. Çeyreklik Yayınlanabilirlik Olasılığı (%)")
            st.plotly_chart(fig_prob, use_container_width=True)

        with g2:
            df_crit = pd.DataFrame(ev.get("criteria_scores", []))
            fig_radar = go.Figure(data=go.Scatterpolar(
                r=df_crit["score"].tolist() + [df_crit["score"].iloc[0]],
                theta=df_crit["criterion_name"].tolist() + [df_crit["criterion_name"].iloc[0]],
                fill="toself"
            ))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 20])), title="Şekil 2. 5 Boyutlu Kalite Profili (20 Üzerinden)")
            st.plotly_chart(fig_radar, use_container_width=True)

        st.subheader("Tablo 1. SSCI Hakem Ölçütleri ve Makale Metninden Doğrudan Kanıtlar")
        st.dataframe(
            df_crit.rename(columns={
                "criterion_name": "Ölçüt",
                "score": "Puan (20)",
                "evidence_from_text": "Makale Metninden Kanıt",
                "justification": "Hakem Gerekçesi"
            }),
            use_container_width=True
        )

        if not auto_bdf.empty:
            with st.expander("📊 Kıyaslamada Kullanılan Gerçek Q1–Q4 Emsal Makaleleri Gör"):
                st.dataframe(auto_bdf[["Quartile", "Journal", "Year", "Title", "research_method", "rq_cognitive_level", "sample_scope"]], use_container_width=True)

        c_s, c_w = st.columns(2)
        with c_s:
            st.subheader("✅ Güçlü Yönler (Metne Dayalı)")
            for s in ev.get("strengths", []):
                st.markdown(f"- {s}")
        with c_w:
            st.subheader("⚠️ Üst Çeyrekliğe Çıkışı Engelleyen Darboğazlar")
            for w in ev.get("bottlenecks", []):
                st.markdown(f"- {w}")

        st.subheader("🚀 Bir Üst Çeyrekliğe Yükseltme Yol Haritası")
        for idx, step in enumerate(ev.get("upgrade_roadmap", []), 1):
            st.markdown(f"**{idx}.** {step}")

        st.subheader(f"🎯 Yüklediğiniz SCImago Listesinden Eşleşen Gerçek {ev['publishable_quartile']} Dergileri")
        matched_df = match_journals_strictly_from_csv(sc_df, ev["publishable_quartile"], j_kws)
        if not matched_df.empty:
            st.dataframe(matched_df, use_container_width=True)
        else:
            st.warning(f"Yüklediğiniz SCImago CSV dosyasında {ev['publishable_quartile']} çeyrekliğinde dergi bulunamadı.")

        pdf_ms = build_manuscript_pdf_report(ev, fname, matched_df, auto_bdf, fig_radar, fig_prob)
        st.download_button(
            "📄 Makale Değerlendirme ve Emsal Kıyaslama Raporunu PDF İndir (.pdf)",
            data=pdf_ms,
            file_name=f"Makale_Q_Tahmini_{ev['publishable_quartile']}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True
        )

with tab_trend:
    with st.form("control_form"):
        c1, c2 = st.columns(2)
        with c1:
            uploaded_csv = st.file_uploader("Alanınızın SCImago CSV Dosyası", type=["csv"])
        with c2:
            api_key = st.text_input("Kendi Gemini API Anahtarınız (AIza...)", type="password", key="trend_key")

        selected_qs = st.multiselect("Çeyreklik Seçin:", ["Q1", "Q2", "Q3", "Q4"], default=["Q1", "Q2", "Q3", "Q4"])
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            kw_filter = st.text_input("Anahtar Kelime", placeholder="Örn: artificial intelligence")
        with f2:
            year_from = st.number_input("Başlangıç Yılı", 2020, 2026, 2024)
        with f3:
            journals_per_q = st.number_input("Çeyreklik Başına Dergi", 5, 50, 15)
        with f4:
            articles_per_q = st.number_input("Çeyreklik Başına Makale", 5, 50, 15)

        submitted = st.form_submit_button("🚀 TREND ANALİZİNİ BAŞLAT", type="primary", use_container_width=True)

    if submitted:
        if not uploaded_csv or not api_key.strip() or not selected_qs:
            st.error("❌ CSV dosyası, API anahtarı ve en az bir çeyreklik seçilmelidir.")
            st.stop()
        scimago_df = parse_scimago_csv(uploaded_csv)
        ordered_qs = [q for q in ["Q1", "Q2", "Q3", "Q4"] if q in selected_qs]
        client = genai.Client(api_key=api_key.strip())

        all_articles = []
        with st.status("OpenAlex verileri çekiliyor...", expanded=True) as status:
            for q in ordered_qs:
                q_pool = scimago_df[scimago_df["Quartile"] == q]
                issns = q_pool.sample(n=min(int(journals_per_q), len(q_pool)), random_state=42)["ISSN"].tolist()
                fetched = fetch_openalex_articles(issns, int(year_from), kw_filter, int(articles_per_q), q)
                all_articles.extend(fetched)
                st.write(f"**{q}**: {len(fetched)} makale çekildi.")
            status.update(label=f"Toplam {len(all_articles)} makale toplandı!", state="complete")

        batches = [all_articles[i:i + 10] for i in range(0, len(all_articles), 10)]
        analyzed = []
        pbar = st.progress(0, text="Gemini kodluyor...")
        for idx, b in enumerate(batches):
            analyzed.extend(analyze_batch_with_gemini(client, b, idx * 10))
            pbar.progress((idx + 1) / len(batches))
            time.sleep(2)
        pbar.empty()

        if analyzed:
            dff = pd.DataFrame(analyzed)
            dff["Quartile"] = pd.Categorical(dff["Quartile"], categories=ordered_qs, ordered=True)
            st.session_state["analysis_results"] = dff.sort_values("Quartile")
            st.session_state["narrative_sections"] = generate_narrative_sections(client, dff, ordered_qs, kw_filter)
            st.success("🎉 Trend analizi tamamlandı!")

    if "analysis_results" in st.session_state:
        dfr = st.session_state["analysis_results"]
        sec = st.session_state.get("narrative_sections", {})
        if sec:
            st.markdown(sec.get("giris_ozet", ""))
        ct_m = (pd.crosstab(dfr["Quartile"], dfr["research_method"], normalize="index") * 100).round(1)
        st.dataframe(ct_m, use_container_width=True)
        st.plotly_chart(px.bar(ct_m.reset_index().melt(id_vars="Quartile"), x="Quartile", y="value", color="research_method", barmode="stack", text_auto=".1f"), use_container_width=True)
        ct_rq = (pd.crosstab(dfr["Quartile"], dfr["rq_cognitive_level"], normalize="index") * 100).round(1)
        st.dataframe(ct_rq, use_container_width=True)
        st.plotly_chart(px.bar(ct_rq.reset_index().melt(id_vars="Quartile"), x="Quartile", y="value", color="rq_cognitive_level", barmode="group", text_auto=".1f"), use_container_width=True)
        if sec:
            st.markdown(sec.get("stratejik_recete", ""))
