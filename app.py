import glob
import io
import os
import tempfile
import zipfile

import streamlit as st

from pipeline import TyphidotPipeline
from report import DISCLAIMER, RESULT_NOTE, VALIDATION_NOTE, VALIDATION_ROWS, VALIDATION_TITLE, annotated_jpeg, build_docx, build_pdf, id_text, lines_text, results_frame, summary_counts

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "typhidot_region_detector.pt")
SAMPLE_DIR = os.path.join(HERE, "samples")
SAMPLES = sorted(f for f in glob.glob(os.path.join(SAMPLE_DIR, "*.*")) if f.lower().endswith((".jpg", ".jpeg", ".png")))

st.set_page_config(page_title="Typhidot Test Reader", page_icon="🧪", layout="wide", initial_sidebar_state="collapsed")


STYLE = """
<style>
.block-container{padding-top:1.2rem;max-width:1400px}
header[data-testid="stHeader"]{background:transparent}
.topbar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;border-bottom:2px solid #0F766E;padding:4px 0 12px 0;margin-bottom:16px}
.topbar h1{margin:0;padding:0;font-size:1.5rem;color:#0B4F4A !important;font-weight:700}
.topbar h1 span{color:#B7791F !important}
.flow{display:flex;gap:6px;flex-wrap:wrap;font-size:.82rem;color:#4B635F}
.flow i{font-style:normal;background:#E9F2EF;border-radius:6px;padding:3px 9px}
.flow b{color:#0F766E}
.panel-title{font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;color:#5B6F6C;margin:2px 0 6px 0;font-weight:700}
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:0 0 12px 0}
.kpi{background:#fff;border:1px solid #DCE7E4;border-top:4px solid var(--c);border-radius:10px;padding:8px 12px}
.kpi .n{font-size:1.6rem;font-weight:700;color:var(--c);line-height:1.1}
.kpi .l{font-size:.75rem;color:#5B6F6C;text-transform:uppercase;letter-spacing:.04em;white-space:nowrap}
.badge{display:inline-block;padding:2px 11px;border-radius:999px;font-weight:700;font-size:.78rem;color:#fff;background:var(--c)}
.pos{--c:#B42318}.neg{--c:#0F766E}.inv{--c:#6B7280}.rev{--c:#B7791F}.all{--c:#264653}
.cardname{font-size:.9rem;font-weight:600;color:#16302D;word-break:break-all;margin:6px 0 2px 0}
.cardline{font-size:.84rem;color:#4B635F;margin:1px 0}
.cardwhy{font-size:.8rem;color:#6B4E0A;background:#FFF6E0;border-radius:6px;padding:4px 8px;margin-top:6px}
.cardok{font-size:.8rem;color:#0B4F4A;background:#E4F3EF;border-radius:6px;padding:4px 8px;margin-top:6px}
.fact{display:flex;gap:8px;margin:4px 0;font-size:.93rem}.fact span:first-child{color:#5B6F6C;min-width:120px}
.note{background:#FFF6E0;border:1px solid #F0D58A;border-radius:10px;padding:10px 14px;color:#6B4E0A;font-size:.9rem;margin-top:8px}
.reason{background:#F1F7F5;border-radius:10px;padding:10px 14px;margin:8px 0;font-size:.92rem}
.empty{border:2px dashed #BFD6D1;border-radius:14px;padding:60px 20px;text-align:center;color:#5B6F6C}
.empty b{display:block;font-size:1.1rem;color:#0B4F4A;margin-bottom:6px}
div[data-testid="stTabs"] button[aria-selected="true"]{color:#0F766E;font-weight:700}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:12px}
.stButton>button[kind="primary"]{background:#0F766E;border:0;border-radius:10px;font-weight:600;width:100%}
.stButton>button[kind="primary"]:hover{background:#0B5C56}
.stDownloadButton>button{border-radius:10px;border:1px solid #0F766E;color:#0F766E;background:#fff;width:100%}
@media(max-width:800px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

RES_CLASS = {"Positive": "pos", "Negative": "neg", "Invalid": "inv", "Review": "rev"}
FILTERS = ["All", "Positive", "Negative", "Review"]

CODE_VERSION = max(os.path.getmtime(os.path.join(HERE, f)) for f in ("pipeline.py", "report.py", "app.py"))


@st.cache_resource(show_spinner="Loading the detection, line and ID models (first run only)...")
def load_pipeline(weights, code_version):
    return TyphidotPipeline(weights, hw_backend="crnn", line_backend="cnn")


@st.dialog("Photograph details", width="large")
def show_details(r):
    x = r["row"]
    cls = RES_CLASS.get(x["final_result"], "all")
    st.markdown(f'**{r["name"]}** &nbsp; <span class="badge {cls}">{x["final_result"].upper()}</span>', unsafe_allow_html=True)
    a, b = st.columns([3, 2])
    a.image(r["rgb"], caption="Photograph with detected regions", width="stretch")
    if r["window"] is not None:
        a.image(r["window"], caption="Result window as read", width="stretch")
    b.markdown(f'<div class="fact"><span>Lines seen</span><span>{lines_text(x)}</span></div>'
               f'<div class="fact"><span>Specimen ID</span><span>{id_text(x)}</span></div>'
               f'<div class="fact"><span>Barcode</span><span>{x["barcode_id"] or "not read"}</span></div>'
               f'<div class="fact"><span>Handwritten ID</span><span>{x["handwritten_id"] or "none read"}</span></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="reason"><b>Why:</b> {x["final_reason"]}</div>', unsafe_allow_html=True)
    if x["final_result"] == "Review":
        b.caption("The lines seen above are what the tool saw, not a result.")
    if x.get("quality_note"):
        b.markdown('<div class="note"><b>Photo quality:</b> ' + x["quality_note"] + ". Consider retaking the photograph in even light, without glare, holding the camera steady.</div>", unsafe_allow_html=True)
    if x["flag"]:
        b.caption("Notes: " + x["flag"])


st.markdown("""<div class="topbar"><h1>Typhidot <span>IgM/IgG</span> Test Reader</h1>
<div class="flow"><i><b>1</b> Find card</i><i><b>2</b> Read result lines</i><i><b>3</b> Verify specimen ID</i><i><b>4</b> One result</i></div></div>""", unsafe_allow_html=True)

left, right = st.columns([1, 2.3], gap="large")
run_items = None

with left:
    st.markdown('<div class="panel-title">1. Choose photographs</div>', unsafe_allow_html=True)
    with st.container(border=True):
        mode = st.radio("Source", ["Sample photographs", "Upload my own"], horizontal=True, label_visibility="collapsed")
        if mode == "Sample photographs":
            if SAMPLES:
                names = [os.path.basename(f) for f in SAMPLES]
                chosen = st.multiselect("Samples", names, default=[n for n in ["526650373.jpg", "489714465.jpg", "530172612.jpg"] if n in names] or names[:3])
                cols = st.columns(3)
                for k, n in enumerate(chosen[:6]):
                    cols[k % 3].image(os.path.join(SAMPLE_DIR, n), width="stretch")
                if st.button(f"Analyse {len(chosen)} sample(s)", type="primary", disabled=not chosen, key="run_demo"):
                    run_items = [(n, open(os.path.join(SAMPLE_DIR, n), "rb").read()) for n in chosen]
            else:
                st.info("No sample photographs are available in this copy of the app.")
        else:
            uploads = st.file_uploader("Upload test photographs", type=["jpg", "jpeg", "png", "jfif", "webp", "bmp"], accept_multiple_files=True)
            if len(uploads) > 40:
                st.warning("More than 40 photographs selected. Processing may be slow, so consider running them in smaller batches.")
            if st.button(f"Analyse {len(uploads)} photograph(s)" if uploads else "Analyse", type="primary", disabled=not uploads, key="run_upload"):
                run_items = [(u.name, u.getvalue()) for u in uploads]
    with st.expander("Settings"):
        weights = st.text_input("Detector weights", DEFAULT_WEIGHTS)
        conf = st.slider("Detection confidence", 0.10, 0.60, 0.25, 0.05, help="Lower finds more regions but may add false detections.")
        operator = st.text_input("Prepared by (optional)")
    with st.expander("How a result is decided"):
        st.caption(RESULT_NOTE)
    with st.expander(VALIDATION_TITLE):
        for k, v in VALIDATION_ROWS:
            st.markdown(f"**{k}.** {v}")
        st.caption(VALIDATION_NOTE)
    st.caption(DISCLAIMER)

if not os.path.exists(weights):
    st.error(f"Detector weights not found at {weights}")
    st.stop()

items = run_items or []
with right:
    if items:
        p = load_pipeline(weights, CODE_VERSION)
        p.conf = conf
        results = []
        bar = st.progress(0.0, text="Starting...")
        tmp = tempfile.mkdtemp()
        for i, (name, data) in enumerate(items):
            bar.progress(i / len(items), text=f"Reading {name} ({i + 1} of {len(items)})")
            path = os.path.join(tmp, f"{i:03d}_{os.path.basename(name)}")
            with open(path, "wb") as fh:
                fh.write(data)
            try:
                row = p.process(path)
                rgb = p.annotated_rgb(row)
                win = p.window_rgb()
                results.append(dict(name=name, row=row, rgb=rgb, jpeg=annotated_jpeg(rgb), window=win, window_jpeg=annotated_jpeg(win, 900) if win is not None else None))
            except Exception as e:
                st.error(f"Could not read {name}: {e}")
        bar.empty()
        st.session_state["results"] = results
        st.session_state["operator"] = operator

    results = st.session_state.get("results")
    st.markdown('<div class="panel-title">2. Results</div>', unsafe_allow_html=True)
    if not results:
        st.markdown('<div class="empty"><b>No results yet</b>Pick photographs on the left and press Analyse.</div>', unsafe_allow_html=True)
    else:
        c = summary_counts(results)
        st.markdown('<div class="kpis">' + "".join(f'<div class="kpi {k}"><div class="n">{c[v]}</div><div class="l">{t}</div></div>' for k, v, t in [("all", "photos", "Photos"), ("pos", "positive", "Positive"), ("neg", "negative", "Negative"), ("rev", "review", "Review")]) + '</div>', unsafe_allow_html=True)
        if c["review"] or c["invalid"]:
            st.warning(f"{c['review'] + c['invalid']} photograph(s) need a person to check them.")

        op = st.session_state.get("operator", "")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("Report (Word)", build_docx(results, operator=op), "Typhidot_report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        d2.download_button("Report (PDF)", build_pdf(results, operator=op), "Typhidot_report.pdf", "application/pdf")
        d3.download_button("Table (CSV)", results_frame(results).to_csv(index=False).encode(), "Typhidot_results.csv", "text/csv")
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as z:
            for r in results:
                z.writestr(f"annotated_{os.path.splitext(r['name'])[0]}.jpg", r["jpeg"])
        d4.download_button("Photos (ZIP)", zbuf.getvalue(), "Typhidot_annotated.zip", "application/zip")

        tab_cards, tab_table = st.tabs(["Photo cards", "Table"])
        with tab_cards:
            flt = st.segmented_control("Show", FILTERS, default="All", label_visibility="collapsed")
            shown = [(i, r) for i, r in enumerate(results) if flt in (None, "All") or r["row"]["final_result"] == flt]
            if not shown:
                st.info("No photographs in this group.")
            for start in range(0, len(shown), 3):
                cols = st.columns(3)
                for col, (i, r) in zip(cols, shown[start:start + 3]):
                    x = r["row"]
                    cls = RES_CLASS.get(x["final_result"], "all")
                    with col.container(border=True):
                        thumb = r["window"] if r["window"] is not None else r["rgb"]
                        st.image(thumb, width="stretch")
                        why = f'<div class="cardok">{x["final_reason"]}</div>' if x["final_result"] in ("Positive", "Negative") else f'<div class="cardwhy">{x["final_reason"]}</div>'
                        st.markdown(f'<span class="badge {cls}">{x["final_result"].upper()}</span><div class="cardname">{r["name"]}</div>'
                                    f'<div class="cardline"><b>Lines:</b> {lines_text(x)}</div>'
                                    f'<div class="cardline"><b>ID:</b> {id_text(x)}</div>{why}', unsafe_allow_html=True)
                        if st.button("View details", key=f"d{i}", use_container_width=True):
                            show_details(r)
        with tab_table:
            st.dataframe(results_frame(results), width="stretch", hide_index=True)
