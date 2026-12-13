import streamlit as st

from config.settings import ASSETS_DIR
from ui import components as ui
from ui.state import get_detector, get_species_db

EMOJI = {"carnivore": "🦁", "herbivore": "🦒", "omnivore": "🐻"}


def render():
    ui.page_header("📚", "Species Explorer", "Browse the species database and see exactly what the loaded model can recognise.")
    db = get_species_db()
    detector, _ = get_detector()
    supported = db.supported_keys(detector.class_names.values()) if detector else None
    if detector is None:
        ui.note("Model not loaded, so support status is unknown.", warn=True)
    elif detector.is_fallback:
        ui.note("Fallback COCO model loaded: only a handful of species are supported until you train the custom model.", warn=True)

    c1, c2, c3 = st.columns([2, 1.4, 1.4])
    q = c1.text_input("Search species", placeholder="e.g. tiger, bear, deer").strip().lower()
    diet = c2.selectbox("Diet", ["All", "Carnivore", "Herbivore", "Omnivore"])
    only_sup = c3.checkbox("Only model-supported", value=False, disabled=supported is None)
    items = [s for s in db.species
             if (diet == "All" or s["diet"] == diet.lower())
             and (not q or q in s["common_name"].lower() or q in s["scientific_name"].lower())
             and (not only_sup or s["key"] in supported)]
    st.caption(f"{len(items)} species")
    if not items:
        st.info("No species match your filters.")
        return
    sel = st.selectbox("Select an animal for details", [s["key"] for s in items],
                       format_func=lambda k: db.lookup(k)["common_name"])
    sp = db.lookup(sel)
    ui.section(sp["common_name"])
    l, r = st.columns([1, 2])
    img = next((p for p in (ASSETS_DIR / "species").glob(f"{sp['key'].replace(' ', '_')}.*")), None)
    if img:
        l.image(str(img), width="stretch")
    else:
        l.markdown(f'<div class="sp-card" style="text-align:center;font-size:4rem;min-height:170px;'
                   f'display:flex;align-items:center;justify-content:center">{EMOJI[sp["diet"]]}</div>',
                   unsafe_allow_html=True)
        l.caption("No photo bundled (add assets/species/<name>.jpg)")
    sup = "unknown" if supported is None else ("ok" if sp["key"] in supported else "warn")
    sup_txt = {"unknown": "Support unknown (model not loaded)", "ok": "Supported by the loaded model",
               "warn": "NOT supported by the loaded model"}[sup]
    r.markdown(f"*{sp['scientific_name']}*")
    r.markdown(f"{ui.badge(sp['diet'].upper(), sp['diet'])} &nbsp; {ui.badge(sup_txt, sup)}", unsafe_allow_html=True)
    r.write(sp["description"])
    if sp.get("notes"):
        r.caption("Note: " + sp["notes"])
    if sp.get("aliases"):
        r.caption("Also known as / model class names mapped: " + ", ".join(sp["aliases"]))
    ui.section("All species")
    cols = st.columns(3)
    for i, s in enumerate(items):
        ok = supported is not None and s["key"] in supported
        cols[i % 3].markdown(
            f'<div class="sp-card"><h4>{s["common_name"]}</h4><i>{s["scientific_name"]}</i>'
            f'<p>{s["description"][:90]}{"..." if len(s["description"]) > 90 else ""}</p>'
            f'{ui.badge(s["diet"], s["diet"])} {ui.badge("supported" if ok else "not supported", "ok" if ok else "warn") if supported is not None else ""}'
            f'</div>', unsafe_allow_html=True)
