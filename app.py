"""
Dashboard Streamlit — Customer Segmentation & Hybrid Recommendation System
Market Basket Analysis (K-Means RFM + Apriori + Item-Based CF)

Aplikasi ini HANYA menampilkan hasil yang sudah dihitung di notebook (folder data/).
Tidak ada pelatihan ulang model di sini.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import sparse
from sklearn.preprocessing import normalize

DATA = Path(__file__).parent / "data"
if not DATA.exists():
    DATA = Path(__file__).parent
st.set_page_config(page_title="Market Basket — Segmentasi & Rekomendasi", page_icon="🛒", layout="wide")

SEG_COLORS = {"Champions": "#2563eb", "Regular Customers": "#10b981", "Recent Buyers": "#f59e0b",
              "At-Risk / Dormant": "#ef4444", "Global": "#64748b"}
SEG_NOTES = {
    "Champions": "Pelanggan paling bernilai: baru belanja, sering, dan nominalnya besar. Prioritaskan program loyalitas, akses awal produk baru, dan layanan khusus.",
    "Regular Customers": "Belanja cukup rutin dengan nilai menengah. Cocok untuk cross-selling dan paket bundling agar naik ke level Champions.",
    "Recent Buyers": "Baru berbelanja tetapi frekuensi masih rendah. Dorong pembelian kedua dengan promo dan rekomendasi produk pelengkap.",
    "At-Risk / Dormant": "Lama tidak belanja dan jarang bertransaksi. Cocok untuk kampanye win-back dengan penawaran terarah.",
}


# ----------------------------------------------------------------------------- data
@st.cache_data
def load_tables():
    t = {name: pd.read_csv(DATA / f"{name}.csv") for name in [
        "rfm_segments", "segment_profile", "kmeans_search", "rules", "rules_comparison", "eval_summary",
        "eval_per_segment", "alpha_search", "bootstrap_ndcg", "cleaning_log", "split_table",
        "overview_monthly", "overview_top_items", "overview_countries", "overview_basket_size", "items"]}
    t["interactions"] = pd.read_csv(DATA / "interactions.csv.gz")
    t["meta"] = json.load(open(DATA / "meta.json"))
    t["kpi"] = json.load(open(DATA / "overview_kpi.json"))
    return t


@st.cache_resource
def build_recommender():
    """Menyiapkan kemiripan produk (CF) dan aturan asosiasi dari data training. Dilakukan sekali."""
    t = load_tables()
    items = t["items"]["Itemname"].tolist()
    idx = {it: i for i, it in enumerate(items)}
    inter, rfm = t["interactions"], t["rfm_segments"]

    tr = inter[(inter["Period"] == "train") & inter["CustomerID"].isin(rfm["CustomerID"])]
    cidx = {c: i for i, c in enumerate(rfm["CustomerID"])}
    UI = sparse.csr_matrix((np.ones(len(tr), dtype=np.float32),
                            (tr["CustomerID"].map(cidx).values, tr["Itemname"].map(idx).values)),
                           shape=(len(cidx), len(items)))
    Xn = normalize(UI.T.tocsr(), axis=1)
    sim = (Xn @ Xn.T).toarray().astype(np.float32)
    np.fill_diagonal(sim, 0)

    pop_global = np.asarray(UI.sum(axis=0)).ravel()
    seg_of = rfm.set_index("CustomerID")["Segment"]
    pop_seg = {}
    for sg in rfm["Segment"].unique():
        rows = [cidx[c] for c in rfm.loc[rfm["Segment"] == sg, "CustomerID"]]
        pop_seg[sg] = np.asarray(UI[rows].sum(axis=0)).ravel()

    rules = {}
    for scope, g in t["rules"].groupby("Scope"):
        rules[scope] = [(tuple(a.split(" || ")), c, conf, lift)
                        for a, c, conf, lift in zip(g["antecedents"], g["consequent"], g["confidence"], g["lift"])]
    return {"items": items, "idx": idx, "sim": sim, "pop_global": pop_global, "pop_seg": pop_seg,
            "rules": rules, "seg_of": seg_of}


def ar_score(history: set, rule_list, n_items, idx):
    """Skor aturan asosiasi: confidence tertinggi dari aturan yang antecedent-nya ada di riwayat."""
    score = np.zeros(n_items, dtype=np.float32)
    why = {}
    for ant, cons, conf, lift in rule_list:
        if cons in history or not set(ant) <= history:
            continue
        j = idx[cons]
        if conf > score[j]:
            score[j] = conf
            why[j] = f"Pembelian {' + '.join(ant)} → {cons} (confidence {conf:.0%}, lift {lift:.1f})"
    return score, why


def recommend(history_items, segment, model, alpha, k):
    R = build_recommender()
    items, idx, sim = R["items"], R["idx"], R["sim"]
    hist = {h for h in history_items if h in idx}
    h_vec = np.zeros(len(items), dtype=np.float32)
    for h in hist:
        h_vec[idx[h]] = 1
    seen = h_vec > 0

    seg_rules = R["rules"].get(segment) if segment in R["rules"] else None
    ar_g, why_g = ar_score(hist, R["rules"]["GLOBAL"], len(items), idx)
    ar_s, why_s = ar_score(hist, seg_rules, len(items), idx) if seg_rules is not None else (ar_g, why_g)
    cf = h_vec @ sim
    pop = R["pop_seg"].get(segment, R["pop_global"])

    def norm(v):
        m = v.max()
        return v / m if m > 0 else v

    if model == "Global Apriori":
        score, why = ar_g, why_g
    elif model == "Segment-Based Apriori":
        score, why = ar_s, why_s
    elif model == "Item-Based CF":
        score, why = cf, {}
    else:  # Hybrid
        score, why = alpha * norm(ar_s) + (1 - alpha) * norm(cf), why_s

    s = np.where(seen, -np.inf, score)
    picked = [j for j in np.argsort(-s)[:k] if s[j] > 0]
    n_model = len(picked)
    for j in np.argsort(-pop):
        if len(picked) >= k:
            break
        if not seen[j] and j not in picked:
            picked.append(j)

    rows = []
    for rank, j in enumerate(picked, 1):
        if rank > n_model:
            reason = "Fallback: produk terpopuler di segmen" if segment in R["pop_seg"] else "Fallback: produk terpopuler"
        else:
            parts = []
            if j in why:
                parts.append(why[j])
            if model in ("Item-Based CF", "Hybrid") and cf[j] > 0 and hist:
                best = max(hist, key=lambda h: sim[idx[h], j])
                parts.append(f"Mirip dengan '{best}' (cosine {sim[idx[best], j]:.2f})")
            reason = " | ".join(parts) if parts else "Skor model"
        rows.append({"Peringkat": rank, "Produk": items[j], "Skor": round(float(score[j]), 3), "Alasan": reason})
    return pd.DataFrame(rows)


def seg_badge(seg):
    return f"<span style='background:{SEG_COLORS.get(seg, '#64748b')};color:white;padding:3px 12px;border-radius:12px;font-size:0.85em'>{seg}</span>"


# ----------------------------------------------------------------------------- sidebar
T = load_tables()
meta, kpi = T["meta"], T["kpi"]

st.sidebar.title("🛒 Market Basket")
st.sidebar.caption("Segmentasi Pelanggan & Hybrid Recommendation")
page = st.sidebar.radio("Halaman", ["Overview", "Customer Segmentation", "Association Rules",
                                    "Product Recommendation", "Model Evaluation"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown(
    f"**Parameter model**\n\n- Segmen (K-Means): k = {meta['k']}\n- Apriori: support ≥ {meta['min_support']:.0%}, confidence ≥ {meta['min_confidence']:.0%}, lift > 1\n"
    f"- Hybrid α = {meta['best_alpha']}\n- Top-K = {meta['k_top']}")
st.sidebar.caption("Model dilatih di notebook; aplikasi ini hanya menampilkan hasil dan tidak melatih ulang.")

# ----------------------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Overview Dataset")
    st.caption(f"Market Basket Analysis (Kaggle) • {kpi['date_min']} s.d. {kpi['date_max']} • nilai transaksi dalam satuan harga dataset (£)")
    c = st.columns(5)
    c[0].metric("Transaksi (BillNo)", f"{kpi['bills']:,}")
    c[1].metric("Pelanggan", f"{kpi['customers']:,}")
    c[2].metric("Produk", f"{kpi['items']:,}")
    c[3].metric("Baris data bersih", f"{kpi['rows_clean']:,}", f"dari {kpi['rows_raw']:,} mentah", delta_color="off")
    c[4].metric("Total Revenue", f"£{kpi['revenue']/1e6:,.2f} jt")
    st.info(f"Hanya **{kpi['pct_with_customer']:.0%}** baris memiliki CustomerID. Baris tanpa CustomerID tetap dihitung di ringkasan ini, "
            "tetapi tidak dipakai untuk segmentasi, aturan asosiasi, dan rekomendasi.")

    L, R_ = st.columns([3, 2])
    m = T["overview_monthly"]
    fig = go.Figure()
    fig.add_bar(x=m["Month"], y=m["Transaksi"], name="Transaksi", marker_color="#2563eb")
    fig.add_scatter(x=m["Month"], y=m["Revenue"], name="Revenue (£)", yaxis="y2", mode="lines+markers", line=dict(color="#f59e0b", width=3))
    fig.update_layout(title="Transaksi dan Revenue per Bulan", yaxis2=dict(overlaying="y", side="right", showgrid=False),
                      legend=dict(orientation="h", y=1.12), height=380, margin=dict(t=70))
    L.plotly_chart(fig, width="stretch")
    bs = T["overview_basket_size"]
    R_.plotly_chart(px.bar(bs, x="Item per basket", y="Jumlah basket", title="Ukuran basket (dipotong di 100 item)",
                           color_discrete_sequence=["#2563eb"]).update_layout(height=380, margin=dict(t=70)), width="stretch")

    L, R_ = st.columns(2)
    ti = T["overview_top_items"].sort_values("Transaksi")
    L.plotly_chart(px.bar(ti, x="Transaksi", y="Itemname", orientation="h", title="15 produk paling sering muncul di transaksi",
                          color_discrete_sequence=["#2563eb"]).update_layout(height=470, yaxis_title=None), width="stretch")
    co = T["overview_countries"].sort_values("Revenue")
    R_.plotly_chart(px.bar(co, x="Revenue", y="Country", orientation="h", title="10 negara dengan revenue tertinggi",
                           color_discrete_sequence=["#10b981"]).update_layout(height=470, yaxis_title=None), width="stretch")

    with st.expander("Pembersihan data & pembagian data (training / validation / testing)", expanded=False):
        a, b = st.columns(2)
        a.markdown("**Log pembersihan**"); a.dataframe(T["cleaning_log"], hide_index=True, width="stretch")
        b.markdown("**Pembagian kronologis**"); b.dataframe(T["split_table"], hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- Segmentation
elif page == "Customer Segmentation":
    st.title("Segmentasi Pelanggan (RFM + K-Means)")
    rfm, prof = T["rfm_segments"], T["segment_profile"].copy()
    st.caption(f"RFM dihitung dari data training (tanggal acuan {meta['ref_date']}). Log-transform + standardisasi sebelum K-Means (k = {meta['k']}).")

    prof = prof.sort_values("Monetary", ascending=False)
    cols = st.columns(len(prof))
    for col, (_, r) in zip(cols, prof.iterrows()):
        col.markdown(seg_badge(r["Segment"]), unsafe_allow_html=True)
        col.metric("Pelanggan", f"{int(r['Pelanggan']):,}", f"{r['% Pelanggan']}% dari pelanggan", delta_color="off")
        col.caption(f"Revenue: **{r['% Revenue']}%** • R {r['Recency']:.0f} hari • F {r['Frequency']:.0f} • M £{r['Monetary']:,.0f}")

    L, R_ = st.columns(2)
    long = prof.melt(id_vars="Segment", value_vars=["% Pelanggan", "% Revenue"], var_name="Ukuran", value_name="Persen")
    L.plotly_chart(px.bar(long, x="Segment", y="Persen", color="Ukuran", barmode="group", title="Porsi pelanggan vs porsi revenue",
                          color_discrete_sequence=["#94a3b8", "#2563eb"]).update_layout(height=400), width="stretch")
    fig = px.scatter(rfm, x="Frequency", y="Monetary", color="Segment", color_discrete_map=SEG_COLORS, hover_data=["CustomerID", "Recency"],
                     log_x=True, log_y=True, opacity=0.6, title="Sebaran pelanggan (skala log)")
    R_.plotly_chart(fig.update_layout(height=400), width="stretch")

    st.subheader("Profil RFM per segmen")
    box = rfm.melt(id_vars=["CustomerID", "Segment"], value_vars=["Recency", "Frequency", "Monetary"], var_name="Fitur")
    fig = px.box(box, x="Segment", y="value", color="Segment", facet_col="Fitur", color_discrete_map=SEG_COLORS, log_y=True)
    fig.update_yaxes(matches=None, showticklabels=True).update_layout(height=380, showlegend=False)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    st.plotly_chart(fig, width="stretch")

    L, R_ = st.columns(2)
    ks = T["kmeans_search"]
    f = go.Figure()
    f.add_scatter(x=ks["k"], y=ks["silhouette"], mode="lines+markers", name="Silhouette", line=dict(color="#f59e0b"))
    f.add_scatter(x=ks["k"], y=ks["inertia"], mode="lines+markers", name="Inertia (Elbow)", yaxis="y2", line=dict(color="#2563eb"))
    f.update_layout(title="Pemilihan jumlah cluster", xaxis_title="k", yaxis=dict(title="Silhouette"),
                    yaxis2=dict(title="Inertia", overlaying="y", side="right", showgrid=False), height=360, legend=dict(orientation="h", y=1.15))
    L.plotly_chart(f, width="stretch")
    with R_:
        st.markdown("**Interpretasi & saran tindakan**")
        for sg in prof["Segment"]:
            st.markdown(f"{seg_badge(sg)}<br><span style='font-size:0.92em'>{SEG_NOTES.get(sg, '')}</span>", unsafe_allow_html=True)
            st.write("")
    sil = ks.loc[ks["k"] == meta["k"], "silhouette"].iloc[0]
    st.caption(f"Silhouette pada k = {meta['k']}: {sil:.3f}. Nilai ini menunjukkan struktur cluster yang cukup terpisah tetapi tidak tajam — "
               "perilaku pelanggan cenderung kontinu, sehingga segmen sebaiknya dibaca sebagai kelompok prioritas tindakan, bukan batas tegas.")
    st.download_button("Unduh hasil segmentasi (CSV)", rfm.to_csv(index=False).encode(), "rfm_segments.csv", "text/csv")

# ----------------------------------------------------------------------------- Rules
elif page == "Association Rules":
    st.title("Association Rules (Apriori)")
    rules = T["rules"]
    scopes = ["GLOBAL"] + [s for s in rules["Scope"].unique() if s != "GLOBAL"]
    c = st.columns([2, 1, 1, 1, 2])
    scope = c[0].selectbox("Cakupan data", scopes, format_func=lambda s: "Global (semua pelanggan)" if s == "GLOBAL" else f"Segmen: {s}")
    min_sup = c[1].slider("Min support", 0.01, 0.05, 0.01, 0.005, format="%.3f")
    min_conf = c[2].slider("Min confidence", 0.2, 1.0, 0.4, 0.05)
    min_lift = c[3].slider("Min lift", 1.0, 80.0, 5.0, 1.0)
    q = c[4].text_input("Cari produk (antecedent / consequent)", "")

    r = rules[rules["Scope"] == scope]
    r = r[(r["support"] >= min_sup) & (r["confidence"] >= min_conf) & (r["lift"] >= min_lift)]
    if q:
        r = r[r["antecedents"].str.contains(q, case=False) | r["consequent"].str.contains(q, case=False)]
    m = st.columns(4)
    m[0].metric("Aturan lolos filter", f"{len(r):,}")
    m[1].metric("Rata-rata lift", f"{r['lift'].mean():.1f}" if len(r) else "-")
    m[2].metric("Rata-rata confidence", f"{r['confidence'].mean():.0%}" if len(r) else "-")
    m[3].metric("Support maksimum", f"{r['support'].max():.1%}" if len(r) else "-")

    if len(r):
        show = r.sort_values("lift", ascending=False).copy()
        show["Aturan"] = show["antecedents"].str.replace(" || ", " + ", regex=False) + "  →  " + show["consequent"]
        L, R_ = st.columns([3, 2])
        L.dataframe(show[["Aturan", "support", "confidence", "lift"]].rename(columns={"support": "Support", "confidence": "Confidence", "lift": "Lift"}),
                    hide_index=True, width="stretch", height=430,
                    column_config={"Support": st.column_config.NumberColumn(format="%.3f"), "Confidence": st.column_config.NumberColumn(format="%.2f"),
                                   "Lift": st.column_config.NumberColumn(format="%.1f")})
        R_.plotly_chart(px.scatter(show, x="support", y="confidence", color="lift", color_continuous_scale="Blues", hover_name="Aturan",
                                   title="Support vs Confidence (warna = lift)").update_layout(height=430), width="stretch")
    else:
        st.warning("Tidak ada aturan yang memenuhi filter. Longgarkan ambang parameter.")

    st.subheader("Perbandingan Global vs Segmen")
    cmp_ = T["rules_comparison"]
    L, R_ = st.columns([3, 2])
    L.dataframe(cmp_, hide_index=True, width="stretch")
    G = set(zip(rules.loc[rules["Scope"] == "GLOBAL", "antecedents"], rules.loc[rules["Scope"] == "GLOBAL", "consequent"]))
    rows = []
    for s in scopes[1:]:
        S = set(zip(rules.loc[rules["Scope"] == s, "antecedents"], rules.loc[rules["Scope"] == s, "consequent"]))
        rows += [{"Segmen": s, "Jenis": "Sama dengan global", "Aturan": len(S & G)}, {"Segmen": s, "Jenis": "Khas segmen", "Aturan": len(S - G)}]
    R_.plotly_chart(px.bar(pd.DataFrame(rows), x="Segmen", y="Aturan", color="Jenis", barmode="stack", title="Aturan bersama vs khas segmen",
                           color_discrete_sequence=["#94a3b8", "#2563eb"]).update_layout(height=320), width="stretch")

    st.subheader("Analisis sensitivitas ambang (aturan global)")
    g = rules[rules["Scope"] == "GLOBAL"]
    sens = pd.DataFrame([[len(g[(g["support"] >= s) & (g["confidence"] >= cf)]) for cf in (0.2, 0.3, 0.4, 0.5)] for s in (0.01, 0.015, 0.02, 0.03)],
                        index=[f"support ≥ {s}" for s in (0.01, 0.015, 0.02, 0.03)], columns=[f"confidence ≥ {c}" for c in (0.2, 0.3, 0.4, 0.5)])
    st.dataframe(sens, width="stretch")
    st.caption("Jumlah aturan turun tajam saat support dinaikkan; pada support ≥ 3% hanya tersisa sedikit aturan. "
               "Karena itu ambang 1% dipakai untuk menjaga cakupan produk pada rekomendasi.")

# ----------------------------------------------------------------------------- Recommendation
elif page == "Product Recommendation":
    st.title("Rekomendasi Produk")
    R = build_recommender()
    rfm, inter = T["rfm_segments"], T["interactions"]
    tab1, tab2 = st.tabs(["Berdasarkan pelanggan", "Simulasi keranjang (pelanggan baru)"])
    model_opts = ["Hybrid", "Segment-Based Apriori", "Global Apriori", "Item-Based CF"]

    with tab1:
        c = st.columns([2, 2, 1, 1])
        cust_ids = sorted(inter["CustomerID"].unique())
        cust = c[0].selectbox("Pelanggan (CustomerID)", cust_ids, index=cust_ids.index(12347) if 12347 in cust_ids else 0)
        model = c[1].selectbox("Model rekomendasi", model_opts)
        k = c[2].number_input("Top-N", 3, 20, meta["k_top"])
        alpha = c[3].slider("α (Hybrid)", 0.0, 1.0, float(meta["best_alpha"]), 0.1, disabled=(model != "Hybrid"))

        hist = inter.loc[inter["CustomerID"] == cust, "Itemname"].tolist()
        row = rfm[rfm["CustomerID"] == cust]
        segment = row["Segment"].iloc[0] if len(row) else None
        L, R_ = st.columns([1, 2])
        with L:
            st.markdown("**Profil pelanggan**")
            if segment:
                st.markdown(seg_badge(segment), unsafe_allow_html=True)
                r0 = row.iloc[0]
                st.write(f"Recency **{r0['Recency']:.0f}** hari • Frequency **{r0['Frequency']:.0f}** • Monetary **£{r0['Monetary']:,.0f}**")
            else:
                st.markdown(seg_badge("Belum tersegmentasi"), unsafe_allow_html=True)
                st.caption("Pelanggan ini belum ada di data training (cold-start): rekomendasi memakai aturan global dan produk terpopuler.")
            st.markdown(f"**Riwayat produk** ({len(hist)} produk berbeda)")
            st.dataframe(pd.DataFrame({"Produk": sorted(hist)}), hide_index=True, height=300, width="stretch")
        with R_:
            st.markdown(f"**Top-{int(k)} rekomendasi — {model}**")
            recs = recommend(hist, segment, model, alpha, int(k))
            st.dataframe(recs, hide_index=True, width="stretch", height=min(80 + 36 * int(k), 600))
            st.caption("Produk yang sudah pernah dibeli pelanggan tidak direkomendasikan. 'Fallback' = diisi produk terpopuler ketika aturan/CF tidak cukup menghasilkan kandidat. "
                       "Riwayat memakai seluruh pembelian pelanggan; aturan dan kemiripan produk dipelajari dari data training.")
        if segment:
            with st.expander("Bandingkan keempat model untuk pelanggan ini"):
                cols = st.columns(len(model_opts))
                for col, mdl in zip(cols, model_opts):
                    col.markdown(f"**{mdl}**")
                    col.dataframe(recommend(hist, segment, mdl, alpha, 5)[["Produk"]], hide_index=True, width="stretch")

    with tab2:
        st.write("Pilih beberapa produk yang ada di keranjang; sistem menyarankan produk pelengkap (aturan global + Item-Based CF).")
        basket = st.multiselect("Produk di keranjang", R["items"], default=["WHITE HANGING HEART T-LIGHT HOLDER"] if "WHITE HANGING HEART T-LIGHT HOLDER" in R["idx"] else [])
        c = st.columns(3)
        model2 = c[0].selectbox("Model", ["Hybrid", "Global Apriori", "Item-Based CF"], key="m2")
        k2 = c[1].number_input("Top-N", 3, 20, 8, key="k2")
        alpha2 = c[2].slider("α (Hybrid)", 0.0, 1.0, float(meta["best_alpha"]), 0.1, key="a2", disabled=(model2 != "Hybrid"))
        if basket:
            st.dataframe(recommend(basket, None, model2, alpha2, int(k2)), hide_index=True, width="stretch")
        else:
            st.info("Pilih minimal satu produk.")

# ----------------------------------------------------------------------------- Evaluation
else:
    st.title("Evaluasi Model")
    ev, seg, al, bt = T["eval_summary"], T["eval_per_segment"], T["alpha_search"], T["bootstrap_ndcg"]
    st.markdown(f"""
**Protokol.** Model dilatih dari data **training** (Des 2010 – Agu 2011); α dipilih di **validation** (Sep–Okt 2011); skor akhir dihitung di **testing** (Nov – 9 Des 2011).
Ground truth = produk yang dibeli pelanggan pada periode testing **dan belum pernah dibeli sebelumnya**. Top-K = {meta['k_top']}.
Pelanggan dievaluasi: **{meta['n_eval_users_test']:,}** (pelanggan lama yang membeli produk baru). Pelanggan cold-start sebanyak **{meta['cold_start_test']:,}** tidak masuk metrik.
""")
    metric = st.radio("Metrik utama", ["NDCG@10", "F1@10", "Precision@10", "Recall@10", "HitRate@10"], horizontal=True)
    order = ["Popularity", "Global Apriori", "Segment-Based Apriori", "Item-Based CF", "Hybrid"]
    ev["Model"] = pd.Categorical(ev["Model"], order); ev = ev.sort_values("Model")
    colors = ["#cbd5e1", "#93c5fd", "#60a5fa", "#fbbf24", "#2563eb"]
    L, R_ = st.columns(2)
    L.plotly_chart(px.bar(ev, x="Model", y=metric, color="Model", color_discrete_sequence=colors, text_auto=".4f",
                          title=f"{metric} — seluruh pelanggan (testing)").update_layout(height=400, showlegend=False), width="stretch")
    ps = seg.copy(); ps["Model"] = pd.Categorical(ps["Model"], order)
    mcol = {"NDCG@10": "ndcg", "F1@10": "f1", "Precision@10": "precision", "Recall@10": "recall"}.get(metric)
    if mcol:
        R_.plotly_chart(px.bar(ps.sort_values("Model"), x="segment", y=mcol, color="Model", barmode="group", color_discrete_sequence=colors,
                               title=f"{metric} per segmen").update_layout(height=400, xaxis_title=None), width="stretch")
    else:
        R_.info("Hit Rate hanya tersedia pada tingkat keseluruhan.")

    st.subheader("Tabel lengkap")
    st.dataframe(ev.set_index("Model").style.format("{:.4f}").highlight_max(axis=0, color="#dbeafe"), width="stretch")
    st.caption("Catalog Coverage = proporsi produk semesta model yang pernah direkomendasikan. User Coverage (tanpa fallback) = proporsi pelanggan yang mendapat minimal satu rekomendasi langsung dari model sebelum fallback.")

    L, R_ = st.columns(2)
    f = go.Figure()
    f.add_scatter(x=al["alpha"], y=al["NDCG@10"], mode="lines+markers", name="NDCG@10", line=dict(color="#2563eb"))
    f.add_scatter(x=al["alpha"], y=al["F1@10"], mode="lines+markers", name="F1@10", line=dict(color="#f59e0b"))
    f.add_vline(x=meta["best_alpha"], line_dash="dash", line_color="grey")
    f.update_layout(title="Pemilihan α di validation (α=0: CF saja, α=1: aturan segmen saja)", xaxis_title="α", height=360, legend=dict(orientation="h", y=1.15))
    L.plotly_chart(f, width="stretch")
    R_.markdown("**Uji selisih NDCG@10 (bootstrap berpasangan, CI 95%)**")
    R_.dataframe(bt.style.format({"Selisih NDCG@10": "{:+.4f}", "CI 95% bawah": "{:+.4f}", "CI 95% atas": "{:+.4f}"}), hide_index=True, width="stretch")

    best = ev.sort_values("NDCG@10", ascending=False).iloc[0]
    st.success(f"Skor NDCG@10 tertinggi: **{best['Model']}** ({best['NDCG@10']:.4f}).")
    st.warning("Catatan membaca hasil: selisih antara Global Apriori, Segment-Based Apriori, Item-Based CF, dan Hybrid kecil dan sebagian besar belum bermakna secara statistik "
               "(lihat kolom 'Bermakna?'). Seluruh model aturan/CF jelas lebih baik daripada baseline popularitas. Periode testing mencakup musim puncak (November), "
               "dan hasil mencerminkan pola transaksi historis, bukan bukti kepuasan pelanggan.")
