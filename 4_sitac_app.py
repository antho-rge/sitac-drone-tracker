import os
import json
import time
import numpy as np
import streamlit as st
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "tracked_scenario.json")

st.set_page_config(
    page_title="SITAC C2 - Détection & Poursuite Multi-Capteurs",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style sombre orienté poste de commandement tactique
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #e0e6ed; }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 12px;
        margin-bottom: 10px;
    }
    .alert-danger {
        background-color: #3d1215;
        border-left: 5px solid #ff4b4b;
        padding: 12px;
        border-radius: 4px;
        color: #ffcccc;
        font-weight: bold;
    }
    .alert-ok {
        background-color: #122b1d;
        border-left: 5px solid #00cc66;
        padding: 12px;
        border-radius: 4px;
        color: #ccffdd;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_tracked_data():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


if not os.path.exists(DATA_FILE):
    st.error(f"Fichier introuvable : {DATA_FILE}. Exécute d'abord 3_tracker_engine.py.")
    st.stop()

frames = load_tracked_data()
total_frames = len(frames)

# Gestion de l'état de lecture
if "frame_idx" not in st.session_state:
    st.session_state.frame_idx = 0
if "playing" not in st.session_state:
    st.session_state.playing = False

# --- BARRE LATÉRALE : CONTRÔLES C2 ---
st.sidebar.title("SITAC C2 — 54e RT")
st.sidebar.caption("Fusion Multi-Capteurs (Kalman + Hongrois)")

col_b1, col_b2, col_b3 = st.sidebar.columns(3)
if col_b1.button("Lecture"):
    st.session_state.playing = True
if col_b2.button("Pause"):
    st.session_state.playing = False
if col_b3.button("Reset"):
    st.session_state.playing = False
    st.session_state.frame_idx = 0

selected_frame = st.sidebar.slider(
    "Chronologie (Frame)",
    min_value=0,
    max_value=total_frames - 1,
    value=st.session_state.frame_idx
)
if not st.session_state.playing:
    st.session_state.frame_idx = selected_frame

st.sidebar.markdown("---")
st.sidebar.subheader("Calques Tactiques")
view_mode = st.sidebar.radio("Vue SITAC", ["Carte Tactique 2D (XY)", "Espace Aérien 3D (XYZ)"])
show_raw_detections = st.sidebar.checkbox("Afficher mesures brutes (bruit + fausses alarmes)", value=True)
show_ground_truth = st.sidebar.checkbox("Afficher vérité terrain (MMAUD)", value=False)
alert_radius = st.sidebar.slider("Rayon zone sensible (m)", 5, 30, 15)

current = frames[st.session_state.frame_idx]
tracks = current["tracks"]
detections = current["detections"]
rf = current["rf_spectrum"]
gt = current["ground_truth"]

# --- EN-TÊTE ET BANDEAU D'ALERTE ---
st.title("SITAC — Surveillance Aérienne Multi-Capteurs")

intruders = [t for t in tracks if not t["cooperative"]]
breaches = [
    t for t in intruders
    if np.linalg.norm(t["position"][:2]) <= alert_radius
]

if breaches:
    b_ids = ", ".join(t["track_id"] for t in breaches)
    st.markdown(
        f'<div class="alert-danger">ALERTE INTRUSION ZONE SENSIBLE (< {alert_radius} m) — '
        f'Piste(s) non-coopérative(s) : {b_ids} | Signature RF détectée : {rf["signature"]} ({rf["freq_mhz"]} MHz)</div>',
        unsafe_allow_html=True
    )
elif intruders:
    st.markdown(
        f'<div class="alert-danger">MENACE NON-COOPÉRATIVE EN APPROCHE — '
        f'{len(intruders)} intrus suivi(s) hors périmètre critique | Lien RF actif : {rf["freq_mhz"]} MHz ({rf["rssi_dbm"]} dBm)</div>',
        unsafe_allow_html=True
    )
else:
    st.markdown(
        '<div class="alert-ok">ESPACE AÉRIEN SOUS CONTRÔLE — Aucune menace non-coopérative confirmée.</div>',
        unsafe_allow_html=True
    )

st.markdown("")

# --- INDICATEURS CLÉS (KPI) ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Temps Mission", f"{current['timestamp']:.1f} s", f"Frame {current['frame']}/{total_frames-1}")
k2.metric("Pistes Confirmées", len(tracks), f"{len(intruders)} intrus / {len(tracks)-len(intruders)} ami")
k3.metric("Détections Brutes (Frame)", len(detections), "Radar + Caméra + Remote ID")
k4.metric("Analyseur Spectre RF", f"{rf['rssi_dbm']} dBm", f"{rf['freq_mhz']} MHz ({rf['signature']})")

# --- COLONNE PRINCIPALE : CARTE SITAC | COLONNE DROITE : FICHES PISTES ---
col_map, col_info = st.columns([2.2, 1])

with col_map:
    fig = go.Figure()

    if view_mode == "Carte Tactique 2D (XY)":
        # Cercle zone sensible
        theta = np.linspace(0, 2 * np.pi, 100)
        fig.add_trace(go.Scatter(
            x=alert_radius * np.cos(theta),
            y=alert_radius * np.sin(theta),
            mode="lines",
            line=dict(color="rgba(255, 75, 75, 0.5)", dash="dash", width=2),
            name=f"Zone sensible ({alert_radius}m)"
        ))

        # Station sol C2
        fig.add_trace(go.Scatter(
            x=[0], y=[0],
            mode="markers+text",
            marker=dict(size=14, color="#00d4ff", symbol="triangle-up"),
            text=["PC SITAC"],
            textposition="bottom center",
            name="Station Sol C2"
        ))

        # Mesures brutes (montre le bruit et les fausses alarmes filtrées)
        if show_raw_detections and detections:
            fig.add_trace(go.Scatter(
                x=[d["x"] for d in detections],
                y=[d["y"] for d in detections],
                mode="markers",
                marker=dict(size=7, color="#8b949e", symbol="x", opacity=0.65),
                text=[f"{d['sensor']} (conf: {d['confidence']})" for d in detections],
                name="Mesures brutes (non filtrées)"
            ))

        # Vérité terrain MMAUD
        if show_ground_truth:
            for name, coords in gt.items():
                fig.add_trace(go.Scatter(
                    x=[coords[0]], y=[coords[1]],
                    mode="markers",
                    marker=dict(size=10, color="#ffd700", symbol="circle-open", line=dict(width=2)),
                    name=f"Vérité Terrain ({name})"
                ))

        # Pistes fusionnées Kalman
        for trk in tracks:
            color = "#2ea043" if trk["cooperative"] else "#ff4b4b"
            hist = np.array(trk["history"])
            if len(hist) > 1:
                fig.add_trace(go.Scatter(
                    x=hist[:, 0], y=hist[:, 1],
                    mode="lines",
                    line=dict(color=color, width=3),
                    showlegend=False
                ))

            pos = trk["position"]
            vel = trk["velocity"]
            fig.add_trace(go.Scatter(
                x=[pos[0]], y=[pos[1]],
                mode="markers+text",
                marker=dict(size=15, color=color, line=dict(width=2, color="white")),
                text=[f"{trk['track_id']} ({trk['drone_id']})"],
                textposition="top center",
                name=f"{trk['track_id']} — {trk['threat']}"
            ))

            # Vecteur vitesse prédit (1.5s)
            fig.add_trace(go.Scatter(
                x=[pos[0], pos[0] + vel[0] * 1.5],
                y=[pos[1], pos[1] + vel[1] * 1.5],
                mode="lines",
                line=dict(color=color, width=2, dash="dot"),
                showlegend=False
            ))

        fig.update_layout(
            template="plotly_dark",
            height=580,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis=dict(title="Est / X (m)", range=[-20, 30], zeroline=True, gridcolor="#21262d"),
            yaxis=dict(title="Nord / Y (m)", range=[-20, 30], scaleanchor="x", scaleratio=1, gridcolor="#21262d"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )

    else:
        # Vue 3D (XYZ)
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0],
            mode="markers+text",
            marker=dict(size=8, color="#00d4ff", symbol="diamond"),
            text=["PC SITAC"],
            name="Station Sol C2"
        ))

        if show_raw_detections and detections:
            fig.add_trace(go.Scatter3d(
                x=[d["x"] for d in detections],
                y=[d["y"] for d in detections],
                z=[d["z"] for d in detections],
                mode="markers",
                marker=dict(size=4, color="#8b949e", symbol="x"),
                name="Mesures brutes"
            ))

        for trk in tracks:
            color = "#2ea043" if trk["cooperative"] else "#ff4b4b"
            hist = np.array(trk["history"])
            if len(hist) > 1:
                fig.add_trace(go.Scatter3d(
                    x=hist[:, 0], y=hist[:, 1], z=hist[:, 2],
                    mode="lines",
                    line=dict(color=color, width=4),
                    showlegend=False
                ))
            pos = trk["position"]
            fig.add_trace(go.Scatter3d(
                x=[pos[0]], y=[pos[1]], z=[pos[2]],
                mode="markers+text",
                marker=dict(size=8, color=color),
                text=[trk["track_id"]],
                name=f"{trk['track_id']} — {trk['threat']}"
            ))

        fig.update_layout(
            template="plotly_dark",
            height=580,
            margin=dict(l=0, r=0, t=30, b=0),
            scene=dict(
                xaxis=dict(title="X (m)", range=[-20, 30]),
                yaxis=dict(title="Y (m)", range=[-20, 30]),
                zaxis=dict(title="Altitude Z (m)", range=[0, 20])
            )
        )

    st.plotly_chart(fig, use_container_width=True)

with col_info:
    st.subheader("Pistes Tactiques Actives")
    if not tracks:
        st.info("Initialisation du filtre de Kalman en cours...")
    for trk in tracks:
        dist_pc = round(float(np.linalg.norm(trk["position"][:2])), 1)
        border_color = "#2ea043" if trk["cooperative"] else "#ff4b4b"
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid {border_color};">
            <strong>{trk['track_id']} — {trk['threat']}</strong><br>
            <small>ID : <code>{trk['drone_id']}</code></small><br>
            Position : <b>X={trk['position'][0]:.1f}m, Y={trk['position'][1]:.1f}m, Z={trk['position'][2]:.1f}m</b><br>
            Distance PC : <b>{dist_pc} m</b> | Vitesse : <b>{trk['speed_ms']} m/s</b><br>
            Capteurs fusionnés : <code>{', '.join(trk['sensors'])}</code>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Télémétrie Spectre RF")
    st.markdown(f"""
    <div class="metric-card">
        Capteur : <b>{rf['sensor']}</b><br>
        Fréquence : <b>{rf['freq_mhz']} MHz</b> (Bande {rf['bandwidth_mhz']} MHz)<br>
        Puissance reçue : <b>{rf['rssi_dbm']} dBm</b><br>
        Signature protocole : <code>{rf['signature']}</code>
    </div>
    """, unsafe_allow_html=True)

# --- BOUCLE D'ANIMATION TEMPS RÉEL ---
if st.session_state.playing:
    if st.session_state.frame_idx < total_frames - 1:
        time.sleep(0.15)
        st.session_state.frame_idx += 1
        st.rerun()
    else:
        st.session_state.playing = False