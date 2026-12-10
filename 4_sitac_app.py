#streamlit run 4_sitac_app.py

import os
import json
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "tracked_scenario.json")

LAT_0 = 1.348300
LON_0 = 103.683100

st.set_page_config(
    page_title="SITAC C2 — Détection & Poursuite Multi-Capteurs",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
        padding: 10px 14px;
        border-radius: 4px;
        color: #ffcccc;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .alert-ok {
        background-color: #122b1d;
        border-left: 5px solid #00cc66;
        padding: 10px 14px;
        border-radius: 4px;
        color: #ccffdd;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


def enu_to_gps(x_east, y_north):
    lat = LAT_0 + (y_north / 111320.0)
    lon = LON_0 + (x_east / (111320.0 * np.cos(np.radians(LAT_0))))
    return lat, lon


def compute_cpa_tcpa(pos_xy, vel_xy):
    r = np.array(pos_xy, dtype=float)
    v = np.array(vel_xy, dtype=float)
    v_sq = float(np.dot(v, v))
    if v_sq < 1e-4:
        return round(float(np.linalg.norm(r)), 1), None
    tcpa = -float(np.dot(r, v)) / v_sq
    if tcpa < 0:
        return round(float(np.linalg.norm(r)), 1), 0.0
    cpa_pos = r + v * tcpa
    return round(float(np.linalg.norm(cpa_pos)), 1), round(tcpa, 1)


@st.cache_data
def load_and_evaluate_data():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        frames = json.load(f)

    eval_metrics = {
        "time": [],
        "err_ami": [],
        "err_intrus": [],
        "raw_err_intrus": [],
        "gt_speed_intrus": [],
        "gt_disp_intrus": []
    }

    prev_gt_avata = None
    prev_t = None
    pos_init_avata = np.array(frames[0]["ground_truth"]["Avata"])

    for fr in frames:
        t = fr["timestamp"]
        eval_metrics["time"].append(t)
        gt_m300 = np.array(fr["ground_truth"]["M300"])
        gt_avata = np.array(fr["ground_truth"]["Avata"])

        # Vitesse réelle et déplacement depuis l'origine (vérité terrain)
        if prev_gt_avata is not None and prev_t is not None and (t - prev_t) > 0:
            speed_gt = float(np.linalg.norm(gt_avata - prev_gt_avata) / (t - prev_t))
        else:
            speed_gt = 0.0
        disp_gt = float(np.linalg.norm(gt_avata - pos_init_avata))

        eval_metrics["gt_speed_intrus"].append(round(speed_gt, 2))
        eval_metrics["gt_disp_intrus"].append(round(disp_gt, 2))

        prev_gt_avata = gt_avata
        prev_t = t

        ami_dists = [
            np.linalg.norm(np.array(t_item["position"]) - gt_m300)
            for t_item in fr["tracks"] if t_item["cooperative"]
        ]
        intrus_dists = [
            np.linalg.norm(np.array(t_item["position"]) - gt_avata)
            for t_item in fr["tracks"] if not t_item["cooperative"]
        ]

        err_ami = float(min(ami_dists)) if ami_dists and min(ami_dists) < 5.0 else None
        err_intrus = float(min(intrus_dists)) if intrus_dists and min(intrus_dists) < 5.0 else None

        raw_dists = [
            np.linalg.norm(np.array([d["x"], d["y"], d["z"]]) - gt_avata)
            for d in fr["detections"]
            if np.linalg.norm(np.array([d["x"], d["y"], d["z"]]) - gt_avata) < 4.0
        ]
        raw_err = float(np.mean(raw_dists)) if raw_dists else None

        eval_metrics["err_ami"].append(err_ami)
        eval_metrics["err_intrus"].append(err_intrus)
        eval_metrics["raw_err_intrus"].append(raw_err)

    return frames, eval_metrics


if not os.path.exists(DATA_FILE):
    st.error(f"Fichier introuvable : {DATA_FILE}. Exécute d'abord 3_tracker_engine.py.")
    st.stop()

frames, eval_metrics = load_and_evaluate_data()
total_frames = len(frames)

# --- BARRE LATÉRALE : PARAMÈTRES TACTIQUES ---
st.sidebar.title("SITAC C2 — 54e RT")
st.sidebar.caption("Fusion Multi-Capteurs (Kalman + Hongrois)")

view_mode = st.sidebar.radio(
    "Vue Tactique",
    ["Carte Tactique OSM (Mode Nuit)", "Grille Métrique 2D (XY)", "Espace Aérien 3D (XYZ)"]
)
show_raw_detections = st.sidebar.checkbox("Mesures brutes (bruit + fausses alarmes)", value=True)
show_ground_truth = st.sidebar.checkbox("Vérité terrain (MMAUD)", value=True)
alert_radius = st.sidebar.slider("Rayon zone sensible (m)", 5, 30, 15)
playback_speed = st.sidebar.slider("Vitesse animation (ms/frame)", 20, 150, 50)

st.title("SITAC — Surveillance Aérienne Multi-Capteurs")

# Sélecteur d'instant pour les fiches détaillées à droite
inspect_idx = st.slider(
    "Inspection instantanée (Fiches Pistes & Télémétrie)",
    min_value=0,
    max_value=total_frames - 1,
    value=min(50, total_frames - 1)
)
current = frames[inspect_idx]
tracks = current["tracks"]
rf = current["rf_spectrum"]
gt = current["ground_truth"]

intruders = [t for t in tracks if not t["cooperative"]]
breaches = [t for t in intruders if np.linalg.norm(t["position"][:2]) <= alert_radius]

if breaches:
    b_ids = ", ".join(t["track_id"] for t in breaches)
    st.markdown(
        f'<div class="alert-danger">ALERTE INTRUSION ZONE SENSIBLE (< {alert_radius} m) — '
        f'Piste(s) non-coopérative(s) : {b_ids} | Signature RF : {rf["signature"]} ({rf["freq_mhz"]} MHz)</div>',
        unsafe_allow_html=True
    )
elif intruders:
    st.markdown(
        f'<div class="alert-danger">MENACE NON-COOPÉRATIVE SUIVIE — '
        f'{len(intruders)} intrus détecté(s) | Lien RF actif : {rf["freq_mhz"]} MHz ({rf["rssi_dbm"]} dBm)</div>',
        unsafe_allow_html=True
    )
else:
    st.markdown(
        '<div class="alert-ok">ESPACE AÉRIEN SOUS CONTRÔLE — Aucune menace non-coopérative confirmée.</div>',
        unsafe_allow_html=True
    )

# --- PARTIE HAUTE : CARTE TACTIQUE + FICHES PISTES ---
col_map, col_info = st.columns([2.15, 1])

with col_map:
    def extract_frame_traces(fr, mode):
        trks = fr["tracks"]
        dets = fr["detections"]
        g_truth = fr["ground_truth"]

        ami_trk = next((t for t in trks if t["cooperative"]), None)
        intrus_trk = next((t for t in trks if not t["cooperative"]), None)

        rx = [d["x"] for d in dets] if (show_raw_detections and dets) else []
        ry = [d["y"] for d in dets] if (show_raw_detections and dets) else []
        rz = [d["z"] for d in dets] if (show_raw_detections and dets) else []

        gx = [g_truth["M300"][0], g_truth["Avata"][0]] if show_ground_truth else []
        gy = [g_truth["M300"][1], g_truth["Avata"][1]] if show_ground_truth else []
        gz = [g_truth["M300"][2], g_truth["Avata"][2]] if show_ground_truth else []

        if ami_trk:
            hist_a = np.array(ami_trk["history"])
            hax, hay, haz = (hist_a[:, 0], hist_a[:, 1], hist_a[:, 2]) if len(hist_a) > 0 else ([], [], [])
            pax, pay, paz = [ami_trk["position"][0]], [ami_trk["position"][1]], [ami_trk["position"][2]]
        else:
            hax, hay, haz, pax, pay, paz = [], [], [], [], [], []

        if intrus_trk:
            hist_i = np.array(intrus_trk["history"])
            hix, hiy, hiz = (hist_i[:, 0], hist_i[:, 1], hist_i[:, 2]) if len(hist_i) > 0 else ([], [], [])
            pix, piy, piz = [intrus_trk["position"][0]], [intrus_trk["position"][1]], [intrus_trk["position"][2]]
        else:
            hix, hiy, hiz, pix, piy, piz = [], [], [], [], [], []

        if mode == "Carte Tactique OSM (Mode Nuit)":
            if len(rx) > 0:
                rx, ry = enu_to_gps(np.array(rx), np.array(ry))
            if len(gx) > 0:
                gx, gy = enu_to_gps(np.array(gx), np.array(gy))
            if len(hax) > 0:
                hax, hay = enu_to_gps(hax, hay)
            if len(pax) > 0:
                pax, pay = enu_to_gps(np.array(pax), np.array(pay))
            if len(hix) > 0:
                hix, hiy = enu_to_gps(hix, hiy)
            if len(pix) > 0:
                pix, piy = enu_to_gps(np.array(pix), np.array(piy))

        return (rx, ry, rz), (gx, gy, gz), (hax, hay, haz), (pax, pay, paz), (hix, hiy, hiz), (pix, piy, piz)

    theta = np.linspace(0, 2 * np.pi, 100)
    zx, zy = alert_radius * np.cos(theta), alert_radius * np.sin(theta)
    pc_x, pc_y = [0.0], [0.0]

    if view_mode == "Carte Tactique OSM (Mode Nuit)":
        zx, zy = enu_to_gps(zx, zy)
        pc_x, pc_y = [LAT_0], [LON_0]

    (rx0, ry0, rz0), (gx0, gy0, gz0), (hax0, hay0, haz0), (pax0, pay0, paz0), (hix0, hiy0, hiz0), (pix0, piy0, piz0) = extract_frame_traces(frames[0], view_mode)

    fig = go.Figure()

    if view_mode == "Carte Tactique OSM (Mode Nuit)":
        fig.add_trace(go.Scattermap(lat=zx, lon=zy, mode="lines", line=dict(color="#ff4b4b", width=2), name=f"Zone sensible ({alert_radius}m)"))
        fig.add_trace(go.Scattermap(lat=pc_x, lon=pc_y, mode="markers+text", marker=dict(size=14, color="#00d4ff"), text=["PC SITAC"], textposition="bottom center", name="Station Sol C2"))
        fig.add_trace(go.Scattermap(lat=rx0, lon=ry0, mode="markers", marker=dict(size=7, color="#aaaaaa", opacity=0.65), name="Mesures brutes"))
        fig.add_trace(go.Scattermap(lat=gx0, lon=gy0, mode="markers", marker=dict(size=10, color="#ffd700"), name="Vérité Terrain (MMAUD)"))
        fig.add_trace(go.Scattermap(lat=hax0, lon=hay0, mode="lines", line=dict(color="#2ea043", width=3), showlegend=False))
        fig.add_trace(go.Scattermap(lat=pax0, lon=pay0, mode="markers+text", marker=dict(size=14, color="#2ea043"), text=["TRK-01 (AMI)"], textposition="top center", name="Ami (Coopératif)"))
        fig.add_trace(go.Scattermap(lat=hix0, lon=hiy0, mode="lines", line=dict(color="#ff4b4b", width=3), showlegend=False))
        fig.add_trace(go.Scattermap(lat=pix0, lon=piy0, mode="markers+text", marker=dict(size=14, color="#ff4b4b"), text=["TRK-02 (INTRUS)"], textposition="top center", name="Intrus (Non-Coopératif)"))
    elif view_mode == "Grille Métrique 2D (XY)":
        fig.add_trace(go.Scatter(x=zx, y=zy, mode="lines", line=dict(color="rgba(255,75,75,0.5)", dash="dash", width=2), name=f"Zone sensible ({alert_radius}m)"))
        fig.add_trace(go.Scatter(x=pc_x, y=pc_y, mode="markers+text", marker=dict(size=14, color="#00d4ff", symbol="triangle-up"), text=["PC SITAC"], textposition="bottom center", name="Station Sol C2"))
        fig.add_trace(go.Scatter(x=rx0, y=ry0, mode="markers", marker=dict(size=7, color="#8b949e", symbol="x", opacity=0.65), name="Mesures brutes"))
        fig.add_trace(go.Scatter(x=gx0, y=gy0, mode="markers", marker=dict(size=10, color="#ffd700", symbol="circle-open", line=dict(width=2)), name="Vérité Terrain (MMAUD)"))
        fig.add_trace(go.Scatter(x=hax0, y=hay0, mode="lines", line=dict(color="#2ea043", width=3), showlegend=False))
        fig.add_trace(go.Scatter(x=pax0, y=pay0, mode="markers+text", marker=dict(size=15, color="#2ea043", line=dict(width=2, color="white")), text=["TRK-01 (AMI)"], textposition="top center", name="Ami (Coopératif)"))
        fig.add_trace(go.Scatter(x=hix0, y=hiy0, mode="lines", line=dict(color="#ff4b4b", width=3), showlegend=False))
        fig.add_trace(go.Scatter(x=pix0, y=piy0, mode="markers+text", marker=dict(size=15, color="#ff4b4b", line=dict(width=2, color="white")), text=["TRK-02 (INTRUS)"], textposition="top center", name="Intrus (Non-Coopératif)"))
    else:
        fig.add_trace(go.Scatter3d(x=zx, y=zy, z=np.zeros_like(zx), mode="lines", line=dict(color="#ff4b4b", width=2), name=f"Zone sensible ({alert_radius}m)"))
        fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text", marker=dict(size=8, color="#00d4ff", symbol="diamond"), text=["PC SITAC"], name="Station Sol C2"))
        fig.add_trace(go.Scatter3d(x=rx0, y=ry0, z=rz0, mode="markers", marker=dict(size=4, color="#8b949e", symbol="x"), name="Mesures brutes"))
        fig.add_trace(go.Scatter3d(x=gx0, y=gy0, z=gz0, mode="markers", marker=dict(size=6, color="#ffd700"), name="Vérité Terrain (MMAUD)"))
        fig.add_trace(go.Scatter3d(x=hax0, y=hay0, z=haz0, mode="lines", line=dict(color="#2ea043", width=4), showlegend=False))
        fig.add_trace(go.Scatter3d(x=pax0, y=pay0, z=paz0, mode="markers+text", marker=dict(size=8, color="#2ea043"), text=["TRK-01"], name="Ami (Coopératif)"))
        fig.add_trace(go.Scatter3d(x=hix0, y=hiy0, z=hiz0, mode="lines", line=dict(color="#ff4b4b", width=4), showlegend=False))
        fig.add_trace(go.Scatter3d(x=pix0, y=piy0, z=piz0, mode="markers+text", marker=dict(size=8, color="#ff4b4b"), text=["TRK-02"], name="Intrus (Non-Coopératif)"))

    needs_redraw = True if view_mode != "Grille Métrique 2D (XY)" else False
    plotly_frames = []
    slider_steps = []

    for idx, fr in enumerate(frames):
        (rx, ry, rz), (gx, gy, gz), (hax, hay, haz), (pax, pay, paz), (hix, hiy, hiz), (pix, piy, piz) = extract_frame_traces(fr, view_mode)
        if view_mode == "Carte Tactique OSM (Mode Nuit)":
            frame_data = [
                go.Scattermap(lat=rx, lon=ry),
                go.Scattermap(lat=gx, lon=gy),
                go.Scattermap(lat=hax, lon=hay),
                go.Scattermap(lat=pax, lon=pay),
                go.Scattermap(lat=hix, lon=hiy),
                go.Scattermap(lat=pix, lon=piy),
            ]
        elif view_mode == "Grille Métrique 2D (XY)":
            frame_data = [
                go.Scatter(x=rx, y=ry),
                go.Scatter(x=gx, y=gy),
                go.Scatter(x=hax, y=hay),
                go.Scatter(x=pax, y=pay),
                go.Scatter(x=hix, y=hiy),
                go.Scatter(x=pix, y=piy),
            ]
        else:
            frame_data = [
                go.Scatter3d(x=rx, y=ry, z=rz),
                go.Scatter3d(x=gx, y=gy, z=gz),
                go.Scatter3d(x=hax, y=hay, z=haz),
                go.Scatter3d(x=pax, y=pay, z=paz),
                go.Scatter3d(x=hix, y=hiy, z=hiz),
                go.Scatter3d(x=pix, y=piy, z=piz),
            ]

        plotly_frames.append(go.Frame(data=frame_data, name=str(idx), traces=[2, 3, 4, 5, 6, 7]))
        # Un step tous les 5 frames pour garder le slider fluide sur 450 frames
        if idx % 5 == 0 or idx == total_frames - 1:
            slider_steps.append({
                "args": [[str(idx)], {"frame": {"duration": 0, "redraw": needs_redraw}, "mode": "immediate"}],
                "label": f"{fr['timestamp']:.0f}s",
                "method": "animate"
            })

    fig.frames = plotly_frames

    layout_common = dict(
        height=540,
        margin=dict(l=10, r=10, t=25, b=10),
        legend=dict(orientation="h", yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(14,17,23,0.75)", font=dict(color="white")),
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "x": 0.02, "y": -0.05,
            "buttons": [
                {
                    "label": "▶ Play",
                    "method": "animate",
                    "args": [None, {"frame": {"duration": playback_speed, "redraw": needs_redraw}, "fromcurrent": True, "transition": {"duration": 0}}]
                },
                {
                    "label": "⏸ Pause",
                    "method": "animate",
                    "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]
                }
            ]
        }],
        sliders=[{
            "active": 0,
            "x": 0.18, "y": -0.05, "len": 0.80,
            "currentvalue": {"prefix": "Temps : ", "font": {"color": "white"}},
            "steps": slider_steps
        }]
    )

    if view_mode == "Carte Tactique OSM (Mode Nuit)":
        fig.update_layout(
            map=dict(style="carto-darkmatter", center=dict(lat=LAT_0, lon=LON_0), zoom=18.0),
            **layout_common
        )
    elif view_mode == "Grille Métrique 2D (XY)":
        fig.update_layout(
            template="plotly_dark",
            xaxis=dict(title="Est / X (m)", range=[-25, 35], gridcolor="#21262d"),
            yaxis=dict(title="Nord / Y (m)", range=[-25, 35], scaleanchor="x", scaleratio=1, gridcolor="#21262d"),
            **layout_common
        )
    else:
        fig.update_layout(
            template="plotly_dark",
            scene=dict(
                xaxis=dict(title="X (m)", range=[-25, 35]),
                yaxis=dict(title="Y (m)", range=[-25, 35]),
                zaxis=dict(title="Altitude Z (m)", range=[0, 25])
            ),
            **layout_common
        )

    st.plotly_chart(fig, width="stretch")

with col_info:
    st.subheader(f"Pistes Actives (T+{current['timestamp']:.1f}s)")
    for trk in tracks:
        dist_pc = round(float(np.linalg.norm(trk["position"][:2])), 1)
        gt_ref = np.array(gt["M300"] if trk["cooperative"] else gt["Avata"])
        err_3d = round(float(np.linalg.norm(np.array(trk["position"]) - gt_ref)), 2)
        cpa, tcpa = compute_cpa_tcpa(trk["position"][:2], trk["velocity"][:2])
        border_color = "#2ea043" if trk["cooperative"] else "#ff4b4b"

        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid {border_color};">
            <strong>{trk['track_id']} — {trk['threat']}</strong><br>
            <small>ID : <code>{trk['drone_id']}</code></small><br>
            Position : <b>X={trk['position'][0]:.1f}m, Y={trk['position'][1]:.1f}m, Z={trk['position'][2]:.1f}m</b><br>
            Distance PC : <b>{dist_pc} m</b> | Vitesse : <b>{trk['speed_ms']} m/s</b><br>
            CPA / TCPA : <b>{cpa} m</b> ({tcpa if tcpa is not None else '--'} s)<br>
            Erreur vs Vérité Terrain : <b>{err_3d} m</b><br>
            Capteurs : <code>{', '.join(trk['sensors'])}</code>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Télémétrie Spectre RF")
    st.markdown(f"""
    <div class="metric-card">
        Capteur : <b>{rf['sensor']}</b><br>
        Fréquence : <b>{rf['freq_mhz']} MHz</b> (Bande {rf['bandwidth_mhz']} MHz)<br>
        Puissance reçue : <b>{rf['rssi_dbm']} dBm</b><br>
        Signature : <code>{rf['signature']}</code>
    </div>
    """, unsafe_allow_html=True)

# --- PARTIE BASSE : ÉVALUATION OBJECTIVE & DÉPLACEMENT RÉEL ---
st.markdown("---")
st.subheader("Précision de localisation 3D & Dynamique de déplacement (450 frames)")

valid_ami = [e for e in eval_metrics["err_ami"] if e is not None]
valid_intrus = [e for e in eval_metrics["err_intrus"] if e is not None]
valid_raw = [e for e in eval_metrics["raw_err_intrus"] if e is not None]

rmse_ami = round(float(np.sqrt(np.mean(np.square(valid_ami)))), 3) if valid_ami else 0.0
rmse_intrus = round(float(np.sqrt(np.mean(np.square(valid_intrus)))), 3) if valid_intrus else 0.0
rmse_raw = round(float(np.sqrt(np.mean(np.square(valid_raw)))), 3) if valid_raw else 0.0
gain_pct = round((1 - rmse_intrus / max(rmse_raw, 0.01)) * 100)

c_m1, c_m2, c_m3, c_chart = st.columns([1, 1, 1, 3.4])
with c_m1:
    st.metric("RMSE Ami (Remote ID + Radar)", f"{rmse_ami} m", "Cible coopérative")
with c_m2:
    st.metric("RMSE Intrus (Kalman)", f"{rmse_intrus} m", f"-{gain_pct}% vs brut")
with c_m3:
    st.metric("RMSE Mesures Brutes", f"{rmse_raw} m", "Sans filtrage")

with c_chart:
    fig_err = make_subplots(specs=[[{"secondary_y": True}]])

    fig_err.add_trace(
        go.Scatter(
            x=eval_metrics["time"], y=eval_metrics["raw_err_intrus"],
            mode="markers", marker=dict(size=4, color="#8b949e", opacity=0.4),
            name="Erreur brute Intrus (m)"
        ),
        secondary_y=False
    )
    fig_err.add_trace(
        go.Scatter(
            x=eval_metrics["time"], y=eval_metrics["err_intrus"],
            mode="lines", line=dict(color="#ff4b4b", width=2.2),
            name="Erreur Kalman Intrus (m)"
        ),
        secondary_y=False
    )
    fig_err.add_trace(
        go.Scatter(
            x=eval_metrics["time"], y=eval_metrics["err_ami"],
            mode="lines", line=dict(color="#2ea043", width=2.0),
            name="Erreur Kalman Ami (m)"
        ),
        secondary_y=False
    )
    # Courbe de déplacement / vitesse réelle du drone (axe Y droit)
    fig_err.add_trace(
        go.Scatter(
            x=eval_metrics["time"], y=eval_metrics["gt_speed_intrus"],
            mode="lines", line=dict(color="#00d4ff", width=1.8, dash="dot"),
            name="Vitesse réelle Intrus (m/s)"
        ),
        secondary_y=True
    )

    fig_err.update_layout(
        template="plotly_dark",
        height=260,
        margin=dict(l=10, r=10, t=10, b=20),
        xaxis_title="Temps (s)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10))
    )
    fig_err.update_yaxes(title_text="Erreur 3D (m)", secondary_y=False, gridcolor="#21262d")
    fig_err.update_yaxes(title_text="Vitesse réelle (m/s)", secondary_y=True, showgrid=False)

    st.plotly_chart(fig_err, width="stretch")