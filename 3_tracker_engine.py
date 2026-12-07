import os
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "detections_scenario.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "tracked_scenario.json")

SENSOR_NOISE_VAR = {
    "REMOTE_ID": 0.3 ** 2,
    "CAMERA_YOLO": 0.8 ** 2,
    "RADAR": 1.2 ** 2,
    "DEFAULT": 1.5 ** 2
}


class KalmanTrack:
    """Piste 3D suivie par un Filtre de Kalman à vitesse constante (x, y, z, vx, vy, vz)."""
    _next_id = 1

    def __init__(self, detection, timestamp):
        self.track_id = f"TRK-{KalmanTrack._next_id:02d}"
        KalmanTrack._next_id += 1

        self.x = np.array([
            detection["x"], detection["y"], detection["z"],
            0.0, 0.0, 0.0
        ], dtype=float)

        self.P = np.diag([1.5, 1.5, 1.5, 5.0, 5.0, 5.0])

        self.H = np.zeros((3, 6))
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = 1.0

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.last_timestamp = timestamp

        self.drone_id = detection.get("drone_id", None)
        self.cooperative = detection.get("cooperative", None)
        self.sensors_seen = {detection["sensor"]}
        self.history = []

    def predict(self, dt):
        F = np.eye(6)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        q = 2.0
        G = np.zeros((6, 3))
        G[0, 0] = G[1, 1] = G[2, 2] = 0.5 * (dt ** 2)
        G[3, 0] = G[4, 1] = G[5, 2] = dt
        Q = (q ** 2) * (G @ G.T)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1
        self.time_since_update += 1

    def update(self, detection, timestamp):
        z = np.array([detection["x"], detection["y"], detection["z"]], dtype=float)
        var = SENSOR_NOISE_VAR.get(detection["sensor"], SENSOR_NOISE_VAR["DEFAULT"])
        R = np.eye(3) * var

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y)
        self.P = (np.eye(6) - K @ self.H) @ self.P

        self.hits += 1
        self.time_since_update = 0
        self.last_timestamp = timestamp
        self.sensors_seen.add(detection["sensor"])

        if detection.get("drone_id"):
            self.drone_id = detection["drone_id"]
        if detection.get("cooperative") is True:
            self.cooperative = True
        elif detection.get("cooperative") is False and self.cooperative is not True:
            self.cooperative = False

    def mahalanobis_distance(self, detection):
        z = np.array([detection["x"], detection["y"], detection["z"]], dtype=float)
        var = SENSOR_NOISE_VAR.get(detection["sensor"], SENSOR_NOISE_VAR["DEFAULT"])
        R = np.eye(3) * var
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        return float(np.sqrt(y.T @ np.linalg.inv(S) @ y))

    @property
    def status(self):
        return "CONFIRMED" if self.hits >= 3 else "TENTATIVE"

    @property
    def threat_level(self):
        return "AMI (COOPERATIF)" if self.cooperative is True else "INTRUS (NON-COOPERATIF)"


class MultiSensorTracker:
    def __init__(self, gating_threshold=6.0, max_missed_frames=6, merge_dist=3.0):
        self.tracks = []
        self.gating_threshold = gating_threshold
        self.max_missed_frames = max_missed_frames
        self.merge_dist = merge_dist

    def _associate_sensor_batch(self, sensor_detections, timestamp):
        """Associe les détections d'un seul capteur aux pistes actives via l'algorithme hongrois."""
        unmatched = list(range(len(sensor_detections)))
        if self.tracks and sensor_detections:
            cost_matrix = np.full((len(self.tracks), len(sensor_detections)), 1e6)
            for i, trk in enumerate(self.tracks):
                for j, det in enumerate(sensor_detections):
                    # Priorité absolue si même Remote ID
                    if trk.drone_id and det.get("drone_id") == trk.drone_id:
                        cost_matrix[i, j] = 0.01
                    else:
                        dist = trk.mahalanobis_distance(det)
                        if dist < self.gating_threshold:
                            cost_matrix[i, j] = dist

            row_idx, col_idx = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_idx, col_idx):
                if cost_matrix[r, c] < self.gating_threshold:
                    self.tracks[r].update(sensor_detections[c], timestamp)
                    unmatched.remove(c)

        for idx in unmatched:
            self.tracks.append(KalmanTrack(sensor_detections[idx], timestamp))

    def _merge_duplicate_tracks(self):
        """Fusionne les pistes redondantes qui suivent la même cible physique."""
        if len(self.tracks) < 2:
            return
        # Trie par ancienneté (hits décroissants) pour garder la piste principale
        self.tracks.sort(key=lambda t: t.hits, reverse=True)
        kept = []
        for trk in self.tracks:
            merged = False
            for main_trk in kept:
                same_id = (trk.drone_id is not None and trk.drone_id == main_trk.drone_id)
                dist_3d = np.linalg.norm(trk.x[:3] - main_trk.x[:3])
                if same_id or dist_3d < self.merge_dist:
                    main_trk.sensors_seen.update(trk.sensors_seen)
                    if trk.drone_id and not main_trk.drone_id:
                        main_trk.drone_id = trk.drone_id
                    if trk.cooperative is True:
                        main_trk.cooperative = True
                    merged = True
                    break
            if not merged:
                kept.append(trk)
        self.tracks = kept

    def step(self, detections, timestamp, dt=0.2):
        # 1. Prédiction de toutes les pistes
        for trk in self.tracks:
            trk.predict(dt)

        # 2. Association séquentielle capteur par capteur (du plus précis au plus bruité)
        for sensor_type in ["REMOTE_ID", "CAMERA_YOLO", "RADAR"]:
            batch = [d for d in detections if d["sensor"] == sensor_type]
            if batch:
                self._associate_sensor_batch(batch, timestamp)

        # 3. Fusion des pistes doublons éventuelles
        self._merge_duplicate_tracks()

        # 4. Suppression des pistes perdues
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_missed_frames]

        # 5. Export des pistes confirmées
        confirmed_output = []
        for trk in self.tracks:
            if trk.status == "CONFIRMED":
                pos = [round(float(v), 3) for v in trk.x[:3]]
                vel = [round(float(v), 3) for v in trk.x[3:]]
                speed = round(float(np.linalg.norm(trk.x[3:])), 2)
                trk.history.append(pos)
                confirmed_output.append({
                    "track_id": trk.track_id,
                    "drone_id": trk.drone_id or "INCONNU",
                    "threat": trk.threat_level,
                    "cooperative": bool(trk.cooperative is True),
                    "position": pos,
                    "velocity": vel,
                    "speed_ms": speed,
                    "sensors": sorted(list(trk.sensors_seen)),
                    "history": trk.history[-30:]
                })
        return confirmed_output


if __name__ == "__main__":
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        scenario = json.load(f)

    tracker = MultiSensorTracker()
    tracked_frames = []
    prev_t = None

    for frame_data in scenario:
        t = frame_data["timestamp"]
        dt = round(t - prev_t, 3) if prev_t is not None else 0.2
        if dt <= 0:
            dt = 0.2
        prev_t = t

        tracks = tracker.step(frame_data["detections"], t, dt=dt)
        tracked_frames.append({
            "frame": frame_data["frame"],
            "timestamp": t,
            "ground_truth": frame_data["ground_truth"],
            "detections": frame_data["detections"],
            "rf_spectrum": frame_data["rf_spectrum"],
            "tracks": tracks
        })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(tracked_frames, f, indent=2)

    final_tracks = tracked_frames[-1]["tracks"]
    print(f"Tracking terminé : {OUTPUT_FILE} généré ({len(tracked_frames)} frames).")
    print(f"Pistes actives à la fin du scénario ({len(final_tracks)}) :")
    for t in final_tracks:
        print(f"  - {t['track_id']} | {t['threat']} | ID: {t['drone_id']} | Capteurs: {t['sensors']} | Vitesse: {t['speed_ms']} m/s")