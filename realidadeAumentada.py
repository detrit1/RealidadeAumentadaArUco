import os, sys, math, time
import cv2
import cv2.aruco as aruco
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

class _StderrFilter:
    _SKIP = ("QFont::", "qt.qpa", "libpng warning", "QObject", "GLib")
    def __init__(self, real): self._r = real
    def write(self, t):
        for ln in t.splitlines(keepends=True):
            if not any(s in ln for s in self._SKIP): self._r.write(ln)
    def flush(self): self._r.flush()
    def fileno(self): return self._r.fileno()
sys.stderr = _StderrFilter(sys.__stderr__)

try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    PYGAME_OK = True
except Exception:
    PYGAME_OK = False

NOTAS_FREQUENCIAS = {
    "DO": 261.63, "RE": 293.66, "MI": 329.63,
    "FA": 349.23, "SOL": 392.00, "LA": 440.00,
}
FUROS_NOTAS = ["DO", "RE", "MI", "FA", "SOL", "LA"]

def _sintetizar_nota(freq: float):
    sr, dur = 44100, 0.55
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    onda = np.sin(2 * np.pi * freq * t) * 0.55
    onda += np.sin(2 * np.pi * freq * 2 * t) * 0.20
    onda += np.sin(2 * np.pi * freq * 3 * t) * 0.08
    onda = (onda / onda.max() * 0.85 * 32767).astype(np.int16)
    a, r = int(0.012 * sr), int(0.12 * sr)
    onda[:a] = (onda[:a] * np.linspace(0, 1, a)).astype(np.int16)
    onda[-r:] = (onda[-r:] * np.linspace(1, 0, r)).astype(np.int16)
    stereo = np.column_stack((onda, onda))
    return pygame.sndarray.make_sound(stereo)

SONS: dict = {}
if PYGAME_OK:
    SONS = {n: _sintetizar_nota(f) for n, f in NOTAS_FREQUENCIAS.items()}

try:
    import mediapipe as mp
    MP_OK = True
    MP_API = "legacy" if hasattr(mp, "solutions") else "new"
except ImportError:
    MP_OK = False
    MP_API = None

_DICT = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
_PARAMS = aruco.DetectorParameters()
_PARAMS.adaptiveThreshWinSizeMin = 3
_PARAMS.adaptiveThreshWinSizeMax = 23
_PARAMS.adaptiveThreshWinSizeStep = 4
_PARAMS.minMarkerPerimeterRate = 0.02
_PARAMS.maxMarkerPerimeterRate = 4.0
_PARAMS.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
DETECTOR = aruco.ArucoDetector(_DICT, _PARAMS)

ID_MET_A = 0
ID_MET_B = 1
ID_OCR_BASE = 2
ID_FURO_BASE = 3

TAMANHO_CM = 6.7

def _detectar(frame) -> dict:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = DETECTOR.detectMarkers(gray)
    vistos = {}
    if ids is not None:
        for i, mid in enumerate(ids.flatten()):
            vistos[int(mid)] = corners[i]
    return vistos

def _centro(corners) -> tuple[int, int]:
    c = corners[0][0]
    return int(c[:, 0].mean()), int(c[:, 1].mean())

def _lado_px(corners) -> float:
    c = corners[0]
    return float(np.mean([np.linalg.norm(c[i] - c[(i+1) % 4]) for i in range(4)]))

def _label(img, texto, pos, escala=0.65, cor=(0, 255, 0), esp=2):
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, esp, cv2.LINE_AA)

def _caixa_texto(img, texto, pos, escala=0.65, cor_txt=(0,255,0)):
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    x, y = pos
    cv2.rectangle(img, (x-4, y-th-6), (x+tw+4, y+4), (0,0,0), -1)
    _label(img, texto, pos, escala, cor_txt)

def modo_metrologia(cap: cv2.VideoCapture):
    print("\n[METROLOGIA] Marcadores ID 0 e ID 1 | Q = sair\n")
    janela = "Metrologia ArUco"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vistos = _detectar(frame)

        for mid in (ID_MET_A, ID_MET_B):
            if mid in vistos:
                aruco.drawDetectedMarkers(frame, [vistos[mid]], np.array([[mid]]))

        if ID_MET_A in vistos and ID_MET_B in vistos:
            ca = _centro([vistos[ID_MET_A]])
            cb = _centro([vistos[ID_MET_B]])
            la = _lado_px(vistos[ID_MET_A])
            lb = _lado_px(vistos[ID_MET_B])
            ref = (la + lb) / 2.0

            dist_px = math.dist(ca, cb)
            dist_borda = max(0.0, dist_px - la / 2 - lb / 2)
            dist_cm = dist_borda * TAMANHO_CM / ref if ref else 0.0

            cv2.line(frame, ca, cb, (0, 220, 255), 2, cv2.LINE_AA)
            for pt in (ca, cb):
                cv2.circle(frame, pt, 7, (0, 200, 255), -1)

            meio = ((ca[0]+cb[0])//2, (ca[1]+cb[1])//2 - 14)
            _caixa_texto(frame, f"{dist_cm:.1f} cm", meio, 0.85, (0, 240, 255))
        else:
            msg = ("Aponte também o segundo marcador"
                   if (ID_MET_A in vistos or ID_MET_B in vistos)
                   else "Aponte os marcadores ID 0 e ID 1")
            _label(frame, msg, (12, 34), cor=(0, 100, 255))

        _label(frame, "METROLOGIA  |  Q = sair",
               (10, frame.shape[0] - 10), escala=0.48, cor=(160, 160, 160))
        cv2.imshow(janela, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyWindow(janela)

_FURO_COR_LIVRE = (100, 100, 100)
_FURO_COR_TAMPADO = (0, 220, 100)
_COOLDOWN = 0.35

def _desenhar_ocarina_3d(frame, cx: int, cy: int, escala: int, furos_estado: list):
    w_body = int(escala * 2.2)
    h_body = int(escala * 1.1)
    corpo_pts = np.array([
        [cx - w_body, cy - h_body // 2],
        [cx + w_body, cy - h_body // 2],
        [cx + w_body + escala // 3, cy],
        [cx + w_body, cy + h_body // 2],
        [cx - w_body, cy + h_body // 2],
    ], dtype=np.int32)

    ov = frame.copy()
    cv2.fillPoly(ov, [corpo_pts], (60, 120, 200))
    cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
    cv2.polylines(frame, [corpo_pts], True, (30, 80, 160), 2, cv2.LINE_AA)

    step = int(w_body * 2 / (len(furos_estado) + 1))
    for idx, coberto in enumerate(furos_estado):
        fx = cx - w_body + step * (idx + 1)
        fy = cy
        raio = max(6, escala // 5)
        cor = _FURO_COR_TAMPADO if coberto else _FURO_COR_LIVRE
        cv2.circle(frame, (fx, fy), raio, cor, -1)
        cv2.circle(frame, (fx, fy), raio, (20, 20, 20), 1)
        nota = FUROS_NOTAS[idx]
        _label(frame, nota, (fx - 12, fy - raio - 5), escala=0.38,
               cor=(240, 240, 100), esp=1)

def modo_ocarina(cap: cv2.VideoCapture):
    print("\n[OCARINA] Base=ID2 | Furos=ID3-8 | Cubra para tocar | Q = sair\n")
    janela = "Ocarina Virtual"
    cooldown: dict[int, float] = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vistos = _detectar(frame)

        furos_estado = []
        nota_ativa = None
        agora = time.time()

        base_presente = ID_OCR_BASE in vistos
        if base_presente:
            aruco.drawDetectedMarkers(frame, [vistos[ID_OCR_BASE]],
                                      np.array([[ID_OCR_BASE]]))
            bx, by = _centro([vistos[ID_OCR_BASE]])
            escala = max(30, int(_lado_px(vistos[ID_OCR_BASE]) * 0.9))
        else:
            bx, by, escala = frame.shape[1]//2, frame.shape[0]//2, 50

        for i in range(6):
            hid = ID_FURO_BASE + i
            tampado = (hid not in vistos)
            furos_estado.append(tampado)

            if tampado and base_presente:
                nota = FUROS_NOTAS[i]
                if PYGAME_OK and (agora - cooldown.get(hid, 0)) > _COOLDOWN:
                    SONS[nota].play()
                    cooldown[hid] = agora
                nota_ativa = nota

            if hid in vistos:
                aruco.drawDetectedMarkers(frame, [vistos[hid]], np.array([[hid]]))

        if base_presente:
            _desenhar_ocarina_3d(frame, bx, by, escala, furos_estado)
            _label(frame, "OCARINA", (bx - 32, by - escala - 12),
                   escala=0.7, cor=(255, 210, 50))

        for i in range(6):
            hid = ID_FURO_BASE + i
            cor = _FURO_COR_TAMPADO if furos_estado[i] and base_presente else _FURO_COR_LIVRE
            suf = " [tampado]" if furos_estado[i] and base_presente else ""
            _label(frame, f"ID {hid}  {FUROS_NOTAS[i]}{suf}",
                   (10, 60 + i * 26), escala=0.46, cor=cor, esp=1)

        if nota_ativa:
            status, cor_s = f"Tocando: {nota_ativa}", (0, 255, 100)
        elif base_presente:
            status, cor_s = "Pronta – cubra um furo", (200, 200, 50)
        else:
            status, cor_s = f"Aponte o marcador ID {ID_OCR_BASE}", (0, 100, 255)

        _label(frame, status, (12, 32), cor=cor_s)
        _label(frame, "OCARINA  |  Q = sair",
               (10, frame.shape[0] - 10), escala=0.48, cor=(160, 160, 160))
        cv2.imshow(janela, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyWindow(janela)

_VERTS = np.array([
    [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
    [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1],
], dtype=np.float64)
_FACES = [
    (0,1,2,3, (90, 160, 255)),
    (4,5,6,7, (255, 130, 50)),
    (0,1,5,4, (70, 210, 110)),
    (2,3,7,6, (200, 70, 170)),
    (0,3,7,4, (215, 200, 50)),
    (1,2,6,5, (50, 195, 215)),
]
_EDGES = [
    (0,1),(1,2),(2,3),(3,0),
    (4,5),(5,6),(6,7),(7,4),
    (0,4),(1,5),(2,6),(3,7),
]
_HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
]

def _projetar_cubo(frame, cx: int, cy: int, tamanho: int, angulo: float):
    focal = tamanho * 4.5
    c, s = math.cos(angulo), math.sin(angulo)
    ax = 0.42
    cx2, sx2 = math.cos(ax), math.sin(ax)

    Ry = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    Rx = np.array([[1,0,0],[0,cx2,-sx2],[0,sx2,cx2]])
    vr = (Ry @ Rx @ (_VERTS * 0.5).T).T

    def proj(v):
        z = max(v[2] + 3.5, 0.001)
        return int(cx + focal * v[0] / z), int(cy - focal * v[1] / z)

    pts = [proj(v) for v in vr]
    z_medio = [np.mean([vr[i][2] for i in f[:4]]) for f in _FACES]

    ov = frame.copy()
    for face, zm in sorted(zip(_FACES, z_medio), key=lambda x: x[1]):
        quad = np.array([pts[face[i]] for i in range(4)], dtype=np.int32)
        cv2.fillPoly(ov, [quad], face[4])
    cv2.addWeighted(ov, 0.88, frame, 0.12, 0, frame)

    for a, b in _EDGES:
        cv2.line(frame, pts[a], pts[b], (20, 20, 20), 1, cv2.LINE_AA)

    sh = frame.copy()
    cv2.ellipse(sh, (cx, cy + tamanho + 6),
                (max(5, tamanho // 2), max(3, tamanho // 5)),
                0, 0, 360, (0,0,0), -1)
    cv2.addWeighted(sh, 0.28, frame, 0.72, 0, frame)

def _extrair_landmarks_legacy(lms, w, h):
    return [(int(l.x * w), int(l.y * h)) for l in lms.landmark]

def _extrair_landmarks_new(lms, w, h):
    return [(int(l.x * w), int(l.y * h)) for l in lms]

def _posicionar_cubo(frame, pts: list, w: int, h: int, angulo: float):
    palma_ids = [0, 5, 9, 13, 17]
    cx = int(np.mean([pts[i][0] for i in palma_ids]))
    cy = int(np.mean([pts[i][1] for i in palma_ids]))
    comp_mao = math.dist(pts[0], pts[9])
    tam = max(10, int(comp_mao * 0.18))
    _projetar_cubo(frame, cx, cy - int(comp_mao * 0.14), tam, angulo)
    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

def _desenhar_esqueleto(frame, pts: list):
    for a, b in _HAND_CONN:
        cv2.line(frame, pts[a], pts[b], (80, 210, 80), 1, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame, pt, 3, (0, 255, 0), -1)

def modo_ar_mediapipe(cap: cv2.VideoCapture):
    if not MP_OK:
        messagebox.showerror("MediaPipe", "MediaPipe não está instalado.\n"
                             "Execute: pip install mediapipe")
        return
    print(f"\n[AR] Mostre a mão aberta na câmera | Q = sair\n")
    janela = "Realidade Virtual"
    angulo = 0.0

    if MP_API == "legacy":
        hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.70,
            min_tracking_confidence=0.60,
        )
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                for lms in res.multi_hand_landmarks:
                    pts = _extrair_landmarks_legacy(lms, w, h)
                    _desenhar_esqueleto(frame, pts)
                    _posicionar_cubo(frame, pts, w, h, angulo)
                angulo += 0.03
            else:
                _label(frame, "Mostre a mao aberta para a camera",
                       (12, 40), cor=(0, 100, 255))
                angulo += 0.01
            _label(frame, "AR  |  Q = sair",
                   (10, frame.shape[0] - 10), escala=0.48, cor=(160,160,160))
            cv2.imshow(janela, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        hands.close()

    else:
        import urllib.request
        model_path = "hand_landmarker.task"
        if not os.path.exists(model_path):
            print("  Baixando modelo MediaPipe Tasks (~9 MB)…")
            try:
                urllib.request.urlretrieve(
                    "https://storage.googleapis.com/mediapipe-models/"
                    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                    model_path,
                )
            except Exception as e:
                print(f"  [ERRO] {e}")
                return

        from mediapipe.tasks import python as _mpt
        from mediapipe.tasks.python import vision as _mpv
        detector = _mpv.HandLandmarker.create_from_options(
            _mpv.HandLandmarkerOptions(
                base_options=_mpt.BaseOptions(model_asset_path=model_path),
                running_mode=_mpv.RunningMode.IMAGE,
                num_hands=1,
            )
        )
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.hand_landmarks:
                for lms in res.hand_landmarks:
                    pts = _extrair_landmarks_new(lms, w, h)
                    _desenhar_esqueleto(frame, pts)
                    _posicionar_cubo(frame, pts, w, h, angulo)
                angulo += 0.03
            else:
                _label(frame, "Mostre a mao aberta para a camera",
                       (12, 40), cor=(0, 100, 255))
                angulo += 0.01
            _label(frame, "AR  |  Q = sair",
                   (10, frame.shape[0] - 10), escala=0.48, cor=(160,160,160))
            cv2.imshow(janela, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        detector.close()

    cv2.destroyWindow(janela)

def gerar_marcadores():
    alvo = [
        (ID_MET_A, "marcador_metrologia_0.png"),
        (ID_MET_B, "marcador_metrologia_1.png"),
        (ID_OCR_BASE, "marcador_ocarina_base.png"),
    ]
    alvo += [(ID_FURO_BASE + i, f"marcador_furo_{i+1}.png") for i in range(6)]
    print("\n[MARCADORES]")
    for mid, fname in alvo:
        img = aruco.generateImageMarker(_DICT, mid, 300)
        img = cv2.copyMakeBorder(img, 30, 30, 30, 30,
                                 cv2.BORDER_CONSTANT, value=255)
        cv2.imwrite(fname, img)
        print(f"  {fname:40s}  ID={mid}")
    print(f"\nImprima com lado real = {TAMANHO_CM} cm")
    messagebox.showinfo("Marcadores gerados",
                        f"8 arquivos PNG gerados.\n"
                        f"Imprima com lado real = {TAMANHO_CM} cm por marcador.")

_DARK = "#0d0f14"
_CARD = "#161b25"
_ACCENT = "#3b82f6"
_ACCENT2 = "#22d3ee"
_TEXT = "#e2e8f0"
_MUTED = "#64748b"
_GREEN = "#22c55e"

def _abrir_camera() -> cv2.VideoCapture | None:
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            print(f"Câmera aberta (índice {idx})")
            return cap
        cap.release()
    return None

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Visão Computacional")
        self.resizable(False, False)
        self.configure(bg=_DARK)

        self.cap: cv2.VideoCapture | None = None
        self._status_var = tk.StringVar(value="Câmera não iniciada")
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._fechar)

    def _build_ui(self):
        pad = dict(padx=20, pady=12)

        header = tk.Frame(self, bg=_CARD, pady=18)
        header.pack(fill="x")
        tk.Label(header, text="⬡ VISÃO COMPUTACIONAL",
                 font=("Courier New", 20, "bold"),
                 bg=_CARD, fg=_ACCENT2).pack()
        tk.Label(header, text="Metrologia · Ocarina · Realidade Virtual",
                 font=("Courier New", 10),
                 bg=_CARD, fg=_MUTED).pack()

        sec_cam = tk.LabelFrame(self, text=" Câmera ", font=("Courier New", 10, "bold"),
                                bg=_DARK, fg=_MUTED, bd=1, relief="flat")
        sec_cam.pack(fill="x", padx=20, pady=(16, 0))

        self._cam_lbl = tk.Label(sec_cam, textvariable=self._status_var,
                                 font=("Courier New", 10), bg=_DARK, fg=_MUTED)
        self._cam_lbl.pack(side="left", **pad)

        self._btn_cam = self._botao(sec_cam, "Iniciar câmera", self._iniciar_camera,
                                   cor=_ACCENT)
        self._btn_cam.pack(side="right", **pad)

        sec_modos = tk.LabelFrame(self, text=" Modos ", font=("Courier New", 10, "bold"),
                                  bg=_DARK, fg=_MUTED, bd=1, relief="flat")
        sec_modos.pack(fill="both", expand=True, padx=20, pady=12)

        modos = [
            ("1  Metrologia ArUco", "Mede distância entre marcadores ID 0 e ID 1",
             self._run_metrologia, _ACCENT),
            ("2  Ocarina Virtual", "Cubra os marcadores ID 3-8 para emitir notas",
             self._run_ocarina, "#a855f7"),
            ("3  Realidade Virtual", "Cubo 3-D sobre a palma (MediaPipe)",
             self._run_ar, _GREEN),
            ("4  Gerar marcadores", "Salva PNGs prontos para impressão",
             self._run_gerar, "#f59e0b"),
        ]

        for titulo, desc, cmd, cor in modos:
            card = tk.Frame(sec_modos, bg=_CARD, padx=16, pady=10)
            card.pack(fill="x", pady=5, padx=8)
            left = tk.Frame(card, bg=_CARD)
            left.pack(side="left", fill="both", expand=True)
            tk.Label(left, text=titulo, font=("Courier New", 12, "bold"),
                     bg=_CARD, fg=_TEXT, anchor="w").pack(anchor="w")
            tk.Label(left, text=desc, font=("Courier New", 9),
                     bg=_CARD, fg=_MUTED, anchor="w").pack(anchor="w")
            self._botao(card, "Executar ▶", cmd, cor=cor).pack(side="right",
                                                                padx=(12, 0))

        bar = tk.Frame(self, bg=_CARD, pady=6)
        bar.pack(fill="x", side="bottom")
        tk.Label(bar, text="pygame: " + ("OK" if PYGAME_OK else "inativo") + "   "
                 "mediapipe: " + ("OK" if MP_OK else "inativo"),
                 font=("Courier New", 9), bg=_CARD, fg=_MUTED).pack()

    def _botao(self, parent, texto, cmd, cor=_ACCENT):
        btn = tk.Button(
            parent, text=texto, command=cmd,
            font=("Courier New", 10, "bold"),
            bg=cor, fg="white", activebackground=cor,
            relief="flat", padx=14, pady=6, cursor="hand2",
        )
        btn.bind("<Enter>", lambda e: btn.configure(bg=self._clarear(cor)))
        btn.bind("<Leave>", lambda e: btn.configure(bg=cor))
        return btn

    @staticmethod
    def _clarear(hex_color: str, fator=30) -> str:
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        return f"#{min(255,r+fator):02x}{min(255,g+fator):02x}{min(255,b+fator):02x}"

    def _iniciar_camera(self):
        if self.cap and self.cap.isOpened():
            messagebox.showinfo("Câmera", "Câmera já está ativa.")
            return
        self.cap = _abrir_camera()
        if self.cap:
            self._status_var.set("✓ Câmera ativa")
            self._cam_lbl.configure(fg=_GREEN)
            self._btn_cam.configure(text="Câmera ativa ✓", state="disabled")
        else:
            messagebox.showerror("Câmera", "Não foi possível abrir a câmera.")

    def _verificar_cam(self) -> bool:
        if self.cap and self.cap.isOpened():
            return True
        messagebox.showwarning("Câmera", "Inicie a câmera primeiro.")
        return False

    def _run_metrologia(self):
        if self._verificar_cam():
            self.withdraw()
            modo_metrologia(self.cap)
            self.deiconify()

    def _run_ocarina(self):
        if self._verificar_cam():
            self.withdraw()
            modo_ocarina(self.cap)
            self.deiconify()

    def _run_ar(self):
        if self._verificar_cam():
            self.withdraw()
            modo_ar_mediapipe(self.cap)
            self.deiconify()

    def _run_gerar(self):
        gerar_marcadores()

    def _fechar(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        self.destroy()

def main():
    app = App()
    app.mainloop()

if __name__ == "__main__":
    main()