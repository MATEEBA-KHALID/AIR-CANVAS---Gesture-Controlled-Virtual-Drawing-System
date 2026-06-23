import cv2
import numpy as np
import mediapipe as mp
import math
import time
import os
import sys
import io
from datetime import datetime
from collections import deque

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


#  LAYOUT

CANVAS_W  = 1280
CANVAS_H  = 720
PANEL_W   = 220          # right toolbar
DRAW_W    = CANVAS_W - PANEL_W   # 1060

SAVE_DIR = os.path.join(os.path.expanduser("~"), "AirCanvas_Saves")
os.makedirs(SAVE_DIR, exist_ok=True)

# BGR colors
BG        = (14,  14,  20 )
PANEL     = (22,  22,  36 )
PANEL2    = (32,  32,  52 )
GOLD      = (30,  190, 235)
WHITE     = (255, 255, 255)
TEXTC     = (225, 225, 230)
DIM       = (105, 105, 130)
GREEN     = (50,  205, 75 )
RED       = (50,  50,  215)
HOVER_C   = (60,  160, 255)
SEP       = (42,  42,  70 )

PALETTE = [
    ("White",  (255, 255, 255)),
    ("Yellow", (0,   230, 255)),
    ("Cyan",   (255, 230, 0  )),
    ("Green",  (30,  215, 30 )),
    ("Pink",   (195, 65,  250)),
    ("Orange", (0,   140, 255)),
    ("Red",    (30,  30,  235)),
    ("Blue",   (220, 95,  20 )),
    ("Purple", (200, 40,  170)),
    ("Lime",   (15,  250, 105)),
    ("Teal",   (160, 200, 5  )),
    ("Gold",   (10,  180, 220)),
]

BRUSH_SIZES = [2, 4, 8, 14, 22]


#  CAMERA

def find_camera():
    backends = ([cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
                if sys.platform == "win32"
                else [cv2.CAP_V4L2, cv2.CAP_ANY])
    for idx in range(5):
        for bk in backends:
            try:
                cap = cv2.VideoCapture(idx + bk)
                if cap and cap.isOpened():
                    ret, f = cap.read()
                    if ret and f is not None:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        cap.set(cv2.CAP_PROP_FPS, 20)
                        print("[Camera] OK index=%d backend=%d" % (idx, bk))
                        return cap
                    cap.release()
            except Exception:
                pass
    return None


#  SHAPE RECOGNISER  v5  -  ground-up rewrite, strict gates

class ShapeRecognizer:

    # ------ geometry helpers -----------

    @staticmethod
    def bbox(pts):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def resample(pts, N=128):
        """Equidistant resampling to N points."""
        if len(pts) < 2:
            return list(pts)
        segs = [0.0]
        for i in range(1, len(pts)):
            segs.append(segs[-1] + math.hypot(pts[i][0]-pts[i-1][0],
                                            pts[i][1]-pts[i-1][1]))
        L = segs[-1]
        if L < 1:
            return list(pts)
        step = L / (N - 1)
        out = [pts[0]]
        j = 0
        for k in range(1, N):
            tgt = k * step
            while j < len(segs)-2 and segs[j+1] < tgt:
                j += 1
            t = (tgt - segs[j]) / max(segs[j+1]-segs[j], 1e-9)
            x = pts[j][0] + t*(pts[j+1][0]-pts[j][0])
            y = pts[j][1] + t*(pts[j+1][1]-pts[j][1])
            out.append((x, y))
        return out

    @staticmethod
    def is_closed(pts):
        """Stroke is closed if start/end gap < 15% of diagonal."""
        if len(pts) < 10:
            return False
        gap = math.hypot(pts[0][0]-pts[-1][0], pts[0][1]-pts[-1][1])
        x0,y0,x1,y1 = (min(p[0] for p in pts), min(p[1] for p in pts),
                        max(p[0] for p in pts), max(p[1] for p in pts))
        diag = math.hypot(x1-x0, y1-y0)
        return gap < max(35, diag * 0.15)

    @staticmethod
    def line_error(pts):
        """RMS perpendicular distance from best-fit line."""
        arr = np.array(pts, dtype=np.float32)
        [vx,vy,x0,y0] = cv2.fitLine(arr, cv2.DIST_L2, 0, 0.01, 0.01)
        errs = []
        for p in pts:
            t = (p[0]-x0[0])*vx[0] + (p[1]-y0[0])*vy[0]
            px = x0[0]+t*vx[0]; py = y0[0]+t*vy[0]
            errs.append(math.hypot(p[0]-px, p[1]-py))
        return float(np.sqrt(np.mean(np.array(errs)**2)))

    @staticmethod
    def radial_stats(pts, cx, cy):
        """Returns (mean_r, cv) where cv=std/mean of radial distances."""
        d = [math.hypot(p[0]-cx, p[1]-cy) for p in pts]
        mn = float(np.mean(d))
        cv = float(np.std(d)) / (mn + 1e-9)
        return mn, cv

    @staticmethod
    def count_corners(pts, win=None, thresh=50):
        """
        Count direction-change corners using a sliding window.
        Returns list of corner indices.
        """
        n = len(pts)
        if n < 8:
            return []
        if win is None:
            win = max(4, n // 16)
        corners = []
        last = -win * 3
        for i in range(win, n - win):
            v1 = (pts[i][0]-pts[i-win][0], pts[i][1]-pts[i-win][1])
            v2 = (pts[i+win][0]-pts[i][0], pts[i+win][1]-pts[i][1])
            l1 = math.hypot(*v1); l2 = math.hypot(*v2)
            if l1 < 2 or l2 < 2:
                continue
            cos_a = max(-1.0, min(1.0, (v1[0]*v2[0]+v1[1]*v2[1])/(l1*l2)))
            ang = math.degrees(math.acos(cos_a))
            if ang > thresh and (i - last) > win * 2:
                corners.append(i)
                last = i
        return corners

    # ------ main recognize --------

    @classmethod
    def recognize(cls, raw_pts):
        if not raw_pts or len(raw_pts) < 6:
            return "freehand", {"pts": raw_pts or []}

        # Deduplicate
        seen = set(); pts = []
        for p in raw_pts:
            k = (int(p[0]), int(p[1]))
            if k not in seen:
                seen.add(k); pts.append(k)

        if len(pts) < 6:
            return "freehand", {"pts": pts}

        x0,y0,x1,y1 = cls.bbox(pts)
        W = max(x1-x0, 1); H2 = max(y1-y0, 1)
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        aspect = min(W,H2) / max(W,H2)
        diag = math.hypot(W, H2)
        closed = cls.is_closed(pts)
        rs = cls.resample(pts, 128)

        # ---- STRAIGHT LINE (open, low residual) ------
        if not closed:
            err = cls.line_error(pts)
            span = math.hypot(W, H2)
            if err < 12 and span > 20:
                return "line", {"p1": pts[0], "p2": pts[-1]}

        # ---- OPEN CURVE -----
        if not closed:
            corners = cls.count_corners(rs, thresh=55)
            if len(corners) == 0:
                # smooth open arc
                step = max(1, len(pts)//60)
                return "curve", {"pts": pts[::step]}
            # has corners but open -> freehand or arrow
            step = max(1, len(pts)//60)
            return "freehand", {"pts": pts[::step]}

        # ---- CLOSED SHAPES -------

        # Radial stats on resampled
        mean_r, cv_r = cls.radial_stats(rs, cx, cy)

        # CIRCLE: very low radial variation AND aspect near 1
        # Strict: cv_r < 0.10 AND aspect > 0.75
        if cv_r < 0.10 and aspect > 0.75:
            return "circle", {"cx": cx, "cy": cy, "r": int(mean_r)}

        # ELLIPSE: moderate radial variation, aspect NOT square-ish
        if cv_r < 0.20 and aspect < 0.80:
            try:
                arr = np.array(pts, dtype=np.float32)
                (ex,ey),(ea,eb),angle = cv2.fitEllipse(arr)
                return "ellipse", {"cx":int(ex),"cy":int(ey),
                                    "a":int(ea/2),"b":int(eb/2),
                                    "angle":angle}
            except Exception:
                pass

        # POLYGON: use approxPolyDP with adaptive epsilon
        arr = np.array(pts, dtype=np.float32)
        peri = cv2.arcLength(arr, True)
        best_n = 0; best_approx = None
        for eps_f in [0.02, 0.03, 0.05, 0.07, 0.09, 0.12]:
            approx = cv2.approxPolyDP(arr, eps_f * peri, True)
            n_v = len(approx)
            if 3 <= n_v <= 12:
                best_n = n_v; best_approx = approx
                if n_v <= 6:
                    break   # good enough

        if best_approx is None or best_n < 3:
            step = max(1, len(pts)//60)
            return "freehand", {"pts": pts[::step]}

        verts = [tuple(v[0].tolist()) for v in best_approx]
        n_v = best_n

        # TRIANGLE
        if n_v == 3:
            return "triangle", {"pts": verts}

        # SQUARE vs RECTANGLE  (4 vertices)
        if n_v == 4:
            sides = [math.hypot(verts[i][0]-verts[(i+1)%4][0],
                                verts[i][1]-verts[(i+1)%4][1])
                    for i in range(4)]
            mn_s, mx_s = min(sides), max(sides)
            side_ratio = mn_s / (mx_s + 1e-9)
            # Square: sides equal (>0.82) AND aspect near 1 (>0.82)
            # Rectangle: everything else with 4 sides
            if side_ratio > 0.82 and aspect > 0.82:
                r2 = int(min(W,H2)//2)
                return "square", {"cx":cx,"cy":cy,"r":r2,
                                "x":x0,"y":y0,"w":W,"h":H2}
            else:
                return "rectangle", {"x":x0,"y":y0,"w":W,"h":H2}

        # PENTAGON
        if n_v == 5:
            return "pentagon", {"pts": verts}

        # HEXAGON
        if n_v == 6:
            return "hexagon", {"pts": verts}

        # STAR (7-12 vertices, alternating inner/outer)
        if 7 <= n_v <= 12:
            dists = sorted([math.hypot(v[0]-cx, v[1]-cy) for v in verts])
            half = n_v // 2
            inn = float(np.mean(dists[:half]))
            out = float(np.mean(dists[half:]))
            if out > 0 and inn/out < 0.65:
                num_pts = max(4, half)
                return "star", {"cx":cx,"cy":cy,"r_out":int(out),
                                "r_in":int(inn),"n":num_pts}

        # fallback
        step = max(1, len(pts)//60)
        return "freehand", {"pts": pts[::step]}



#  TEXT DETECTOR

class TextDetector:
    TIMEOUT = 1.8   # seconds idle before committing

    def __init__(self):
        self.strokes = []
        self.last_t  = None

    def add(self, pts):
        self.strokes.append(list(pts))
        self.last_t = time.time()

    def reset(self):
        self.strokes = []
        self.last_t  = None

    def timed_out(self):
        if not self.strokes or self.last_t is None:
            return False
        return (time.time() - self.last_t) > self.TIMEOUT

    def is_text(self):
        """
        Text heuristics:
        - 2+ strokes
        - Each stroke height < 100px         
        - Strokes roughly at same vertical level (std of y-center < 70)
        - Total horizontal span > total vertical span (landscape)
        """
        if len(self.strokes) < 2:
            return False
        heights = []; ycs = []; xcs = []
        for s in self.strokes:
            if len(s) < 2:
                continue
            ys = [p[1] for p in s]; xs = [p[0] for p in s]
            heights.append(max(ys)-min(ys))
            ycs.append(float(np.mean(ys)))
            xcs.append(float(np.mean(xs)))
        if len(heights) < 2:
            return False
        mean_h = float(np.mean(heights))
        std_yc  = float(np.std(ycs))
        # Wide spread horizontally
        x_span = max(xcs)-min(xcs) if xcs else 0
        return (mean_h < 100 and std_yc < 65 and
                (mean_h < 70 or x_span > mean_h * 2))

    def all_pts(self):
        return [p for s in self.strokes for p in s]



#  CANVAS OBJECT

def draw_poly(img, pts_list, color, thick):
    arr = np.array([(int(x),int(y)) for x,y in pts_list], np.int32)
    cv2.polylines(img, [arr], True, color, thick, cv2.LINE_AA)

def draw_star(img, cx, cy, r_out, r_in, n, color, thick):
    pts = []
    for i in range(2*n):
        r = r_out if i % 2 == 0 else r_in
        a = math.radians(-90 + i * 180.0 / n)
        pts.append((int(cx+r*math.cos(a)), int(cy+r*math.sin(a))))
    cv2.polylines(img, [np.array(pts,np.int32)], True, color, thick, cv2.LINE_AA)

class CanvasObj:
    def __init__(self, shape, params, color, thick, bbox):
        self.shape  = shape
        self.params = params
        self.color  = color
        self.thick  = thick
        self.bbox   = bbox   # (x,y,w,h)

    def render(self, img, highlight=False):
        c = GOLD if highlight else self.color
        t = self.thick; p = self.params; s = self.shape

        if s == "circle":
            cv2.circle(img,(p["cx"],p["cy"]),max(1,p["r"]),c,t,cv2.LINE_AA)
        elif s == "ellipse":
            cv2.ellipse(img,(p["cx"],p["cy"]),
                        (max(1,p["a"]),max(1,p["b"])),
                        p["angle"],0,360,c,t,cv2.LINE_AA)
        elif s == "square":
            cv2.rectangle(img,(p["x"],p["y"]),
                        (p["x"]+p["w"],p["y"]+p["h"]),c,t,cv2.LINE_AA)
        elif s == "rectangle":
            cv2.rectangle(img,(p["x"],p["y"]),
                        (p["x"]+p["w"],p["y"]+p["h"]),c,t,cv2.LINE_AA)
        elif s in ("triangle","pentagon","hexagon"):
            draw_poly(img, p["pts"], c, t)
        elif s == "star":
            draw_star(img,p["cx"],p["cy"],p["r_out"],p["r_in"],
                    p.get("n",5),c,t)
        elif s == "line":
            cv2.line(img,tuple(map(int,p["p1"])),
                    tuple(map(int,p["p2"])),c,t,cv2.LINE_AA)
        elif s in ("curve","freehand"):
            pts2 = p.get("pts",[])
            if len(pts2) > 1:
                arr = np.array(pts2,np.int32).reshape(-1,1,2)
                cv2.polylines(img,[arr],False,c,t,cv2.LINE_AA)
        elif s == "text_block":
            for st in p.get("strokes",[]):
                if len(st) > 1:
                    arr = np.array(st,np.int32).reshape(-1,1,2)
                    cv2.polylines(img,[arr],False,c,t,cv2.LINE_AA)
            bx,by,bw,bh = self.bbox
            # dashed outline
            for dx in range(0,bw,12):
                cv2.line(img,(bx+dx,by),(min(bx+dx+7,bx+bw),by),c,1)
                cv2.line(img,(bx+dx,by+bh),(min(bx+dx+7,bx+bw),by+bh),c,1)
            for dy in range(0,bh,12):
                cv2.line(img,(bx,by+dy),(bx,min(by+dy+7,by+bh)),c,1)
                cv2.line(img,(bx+bw,by+dy),(bx+bw,min(by+dy+7,by+bh)),c,1)
            cv2.putText(img,"[TEXT]",(bx,by-7),
                        cv2.FONT_HERSHEY_DUPLEX,0.40,c,1,cv2.LINE_AA)

        if highlight:
            bx,by,bw,bh = self.bbox
            cv2.rectangle(img,(bx-7,by-7),(bx+bw+7,by+bh+7),GOLD,1)

    def hit(self, px, py):
        bx,by,bw,bh = self.bbox
        return (bx-18<=px<=bx+bw+18) and (by-18<=py<=by+bh+18)

    def shift(self, dx, dy):
        p = self.params; s = self.shape
        def mv(v): return (v[0]+dx, v[1]+dy)
        if s in ("circle","ellipse"):
            p["cx"]+=dx; p["cy"]+=dy
        elif s in ("square","rectangle"):
            p["x"]+=dx; p["y"]+=dy
        elif s in ("triangle","pentagon","hexagon"):
            p["pts"] = [mv(v) for v in p["pts"]]
        elif s == "star":
            p["cx"]+=dx; p["cy"]+=dy
        elif s == "line":
            p["p1"]=mv(p["p1"]); p["p2"]=mv(p["p2"])
        elif s in ("curve","freehand"):
            p["pts"] = [mv(v) for v in p["pts"]]
        elif s == "text_block":
            p["strokes"] = [[mv(v) for v in st] for st in p["strokes"]]
        bx,by,bw,bh = self.bbox
        self.bbox = (bx+dx,by+dy,bw,bh)



#  GESTURE DETECTOR

class GestureDetector:
    def __init__(self):
        mp_h = mp.solutions.hands
        self.hands = mp_h.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.72,
            min_tracking_confidence=0.65)
        self.mp_h   = mp_h
        self.mdr    = mp.solutions.drawing_utils
        self.mst    = mp.solutions.drawing_styles

    def _finger_state(self, lm):
        # Returns [thumb, idx, mid, ring, pinky]  True=extended
        tips   = [4,  8,  12, 16, 20]
        joints = [3,  6,  10, 14, 18]
        state  = [lm[4].x < lm[3].x]
        for t, j in zip(tips[1:], joints[1:]):
            state.append(lm[t].y < lm[j].y)
        return state

    def detect(self, rgb, shape):
        H, W = shape[:2]
        res = self.hands.process(rgb)
        gesture = "idle"; tip = None; skel = None

        if res.multi_hand_landmarks:
            hlm = res.multi_hand_landmarks[0]
            lm  = hlm.landmark
            st  = self._finger_state(lm)
            tip = (int(lm[8].x*W), int(lm[8].y*H))
            ext = sum(st[1:])

            if ext == 0 and not st[0]:
                gesture = "fist"
            elif st[1] and not st[2] and not st[3] and not st[4]:
                # Check thumb distance to index for pinch
                th = (int(lm[4].x*W), int(lm[4].y*H))
                pinch_d = math.hypot(th[0]-tip[0], th[1]-tip[1])
                if pinch_d < 38:
                    gesture = "pinch"
                else:
                    gesture = "draw"
            elif st[1] and st[2] and not st[3] and not st[4]:
                spread = math.hypot(lm[8].x-lm[12].x, lm[8].y-lm[12].y)
                gesture = "save" if spread > 0.09 else "move"
            else:
                gesture = "idle"

            skel = np.zeros((H,W,3),dtype=np.uint8)
            self.mdr.draw_landmarks(
                skel, hlm, self.mp_h.HAND_CONNECTIONS,
                self.mst.get_default_hand_landmarks_style(),
                self.mst.get_default_hand_connections_style())

        return gesture, tip, skel



#  TOOLBAR PANEL  (rendered into a surface, zones in full coords)

class ToolbarPanel:
    def __init__(self):
        self.zones = []          # list of zone dicts
        self.hover_idx = -1      # index into self.zones

    def _add(self, tp, label, rx, ry, rw, rh, data, col=TEXTC):
        # rx,ry are relative to panel left edge
        self.zones.append({
            "type": tp, "label": label,
            "rx": rx, "ry": ry, "rw": rw, "rh": rh,
            "data": data, "col": col
        })

    def rebuild(self, panel_h):
        self.zones = []
        y = 68
        cols = 4; pad = 10
        sz = (PANEL_W - pad*2 - (cols-1)*4) // cols

        # Color swatches
        for i, (nm, bgr) in enumerate(PALETTE):
            row = i//cols; col = i%cols
            bx = pad + col*(sz+4); by = y + row*(sz+4)
            self._add("color", nm, bx, by, sz, sz, i, bgr)
        rows = (len(PALETTE)-1)//cols + 1
        y += rows*(sz+4) + 10

        # Eraser
        self._add("eraser","Eraser",10,y,PANEL_W-20,32,None,RED)
        y += 42

        # Brush sizes
        bw = (PANEL_W-20-(len(BRUSH_SIZES)-1)*4)//len(BRUSH_SIZES)
        for bi, bs in enumerate(BRUSH_SIZES):
            bx2 = 10 + bi*(bw+4)
            self._add("brush",f"{bs}px",bx2,y,bw,36,bi,GOLD)
        y += 46

        # Clear button
        self._add("clear","CLEAR",10,panel_h-52,PANEL_W-20,36,None,RED)

    def hit(self, rel_x, rel_y):
        """rel_x/y = position relative to panel left edge."""
        for i, z in enumerate(self.zones):
            if (z["rx"] <= rel_x <= z["rx"]+z["rw"] and
                    z["ry"] <= rel_y <= z["ry"]+z["rh"]):
                return i
        return -1

    def draw(self, surf, color_idx, brush_idx, eraser_on, n_obj, cur_color):
        H = surf.shape[0]
        surf[:] = PANEL
        for i in range(PANEL_W):
            a = 1 - (i/PANEL_W)*0.10
            surf[:,i] = (np.array(PANEL)*a).astype(np.uint8)

        def T(txt,x,y,sc,col,th=1):
            cv2.putText(surf,txt,(x,y),cv2.FONT_HERSHEY_DUPLEX,sc,col,th,cv2.LINE_AA)
        def RR(x,y,w,h,r,col,fill=True):
            r=min(r,max(1,w//2),max(1,h//2))
            if fill:
                cv2.rectangle(surf,(x+r,y),(x+w-r,y+h),col,-1)
                cv2.rectangle(surf,(x,y+r),(x+w,y+h-r),col,-1)
                for (cx,cy) in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
                    cv2.circle(surf,(cx,cy),r,col,-1)
            else:
                cv2.rectangle(surf,(x+r,y),(x+w-r,y+h),col,1)
                cv2.rectangle(surf,(x,y+r),(x+w,y+h-r),col,1)
                for (cx,cy) in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
                    cv2.circle(surf,(cx,cy),r,col,1)

        cv2.line(surf,(0,0),(PANEL_W,0),GOLD,3)
        T("AIR CANVAS",12,26,0.68,GOLD,2)
        T("STUDIO v5.0",12,44,0.38,DIM)
        cv2.line(surf,(8,55),(PANEL_W-8,55),SEP,1)

        T("COLORS",10,67,0.37,DIM)

        for z in self.zones:
            tp = z["type"]
            rx,ry,rw,rh = z["rx"],z["ry"],z["rw"],z["rh"]
            hov = (self.zones.index(z) == self.hover_idx)

            if tp == "color":
                i = z["data"]; bgr = z["col"]
                sel = (i == color_idx) and not eraser_on
                RR(rx,ry,rw,rh,5,bgr)
                if hov:
                    RR(rx-3,ry-3,rw+6,rh+6,7,HOVER_C,fill=False)
                if sel:
                    RR(rx-2,ry-2,rw+4,rh+4,6,WHITE,fill=False)
                    cv2.circle(surf,(rx+rw//2,ry+rh//2),4,WHITE,-1)

            elif tp == "eraser":
                bg = RED if eraser_on else (38,38,60)
                RR(rx,ry,rw,rh,7,bg)
                if hov: RR(rx-2,ry-2,rw+4,rh+4,8,HOVER_C,fill=False)
                lbl = "[ ERASER ON ]" if eraser_on else "[ Eraser ]"
                T(lbl, rx+10, ry+22, 0.45, WHITE)
                T("ERASER",10,ry-7,0.37,DIM)

            elif tp == "brush":
                bi = z["data"]; bs = BRUSH_SIZES[bi]
                sel = (bi == brush_idx) and not eraser_on
                bg = GOLD if sel else PANEL2
                RR(rx,ry,rw,rh,5,bg)
                if hov: RR(rx-2,ry-2,rw+4,rh+4,6,HOVER_C,fill=False)
                dot_c = (10,10,10) if sel else cur_color
                cv2.circle(surf,(rx+rw//2,ry+rh//2),max(2,min(bs//2,13)),dot_c,-1)
                if z == self.zones[len(PALETTE)+1]:   # first brush
                    T("BRUSH SIZE",10,ry-7,0.37,DIM)

            elif tp == "clear":
                hbg = (50,18,18) if hov else (36,36,62)
                RR(rx,ry,rw,rh,8,hbg)
                RR(rx,ry,rw,rh,8,RED,fill=False)
                T("CLEAR CANVAS", rx+12, ry+24, 0.44,(115,115,240),1)

        # Gesture guide
        gy = H - 180
        cv2.line(surf,(8,gy-8),(PANEL_W-8,gy-8),SEP,1)
        T("GESTURE GUIDE",10,gy,0.36,DIM); gy+=15
        guides=[
            ("1 Finger","Draw / Write"),
            ("Fist",    "Clear All"),
            ("2 Close", "Move Shape"),
            ("V Sign",  "Save PNG"),
            ("Pinch",   "Toolbar Pick"),
            ("-> Hover","Select Tool"),
        ]
        for icon,lbl in guides:
            T("["+icon+"]",10,gy,0.33,GOLD)
            T(lbl,100,gy,0.33,TEXTC)
            gy+=15

        # Active color
        T(f"Obj:{n_obj}",10,H-10,0.36,DIM)
        ac = (80,80,100) if eraser_on else cur_color
        cv2.rectangle(surf,(PANEL_W-46,H-20),(PANEL_W-8,H-6),ac,-1)
        cv2.rectangle(surf,(PANEL_W-46,H-20),(PANEL_W-8,H-6),WHITE,1)

        # Hover tooltip bubble
        if self.hover_idx >= 0:
            z = self.zones[self.hover_idx]
            lbl = z["label"]
            fw,_ = cv2.getTextSize(lbl,cv2.FONT_HERSHEY_DUPLEX,0.46,1)
            tx2 = max(2, z["rx"]+z["rw"]//2-fw[0]//2)
            ty2 = max(20, z["ry"]-8)
            cv2.rectangle(surf,(tx2-5,ty2-16),(tx2+fw[0]+5,ty2+5),(18,18,32),-1)
            cv2.rectangle(surf,(tx2-5,ty2-16),(tx2+fw[0]+5,ty2+5),HOVER_C,1)
            cv2.putText(surf,lbl,(tx2,ty2),
                        cv2.FONT_HERSHEY_DUPLEX,0.46,HOVER_C,1,cv2.LINE_AA)



#  MAIN APP

class AirCanvas:
    def __init__(self, cap):
        self.cap = cap
        self.canvas  = np.zeros((CANVAS_H,DRAW_W,3),dtype=np.uint8)
        self.objects = []
        self.stroke  = []

        self.color_idx  = 0
        self.color      = PALETTE[0][1]
        self.brush_idx  = 1
        self.brush_size = BRUSH_SIZES[1]
        self.eraser_on  = False

        self.detector   = GestureDetector()
        self.recognizer = ShapeRecognizer()
        self.txt_det    = TextDetector()
        self.panel      = ToolbarPanel()

        self.last_g    = "idle"
        self.stable_n  = 0
        self.STABLE    = 7

        self.drawing     = False
        self.prev_tip    = None
        self.move_mode   = False
        self.move_obj    = None
        self.move_anchor = None

        self.pinch_cd  = 0
        self.cd_save   = 0
        self.cd_clear  = 0

        self.status_msg  = "Ready  |  Show a gesture to start"
        self.status_t    = time.time()
        self.status_life = 4.0

        self.fps_q  = deque(maxlen=30)
        self.prev_t = time.time()

    # ---- helpers ----
    def T(self,img,txt,x,y,sc,col,th=1):
        cv2.putText(img,txt,(x,y),cv2.FONT_HERSHEY_DUPLEX,sc,col,th,cv2.LINE_AA)

    def RR(self,img,x,y,w,h,r,col,fill=True):
        r=min(r,max(1,w//2),max(1,h//2))
        if fill:
            cv2.rectangle(img,(x+r,y),(x+w-r,y+h),col,-1)
            cv2.rectangle(img,(x,y+r),(x+w,y+h-r),col,-1)
            for cx,cy in[(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
                cv2.circle(img,(cx,cy),r,col,-1)
        else:
            cv2.rectangle(img,(x+r,y),(x+w-r,y+h),col,1)
            cv2.rectangle(img,(x,y+r),(x+w,y+h-r),col,1)
            for cx,cy in[(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
                cv2.circle(img,(cx,cy),r,col,1)

    def set_status(self, msg, life=2.5):
        self.status_msg  = msg
        self.status_t    = time.time()
        self.status_life = life

    def apply_zone(self, zi):
        if zi < 0 or zi >= len(self.panel.zones):
            return
        z = self.panel.zones[zi]
        tp = z["type"]
        if tp == "color":
            self.color_idx = z["data"]
            self.color     = PALETTE[z["data"]][1]
            self.eraser_on = False
            self.set_status("Color: %s" % PALETTE[z["data"]][0])
        elif tp == "eraser":
            self.eraser_on = not self.eraser_on
            self.set_status("Eraser " + ("ON" if self.eraser_on else "OFF"))
        elif tp == "brush":
            self.brush_idx  = z["data"]
            self.brush_size = BRUSH_SIZES[z["data"]]
            self.eraser_on  = False
            self.set_status("Brush: %dpx" % self.brush_size)
        elif tp == "clear":
            self.clear_canvas()

    # ---- canvas ops -----
    def commit_stroke(self):
        pts = list(self.stroke)
        self.stroke = []
        if not pts or len(pts) < 4:
            return

        if self.eraser_on:
            to_del = [o for o in self.objects
                    if any(o.hit(p[0],p[1]) for p in pts[::4])]
            for o in to_del:
                self.objects.remove(o)
            self.txt_det.reset()
            self.redraw()
            return

        # Classify: is this a confident shape or possible text stroke?
        shape, params = self.recognizer.recognize(pts)

        # If it's a clear shape (not freehand), commit immediately
        if shape != "freehand":
            self.txt_det.reset()   # clear any pending text
            self._add_obj(shape, params, pts)
        else:
            # Could be part of text or a freehand doodle
            # Add to text detector; will flush on timeout
            self.txt_det.add(pts)

    def _add_obj(self, shape, params, pts):
        xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
        bbox=(min(xs),min(ys),max(xs)-min(xs)+1,max(ys)-min(ys)+1)
        obj = CanvasObj(shape, params, self.color, self.brush_size, bbox)
        self.objects.append(obj)
        self.redraw()
        self.set_status("Shape: " + shape.upper())

    def flush_text(self):
        strokes = list(self.txt_det.strokes)
        self.txt_det.reset()
        if not strokes:
            return
        all_pts = [p for s in strokes for p in s]
        if not all_pts:
            return
        xs=[p[0] for p in all_pts]; ys=[p[1] for p in all_pts]
        bbox=(min(xs),min(ys),max(xs)-min(xs)+1,max(ys)-min(ys)+1)

        if self.txt_det.is_text() or len(strokes) >= 2:
            # Try to determine if it really looks like text
            heights=[max([p[1] for p in s])-min([p[1] for p in s])
                    for s in strokes if len(s)>1]
            ycs=[float(np.mean([p[1] for p in s])) for s in strokes if len(s)>1]
            is_t=(len(heights)>=2 and
                float(np.mean(heights))<100 and
                float(np.std(ycs))<65)
            if is_t:
                obj=CanvasObj("text_block",{"strokes":strokes},
                            self.color,self.brush_size,bbox)
                self.objects.append(obj)
                self.redraw()
                self.set_status("TEXT recognized")
                return

        # Not text - commit each stroke individually
        for s in strokes:
            if len(s) < 4:
                continue
            shape, params = self.recognizer.recognize(s)
            self._add_obj(shape, params, s)

    def redraw(self):
        self.canvas[:] = 0
        for o in self.objects:
            o.render(self.canvas)

    def find_obj(self, px, py):
        for o in reversed(self.objects):
            if o.hit(px, py):
                return o
        return None

    def clear_canvas(self):
        self.objects.clear()
        self.canvas[:] = 0
        self.stroke = []
        self.txt_det.reset()
        self.set_status("Canvas cleared")

    def save_canvas(self):
        if self.cd_save > 0:
            return
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(SAVE_DIR, "AirCanvas_%s.png" % ts)
        cv2.imwrite(path, self.canvas)
        self.set_status("Saved: " + path, 4.0)
        self.cd_save = 55

    # ---- overlays -----
    def render_status(self, frame):
        age = time.time() - self.status_t
        if age > self.status_life:
            return
        H = frame.shape[0]
        alpha = min(1.0, (self.status_life-age)/0.5)
        ov = frame.copy()
        cv2.rectangle(ov,(0,H-36),(DRAW_W,H),(10,10,20),-1)
        cv2.addWeighted(ov,alpha,frame,1-alpha,0,frame)
        col = GREEN if ("Saved" in self.status_msg or
                        "Ready" in self.status_msg) else GOLD
        self.T(frame, self.status_msg, 14, H-10, 0.46, col)

    def render_badge(self, frame, g):
        info={
            "draw":  ("DRAWING", GOLD),
            "fist":  ("CLEAR",   RED),
            "move":  ("MOVING",  GREEN),
            "save":  ("SAVING",  (35,185,215)),
            "pinch": ("SELECT",  HOVER_C),
            "idle":  ("IDLE",    DIM),
        }
        lbl,col = info.get(g, ("?", DIM))
        self.RR(frame,10,10,148,36,7,(16,16,28))
        cv2.circle(frame,(30,28),10,col,-1)
        self.T(frame, lbl, 48, 34, 0.55, col, 1)

    def render_fps(self, frame):
        now = time.time()
        self.fps_q.append(1.0/max(now-self.prev_t,1e-9))
        self.prev_t = now
        fps = float(np.mean(self.fps_q))
        self.T(frame,"FPS %.0f"%fps, DRAW_W-72, 22, 0.42, DIM)

    # ---- main loop -----
    def run(self):
        WIN = "Air Canvas Studio"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, CANVAS_W, CANVAS_H)

        def mouse_cb(event, mx, my, flags, _):
            if event == cv2.EVENT_LBUTTONDOWN and mx >= DRAW_W:
                rel_x = mx - DRAW_W; rel_y = my
                zi = self.panel.hit(rel_x, rel_y)
                if zi >= 0:
                    self.apply_zone(zi)
        cv2.setMouseCallback(WIN, mouse_cb)

        print("="*56)
        print("  AIR CANVAS STUDIO v5.0  |  Camera OK  |  Q to quit")
        print("  Saves ->", SAVE_DIR)
        print("="*56)

        while True:
            ret, raw = self.cap.read()
            if not ret or raw is None:
                time.sleep(0.04); continue

            frame = cv2.flip(raw, 1)
            frame = cv2.resize(frame, (CANVAS_W, CANVAS_H))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gesture, tip, skel = self.detector.detect(rgb, frame.shape)

            # Stabilise gesture
            if gesture == self.last_g:
                self.stable_n += 1
            else:
                self.stable_n = 0
                self.last_g = gesture
            stable  = self.stable_n >= self.STABLE
            stable_g = gesture if stable else "idle"

            # Rebuild toolbar zones
            self.panel.rebuild(CANVAS_H)

            # Determine hover zone for toolbar
            in_toolbar = tip is not None and tip[0] >= DRAW_W
            in_draw    = tip is not None and tip[0] <  DRAW_W

            if in_toolbar:
                rel_x = tip[0] - DRAW_W; rel_y = tip[1]
                self.panel.hover_idx = self.panel.hit(rel_x, rel_y)
            else:
                self.panel.hover_idx = -1

            
            #  BUILD DISPLAY
            
            display = np.full((CANVAS_H,CANVAS_W,3), BG, dtype=np.uint8)

            # Dim camera in draw area
            cam_crop = cv2.resize(frame[:,:DRAW_W],(DRAW_W,CANVAS_H))
            display[:,:DRAW_W] = (cam_crop * 0.17).astype(np.uint8)

            # Canvas objects
            mask = self.canvas > 0
            display[:,:DRAW_W][mask] = self.canvas[mask]

            # Live stroke preview
            if len(self.stroke) > 1:
                col2 = BG if self.eraser_on else self.color
                arr  = np.array(self.stroke,np.int32).reshape(-1,1,2)
                cv2.polylines(display,[arr],False,col2,self.brush_size,cv2.LINE_AA)

            # Skeleton overlay
            if skel is not None:
                ov = cv2.resize(skel[:,:DRAW_W],(DRAW_W,CANVAS_H))
                ovm = ov > 0
                display[:,:DRAW_W][ovm] = (
                    display[:,:DRAW_W][ovm]*0.25 + ov[ovm]*0.75
                ).astype(np.uint8)

            # Fingertip cursor
            if tip and tip[0] < DRAW_W:
                cc = BG if self.eraser_on else self.color
                cv2.circle(display,tip,self.brush_size+5,cc,2,cv2.LINE_AA)
                cv2.circle(display,tip,3,WHITE,-1)

            
            #  TOOLBAR GESTURE INTERACTION
            
            if in_toolbar and stable_g in ("draw","pinch") and self.pinch_cd == 0:
                zi = self.panel.hit(tip[0]-DRAW_W, tip[1])
                if zi >= 0:
                    self.apply_zone(zi)
                    self.pinch_cd = 40

            if self.pinch_cd > 0:
                self.pinch_cd -= 1

            # Hover ring in toolbar
            if in_toolbar and tip:
                cv2.circle(display,tip,18,HOVER_C,2,cv2.LINE_AA)
                cv2.circle(display,tip,4,WHITE,-1)

            
            #  DRAW AREA GESTURE LOGIC
            
            if in_draw:
                if stable_g == "fist":
                    if self.cd_clear == 0:
                        self.clear_canvas(); self.cd_clear = 65
                    self.stroke = []; self.drawing = False

                elif stable_g == "save":
                    if not self.drawing:
                        self.save_canvas()

                elif stable_g == "draw":
                    self.move_mode = False
                    if not self.drawing:
                        self.drawing = True
                        self.stroke  = [tip]
                    else:
                        if self.prev_tip:
                            d = math.hypot(tip[0]-self.prev_tip[0],
                                        tip[1]-self.prev_tip[1])
                            if d < 80:
                                self.stroke.append(tip)

                elif stable_g == "move":
                    if self.drawing:
                        self.commit_stroke(); self.drawing = False
                    if not self.move_mode:
                        self.move_obj    = self.find_obj(*tip)
                        self.move_anchor = tip
                        self.move_mode   = True
                    else:
                        if self.move_obj and self.move_anchor:
                            dx = tip[0]-self.move_anchor[0]
                            dy = tip[1]-self.move_anchor[1]
                            self.move_obj.shift(dx,dy)
                            self.move_anchor = tip
                            self.redraw()

                elif stable_g == "idle":
                    if self.drawing and len(self.stroke) > 3:
                        self.commit_stroke()
                    self.drawing   = False
                    self.move_mode = False
                    self.move_obj  = None
            else:
                if self.drawing and len(self.stroke) > 3:
                    self.commit_stroke()
                if not in_toolbar:
                    self.drawing   = False
                    self.move_mode = False

            # Flush text on timeout
            if self.txt_det.timed_out():
                self.flush_text()

            self.prev_tip = tip
            if self.cd_save  > 0: self.cd_save  -= 1
            if self.cd_clear > 0: self.cd_clear -= 1

            # Move highlight
            if self.move_mode and self.move_obj:
                self.move_obj.render(display[:,:DRAW_W], highlight=True)

            
            #  TOOLBAR RENDER
            
            panel_surf = display[:,DRAW_W:].copy()
            self.panel.draw(panel_surf,
                            self.color_idx, self.brush_idx,
                            self.eraser_on, len(self.objects), self.color)
            display[:,DRAW_W:] = panel_surf
            cv2.line(display,(DRAW_W,0),(DRAW_W,CANVAS_H),GOLD,2)

            
            #  UI CHROME
            
            self.render_badge(display, stable_g)
            self.render_status(display)
            self.render_fps(display)

            # Save flash
            if self.cd_save > 28:
                cxx = DRAW_W//2
                self.RR(display,cxx-120,CANVAS_H//2-30,240,60,14,(12,50,12))
                self.T(display,"Canvas Saved!",cxx-98,CANVAS_H//2+12,0.78,GREEN,2)

            cv2.imshow(WIN, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('c'):
                self.clear_canvas()
            elif key == ord('s'):
                self.save_canvas()
            elif key == ord('e'):
                self.eraser_on = not self.eraser_on
                self.set_status("Eraser "+("ON" if self.eraser_on else "OFF"))

        self.cap.release()
        cv2.destroyAllWindows()



#  ENTRY POINT

if __name__ == "__main__":
    print("+----------------------------------------------------------+")
    print("|          AIR CANVAS STUDIO                          |")
    print("|                                                          |")
    print("|  DRAW AREA GESTURES:                                     |")
    print("|   [1 Finger]   ->  Draw shapes / write text             |")
    print("|   [Fist]       ->  Clear all                            |")
    print("|   [2 Close]    ->  Move any shape                       |")
    print("|   [V Spread]   ->  Save as PNG                          |")
    print("|                                                          |")
    print("|  TOOLBAR (right panel) GESTURES:                        |")
    print("|   Point into panel -> hover highlight                   |")
    print("|   1 Finger tap     -> select color/brush/eraser/clear   |")
    print("|   Pinch in panel   -> select item                       |")
    print("|                                                          |")
    print("|  KEYS:  Q/ESC=Quit  C=Clear  S=Save  E=Eraser          |")
    print("+----------------------------------------------------------+")
    print()
    print("[Init] Searching for camera...")

    cap = find_camera()
    if cap is None:
        print()
        print("ERROR: No webcam found. Steps to fix:")
        print("  1. Make sure webcam is plugged in")
        print("  2. Close Zoom / Teams / OBS / any app using camera")
        print("  3. Windows: Settings > Privacy > Camera > Allow apps")
        print("  4. pip install opencv-python --upgrade")
        print("  5. Restart PC and try again")
        input("Press Enter to exit...")
        sys.exit(1)

    try:
        AirCanvas(cap).run()
    except KeyboardInterrupt:
        print("\nExited.")
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        try:
            cap.release()
        except Exception:
            pass
        cv2.destroyAllWindows()