"""PHÁP SƯ CUỐI CÙNG - điều khiển bằng camera (OpenCV + MediaPipe + pygame)."""
import argparse, collections, csv, json, math, os, queue, random, shutil, subprocess, tempfile, threading, time
import numpy as np
import pygame

W, H, N = 960, 640, 32
WW, WH = 1920, 1280                     # kích thước bản đồ khám phá
SAMPLES, LOG = "samples.json", "log.csv"

# ---------------- NHẬN DẠNG CỬ CHỈ ĐỘNG (chuỗi quỹ đạo) ----------------
# tên: (nét mẫu, phép, màu, hồi chiêu giây, nét kín)
SPELLS = {
    "ngang": ([(0, 0), (1, 0)], "Cầu lửa", (255, 120, 40), .5, False),
    "doc":   ([(0, 0), (0, 1)], "Thiên thạch", (255, 70, 70), 3, False),
    "V":     ([(0, 0), (.5, 1), (1, 0)], "Đóng băng", (120, 220, 255), 4, False),
    "mu ^":  ([(0, 1), (.5, 0), (1, 1)], "Sóng đẩy", (190, 150, 90), 2, False),
    "O":     ([(math.cos(a), math.sin(a)) for a in np.linspace(0, 6.283, 40)], "Khiên", (90, 160, 255), 6, True),
    "Z":     ([(0, 0), (1, 0), (0, 1), (1, 1)], "Sét", (255, 240, 80), 5, False),
    "L":     ([(0, 0), (0, 1), (.7, 1)], "Hồi máu", (90, 255, 130), 7, False),
    "tam giac": ([(.5, 0), (1, 1), (0, 1), (.5, 0)], "Bão phép", (220, 100, 255), 9, True),
}
NAMES = list(SPELLS)

def normalize(points):
    p = np.array(points, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, d[-1], N)
    q = np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]
    q -= q.mean(axis=0)
    return q / max(np.ptp(q, axis=0).max(), 1e-6)

def variants(name, pts):
    q = normalize(pts)
    both = [q, q[::-1]]                     # chấp nhận vẽ xuôi hoặc ngược
    if SPELLS[name][4]:                     # nét kín: bắt đầu ở đâu cũng được
        both = [np.roll(v, s, axis=0) for v in both for s in range(N)]
    return np.array(both)

def load_samples():
    if os.path.exists(SAMPLES):
        with open(SAMPLES, encoding="utf-8") as f:
            return json.load(f)
    return []

def recognize(points, samples, threshold=.17):
    q = normalize(points)
    bank = [(n, SPELLS[n][0]) for n in NAMES]
    bank += [(s["label"], s["points"]) for s in samples if s["label"] in SPELLS]
    best, name = 9.0, None
    for label, pts in bank:
        d = np.linalg.norm(variants(label, pts) - q, axis=2).mean(axis=1).min()
        if d < best:
            best, name = d, label
    return (name if best < threshold else None), max(0, 1 - best * 2)

def valid(stroke):
    return len(stroke) >= 8 and np.ptp(np.array(stroke), axis=0).max() > .08

def evaluate():
    data = load_samples()
    if not data:
        return print("Chưa có dữ liệu. Trong game nhấn TAB để thu thập.")
    pairs = [(s["label"], recognize(s["points"], data[:i] + data[i + 1:])[0] or "none")
             for i, s in enumerate(data)]
    real = [(a, b) for a, b in pairs if a != "none"]
    f1 = []
    for c in sorted({a for a, _ in real}):
        tp = sum(a == c and b == c for a, b in pairs)
        wrong = sum((a == c) != (b == c) for a, b in pairs)
        f1.append(2 * tp / max(2 * tp + wrong, 1))
    if real:
        print(f"Accuracy: {sum(a == b for a, b in real) / len(real):.3f}  Macro-F1: {np.mean(f1):.3f}")
    none = [b for a, b in pairs if a == "none"]
    if none:
        print(f"Tỷ lệ kích hoạt nhầm: {sum(b != 'none' for b in none) / len(none):.3f}")

# ---------------- CAMERA (chạy luồng riêng để game không giật) ----------------
class Camera(threading.Thread):
    def __init__(self, index):
        super().__init__(daemon=True)
        import cv2, mediapipe as mp
        self.cv2, self.mp = cv2, mp
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"Không mở được camera {index}. Thử --camera 0, 1 hoặc 2.")
        self.move, self.stroke, self.frame, self.aspect = (0, 0), [], None, 4 / 3
        self.done, self.running = queue.Queue(), True

    def run(self):
        cv2 = self.cv2
        hands = self.mp.solutions.hands.Hands(max_num_hands=2, model_complexity=0,
                    min_detection_confidence=.6, min_tracking_confidence=.5)
        drawing, lost, stroke = False, 0, []
        while self.running:
            ok, img = self.cap.read()
            if not ok:
                time.sleep(.02)
                continue
            start = time.perf_counter()
            img = cv2.flip(img, 1)
            self.aspect = img.shape[1] / img.shape[0]
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            move, right = (0, 0), None
            for hand in res.multi_hand_landmarks or []:
                lm = hand.landmark
                if lm[9].x < .5:            # nửa trái: cần điều khiển ảo
                    v = np.array([(lm[9].x - .25) / .12, (lm[9].y - .6) / .16])
                    if np.linalg.norm(v) > .35:
                        move = tuple(np.clip(v, -1, 1))
                else:                       # nửa phải: tay vẽ phép
                    right = lm
                for p in lm:
                    cv2.circle(img, (int(p.x * img.shape[1]), int(p.y * img.shape[0])), 4, (0, 255, 0), -1)
            if right:
                lost = 0
                size = math.hypot((right[0].x - right[9].x) * self.aspect, right[0].y - right[9].y)
                pinch = math.hypot((right[4].x - right[8].x) * self.aspect, right[4].y - right[8].y) / max(size, 1e-6)
                drawing = pinch < (.55 if drawing else .35)
                if drawing:
                    stroke.append(((right[4].x + right[8].x) / 2 * self.aspect, (right[4].y + right[8].y) / 2))
            else:
                lost += 1
                if lost > 5:
                    drawing = False
            if not drawing and stroke:
                self.done.put((stroke, start))
                stroke = []
            self.move, self.stroke = move, list(stroke)
            cv2.line(img, (img.shape[1] // 2, 0), (img.shape[1] // 2, img.shape[0]), (255, 255, 255), 2)
            cv2.circle(img, (img.shape[1] // 4, int(img.shape[0] * .6)), 35, (0, 255, 255), 2)
            self.frame = cv2.cvtColor(cv2.resize(img, (240, 180)), cv2.COLOR_BGR2RGB)
        self.cap.release()

# ---------------- GAME ----------------
CHAPTERS = [  # tên, màu nền, số quái, loại quái, tên boss, cốt truyện
    ("Chương 1: Rừng Tro", (28, 40, 30), 8, ["linh"], "Chúa Sói Tro",
     "Sau đại chiến, bạn là pháp sư cuối cùng. Hãy thanh tẩy khu rừng."),
    ("Chương 2: Thành Đổ Nát", (38, 34, 50), 12, ["linh", "cung"], "Hiệp Sĩ Rỗng",
     "Mảnh Lõi Thế Giới đầu tiên chỉ đường đến kinh thành bỏ hoang."),
    ("Chương 3: Vực Hư Không", (45, 22, 30), 15, ["linh", "cung", "da"], "Ma Vương Hư Không",
     "Mảnh cuối cùng nằm dưới vực. Đánh bại Ma Vương để hồi sinh thế giới."),
]
KINDS = {"linh": (40, 85, 10, 15, (200, 80, 80)), "cung": (30, 60, 8, 15, (230, 170, 60)),
         "da": (110, 45, 20, 22, (140, 140, 160)), "boss": (500, 55, 25, 40, (170, 50, 200))}
# máu, tốc độ, sát thương, bán kính, màu

# ---------------- CỐT TRUYỆN: mỗi trang là (người nói, lời thoại) ----------------
INTRO = [
    ("Người kể chuyện", "Ngàn năm trước, Lõi Thế Giới ban phép thuật cho muôn loài. Rừng xanh tốt, thành quách rực sáng, con người sống trong yên bình."),
    ("Người kể chuyện", "Rồi Ma Vương Hư Không trỗi dậy. Trong cuộc đại chiến, Lõi vỡ thành ba mảnh, bầu trời hóa tro và các pháp sư lần lượt ngã xuống."),
    ("Tinh Linh", "Tỉnh dậy đi! Cậu là pháp sư cuối cùng còn sống. Tớ sẽ đi cùng và giúp cậu chiến đấu."),
    ("Tinh Linh", "Hãy vẽ ký hiệu trong không trung để thi triển phép. Tìm lại đủ ba mảnh Lõi, chúng ta sẽ khôi phục thế giới!"),
]
MOB_STORY = [
    [("Quái Vật Rừng Tro", "Grào... Mùi phép thuật của loài người! Ngươi cũng đến để thiêu rụi nốt khu rừng này sao?"),
     ("Pháp sư", "Không! Ta đến để thanh tẩy ma khí và giải thoát cho các ngươi."),
     ("Tinh Linh", "Cẩn thận đấy! Hắc ám đang điều khiển tâm trí chúng, hãy dùng phép thuật ngăn chúng lại!")],
    [("Xạ Thủ Thành Cổ", "Kẻ xâm nhập! Lệnh của Hiệp Sĩ Rỗng là không cho bất kỳ ai bước qua cổng thành đổ nát này!"),
     ("Tinh Linh", "Chúng biết giữ khoảng cách và bắn từ xa. Hãy dùng Khiên hoặc Sóng Đẩy để áp sát!"),
     ("Pháp sư", "Ta buộc phải đi qua đây để lấy lại mảnh Lõi thứ hai. Lên nào!")],
    [("Người Đá Vực Sâu", "Rầm... Hư Không đã ban cho ta thân thể bất hoại. Phép thuật yếu ớt của ngươi vô dụng thôi!"),
     ("Pháp sư", "Lớp giáp đá của nó rất dày, nhưng không thể chịu nổi Thiên Thạch hay Sét đâu!"),
     ("Tinh Linh", "Ma Vương ở ngay phía trước rồi. Vượt qua bọn chúng thôi!")],
]
BOSS_STORY = [
    [("Chúa Sói Tro", "Kẻ nào dám bước vào rừng của ta? Lửa chiến tranh đã thiêu rụi bầy đàn ta, chỉ vì phép thuật của loài người!"),
     ("Tinh Linh", "Nó từng là thần hộ vệ khu rừng. Mảnh Lõi trong ngực đang làm nó hóa điên."),
     ("Pháp sư", "Ta sẽ giải thoát ngươi và trả lại màu xanh cho khu rừng này.")],
    [("Hiệp Sĩ Rỗng", "Ta đã thề giữ cổng thành đến hơi thở cuối cùng. Hơi thở đã tắt, nhưng lời thề thì chưa."),
     ("Pháp sư", "Nhà vua đã mất, kinh thành cũng không còn. Ngươi đang canh giữ điều gì?"),
     ("Hiệp Sĩ Rỗng", "Mảnh Lõi thứ hai. Muốn lấy nó, hãy chứng minh ngươi mạnh hơn những kẻ đã bỏ rơi chúng ta!")],
    [("Ma Vương Hư Không", "Pháp sư cuối cùng... Ngươi mang đến cho ta hai mảnh Lõi còn thiếu. Thật chu đáo."),
     ("Ma Vương Hư Không", "Ta từng là người gác Lõi. Ta phá vỡ nó vì con người dùng phép thuật để tàn sát lẫn nhau."),
     ("Pháp sư", "Có thể chúng ta đã sai. Nhưng thế giới xứng đáng được làm lại. Kết thúc thôi!")],
]
ENDING = [
    ("Ma Vương Hư Không", "Khụ... Sức mạnh của ngươi... Quả nhiên ánh sáng của Lõi Thế Giới vẫn chưa hoàn toàn tắt..."),
    ("Ma Vương Hư Không", "Hãy giữ lời hứa của ngươi, pháp sư cuối cùng. Đừng để thế giới này lặp lại bi kịch năm xưa..."),
    ("Người kể chuyện", "Ba mảnh Lõi Thế Giới bay lên không trung, hòa làm một khối ánh sáng rực rỡ xua tan màn đêm Hư Không."),
    ("Tinh Linh", "Nhìn kìa! Những mầm xanh đang mọc lại trên tro tàn, bầu trời cũng trong xanh trở lại rồi!"),
    ("Pháp sư", "Cảm ơn cậu đã đồng hành cùng tớ. Kỷ nguyên mới của phép thuật và hòa bình chính thức bắt đầu từ hôm nay."),
]

BADGES = {  # tên, màu, mô tả
    "lua": ("Lửa", (255, 120, 40), "+30% sát thương"),
    "bang": ("Băng", (120, 220, 255), "Đóng băng lâu gấp đôi"),
    "gio": ("Gió", (150, 255, 200), "+25% tốc độ, hồi chiêu -15%"),
    "mau": ("Sinh Mệnh", (255, 100, 140), "+40 máu, hồi 1 máu mỗi giây"),
    "kim": ("Kho Báu", (255, 220, 100), "Hút vật phẩm từ xa"),
}
BADGE_KEYS = list(BADGES)
ITEMS = {"tim": ((255, 80, 110), "+25 máu"), "tinhthe": ((100, 230, 255), "+1 tinh thể"),
         "sao": ((255, 230, 80), "Sức mạnh x1.5 (10s)"), "giay": ((130, 255, 160), "Chạy nhanh (10s)"),
         "khien": ((100, 160, 255), "Khiên 5s")}

# Bộ chiêu thức đặc trưng riêng cho từng Boss theo từng chương (var = 0, 1, 2)
BOSS_ROSTERS = {
    0: ["wolf_pounce", "ember_breath", "wolf_howl"],                    # Chúa Sói Tro
    1: ["knight_charge", "sword_wave", "blade_rain"],                   # Hiệp Sĩ Rỗng
    2: ["void_slam", "void_spiral", "void_zone", "void_blink"],         # Ma Vương Hư Không
}
BOSS_SKILL_META = {
    "wolf_pounce":   ("Vồ Mồi Rừng Tro", (255, 110, 45)),
    "ember_breath":  ("Hơi Thở Lửa Tro", (255, 155, 50)),
    "wolf_howl":     ("Tiếng Rú Gọi Bầy", (255, 85, 65)),
    "knight_charge": ("Xung Kích Thiết Giáp", (130, 210, 255)),
    "sword_wave":    ("Trảm Sóng Kiếm Khí", (110, 235, 255)),
    "blade_rain":    ("Kiếm Trận Giáng Thế", (175, 225, 255)),
    "void_slam":     ("Địa Chấn Hư Không", (215, 70, 255)),
    "void_spiral":   ("Bão Đạn Hư Không", (235, 90, 255)),
    "void_zone":     ("Vực Thẳm Bùng Nổ", (180, 55, 240)),
    "void_blink":    ("Dịch Chuyển Hắc Ám", (255, 75, 145)),
}

class Game:
    def __init__(self, play_intro_video=True):
        self.max_hp, self.power, self.speed, self.level = 100, 1.0, 220, 0
        self.state = "video_intro" if play_intro_video else "lobby"
        self.page = 0
        self.sandbox, self.free, self.goal, self.good, self.total = False, True, None, 0, 0
        self.badges, self.crystals = [], 0
        self.reset()

    def reset(self):
        self.hp, self.pos = self.max_hp, np.array([WW / 2, WH / 2])
        self.buff, self.log, self.items = {"sao": 0, "giay": 0}, [], []
        self.chests = [dict(pos=self.spot(), open=False) for _ in range(6)]
        for _ in range(14):
            self.drop(self.spot(), "tinhthe")
        self.enemies, self.shots, self.fx, self.cool = [], [], [], {}
        self.hazards, self.boss_events = [], []
        self.left, self.boss_out, self.mob_talked, self.timer = CHAPTERS[self.level][2], False, False, 0
        self.shield = self.combo = self.combo_t = self.ally_t = 0
        self.last, self.msg = None, ""
        self.cast_anim = 0.0
        self.cast_color = (120, 220, 255)
        self.cast_spell = None

    def spawn(self, kind, var=None, at=None):
        hp = KINDS[kind][0] * (1 + .4 * self.level)
        if at is not None:
            x, y = np.clip(at, 30, [WW - 30, WH - 30])
        else:
            a = random.uniform(0, 6.283)       # quái xuất hiện ngoài tầm nhìn, quanh người chơi
            x, y = np.clip(self.pos + np.array([math.cos(a), math.sin(a)]) * 560, 0, [WW, WH])
        if var is None:
            var = self.level if kind == "boss" else random.randrange(5)
        e = dict(kind=kind, pos=np.array([x, y], float), hp=hp, max=hp, cd=2.0, frozen=0.0, var=var)
        if kind == "boss":
            e.update(skill=None, phase="idle", st=0.0, skill_cd=2.2, dir=np.array([1.0, 0.0]),
                     spin_a=0.0, pulse_n=0, skill_idx=0, target_pos=self.pos.copy())
        self.enemies.append(e)
        return e

    def nearest(self):
        return min(self.enemies, key=lambda e: np.linalg.norm(e["pos"] - self.pos), default=None)

    def cast(self, name):
        _, title, color, cd, _ = SPELLS[name]
        if self.cool.get(name, 0) > 0:
            self.msg = f"{title} đang hồi chiêu"
            return
        self.cool[name] = cd * (.85 if "gio" in self.badges else 1)
        self.combo = self.combo + 1 if self.combo_t > 0 and name != self.last else 1
        self.combo_t, self.last = 4, name
        self.cast_anim, self.cast_color, self.cast_spell = 0.55, color, name
        mul = self.power * (1 + .2 * min(self.combo - 1, 5)) * (1.3 if "lua" in self.badges else 1) * (1.5 if self.buff["sao"] > 0 else 1)
        self.msg = f"{title}!  Combo x{self.combo}"
        target = self.nearest()
        if name == "O":
            self.shield = 4
        elif name == "L":
            self.hp = min(self.max_hp, self.hp + 30 * self.power)
        elif name == "ngang":
            v = (target["pos"] - self.pos) if target else np.array([1.0, 0.0])
            v = v / max(np.linalg.norm(v), 1) * 540
            self.shots.append([self.pos.copy(), v, 30 * mul, True, color, "fireball"])
        for e in self.enemies:
            dist = np.linalg.norm(e["pos"] - self.pos)
            if name == "doc" and target and np.linalg.norm(e["pos"] - target["pos"]) < 135:
                e["hp"] -= 60 * mul
            elif name == "V":
                e["frozen"] = (1.5 if e["kind"] == "boss" else 3) * (2 if "bang" in self.badges else 1)
                e["hp"] -= 10 * mul
            elif name == "mu ^" and dist < 230:
                e["pos"] = np.clip(e["pos"] + (e["pos"] - self.pos) / max(dist, 1) * 165, 20, [WW - 20, WH - 20])
                e["hp"] -= 20 * mul
            elif name == "Z":
                e["hp"] -= 35 * mul
            elif name == "tam giac":
                e["hp"] -= 70 * mul
        at = target["pos"] if name == "doc" and target else self.pos
        self.fx.append([at.copy(), color, .45])

    def hurt(self, damage):
        if self.shield <= 0:
            self.hp -= damage

    def update_boss(self, e, dt, rage):
        """Mỗi Boss ở 3 chương sử dụng bộ chiêu thức đặc trưng riêng."""
        _, speed, dmg, r, _ = KINDS["boss"]
        boss_id = e.get("var", self.level) % 3
        roster = BOSS_ROSTERS[boss_id]
        v = self.pos - e["pos"]
        dist = max(np.linalg.norm(v), 1.0)
        to_player = v / dist
        e["skill_cd"] -= dt * (1.35 if rage else 1.0)

        if e["skill"] is None and e["skill_cd"] <= 0:
            sk = roster[e["skill_idx"] % len(roster)]
            e["skill_idx"] += 1
            e["skill"] = sk
            e["phase"] = "windup"
            e["st"] = 0.65 if rage else 0.85
            e["dir"] = to_player.copy()
            e["spin_a"] = math.atan2(to_player[1], to_player[0])
            e["pulse_n"] = 0
            self.boss_events.append(("windup", sk, e["pos"].copy(), e["dir"].copy()))

            if sk == "blade_rain":
                # Hiệp Sĩ Rỗng triệu hồi vòng kiếm trận rơi từ trên cao
                count = 5 if rage else 3
                for i in range(count):
                    offset = np.array([0.0, 0.0]) if i == 0 else np.array([
                        math.cos(i * 6.283 / (count - 1) + random.uniform(-.25, .25)),
                        math.sin(i * 6.283 / (count - 1) + random.uniform(-.25, .25))
                    ]) * random.uniform(85, 155)
                    zpos = np.clip(self.pos + offset, 60, [WW - 60, WH - 60])
                    self.hazards.append(dict(kind="blade", pos=zpos, r=68, timer=0.9, max_t=0.9, dmg=dmg * 1.05))
            elif sk == "void_zone":
                # Ma Vương mở ma trận vực thẳm dưới chân
                count = 5 if rage else 3
                for i in range(count):
                    offset = np.array([0.0, 0.0]) if i == 0 else np.array([
                        math.cos(i * 6.283 / (count - 1) + random.uniform(-.3, .3)),
                        math.sin(i * 6.283 / (count - 1) + random.uniform(-.3, .3))
                    ]) * random.uniform(95, 165)
                    zpos = np.clip(self.pos + offset, 60, [WW - 60, WH - 60])
                    self.hazards.append(dict(kind="void", pos=zpos, r=78, timer=0.95, max_t=0.95, dmg=dmg * 1.1))
            elif sk == "void_blink":
                # Ma Vương chọn điểm dịch chuyển phía sau/cạnh pháp sư
                ang = math.atan2(to_player[1], to_player[0]) + random.choice([-1.2, 1.2])
                e["target_pos"] = np.clip(self.pos + np.array([math.cos(ang), math.sin(ang)]) * 135, 60, [WW - 60, WH - 60])

        sk = e["skill"]
        if sk is not None:
            e["st"] -= dt

            # ---- CHƯƠNG 1: CHÚA SÓI TRO ----
            if sk == "wolf_pounce":
                if e["phase"] == "windup":
                    e["dir"] = to_player.copy()
                    if e["st"] <= 0:
                        e["phase"], e["st"] = "active", 0.42
                        self.boss_events.append(("cast", sk, e["pos"].copy(), e["dir"].copy()))
                else:
                    e["pos"] = np.clip(e["pos"] + e["dir"] * (speed * (11.2 if rage else 9.2)) * dt, 30, [WW - 30, WH - 30])
                    if random.random() < 0.75:
                        self.boss_events.append(("trail", sk, e["pos"].copy(), (255, 110, 40)))
                    if dist < r + 24:
                        self.hurt(dmg * 1.2 * dt * 4)
                    if e["st"] <= 0:
                        e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.3

            elif sk == "ember_breath":
                if e["phase"] == "windup":
                    e["dir"] = to_player.copy()
                    if e["st"] <= 0:
                        e["phase"], e["st"] = "active", 0.95
                        self.boss_events.append(("cast", sk, e["pos"].copy(), e["dir"].copy()))
                else:
                    waves = 5 if rage else 3
                    done = int((0.95 - max(e["st"], 0)) / (0.95 / waves))
                    while e["pulse_n"] < done:
                        e["pulse_n"] += 1
                        base_a = math.atan2(to_player[1], to_player[0])
                        spread = np.linspace(-0.48, 0.48, 5 if rage else 3)
                        for off in spread:
                            a = base_a + off + random.uniform(-0.05, 0.05)
                            d = np.array([math.cos(a), math.sin(a)])
                            self.shots.append([e["pos"].copy(), d * 285, dmg * 0.75, False, (255, 130, 40), "ember_orb"])
                    if e["st"] <= 0:
                        e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.4

            elif sk == "wolf_howl":
                if e["phase"] == "windup":
                    if e["st"] <= 0:
                        e["phase"], e["st"] = "active", 0.3
                        blast_r = 195 if rage else 160
                        self.boss_events.append(("cast", sk, e["pos"].copy(), blast_r))
                        if dist < blast_r:
                            self.hurt(dmg * 0.85)
                            self.pos = np.clip(self.pos + to_player * 140, 20, [WW - 20, WH - 20])
                        wolves = sum(1 for m in self.enemies if m["kind"] == "linh")
                        for i in range(max(0, min(2, 3 - wolves))):
                            ang = i * 2.1 + random.uniform(0, 1.0)
                            self.spawn("linh", var=0, at=e["pos"] + np.array([math.cos(ang), math.sin(ang)]) * 75)
                elif e["st"] <= 0:
                    e["skill"], e["phase"], e["skill_cd"] = None, "idle", 3.0

            # ---- CHƯƠNG 2: HIỆP SĨ RỖNG ----
            elif sk == "knight_charge":
                if e["phase"] == "windup":
                    e["dir"] = to_player.copy()
                    if e["st"] <= 0:
                        e["phase"], e["st"] = "active", 0.46
                        self.boss_events.append(("cast", sk, e["pos"].copy(), e["dir"].copy()))
                else:
                    e["pos"] = np.clip(e["pos"] + e["dir"] * (speed * (10.5 if rage else 8.8)) * dt, 30, [WW - 30, WH - 30])
                    if random.random() < 0.8:
                        self.boss_events.append(("trail", sk, e["pos"].copy(), (120, 215, 255)))
                    if dist < r + 26:
                        self.hurt(dmg * 1.35 * dt * 4)
                    if e["st"] <= 0:
                        e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.4

            elif sk == "sword_wave":
                if e["phase"] == "windup":
                    e["dir"] = to_player.copy()
                    if e["st"] <= 0:
                        e["phase"], e["st"] = "active", 0.45
                        self.boss_events.append(("cast", sk, e["pos"].copy(), e["dir"].copy()))
                        base_a = math.atan2(to_player[1], to_player[0])
                        for off in (np.linspace(-0.55, 0.55, 5) if rage else (-0.32, 0.0, 0.32)):
                            a = base_a + off
                            d = np.array([math.cos(a), math.sin(a)])
                            self.shots.append([e["pos"].copy(), d * 340, dmg * 0.9, False, (120, 230, 255), "slash_arc"])
                elif e["st"] <= 0:
                    e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.3

            elif sk == "blade_rain":
                if e["phase"] == "windup" and e["st"] <= 0:
                    e["phase"], e["st"] = "active", 0.35
                    self.boss_events.append(("cast", sk, e["pos"].copy(), None))
                elif e["phase"] == "active" and e["st"] <= 0:
                    e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.6

            # ---- CHƯƠNG 3: MA VƯƠNG HƯ KHÔNG ----
            elif sk == "void_slam":
                if e["phase"] == "windup":
                    e["pos"] = np.clip(e["pos"] + to_player * (speed * 0.35) * dt, 30, [WW - 30, WH - 30])
                    if e["st"] <= 0:
                        e["phase"], e["st"] = "active", 0.28
                        blast_r = 225 if rage else 185
                        self.boss_events.append(("cast", sk, e["pos"].copy(), blast_r))
                        if dist < blast_r:
                            self.hurt(dmg * 1.2)
                            self.pos = np.clip(self.pos + to_player * 150, 20, [WW - 20, WH - 20])
                elif e["st"] <= 0:
                    e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.5

            elif sk == "void_spiral":
                if e["phase"] == "windup":
                    if e["st"] <= 0:
                        e["phase"], e["st"] = "active", 1.35
                        self.boss_events.append(("cast", sk, e["pos"].copy(), None))
                else:
                    total_waves = 7 if rage else 5
                    done_waves = int((1.35 - max(e["st"], 0)) / (1.35 / total_waves))
                    while e["pulse_n"] < done_waves:
                        e["pulse_n"] += 1
                        e["spin_a"] += 0.42
                        ways = 6 if rage else 4
                        for k in range(ways):
                            a = e["spin_a"] + k * 6.283 / ways
                            d = np.array([math.cos(a), math.sin(a)])
                            self.shots.append([e["pos"].copy(), d * 265, dmg * 0.85, False, (220, 70, 255), "boss_orb"])
                    if e["st"] <= 0:
                        e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.4

            elif sk == "void_zone":
                if e["phase"] == "windup" and e["st"] <= 0:
                    e["phase"], e["st"] = "active", 0.35
                    self.boss_events.append(("cast", sk, e["pos"].copy(), None))
                elif e["phase"] == "active" and e["st"] <= 0:
                    e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.5

            elif sk == "void_blink":
                if e["phase"] == "windup":
                    if e["st"] <= 0:
                        old_p = e["pos"].copy()
                        e["pos"] = e["target_pos"].copy()
                        e["phase"], e["st"] = "active", 0.3
                        self.boss_events.append(("cast", sk, old_p, e["pos"].copy()))
                        if np.linalg.norm(self.pos - e["pos"]) < 145:
                            self.hurt(dmg * 1.0)
                        for k in range(8 if rage else 6):
                            a = k * 6.283 / (8 if rage else 6)
                            self.shots.append([e["pos"].copy(), np.array([math.cos(a), math.sin(a)]) * 250, dmg * 0.8, False, (255, 80, 160), "boss_orb"])
                elif e["st"] <= 0:
                    e["skill"], e["phase"], e["skill_cd"] = None, "idle", 2.4
            return

        # Di chuyển & đòn đánh cơ bản riêng theo từng Boss khi chờ hồi tuyệt kỹ
        move_mul = (1.65 if boss_id == 0 else 1.25 if boss_id == 1 else 1.35) * (1.35 if rage else 1.0)
        e["pos"] = np.clip(e["pos"] + to_player * speed * move_mul * dt, 30, [WW - 30, WH - 30])
        e["cd"] -= dt
        if e["cd"] <= 0:
            if boss_id == 0:
                self.shots.append([e["pos"].copy(), to_player * 270, dmg * 0.8, False, (255, 120, 45), "ember_orb"])
            elif boss_id == 1:
                self.shots.append([e["pos"].copy(), to_player * 300, dmg * 0.9, False, (120, 225, 255), "slash_arc"])
            else:
                for a in np.linspace(-.6, .6, 5 if rage else 3):
                    c, s = math.cos(a), math.sin(a)
                    d = np.array([to_player[0] * c - to_player[1] * s, to_player[0] * s + to_player[1] * c])
                    self.shots.append([e["pos"].copy(), d * 245, dmg * 0.85, False, (220, 80, 255), "boss_orb"])
            e["cd"] = 2.0 if rage else 2.4
        if dist < r + 16:
            self.hurt(dmg * dt * 1.5)

    def update(self, dt, move):
        if self.state != "play":
            return
        speed = self.speed * (1.25 if "gio" in self.badges else 1) * (1.4 if self.buff["giay"] > 0 else 1)
        self.pos = np.clip(self.pos + np.array(move) * speed * dt, 20, [WW - 20, WH - 20])
        self.shield, self.combo_t = self.shield - dt, self.combo_t - dt
        self.cast_anim = max(0.0, self.cast_anim - dt)
        self.cool = {k: v - dt for k, v in self.cool.items()}
        self.buff = {k: v - dt for k, v in self.buff.items()}
        if "mau" in self.badges:
            self.hp = min(self.max_hp, self.hp + dt)
        self.timer -= dt
        if self.sandbox:                       # phòng tập: bất tử
            self.hp = self.max_hp
            if self.free:
                self.cool = {}
        elif self.left > 0 and self.timer <= 0:
            self.spawn(random.choice(CHAPTERS[self.level][3]))
            self.left, self.timer = self.left - 1, 3.2
            if not self.mob_talked:
                self.mob_talked = True
                self.state, self.page = "mob_talk", 0
                return
        elif self.left == 0 and not self.enemies and not self.boss_out:
            self.spawn("boss")
            self.boss_out = True
            self.state, self.page, self.shots, self.hazards = "boss", 0, [], []
            return
        for e in self.enemies:
            if e.get("dummy"):
                e["frozen"] -= dt
                continue
            if e["frozen"] > 0:
                e["frozen"] -= dt
                continue
            _, speed, dmg, r, _ = KINDS[e["kind"]]
            rage = e["kind"] == "boss" and e["hp"] < e["max"] / 2
            if e["kind"] == "boss":
                self.update_boss(e, dt, rage)
                continue
            v = self.pos - e["pos"]
            dist = max(np.linalg.norm(v), 1)
            v = v / dist
            e["cd"] -= dt
            if e["kind"] == "cung":            # AI: giữ khoảng cách, né ngang
                step = v if dist > 280 else -v if dist < 180 else np.array([-v[1], v[0]])
            else:                              # AI: đuổi theo
                step = v
            e["pos"] = np.clip(e["pos"] + step * speed * dt, 0, [WW, WH])
            if e["kind"] == "cung" and e["cd"] <= 0:
                self.shots.append([e["pos"].copy(), v * 230, dmg, False, (255, 170, 60), "arrow"])
                e["cd"] = 2.2
            if dist < r + 16:
                self.hurt(dmg * dt * 1.5)

        # Cập nhật các vùng nguy hiểm do Boss triệu hồi
        for hz in self.hazards[:]:
            hz["timer"] -= dt
            if hz["timer"] <= 0:
                if np.linalg.norm(self.pos - hz["pos"]) < hz["r"]:
                    self.hurt(hz["dmg"])
                self.boss_events.append(("hazard_boom", hz["kind"], hz["pos"].copy(), hz["r"]))
                self.hazards.remove(hz)

        for s in self.shots[:]:
            s[0] += s[1] * dt
            pos, _, dmg, mine, _, kind = s
            hit = False
            if mine:
                for e in self.enemies:
                    if np.linalg.norm(e["pos"] - pos) < KINDS[e["kind"]][3] + 10:
                        e["hp"] -= dmg
                        hit = True
                        if kind == "fireball":
                            self.boss_events.append(("fire_hit", "fireball", pos.copy(), None))
                        break
            elif np.linalg.norm(self.pos - pos) < (26 if kind == "slash_arc" else 20):
                self.hurt(dmg)
                hit = True
            if hit or not (0 <= pos[0] <= WW and 0 <= pos[1] <= WH):
                self.shots = [x for x in self.shots if x is not s]
        self.ally_t -= dt                      # NPC đồng hành Tinh Linh tự bắn hỗ trợ
        target = self.nearest()
        if target and self.ally_t <= 0:
            v = target["pos"] - self.pos
            self.shots.append([self.pos.copy(), v / max(np.linalg.norm(v), 1) * 350, 6 * self.power, True, (150, 255, 230), "spirit"])
            self.ally_t = 1.5
        for e in self.enemies:
            if e["hp"] <= 0 and not e.get("dummy"):
                self.loot(e)
        self.enemies = [e for e in self.enemies if e["hp"] > 0]
        self.collect(dt)
        if self.hp <= 0:
            self.state = "lose"
        elif self.boss_out and not self.enemies:
            self.hazards.clear()
            if self.level == len(CHAPTERS) - 1:
                self.state, self.page, self.shots = "video_ending", 0, []
            else:
                self.state = "upgrade"

    def spot(self):
        while True:
            p = np.array([random.randint(100, WW - 100), random.randint(100, WH - 100)], float)
            if np.linalg.norm(p - self.pos) > 250:
                return p

    def drop(self, pos, kind):
        self.items.append(dict(kind=kind, pos=np.array(pos, float) + np.random.uniform(-25, 25, 2)))

    def loot(self, e):
        for _ in range(4 if e["kind"] == "boss" else 1):
            roll = random.random()
            kind = "tinhthe" if roll < .45 else "tim" if roll < .6 else random.choice(["sao", "giay", "khien"]) if roll < .72 else None
            if kind or e["kind"] == "boss":
                self.drop(e["pos"], kind or "tim")

    def add_badge(self, key):
        if key in self.badges:
            return False
        self.badges.append(key)
        if key == "mau":
            self.max_hp += 40
            self.hp += 40
        return True

    def collect(self, dt):
        reach = 180 if "kim" in self.badges else 0
        for it in self.items[:]:
            d = np.linalg.norm(it["pos"] - self.pos)
            if d < reach:
                it["pos"] += (self.pos - it["pos"]) / max(d, 1) * 420 * dt
            if d < 30:
                self.items = [x for x in self.items if x is not it]
                kind = it["kind"]
                if kind == "tim":
                    self.hp = min(self.max_hp, self.hp + 25)
                elif kind == "khien":
                    self.shield = 5
                elif kind in ("sao", "giay"):
                    self.buff[kind] = 10
                else:
                    self.crystals += 1
                    if self.crystals % 10 == 0:
                        self.power += .1
                        self.log.append((self.pos - (0, 60), "Cộng hưởng! +0.1 sức mạnh", ITEMS["tinhthe"][0]))
                self.log.append((it["pos"].copy(), ITEMS[kind][1], ITEMS[kind][0]))
        for c in self.chests:
            if not c["open"] and np.linalg.norm(c["pos"] - self.pos) < 40:
                c["open"] = True
                new = [b for b in BADGES if b not in self.badges]
                if new and random.random() < .5:
                    key = random.choice(new)
                    self.add_badge(key)
                    self.log.append((c["pos"] - (0, 40), f"Phù hiệu {BADGES[key][0]}!", BADGES[key][1]))
                else:
                    for kind in ("tinhthe", "tinhthe", "tinhthe", "tim"):
                        self.drop(c["pos"], kind)
                    self.log.append((c["pos"] - (0, 40), "Rương kho báu!", GOLD))

    def dummies(self):
        """Ba bia tập đứng yên, không tấn công."""
        for x in (-250, 0, 250):
            self.spawn("da")
            self.enemies[-1].update(pos=self.pos + (x, -200.0), dummy=True)

    def practice(self, name):
        """Chấm điểm thử thách vẽ hình."""
        if self.sandbox and self.goal:
            self.total += 1
            if name == self.goal:
                self.good += 1
                self.goal = random.choice([n for n in NAMES if n != name])

    def sandbox_key(self, k):
        if k == pygame.K_1: self.dummies()
        elif k == pygame.K_2: self.spawn(random.choice(["linh", "cung", "da"]))
        elif k == pygame.K_3: self.spawn("boss", var=0)   # Chúa Sói Tro
        elif k == pygame.K_4: self.spawn("boss", var=1)   # Hiệp Sĩ Rỗng
        elif k == pygame.K_5: self.spawn("boss", var=2)   # Ma Vương Hư Không
        elif k == pygame.K_x:
            self.enemies, self.shots, self.hazards = [], [], []
            self.dummies()
        elif k == pygame.K_c: self.free = not self.free
        elif k == pygame.K_g:
            self.goal = None if self.goal else random.choice(NAMES)
            self.good = self.total = 0
        elif k == pygame.K_p:
            self.add_badge(random.choice(BADGE_KEYS))
        elif k == pygame.K_i:
            for kind in ITEMS:
                self.drop(self.pos + (80, 0), kind)
        elif k == pygame.K_b: self.__init__(play_intro_video=False)

    def dialog(self):
        if self.state == "intro":
            return INTRO
        if self.state == "mob_talk":
            return MOB_STORY[self.level]
        if self.state == "boss":
            return BOSS_STORY[self.level]
        return ENDING if self.state == "ending" else None

    def key(self, k):
        if self.sandbox:
            return self.sandbox_key(k)
        if self.state == "lobby":
            if k == pygame.K_t:
                self.sandbox, self.state = True, "play"
                self.dummies()
                return
            if k == pygame.K_v:
                self.state = "video_intro"
                return
        pages = self.dialog()
        if pages:
            if k in (pygame.K_SPACE, pygame.K_RETURN):
                self.page += 1
                if k == pygame.K_RETURN or self.page >= len(pages):
                    if self.state == "intro":
                        self.state = "story" if self.badges else "badge"
                    elif self.state == "ending":
                        self.state = "win"
                    else:
                        self.state = "play"
                    self.page = 0
        elif self.state == "badge" and pygame.K_1 <= k <= pygame.K_5:
            self.add_badge(BADGE_KEYS[k - pygame.K_1])
            self.state = "story"
        elif k == pygame.K_SPACE and self.state == "lobby":
            self.state = "intro"
        elif k == pygame.K_SPACE and self.state == "story":
            self.state = "play"
        elif k == pygame.K_SPACE and self.state == "lose":
            self.reset()
            self.state = "play"
        elif k == pygame.K_SPACE and self.state == "win":
            self.__init__(play_intro_video=False)
        elif self.state == "upgrade" and k in (pygame.K_1, pygame.K_2, pygame.K_3):
            if k == pygame.K_1: self.power += .3
            if k == pygame.K_2: self.max_hp += 40
            if k == pygame.K_3: self.speed += 50
            self.level += 1
            self.reset()
            self.state = "story"

# ---------------- TÌM FILE ẢNH / NHẠC / VIDEO / TIẾNG CHIÊU / TIẾNG BOSS ----------------
AUDIO_EXT = (".wav", ".ogg", ".mp3", ".flac", ".mp4")
AUDIO_PRIORITY = {".wav": 0, ".ogg": 1, ".mp3": 2, ".flac": 3, ".mp4": 4}
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
FOLDER = os.path.dirname(os.path.abspath(__file__))

def norm_name(s):
    """'Left Alone' / 'left_alone' / 'LEFT-ALONE' -> 'leftalone'."""
    return "".join(ch for ch in s.lower() if ch.isalnum())

def find_asset(key, exts):
    """Tìm file trong thư mục game, ưu tiên file âm thanh thuần (.wav/.ogg/.mp3) hơn .mp4."""
    found = []
    for f in os.listdir(FOLDER):
        stem, ext = os.path.splitext(f)
        ext_l = ext.lower()
        n = norm_name(stem)
        if ext_l in exts and key in n:
            found.append((n != key, AUDIO_PRIORITY.get(ext_l, 9), f))
    return os.path.join(FOLDER, min(found)[2]) if found else None

def find_ffmpeg():
    """Tìm ffmpeg từ imageio_ffmpeg hoặc PATH hệ thống."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")

def extract_wav_from_mp4(path, start_s=0.0, end_s=None):
    """Trích âm thanh từ MP4 sang PCM/WAV qua ffmpeg hoặc moviepy."""
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
        if start_s > 0:
            cmd += ["-ss", str(start_s)]
        cmd += ["-i", path]
        if end_s is not None:
            cmd += ["-t", str(max(0.05, end_s - start_s))]
        cmd += ["-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", "pipe:1"]
        raw = subprocess.check_output(cmd)
        if raw:
            arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
            return pygame.sndarray.make_sound(np.ascontiguousarray(arr))
    try:
        from moviepy.editor import VideoFileClip
    except ImportError:
        from moviepy import VideoFileClip
    clip = VideoFileClip(path)
    try:
        if clip.audio is None:
            return None
        sub = clip.audio.subclipped(start_s, end_s) if hasattr(clip.audio, "subclipped") else clip.audio.subclip(start_s, end_s)
        tmp = os.path.join(tempfile.gettempdir(), f"pscc_{norm_name(os.path.basename(path))}_{int(start_s*10)}.wav")
        sub.write_audiofile(tmp, fps=44100, nbytes=2, buffersize=2000, logger=None)
        return pygame.mixer.Sound(tmp)
    finally:
        clip.close()

def load_sound_clip(path, start_s=0.0, end_s=None):
    """Đọc âm thanh từ mp3/wav/ogg hoặc trích từ mp4."""
    if not path or not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mp4":
        stem = os.path.splitext(path)[0]
        for aext in (".wav", ".ogg", ".mp3"):
            if os.path.exists(stem + aext):
                path, ext = stem + aext, aext
                break
    if ext == ".mp4":
        try:
            snd = extract_wav_from_mp4(path, start_s, end_s)
            if snd:
                return snd
        except Exception:
            pass
        print(f"Lưu ý: Không giải mã được audio từ {os.path.basename(path)}.")
        return None
    try:
        snd = pygame.mixer.Sound(path)
        if start_s > 0 or end_s is not None:
            rate = pygame.mixer.get_init()[0]
            arr = pygame.sndarray.array(snd)
            i0 = int(start_s * rate)
            i1 = int(end_s * rate) if end_s is not None else len(arr)
            return pygame.sndarray.make_sound(np.ascontiguousarray(arr[i0:i1]))
        return snd
    except pygame.error as err:
        print(f"Không đọc được âm thanh {os.path.basename(path)}: {err}")
        return None

class VideoPlayer:
    """Phát video MP4 đầy màn hình (phủ kín 960x640) kèm tiếng gốc (ưu tiên MP3)."""
    def __init__(self, music):
        self.music = music
        self.paths = {
            "video_intro": find_asset("introgioithieu", VIDEO_EXT),
            "video_ending": find_asset("doanket", VIDEO_EXT),
        }
        self.audio_paths = {
            "video_intro": find_asset("introgioithieu", AUDIO_EXT),
            "video_ending": find_asset("doanket", AUDIO_EXT),
        }
        self.sounds = {}
        if music.ok:
            for key, ap in self.audio_paths.items():
                if ap:
                    self.sounds[key] = load_sound_clip(ap)
        self.cap = None
        self.sound = None
        self.channel = None
        self.using_music_stream = False
        self.surf = None
        self.fps = 30.0
        self.frame_idx = -1
        self.start_t = 0.0
        self.active_state = None
        try:
            import cv2
            self.cv2 = cv2
        except ImportError:
            self.cv2 = None

    def has_video(self, state):
        p = self.paths.get(state)
        return bool(self.cv2 and p and os.path.exists(p))

    def start(self, state):
        self.stop()
        path = self.paths.get(state)
        if not self.has_video(state):
            return False
        cap = self.cv2.VideoCapture(path)
        if not cap.isOpened():
            return False
        self.cap = cap
        fps = cap.get(self.cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 30.0
        self.frame_idx = -1
        self.start_t = time.perf_counter()
        self.active_state = state
        if self.music.ok:
            self.sound = self.sounds.get(state)
            if self.sound:
                self.sound.set_volume(0 if self.music.muted else .95)
                self.channel = self.sound.play()
            else:
                ap = self.audio_paths.get(state)
                if ap and os.path.splitext(ap)[1].lower() in (".mp3", ".ogg", ".wav", ".flac"):
                    try:
                        pygame.mixer.music.load(ap)
                        pygame.mixer.music.set_volume(0 if self.music.muted else .95)
                        pygame.mixer.music.play()
                        self.using_music_stream = True
                    except pygame.error:
                        pass
        return True

    def stop(self):
        if self.channel:
            self.channel.stop()
            self.channel = None
        if self.using_music_stream:
            pygame.mixer.music.stop()
            self.using_music_stream = False
        self.sound = None
        if self.cap:
            self.cap.release()
            self.cap = None
        self.surf = None
        self.active_state = None

    def update(self):
        if not self.cap:
            return False
        vol = 0 if self.music.muted else .95
        if self.sound and self.music.ok:
            self.sound.set_volume(vol)
        elif self.using_music_stream and self.music.ok:
            pygame.mixer.music.set_volume(vol)
        target = int((time.perf_counter() - self.start_t) * self.fps)
        while self.frame_idx < target:
            ok, frame = self.cap.read()
            if not ok:
                self.stop()
                return False
            self.frame_idx += 1
            if self.frame_idx == target:
                rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
                vh, vw = rgb.shape[:2]
                # Phóng to phủ kín toàn màn hình W x H (không để viền đen)
                k = max(W / vw, H / vh)
                nw, nh = max(W, math.ceil(vw * k)), max(H, math.ceil(vh * k))
                resized = self.cv2.resize(rgb, (nw, nh), interpolation=self.cv2.INTER_LINEAR)
                x0, y0 = (nw - W) // 2, (nh - H) // 2
                cropped = resized[y0:y0 + H, x0:x0 + W]
                self.surf = pygame.surfarray.make_surface(cropped.swapaxes(0, 1))
        return True

    def draw(self, screen, font):
        if self.surf:
            screen.blit(self.surf, (0, 0))
        else:
            screen.fill((0, 0, 0))
        tip = "SPACE / ENTER: Bỏ qua video   |   M: Tắt/bật tiếng"
        ts = font.render(tip, True, (235, 235, 245))
        bg = pygame.Surface((ts.get_width() + 24, ts.get_height() + 10), pygame.SRCALPHA)
        bg.fill((0, 0, 0, 150))
        bx = W // 2 - bg.get_width() // 2
        screen.blit(bg, (bx, H - 42))
        screen.blit(ts, (bx + 12, H - 37))

def synth_spell_sfx(name):
    """Tự tổng hợp tiếng chiêu (dự phòng khi không có file hoặc không có ffmpeg)."""
    rate, _, ch = pygame.mixer.get_init()
    dur = {"ngang": .35, "doc": .75, "V": .55, "mu ^": .40,
           "O": .60, "Z": .45, "L": .65, "tam giac": 1.1}[name]
    t = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(sum(map(ord, name)))
    noise = rng.uniform(-1, 1, len(t))
    if name == "ngang":        # Cầu lửa: tiếng vút + nổ lửa trầm
        f = 520 * np.exp(-t * 6) + 90
        w = np.sin(6.283 * np.cumsum(f) / rate) * np.exp(-t * 7) * .6 + noise * np.exp(-t * 10) * .5
    elif name == "doc":        # Thiên thạch: rít từ cao xuống + nổ chấn động
        f = 950 * np.exp(-t * 3.5) + 55
        boom = np.sin(6.283 * 55 * t) * np.exp(-np.maximum(t - .28, 0) * 6) * (t > .25)
        w = np.sin(6.283 * np.cumsum(f) / rate) * np.exp(-t * 4) * .45 + boom * .8 + noise * np.exp(-t * 5) * .45
    elif name == "V":          # Đóng băng: tiếng pha lê vỡ lanh canh
        w = noise * np.exp(-t * 14) * .5
        for freq in (1480, 2190, 2960, 3720):
            w += np.sin(6.283 * freq * t) * np.exp(-t * 9) * .22
    elif name == "mu ^":       # Sóng đẩy: luồng gió xoáy bùng ra
        mod = .5 + .5 * np.sin(6.283 * 9 * t)
        w = (noise * mod * .7 + np.sin(6.283 * (180 - 110 * t / dur) * t) * .4) * np.exp(-t * 5)
    elif name == "O":          # Khiên: tiếng ngân năng lượng thần thánh
        w = sum(np.sin(6.283 * f * t) * np.exp(-t * 4) for f in (330, 495, 660, 990)) * .22
    elif name == "Z":          # Sét: tiếng phóng điện giật đanh
        crackle = np.sign(noise) * (np.abs(noise) > .75)
        w = (crackle * .7 + np.sin(6.283 * (1200 * np.exp(-t * 12) + 80) * t) * .5) * np.exp(-t * 7)
    elif name == "L":          # Hồi máu: hợp âm chuông sáng bay lên
        notes = [523.25, 659.25, 783.99, 1046.5]
        w = np.zeros_like(t)
        for i, f in enumerate(notes):
            delay = i * .09
            env = np.where(t >= delay, np.exp(-(t - delay) * 5), 0.0)
            w += np.sin(6.283 * f * (t - delay)) * env * .28
    else:                      # Bão phép: hợp âm cuồng nộ + sấm nổ liên hoàn
        f = 110 + 180 * (t / dur)
        w = (np.sin(6.283 * f * t) + .5 * np.sin(6.283 * f * 1.5 * t)) * np.sin(3.1415 * t / dur) * .5
        w += noise * np.exp(-t * 2.2) * .55
    data = (np.clip(w, -1, 1) * 18000).astype(np.int16)
    if ch > 1:
        data = np.repeat(data[:, None], ch, axis=1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(data))

def synth_boss_sfx(kind):
    """Tự tổng hợp tiếng gầm/cười trầm hùng của Boss (dự phòng khi không có file âm thanh)."""
    rate, _, ch = pygame.mixer.get_init()
    dur = 2.4 if kind == "voice" else 1.8
    t = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(99 if kind == "voice" else 77)
    noise = rng.uniform(-1, 1, len(t))
    if kind == "voice":
        syllables = np.maximum(0, np.sin(6.283 * 2.2 * t)) ** 0.7
        f = 78 - 18 * (t / dur) + 12 * np.sin(6.283 * 3.1 * t)
        voice = (np.sin(6.283 * np.cumsum(f) / rate)
                 + .65 * np.sin(6.283 * np.cumsum(f * 1.5) / rate)
                 + .35 * np.sin(6.283 * np.cumsum(f * 2.0) / rate)
                 + noise * .18)
        w = voice * syllables * np.sin(3.1415 * t / dur)
    else:
        pulses = np.maximum(0, np.sin(6.283 * 4.2 * t)) ** 1.6
        f = 125 - 38 * (t / dur) + 10 * pulses
        laugh = (np.sin(6.283 * np.cumsum(f) / rate)
                 + .55 * np.sin(6.283 * np.cumsum(f * 1.5) / rate)
                 + noise * .22)
        w = laugh * pulses * np.exp(-t * .55)
    data = (np.clip(w, -1, 1) * 22000).astype(np.int16)
    if ch > 1:
        data = np.repeat(data[:, None], ch, axis=1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(data))

class SpellSFX:
    """Quản lý tiếng chiêu: ưu tiên file riêng / cắt từ hieuungchieu.mp4, thiếu thì tự tổng hợp."""
    OWN_FILES = {
        "ngang": "caulua",     # Cầu lửa (caulua.mp4)
        "V":     "bang",       # Đóng băng (bang.mp4)
        "O":     "khien",      # Khiên (khien.mp4)
        "tam giac": "songphep" # Bão phép (songphep.mp4)
    }
    MASTER_CUTS = {
        "doc":  (8.4, 10.3),   # Thiên thạch -> EARTH
        "mu ^": (10.3, 12.1),  # Sóng đẩy    -> WIND
        "Z":    (6.7, 8.4),    # Sét         -> LIGHTNING
        "L":    (20.6, 23.6),  # Hồi máu     -> HEALING
    }
    VOL = .75

    def __init__(self, music):
        self.music = music
        self.sounds = {}
        if not music.ok:
            return
        master = find_asset("hieuungchieu", AUDIO_EXT)
        for name in NAMES:
            snd = None
            if name in self.OWN_FILES:
                p = find_asset(self.OWN_FILES[name], AUDIO_EXT)
                snd = load_sound_clip(p)
            if snd is None and master and name in self.MASTER_CUTS:
                s0, s1 = self.MASTER_CUTS[name]
                snd = load_sound_clip(master, s0, s1)
            if snd is None:
                snd = synth_spell_sfx(name)
            self.sounds[name] = snd

    def play(self, name):
        if not self.music.ok or self.music.muted:
            return
        snd = self.sounds.get(name)
        if snd:
            snd.set_volume(self.VOL)
            snd.play()

class BossSFX:
    """Quản lý tiếng nói và tiếng cười của Boss (ưu tiên MP3, kênh riêng tự ngắt khi chuyển cảnh)."""
    VOL = 1.0

    def __init__(self, music):
        self.music = music
        self.sounds = {}
        self.channel = None
        self.prev_state = None
        self.raged = set()
        if not music.ok:
            return
        for key, asset_key in (("voice", "tiengnoicuaboss"), ("laugh", "tiengcuoi")):
            p = find_asset(asset_key, AUDIO_EXT)
            snd = load_sound_clip(p)
            if snd is None:
                snd = synth_boss_sfx(key)
            self.sounds[key] = snd

    def stop(self):
        if self.channel:
            self.channel.stop()
            self.channel = None

    def play(self, key):
        if not self.music.ok or self.music.muted:
            return
        snd = self.sounds.get(key)
        if snd:
            self.stop()
            snd.set_volume(self.VOL)
            self.channel = snd.play()

    def update(self, game):
        if game.state == "lobby":
            self.raged.clear()
            self.stop()
        if game.state != self.prev_state:
            if game.state == "boss":
                self.play("voice")                    # Boss vừa xuất hiện & mở thoại
            elif self.prev_state == "boss" and game.state == "play":
                self.play("laugh")                    # Ngắt lời thoại, bật tiếng cười khi vào trận
            elif game.state in ("upgrade", "video_ending", "lose"):
                self.stop()
            self.prev_state = game.state
        if game.state == "play":
            for e in game.enemies:
                if e["kind"] == "boss" and e["hp"] < e["max"] / 2 and id(e) not in self.raged:
                    self.raged.add(id(e))
                    self.play("laugh")                # Boss cười khi hóa cuồng nộ (< 50% máu)

def extract_sprites(path, tol=25, min_area=1500):
    """Tự động tách các nhân vật khỏi ảnh nền đồng màu (boss.png / quaithuong.png) thành list Surface trong suốt."""
    if not path or not os.path.exists(path):
        return []
    try:
        surf = pygame.image.load(path).convert_alpha()
        w, h = surf.get_size()
        rgb = pygame.surfarray.array3d(surf).astype(np.int16)      # (w, h, 3)
        al = pygame.surfarray.array_alpha(surf)                     # (w, h)
        border = np.concatenate([rgb[:, 0], rgb[:, -1], rgb[0, :], rgb[-1, :]], axis=0)
        bg = np.median(border, axis=0)
        dist = np.abs(rgb - bg).max(axis=2)
        fg = (dist > tol) & (al > 128)
        vis = np.zeros((w, h), dtype=bool)
        stack = []
        for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if not fg[sx, sy]:
                vis[sx, sy] = True
                stack.append((sx, sy))
        while stack:
            cx, cy = stack.pop()
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if 0 <= nx < w and 0 <= ny < h and not vis[nx, ny] and not fg[nx, ny]:
                    vis[nx, ny] = True
                    stack.append((nx, ny))
        solid = ~vis
        pad = 6
        dil = np.zeros_like(solid)
        for dx in range(-pad, pad + 1):
            for dy in range(-pad, pad + 1):
                if dx * dx + dy * dy <= pad * pad:
                    x0, x1 = max(0, dx), min(w, w + dx)
                    y0, y1 = max(0, dy), min(h, h + dy)
                    dil[x0:x1, y0:y1] |= solid[x0 - dx:x1 - dx, y0 - dy:y1 - dy]
        seen = np.zeros_like(dil)
        out = []
        for x in range(w):
            for y in range(h):
                if dil[x, y] and not seen[x, y]:
                    st = [(x, y)]
                    seen[x, y] = True
                    minx = maxx = x
                    miny = maxy = y
                    area = 0
                    while st:
                        px, py = st.pop()
                        if solid[px, py]:
                            area += 1
                            if px < minx: minx = px
                            if px > maxx: maxx = px
                            if py < miny: miny = py
                            if py > maxy: maxy = py
                        for nx, ny in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)):
                            if 0 <= nx < w and 0 <= ny < h and dil[nx, ny] and not seen[nx, ny]:
                                seen[nx, ny] = True
                                st.append((nx, ny))
                    if area >= min_area:
                        x0, y0 = max(0, minx - 2), max(0, miny - 2)
                        x1, y1 = min(w, maxx + 3), min(h, maxy + 3)
                        sub = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
                        s_rgb = pygame.surfarray.pixels3d(sub)
                        s_al = pygame.surfarray.pixels_alpha(sub)
                        s_rgb[:] = rgb[x0:x1, y0:y1]
                        s_al[:] = np.where(solid[x0:x1, y0:y1], 255, 0)
                        del s_rgb, s_al
                        out.append((area, x0, y0, sub))
        return out
    except Exception as err:
        print(f"Không tách được sprite từ {os.path.basename(path)}: {err}")
        return []

# ---------------- ĐỒ HỌA, ANIMATION, THÔNG SỐ ----------------
WHITE, GOLD = (255, 255, 255), (255, 220, 100)

def load_bg(name, fallback):
    """Tải ảnh cạnh file game; ảnh dọc tự xoay ngang, cắt vừa khung."""
    path = find_asset(name, IMAGE_EXT)
    if not path:
        print(f"Không thấy ảnh '{name}', dùng nền mặc định.")
        return fallback
    try:
        img = pygame.image.load(path).convert()      # convert: tránh lỗi palette/alpha
        if img.get_height() > img.get_width():
            img = pygame.transform.rotate(img, -90)
        k = max(W / img.get_width(), H / img.get_height())
        img = pygame.transform.smoothscale(img, (math.ceil(img.get_width() * k), math.ceil(img.get_height() * k)))
        out = pygame.Surface((W, H))
        out.blit(img, img.get_rect(center=(W // 2, H // 2)))
        out.fill((150, 150, 150), special_flags=pygame.BLEND_MULT)   # làm tối để dễ nhìn
        return out
    except (pygame.error, ValueError) as err:
        print(f"Không đọc được ảnh {os.path.basename(path)}: {err}")
        return fallback

def make_music(bpm, notes, drum):
    """Tự tổng hợp một đoạn nhạc lặp (chỉ dùng khi thiếu file nhạc)."""
    rate, channels = pygame.mixer.get_init()[0], pygame.mixer.get_init()[2]
    n = int(rate * 60 / bpm / 2)
    t = np.arange(n) / rate
    env = np.minimum(1, t * 60) * np.linspace(1, 0, n)
    out = []
    for i, note in enumerate(notes):
        f = 220 * 2 ** (note / 12)
        wave = (np.sin(6.283 * f * t) + .5 * np.sin(6.283 * f / 2 * t)) * env * .5
        if drum and i % drum == 0:
            wave += np.sin(6.283 * 70 * t * np.exp(-t * 6)) * np.exp(-t * 18) * .8
        out.append(wave)
    data = (np.clip(np.concatenate(out), -1, 1) * 9000).astype(np.int16)
    if channels > 1:
        data = np.repeat(data[:, None], channels, axis=1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(data))

class Music:
    """left alone: sảnh + đánh thường | glory: đánh boss."""
    SYNTH = {"man": (120, [0, 3, 7, 3, 5, 8, 12, 8, -2, 2, 5, 2, 3, 7, 10, 7], 4),
             "boss": (170, [-12, -12, -11, -12, -6, -12, -5, -6, -12, -12, -11, -12, 0, -1, -5, -6], 2)}
    KEYS = {"man": "leftalone", "boss": "glory"}
    VOL = .42

    def __init__(self):
        self.current, self.muted, self.ok = None, False, True
        self.files, self.synth, self.playing = {}, {}, None
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2)
        except pygame.error as err:
            print("Không bật được âm thanh:", err)
            self.ok = False
            return
        for name, key in self.KEYS.items():
            path = find_asset(key, (".ogg", ".mp3", ".wav", ".flac"))
            if path:
                self.files[name] = path
            else:
                print(f"Không thấy nhạc '{key}' trong thư mục game, dùng nhạc tự tổng hợp.")

    def volume(self):
        return 0 if self.muted else self.VOL

    def stop(self):
        if not self.ok or self.current is None:
            return
        self.current = None
        pygame.mixer.music.stop()
        if self.playing:
            self.playing.stop()
            self.playing = None

    def update(self, game):
        if not self.ok:
            return
        if game.state in ("video_intro", "video_ending"):
            self.stop()
            return
        boss = game.state == "boss" or (game.state == "play" and game.boss_out)
        name = "boss" if boss else "man"
        if name == self.current:
            return
        self.current = name
        pygame.mixer.music.stop()
        if self.playing:
            self.playing.stop()
        self.playing = None
        if name in self.files:
            try:
                pygame.mixer.music.load(self.files[name])
                pygame.mixer.music.set_volume(self.volume())
                pygame.mixer.music.play(-1, fade_ms=500)
                return
            except pygame.error as err:
                print(f"Không phát được {os.path.basename(self.files[name])}: {err}")
        try:                                           # dự phòng: nhạc tổng hợp
            if name not in self.synth:
                self.synth[name] = make_music(*self.SYNTH[name])
            self.playing = self.synth[name]
            self.playing.set_volume(self.volume())
            self.playing.play(loops=-1, fade_ms=500)
        except pygame.error as err:
            print("Không tạo được nhạc dự phòng:", err)

    def toggle(self):
        self.muted = not self.muted
        if self.ok:
            pygame.mixer.music.set_volume(self.volume())
            if self.playing:
                self.playing.set_volume(self.volume())

class View:
    def __init__(self, screen):
        self.screen, self.world = screen, pygame.Surface((WW, WH))
        self.font = pygame.font.SysFont("segoeui,arial,dejavusans", 17)
        self.big = pygame.font.SysFont("segoeui,arial,dejavusans", 28, bold=True)
        self.t = self.shake = self.dealt = self.score = self.ms = 0
        self.kills = self.casts = self.tries = 0
        self.hp, self.show, self.name = 100, True, "-"
        self.parts, self.texts, self.bolts, self.meteors, self.prev, self.glows = [], [], [], [], {}, {}
        self.ghosts, self.pillars, self.runes, self.rings = [], [], [], []
        self.stars = [[random.randrange(WW), random.randrange(WH), random.uniform(8, 35)] for _ in range(150)]
        self.backs = []
        for chapter in CHAPTERS:
            back = pygame.Surface((W, H))
            for y in range(H):
                k = .45 + 1.1 * y / H
                pygame.draw.line(back, [min(255, int(c * k)) for c in chapter[1]], (0, y), (W, y))
            self.backs.append(back)
        self.lobby = load_bg("sanh1", self.backs[0])
        self.backs = [load_bg(f"anh{i + 2}", b) for i, b in enumerate(self.backs)]
        self.storm, self.origin = 0, (0, 0)
        self.lobby_t, self.sparks, self.cam = 0, [], np.zeros(2)
        self.replay_btn = pygame.Rect(W // 2 - 145, 435, 290, 36)
        self.backs = [self.props(i, pygame.transform.smoothscale(b, (WW, WH))) for i, b in enumerate(self.backs)]

    def text(self, value, x, y, color=WHITE, big=False, center=False, surf=None):
        font, surf = self.big if big else self.font, surf or self.screen
        if center:
            x -= font.size(value)[0] / 2
        surf.blit(font.render(value, True, (0, 0, 0)), (x + 1, y + 2))
        surf.blit(font.render(value, True, color), (x, y))

    def glow(self, pos, color, r):
        r = int(r)
        if r <= 0:
            return
        if (color, r) not in self.glows:
            g = pygame.Surface((r * 2, r * 2))
            for i in range(r, 0, -2):
                pygame.draw.circle(g, [int(c * (1 - i / r) * .6) for c in color], (r, r), i)
            self.glows[color, r] = g
        self.world.blit(self.glows[color, r], (pos[0] - r, pos[1] - r), special_flags=pygame.BLEND_ADD)

    def burst(self, pos, color, n=20, speed=200):
        for _ in range(n):
            a, v = random.uniform(0, 6.28), random.uniform(.2, 1) * speed
            self.parts.append([np.array(pos, float), np.array([math.cos(a), math.sin(a)]) * v, random.uniform(.3, .9), color])

    def record(self, name, score, ms):
        self.name, self.score, self.ms = name or "không rõ", score, ms
        self.tries += 1

    def cast(self, name, game):
        if game.cool.get(name, 0) > 0:
            return
        self.casts += 1
        color = SPELLS[name][2]
        self.burst(game.pos, color, 38, 230)
        self.runes.append([game.pos.copy(), 0.0, 0.75, color, 58 if name != "tam giac" else 95, 6])
        self.ghosts.append([game.pos.copy(), 0.0, 0.35, color, 34])
        target = game.nearest()
        if name == "ngang":
            self.rings.append([game.pos.copy(), 0, color, .35, 75])
        elif name == "Z":
            self.bolts += [[e["pos"].copy(), .38] for e in game.enemies]
            for e in game.enemies:
                self.runes.append([e["pos"].copy(), 0.0, 0.5, color, 46, 4])
        elif name == "doc" and target:
            self.meteors.append([target["pos"].copy(), .42])
            self.runes.append([target["pos"].copy(), 0.0, 0.5, (255, 90, 50), 130, 8])
        elif name in ("V", "tam giac"):
            for e in game.enemies:
                self.burst(e["pos"], color, 22, 140)
        if name == "tam giac":
            self.storm, self.origin = 1.4, game.pos.copy()
        elif name == "L":
            self.texts.append([game.pos - (0, 40), "+HP", color, 1.0])
            self.pillars.append([game.pos.copy(), 0.0, 0.85, color, 34])

    def story(self, game):
        pages = game.dialog()
        key = (game.state, game.level, game.page)
        if key != getattr(self, "page_key", None):
            self.page_key, self.page_time = key, self.t
        speaker, line = pages[game.page]
        shown = line[:int((self.t - self.page_time) * 45)]      # hiệu ứng gõ chữ
        self.panel((60, 320, W - 120, 220))
        pygame.draw.rect(self.screen, GOLD, (60, 320, W - 120, 220), 2, border_radius=8)
        if game.state == "boss":
            warn = (255, 70, 70) if int(self.t * 3) % 2 else GOLD
            self.text(f"BOSS XUẤT HIỆN: {CHAPTERS[game.level][4]}", W / 2, 250, warn, big=True, center=True)
        elif game.state == "mob_talk":
            self.text("CHẠM TRÁN QUÁI VẬT", W / 2, 255, (255, 160, 90), big=True, center=True)
        elif game.state == "ending":
            self.text("HỒI SINH LÕI THẾ GIỚI", W / 2, 250, (140, 255, 220), big=True, center=True)
        self.text(speaker, 85, 334, GOLD, big=True)
        row, y = "", 385
        for word in shown.split():
            if self.font.size(row + word)[0] > W - 180:
                self.text(row, 85, y)
                row, y = "", y + 28
            row += word + " "
        self.text(row, 85, y)
        self.text(f"{game.page + 1}/{len(pages)}   SPACE: tiếp tục   ENTER: bỏ qua", W / 2, 508, (170, 170, 200), center=True)

    def mage(self, game, moving):
        x, y = game.pos
        y += math.sin(self.t * (12 if moving else 3)) * 3
        w, d = self.world, pygame.draw
        self.glow((x, y), (60, 80, 200), 55)
        d.ellipse(w, (10, 10, 18), (x - 18, game.pos[1] + 17, 36, 10))
        d.polygon(w, (65, 75, 200), [(x, y - 12), (x - 18, y + 22), (x + 18, y + 22)])
        d.circle(w, (240, 200, 170), (x, y - 13), 9)
        d.polygon(w, (110, 70, 210), [(x - 18, y - 17), (x + 18, y - 17), (x + 5, y - 44)])
        d.line(w, (150, 100, 60), (x + 20, y - 22), (x + 20, y + 22), 4)
        self.glow((x + 20, y - 24), (100, 255, 230), 18)
        d.circle(w, (200, 255, 240), (x + 20, y - 24), 5)
        if moving:
            self.parts.append([np.array([x, y + 20]), np.array([random.uniform(-30, 30), 20.]), .4, (130, 150, 255)])
        if game.shield > 0:
            self.glow((x, y), (50, 120, 255), 60)
            for i in range(6):
                a = self.t * 3 + i * 1.047
                d.circle(w, (150, 200, 255), (x + 38 * math.cos(a), y + 38 * math.sin(a)), 5)
            d.circle(w, (90, 160, 255), (x, y), 38, 2)

    def enemy(self, e, game):
        w, d, kind = self.world, pygame.draw, e["kind"]
        r, color = KINDS[kind][3:]
        x, y = e["pos"]
        frozen = e["frozen"] > 0
        if frozen:
            color = (150, 220, 255)
        else:
            y += math.sin(self.t * 6 + id(e) % 7) * 3
        if kind == "boss":
            self.glow((x, y), (150, 30, 180), int(r * 2 + 6 * math.sin(self.t * 4)))
            for side in (-1, 1):
                d.polygon(w, (230, 220, 200), [(x + side * 12, y - 32), (x + side * 46, y - 62), (x + side * 34, y - 18)])
        sides, spin = {"linh": (14, 0), "cung": (4, 0), "da": (6, 0), "boss": (16, self.t)}[kind]
        pts = []
        for i in range(sides):
            a = i * 6.283 / sides + spin
            k = r * (1.2 if kind in ("linh", "boss") and i % 2 else 1)
            pts.append((x + k * math.cos(a), y + k * math.sin(a)))
        d.polygon(w, color, pts)
        d.polygon(w, (25, 15, 30), pts, 3)
        look = game.pos - e["pos"]
        look = look / max(np.linalg.norm(look), 1) * 2
        for side in (-1, 1):
            eye = (x + side * r * .35, y - r * .15)
            d.circle(w, WHITE, eye, max(4, r // 5))
            d.circle(w, (180, 0, 0), (eye[0] + look[0], eye[1] + look[1]), max(2, r // 10))
        d.rect(w, (40, 0, 0), (x - r, y - r - 12, 2 * r, 5))
        d.rect(w, (255, 70, 70), (x - r, y - r - 12, 2 * r * max(e["hp"], 0) / e["max"], 5))

    def track(self, game):
        now = {id(e): (e, e["hp"]) for e in game.enemies}
        for key, (e, old) in self.prev.items():
            lost = old - e["hp"]
            if lost > 0:
                self.dealt += lost
                self.texts.append([e["pos"] - (0, 20), f"-{lost:.0f}", GOLD, .8])
                self.burst(e["pos"], GOLD, 6, 100)
            if key not in now and e["hp"] <= 0:
                self.kills += 1
                self.burst(e["pos"], KINDS[e["kind"]][4], 50, 260)
        self.prev = now
        if game.hp < self.hp - .1:
            self.shake = .2
        self.hp = game.hp

    def bar(self, x, y, width, ratio, color, label):
        pygame.draw.rect(self.screen, (20, 20, 30), (x, y, width, 22), border_radius=8)
        pygame.draw.rect(self.screen, color, (x, y, width * min(max(ratio, 0), 1), 22), border_radius=8)
        pygame.draw.rect(self.screen, WHITE, (x, y, width, 22), 1, border_radius=8)
        self.text(label, x + width / 2, y - 1, center=True)

    def panel(self, rect):
        g = pygame.Surface(rect[2:], pygame.SRCALPHA)
        g.fill((8, 8, 20, 180))
        self.screen.blit(g, rect[:2])

    def props(self, level, surf):
        """Vẽ sẵn cây, cột đá, tinh thể rải khắp bản đồ."""
        rnd, d = random.Random(level), pygame.draw
        for _ in range(70):
            x, y, s = rnd.randrange(WW), rnd.randrange(WH), rnd.randint(14, 34)
            if level == 0:
                d.rect(surf, (60, 40, 30), (x - 3, y, 6, s))
                d.polygon(surf, (30 + rnd.randint(0, 30), 80, 50), [(x, y - 2 * s), (x - s, y + 4), (x + s, y + 4)])
            elif level == 1:
                d.rect(surf, (90, 85, 110), (x - s // 2, y - s, s, 2 * s))
                d.rect(surf, (60, 55, 80), (x - s // 2, y - s, s, 6))
            else:
                d.polygon(surf, (150, 40, 90), [(x, y - 2 * s), (x - s // 2, y), (x + s // 2, y)])
                d.polygon(surf, (90, 20, 60), [(x, y - 2 * s), (x, y), (x + s // 2, y)])
        d.rect(surf, WHITE, (0, 0, WW, WH), 6)
        return surf

    def objects(self, game):
        """Rương và vật phẩm trên bản đồ."""
        w, d = self.world, pygame.draw
        for c in game.chests:
            x, y = c["pos"]
            if not c["open"]:
                self.glow((x, y), (255, 200, 80), 50)
            d.rect(w, (70, 50, 30) if c["open"] else (110, 70, 35), (x - 20, y - 12, 40, 26), border_radius=4)
            d.rect(w, (230, 180, 60), (x - 20, y - 12 - (8 if c["open"] else 0), 40, 8))
            if not c["open"]:
                d.circle(w, (255, 230, 120), (x, y + 2), 4)
        for it in game.items:
            kind, color = it["kind"], ITEMS[it["kind"]][0]
            x, y = it["pos"][0], it["pos"][1] + math.sin(self.t * 4 + it["pos"][0]) * 4
            self.glow((x, y), color, 26)
            if kind == "tinhthe":
                d.polygon(w, color, [(x, y - 11), (x + 8, y), (x, y + 11), (x - 8, y)])
            elif kind == "tim":
                d.circle(w, color, (x - 5, y - 3), 6)
                d.circle(w, color, (x + 5, y - 3), 6)
                d.polygon(w, color, [(x - 11, y), (x + 11, y), (x, y + 12)])
            elif kind == "sao":
                d.polygon(w, color, [(x + (12 if i % 2 == 0 else 5) * math.sin(i * .628), y - (12 if i % 2 == 0 else 5) * math.cos(i * .628)) for i in range(10)])
            elif kind == "giay":
                d.lines(w, color, False, [(x - 9, y - 8), (x, y), (x - 9, y + 8)], 4)
                d.lines(w, color, False, [(x + 1, y - 8), (x + 10, y), (x + 1, y + 8)], 4)
            else:
                d.circle(w, color, (x, y), 11, 3)

    def minimap(self, game):
        x0, y0, mw, mh = W - 170, 440, 160, 107
        self.panel((x0, y0, mw, mh))
        sx, sy = mw / WW, mh / WH
        for c in game.chests:
            if not c["open"]:
                pygame.draw.rect(self.screen, GOLD, (x0 + c["pos"][0] * sx - 2, y0 + c["pos"][1] * sy - 2, 5, 5))
        for e in game.enemies:
            pygame.draw.circle(self.screen, (255, 70, 70), (x0 + e["pos"][0] * sx, y0 + e["pos"][1] * sy), 3)
        pygame.draw.circle(self.screen, (120, 200, 255), (x0 + game.pos[0] * sx, y0 + game.pos[1] * sy), 4)
        pygame.draw.rect(self.screen, WHITE, (x0 + self.cam[0] * sx, y0 + self.cam[1] * sy, W * sx, H * sy), 1)
        pygame.draw.rect(self.screen, WHITE, (x0, y0, mw, mh), 1)

    def badge_menu(self, game):
        self.panel((40, 150, W - 80, 340))
        self.text("CHỌN PHÙ HIỆU KHỞI ĐẦU (bấm phím 1-5)", W / 2, 165, GOLD, big=True, center=True)
        for i, key in enumerate(BADGE_KEYS):
            name, color, desc = BADGES[key]
            x = 60 + i * 176
            pygame.draw.rect(self.screen, color, (x, 230, 166, 240), 2, border_radius=10)
            pygame.draw.circle(self.screen, color, (x + 83, 285 + math.sin(self.t * 3 + i) * 4), 30)
            self.text(f"{i + 1}. {name}", x + 83, 340, color, center=True)
            row, y = "", 380
            for word in desc.split():
                if self.font.size(row + word)[0] > 150:
                    self.text(row, x + 83, y, center=True)
                    row, y = "", y + 22
                row += word + " "
            self.text(row, x + 83, y, center=True)

    def draw_lobby(self, dt):
        """Hiệu ứng vào sảnh: sáng dần, vòng phép, tia sáng bay, tên game rơi xuống."""
        self.lobby_t += dt
        age, w, d = self.lobby_t, self.world, pygame.draw
        w.blit(self.lobby, (0, 0))
        grow = min(age / 1.2, 1)
        center = np.array([W / 2, H / 2])
        self.glow(center, (110, 60, 200), 260)
        for ring, spin in ((290, .5), (240, -.8)):
            r = ring * grow
            d.circle(w, (150, 110, 255), center, max(r, 3), 2)
            for i in range(8):
                a = self.t * spin + i * .785
                at = center + np.array([math.cos(a), math.sin(a)]) * r
                self.glow(at, (120, 220, 255), 16)
                d.circle(w, WHITE, at, 3)
        if len(self.sparks) < 90:
            self.sparks.append([random.uniform(0, W), H + 5.0, random.uniform(40, 130)])
        for sp in self.sparks:
            sp[1] -= sp[2] * dt
            d.circle(w, (255, 220, 130), (sp[0] + math.sin(self.t + sp[2]) * 15, sp[1]), 1 + int(sp[2] / 50))
        self.sparks = [sp for sp in self.sparks if sp[1] > 0]
        self.screen.blit(w, (0, 0))
        fall = min(age / .9, 1)
        y = -60 + 280 * (1 - (1 - fall) ** 3) + math.sin(self.t * 2) * 5
        if age > .9:
            self.panel((140, 190, W - 280, 315))
        self.text("PHÁP SƯ CUỐI CÙNG", W / 2, y, GOLD, big=True, center=True)
        if age > 1.1:
            self.text("Nhóm 14", W / 2, 275, center=True)
        if age > 1.4:
            self.text("Nhấn SPACE để bắt đầu", W / 2, 325, GOLD if int(self.t * 2) % 2 else WHITE, big=True, center=True)
            self.text("Nhấn T để vào phòng tập (sandbox)", W / 2, 375, (150, 255, 230), center=True)
            self.text("M: bật/tắt nhạc    ESC: thoát", W / 2, 405, center=True)
            btn = self.replay_btn
            hover = btn.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, (65, 50, 125) if hover else (35, 30, 75), btn, border_radius=8)
            pygame.draw.rect(self.screen, GOLD if hover else (150, 140, 220), btn, 2, border_radius=8)
            self.text("▶ Xem lại video mở đầu (Phím V)", W / 2, btn.y + 7, GOLD if hover else WHITE, center=True)
        if age < 1:                          # sáng dần từ màn đen
            veil = pygame.Surface((W, H))
            veil.set_alpha(int(255 * (1 - age)))
            self.screen.blit(veil, (0, 0))

    def process_boss_events(self, game):
        """Chuyển các sự kiện chiêu thức đặc trưng của 3 Boss thành hiệu ứng hình ảnh."""
        for ev in game.boss_events:
            etype, sk, pos, extra = ev
            if etype == "windup":
                title, col = BOSS_SKILL_META[sk]
                self.runes.append([pos.copy(), 0.0, 0.75, col, 95, 8])
                self.burst(pos, col, 28, 175)
                self.texts.append([pos - (0, 68), title, col, 1.15])
            elif etype == "cast":
                if sk in ("wolf_pounce", "knight_charge"):
                    col = (255, 110, 45) if sk == "wolf_pounce" else (120, 215, 255)
                    self.rings.append([pos.copy(), 0, col, 0.45, 135])
                    self.burst(pos, col, 34, 270)
                    self.shake = max(self.shake, 0.2)
                elif sk == "ember_breath":
                    self.rings.append([pos.copy(), 0, (255, 140, 45), 0.5, 115])
                    self.burst(pos, (255, 150, 50), 36, 230)
                elif sk == "wolf_howl":
                    blast_r = extra
                    self.rings += [
                        [pos.copy(), 0, (255, 95, 55), 0.55, blast_r],
                        [pos.copy(), -0.1, (255, 200, 110), 0.55, blast_r * 0.65],
                    ]
                    self.burst(pos, (255, 110, 60), 55, 310)
                    self.shake = max(self.shake, 0.3)
                elif sk == "sword_wave":
                    self.rings.append([pos.copy(), 0, (120, 230, 255), 0.4, 125])
                    self.burst(pos, (150, 240, 255), 32, 250)
                elif sk == "blade_rain":
                    self.runes.append([pos.copy(), 0.0, 0.6, (160, 225, 255), 105, 6])
                    self.burst(pos, (160, 225, 255), 30, 210)
                elif sk == "void_slam":
                    blast_r = extra
                    self.rings += [
                        [pos.copy(), 0, (215, 70, 255), 0.55, blast_r],
                        [pos.copy(), -0.1, (255, 150, 255), 0.55, blast_r * 0.7],
                    ]
                    self.burst(pos, (215, 80, 255), 65, 340)
                    self.shake = max(self.shake, 0.35)
                elif sk == "void_spiral":
                    self.runes.append([pos.copy(), 0.0, 1.35, (235, 90, 255), 110, 10])
                    self.burst(pos, (235, 90, 255), 35, 210)
                elif sk == "void_zone":
                    self.burst(pos, (180, 60, 240), 30, 220)
                elif sk == "void_blink":
                    new_p = extra
                    for p in (pos, new_p):
                        self.rings.append([p.copy(), 0, (255, 80, 160), 0.45, 145])
                        self.burst(p, (220, 70, 240), 42, 280)
                    self.shake = max(self.shake, 0.25)
            elif etype == "trail":
                col = extra
                self.ghosts.append([pos.copy(), 0.0, 0.25, col, 42])
                self.parts.append([pos.copy(), np.random.uniform(-60, 60, 2), 0.3, col])
            elif etype == "hazard_boom":
                rad = extra
                if sk == "blade":
                    self.pillars.append([pos.copy(), 0.0, 0.55, (140, 225, 255), rad * 0.75])
                    self.rings.append([pos.copy(), 0, (190, 245, 255), 0.4, rad * 1.3])
                    self.burst(pos, (160, 235, 255), 42, 280)
                else:
                    self.pillars.append([pos.copy(), 0.0, 0.65, (190, 60, 255), rad])
                    self.rings.append([pos.copy(), 0, (230, 100, 255), 0.45, rad * 1.35])
                    self.burst(pos, (200, 70, 255), 48, 290)
                self.shake = max(self.shake, 0.24)
            elif etype == "fire_hit":
                self.rings.append([pos.copy(), 0, (255, 130, 40), 0.3, 65])
                self.burst(pos, (255, 150, 50), 22, 200)
        game.boss_events.clear()

    def draw_spells_and_boss_fx(self, game, dt):
        """Vẽ vùng cảnh báo của 3 Boss, vòng cổ ngữ xoay, cột sáng và đạn theo từng loại."""
        w, d = self.world, pygame.draw
        for e in game.enemies:
            if e["kind"] == "boss" and e.get("phase") == "windup":
                sk = e.get("skill")
                if sk in ("wolf_pounce", "knight_charge"):
                    col = (255, 90, 40) if sk == "wolf_pounce" else (110, 210, 255)
                    p0 = e["pos"]
                    p1 = p0 + e["dir"] * 390
                    d.line(w, col, p0, p1, 18)
                    d.line(w, WHITE, p0, p1, 4)
                    self.glow(p0, col, 75)
                elif sk in ("wolf_howl", "void_slam"):
                    col = (255, 100, 50) if sk == "wolf_howl" else (215, 70, 255)
                    rad = (195 if e["hp"] < e["max"] / 2 else 160) if sk == "wolf_howl" else (225 if e["hp"] < e["max"] / 2 else 185)
                    prog = 1.0 - max(e["st"], 0) / 0.85
                    d.circle(w, col, e["pos"], rad, 3)
                    d.circle(w, WHITE, e["pos"], max(6, int(rad * min(prog, 1.0))), 2)
                elif sk == "void_blink":
                    tp = e.get("target_pos", e["pos"])
                    d.circle(w, (255, 80, 160), tp, 135, 2)
                    d.line(w, (220, 70, 240), e["pos"], tp, 2)

        for hz in game.hazards:
            prog = 1.0 - max(hz["timer"], 0) / hz["max_t"]
            pos, rad = hz["pos"], hz["r"]
            if hz["kind"] == "blade":
                self.glow(pos, (120, 210, 255), int(rad * 1.1))
                d.circle(w, (130, 220, 255), pos, rad, 3)
                d.circle(w, WHITE, pos, max(4, int(rad * prog)), 2)
                for i in range(4):
                    a = self.t * 6 + i * 1.5708
                    d.line(w, (180, 240, 255), (pos[0] + math.cos(a) * rad * 0.3, pos[1] + math.sin(a) * rad * 0.3),
                           (pos[0] + math.cos(a) * rad * 0.9, pos[1] + math.sin(a) * rad * 0.9), 2)
            else:
                self.glow(pos, (160, 40, 220), int(rad * 1.1))
                d.circle(w, (190, 60, 240), pos, rad, 3)
                d.circle(w, (240, 140, 255), pos, max(4, int(rad * prog)), 2)
                pts = [(pos[0] + rad * 0.8 * math.cos(self.t * 5 + i * 2.094),
                        pos[1] + rad * 0.8 * math.sin(self.t * 5 + i * 2.094)) for i in range(3)]
                d.polygon(w, (210, 80, 255), pts, 2)

        for rn in self.runes:
            rn[1] += dt
            pos, age, dur, col, rad, sides = rn
            k = max(0.0, 1.0 - age / dur)
            if k <= 0:
                continue
            r_now = rad * (0.75 + 0.35 * min(age * 4, 1))
            self.glow(pos, col, int(r_now * 1.2))
            d.circle(w, col, pos, max(4, int(r_now)), max(1, int(3 * k)))
            pts = [(pos[0] + r_now * math.cos(self.t * 6 + i * 6.283 / sides),
                    pos[1] + r_now * math.sin(self.t * 6 + i * 6.283 / sides)) for i in range(sides)]
            if len(pts) >= 3:
                d.polygon(w, col, pts, max(1, int(2 * k)))
        self.runes = [r for r in self.runes if r[1] < r[2]]

        for gh in self.ghosts:
            gh[1] += dt
            pos, age, dur, col, rad = gh
            k = max(0.0, 1.0 - age / dur)
            if k <= 0:
                continue
            self.glow(pos, col, int(rad * 1.4 * k))
            d.circle(w, col, pos, max(3, int(rad * k)), 2)
        self.ghosts = [g for g in self.ghosts if g[1] < g[2]]

        for pl in self.pillars:
            pl[1] += dt
            pos, age, dur, col, rad = pl
            if age >= dur:
                continue
            pw = max(4, int(rad * 1.1 * math.sin(min(age / dur, 1.0) * 3.1415)))
            self.glow(pos, col, int(rad * 1.6))
            d.rect(w, col, (pos[0] - pw // 2, pos[1] - 260, pw, 260))
            d.rect(w, WHITE, (pos[0] - max(2, pw // 5), pos[1] - 260, max(2, pw // 2.5), 260))
        self.pillars = [p for p in self.pillars if p[1] < p[2]]

    def draw(self, game, dt, move, stroke, fps, mode):
        self.t += dt
        self.track(game)
        self.process_boss_events(game)
        w, d = self.world, pygame.draw
        if game.state == "lobby":
            return self.draw_lobby(dt)
        self.lobby_t, self.sparks = 0, []     # để lần sau vào sảnh chạy lại hiệu ứng
        for pos, label, color in game.log:
            self.texts.append([np.array(pos, float), label, color, 1.2])
        game.log = []
        w.blit(self.backs[game.level], (0, 0))
        for star in self.stars:
            star[1] = (star[1] - star[2] * dt) % WH
            d.circle(w, ((150, 220, 150), (170, 160, 230), (255, 120, 90))[game.level], star[:2], 1 + int(star[2] > 25))
        self.draw_spells_and_boss_fx(game, dt)
        for f in game.fx:
            f[2] -= dt
            for gap in (0, 25):
                d.circle(w, f[1], f[0], max(1, int(40 + (.45 - f[2]) * 500 - gap)), 3)
        game.fx = [f for f in game.fx if f[2] > 0]
        self.objects(game)
        for e in game.enemies:
            self.enemy(e, game)
        for item in game.shots:
            pos, vel, _, _, color = item[:5]
            skind = item[5] if len(item) > 5 else "orb"
            if skind in ("fireball", "ember_orb"):
                rad = 9 if skind == "fireball" else 7
                self.glow(pos, (255, 110, 30), 34 if skind == "fireball" else 26)
                d.line(w, (255, 90, 20), pos - vel * .08, pos, rad + 1)
                d.circle(w, (255, 160, 50), pos, rad)
                d.circle(w, (255, 245, 180), pos, max(3, rad - 4))
                if random.random() < 0.7:
                    self.parts.append([pos.copy(), -vel * 0.2 + np.random.uniform(-40, 40, 2), 0.22, (255, 140, 40)])
            elif skind == "slash_arc":
                # Lưỡi liềm kiếm khí của Hiệp Sĩ Rỗng
                ang = math.atan2(vel[1], vel[0])
                perp = np.array([-math.sin(ang), math.cos(ang)])
                fwd = np.array([math.cos(ang), math.sin(ang)])
                arc = [pos - fwd * 12 - perp * 24, pos + fwd * 8 - perp * 12,
                       pos + fwd * 14, pos + fwd * 8 + perp * 12, pos - fwd * 12 + perp * 24]
                self.glow(pos, (110, 225, 255), 32)
                d.lines(w, (110, 225, 255), False, arc, 7)
                d.lines(w, WHITE, False, arc, 3)
            elif skind == "boss_orb":
                self.glow(pos, color, 30)
                d.line(w, color, pos - vel * .07, pos, 8)
                d.circle(w, color, pos, 8)
                d.circle(w, WHITE, pos, 4)
            else:
                self.glow(pos, color, 22)
                d.line(w, color, pos - vel * .06, pos, 5)
                d.circle(w, WHITE, pos, 4)
        self.mage(game, any(move) and game.state == "play")
        for pos, left in self.bolts:
            pts = [(pos[0] + random.randint(-22, 22) * (i < 7), pos[1] - 340 * (1 - i / 7)) for i in range(8)]
            d.lines(w, (255, 240, 80), False, pts, 6)
            d.lines(w, WHITE, False, pts, 2)
            self.glow(pos, (255, 240, 80), 55)
        self.bolts = [[p, t - dt] for p, t in self.bolts if t > dt]
        for m in self.meteors:
            m[1] -= dt
            at = m[0] - np.array([260, 540]) * max(m[1], 0) / .42
            self.glow(at, (255, 100, 30), 70)
            d.line(w, (255, 90, 30), at - np.array([60, 125]), at, 14)
            d.circle(w, (255, 180, 80), at, 20)
            if m[1] <= 0:
                self.burst(m[0], (255, 110, 40), 90, 380)
                self.rings.append([m[0].copy(), 0, (255, 140, 50), 0.45, 150])
                self.shake = .28
        self.meteors = [m for m in self.meteors if m[1] > 0]
        for part in self.parts:
            part[0] += part[1] * dt
            part[2] -= dt
            d.circle(w, part[3], part[0], max(1, part[2] * 6))
        self.parts = [x for x in self.parts if x[2] > 0][-700:]
        for item in self.texts:
            item[0] = item[0] - (0, 40 * dt)
            item[3] -= dt
            self.text(item[1], *item[0], item[2], center=True, surf=w)
        self.texts = [x for x in self.texts if x[3] > 0]
        if self.storm > 0:                    # BÃO PHÉP BÙNG NỔ
            self.storm -= dt
            age = 1.4 - self.storm
            self.glow(self.origin, (200, 80, 255), 220)
            for i in range(4):
                r = (age - i * .18) * 800
                if r > 5:
                    d.circle(w, ((255, 255, 255), (230, 120, 255))[i % 2], self.origin, r, max(2, int(18 * self.storm)))
            for i in range(60):
                a = i % 5 * 1.256 + age * 9 + i // 5 * .28
                r = 30 + i // 5 * 38 * min(age * 2, 1)
                at = self.origin + np.array([math.cos(a), math.sin(a)]) * r
                d.circle(w, (240, 170, 255), at, max(2, 9 * self.storm))
            if random.random() < .5:
                at = self.origin + np.random.uniform(-450, 450, 2)
                color = random.choice([(255, 120, 40), (220, 100, 255), (255, 240, 120)])
                self.glow(at, color, 90)
                self.burst(at, color, 30, 300)
            if age < .25:
                flash = int(220 * (1 - age / .25))
                w.fill((flash, flash // 2, flash), special_flags=pygame.BLEND_ADD)
            self.shake = max(self.shake, .05)
        self.shake -= dt
        offset = (random.randint(-6, 6), random.randint(-6, 6)) if self.shake > 0 else (0, 0)
        self.screen.fill((0, 0, 0))
        self.cam = np.clip(game.pos - (W / 2, H / 2), 0, [WW - W, WH - H]).astype(int)
        self.screen.blit(w, offset, pygame.Rect(int(self.cam[0]), int(self.cam[1]), W, H))
        if len(stroke) > 1:                   # nét vẽ phép nằm trên màn hình, không theo bản đồ
            pygame.draw.lines(self.screen, (255, 200, 60), False, stroke, 10)
            pygame.draw.lines(self.screen, WHITE, False, stroke, 3)
            pygame.draw.circle(self.screen, (255, 230, 120), stroke[-1], 14, 3)
        self.hud(game, fps, mode, move)

    def hud(self, game, fps, mode, move):
        self.panel((8, 8, 320, 100))
        self.text("PHÒNG TẬP" if game.sandbox else CHAPTERS[game.level][0], 18, 12, GOLD)
        if game.sandbox:
            rows = ["1: bia   2: quái   3: Sói Tro   4: Hiệp Sĩ   5: Ma Vương",
                    "X: làm mới   P: phù hiệu   I: vật phẩm   B: sảnh",
                    f"C: hồi chiêu ({'TẮT' if game.free else 'BẬT'})   G: thử thách vẽ"]
            if game.goal:
                rows += [f"Hãy vẽ: [{game.goal}] {SPELLS[game.goal][1]}  ({game.good}/{game.total})"]
            self.panel((8, 165, 420, 24 * len(rows) + 10))
            for i, row in enumerate(rows):
                self.text(row, 18, 170 + i * 24, GOLD if i > 2 else WHITE)
        self.bar(18, 40, 300, game.hp / game.max_hp, (200, 50, 70), f"Máu {max(0, game.hp):.0f}/{game.max_hp}")
        total = CHAPTERS[game.level][2]
        self.bar(18, 70, 300, (total - game.left) / total, (60, 130, 200), f"Quái đã xuất hiện {total - game.left}/{total}")
        boss = next((e for e in game.enemies if e["kind"] == "boss"), None)
        if boss:
            b_idx = boss.get("var", game.level) % len(CHAPTERS)
            self.bar(340, 14, 360, boss["hp"] / boss["max"], (150, 40, 180), CHAPTERS[b_idx][4])
            if boss.get("skill"):
                sk_title, sk_col = BOSS_SKILL_META.get(boss["skill"], ("", GOLD))
                self.text(f"Tuyệt kỹ Boss: {sk_title}", 520, 42, sk_col, center=True)
        if game.combo_t > 0:
            self.text(game.msg, 18, 114, GOLD, big=True)
            d_width = 200 * game.combo_t / 4
            pygame.draw.rect(self.screen, GOLD, (18, 152, d_width, 5))
        elif game.msg:
            self.text(game.msg, 18, 114)
        if self.show:
            rows = [f"Chế độ: {mode}   FPS: {fps:.0f}", f"Cử chỉ: {self.name}",
                    f"Độ tin cậy: {self.score:.0%}", f"Độ trễ: {self.ms:.0f} ms",
                    f"Nét vẽ / phép đã tung: {self.tries} / {self.casts}",
                    f"Hạ gục: {self.kills}   Sát thương: {self.dealt:.0f}",
                    f"Sức mạnh: x{game.power:.1f}   Tốc độ: {game.speed}",
                    f"Di chuyển: {move[0]:+.1f}, {move[1]:+.1f}", "F1: ẩn/hiện thông số"]
            self.panel((W - 250, 198, 240, 24 * len(rows) + 10))
            for i, row in enumerate(rows):
                self.text(row, W - 240, 202 + i * 24)
        for i, name in enumerate(NAMES):
            x, y = 12 + i * 117, H - 88
            _, title, color, cd, _ = SPELLS[name]
            wait = max(game.cool.get(name, 0), 0)
            self.panel((x, y, 112, 80))
            pts = normalize(SPELLS[name][0]) * 36 + (x + 56, y + 28)
            pygame.draw.lines(self.screen, color, False, pts.tolist(), 4)
            if wait:
                self.panel((x, y, 112, int(80 * min(wait / cd, 1))))
                self.text(f"{wait:.1f}s", x + 56, y + 14, big=True, center=True)
            self.text(title, x + 56, y + 54, color, center=True)
            pygame.draw.rect(self.screen, (90, 90, 110) if wait else color, (x, y, 112, 80), 2, border_radius=6)
        self.minimap(game)
        for i, key in enumerate(game.badges):
            pygame.draw.circle(self.screen, BADGES[key][1], (352 + i * 30, 56), 12)
            pygame.draw.circle(self.screen, WHITE, (352 + i * 30, 56), 12, 2)
        extra = [f"Tinh thể: {game.crystals}"] + [f"{n} {game.buff[k]:.0f}s" for k, n in (("sao", "Sức mạnh"), ("giay", "Tốc độ")) if game.buff[k] > 0]
        self.text("   ".join(extra), 340, 76)

# ---------------- NÂNG CẤP ĐỒ HỌA (đặt BLOOM = False nếu máy yếu bị tụt FPS) ----------------
AMBIENT = [((190, 255, 160), 6, -18), ((200, 190, 240), 22, -4), ((255, 130, 70), -4, -55)]
FOG_TINT = [(120, 170, 130), (150, 140, 195), (210, 90, 110)]
BLOOM = True


def install(g):
    View, W, H, WW, WH = g["View"], g["W"], g["H"], g["WW"], g["WH"]
    KINDS, SPELLS, GOLD, WHITE = g["KINDS"], g["SPELLS"], g["GOLD"], g["WHITE"]
    orig_init, orig_draw, orig_hud = View.__init__, View.draw, View.hud
    orig_objects, orig_lobby, orig_cast = View.objects, View.draw_lobby, View.cast

    # ---------- tạo texture một lần lúc khởi động ----------
    def noise_layer(rnd, cw, ch):
        small = pygame.Surface((cw, ch))
        arr = pygame.surfarray.pixels3d(small)
        arr[:] = rnd.integers(0, 256, (cw, ch, 1))
        del arr
        big = pygame.transform.smoothscale(small, (WW, WH))
        return pygame.surfarray.array3d(big)[:, :, :1].astype(np.int16) - 127

    def make_fog(tint):
        small = pygame.Surface((40, 27), pygame.SRCALPHA)
        rgb, al = pygame.surfarray.pixels3d(small), pygame.surfarray.pixels_alpha(small)
        rgb[:] = tint
        al[:] = np.random.randint(0, 70, (40, 27))
        al[-1] = al[0]                                  # cho cuộn liền mạch
        del rgb, al
        return pygame.transform.smoothscale(small, (W, H))

    def init(self, screen):
        orig_init(self, screen)
        self.dt, self.face, self.lastx, self.rings = .016, 1, 0.0, []
        self.pcache, self.shadows = {}, {}
        ys, xs = np.mgrid[0:H, 0:W]
        dist = np.sqrt(((xs - W / 2) / (W / 2)) ** 2 + ((ys - H / 2) / (H / 2)) ** 2)
        self.vig = pygame.Surface((W, H), pygame.SRCALPHA)
        al = pygame.surfarray.pixels_alpha(self.vig)
        al[:] = (np.clip((dist - .55) / .75, 0, 1) ** 1.6 * 190).T.astype(np.uint8)
        del al
        rnd, rr = np.random.default_rng(7), random.Random(5)
        low, fine = noise_layer(rnd, 32, 21), noise_layer(rnd, 480, 320)
        tex = (low * .10 + fine * .07).astype(np.int16)
        for i, back in enumerate(self.backs):
            for _ in range(280):
                x, y = rr.randrange(WW), rr.randrange(WH)
                if i == 0:                              # cỏ
                    for dx in (-4, 0, 4):
                        pygame.draw.line(back, (40 + rr.randint(0, 30), 95 + rr.randint(0, 40), 55), (x + dx, y), (x + dx * 2, y - rr.randint(6, 14)), 2)
                elif i == 1:                            # vết nứt đá
                    pts = [(x, y)]
                    for _ in range(4):
                        pts.append((pts[-1][0] + rr.randint(-14, 14), pts[-1][1] + rr.randint(4, 14)))
                    pygame.draw.lines(back, (22, 20, 34), False, pts, 2)
                else:                                   # khe dung nham
                    pts = [(x, y)]
                    for _ in range(4):
                        pts.append((pts[-1][0] + rr.randint(-16, 16), pts[-1][1] + rr.randint(-16, 16)))
                    pygame.draw.lines(back, (255, 90, 40), False, pts, 3)
                    pygame.draw.lines(back, (255, 200, 120), False, pts, 1)
            px = pygame.surfarray.pixels3d(back)
            px[:] = np.clip(px.astype(np.int16) + tex, 0, 255)
            del px
        self.fogs = [make_fog(t) for t in FOG_TINT]
        self.amb = [[random.uniform(0, WW), random.uniform(0, WH), random.uniform(0, 6.28),
                     random.uniform(.6, 1.4), random.choice((4, 6, 8))] for _ in range(70)]
        raw_boss = extract_sprites(find_asset("boss", IMAGE_EXT), tol=26, min_area=1500)
        top3_boss = sorted(sorted(raw_boss, key=lambda t: -t[0])[:3], key=lambda t: -t[2])
        self.boss_sprites = [t[3] for t in top3_boss]
        raw_mob = extract_sprites(find_asset("quaithuong", IMAGE_EXT), tol=22, min_area=1500)
        self.mob_sprites = [t[3] for t in sorted(raw_mob, key=lambda t: (t[2] // 90, t[1]))]
        self.sprite_cache = {}

    # ---------- hậu kỳ: sương, viền tối, bloom ----------
    def post(self, level, fog=True):
        s = self.screen
        if fog:
            ox = int(self.t * 14) % W
            s.blit(self.fogs[level], (-ox, 0))
            s.blit(self.fogs[level], (W - ox, 0))
        s.blit(self.vig, (0, 0))
        if BLOOM:
            try:
                small = pygame.transform.smoothscale(s, (W // 5, H // 5))
                small.fill((130, 130, 130), special_flags=pygame.BLEND_SUB)
                small.blit(small, (0, 0), special_flags=pygame.BLEND_ADD)
                small.blit(small, (0, 0), special_flags=pygame.BLEND_ADD)
                s.blit(pygame.transform.smoothscale(small, (W, H)), (0, 0), special_flags=pygame.BLEND_ADD)
            except (pygame.error, ValueError):
                pass

    def hud(self, game, fps, mode, move):
        post(self, game.level)
        orig_hud(self, game, fps, mode, move)

    def draw(self, game, dt, *args):
        self.dt = dt
        return orig_draw(self, game, dt, *args)

    def draw_lobby(self, dt):
        orig_lobby(self, dt)
        ray = pygame.Surface((240, 160))                # tia sáng quét chậm
        for i in range(7):
            a = self.t * .12 + i * .9
            pygame.draw.polygon(ray, (16, 12, 30), [(120, 80), (120 + math.cos(a - .09) * 300, 80 + math.sin(a - .09) * 300),
                                                    (120 + math.cos(a + .09) * 300, 80 + math.sin(a + .09) * 300)])
        self.screen.blit(pygame.transform.smoothscale(ray, (W, H)), (0, 0), special_flags=pygame.BLEND_ADD)
        post(self, 0, fog=False)

    # ---------- ánh sáng, hạt không khí, bóng đổ, sóng xung kích ----------
    def shadow(self, r):
        if r not in self.shadows:
            s = pygame.Surface((r * 2, r), pygame.SRCALPHA)
            pygame.draw.ellipse(s, (0, 0, 0, 90), s.get_rect())
            self.shadows[r] = s
        return self.shadows[r]

    def objects(self, game):
        w, dt = self.world, self.dt
        self.glow(game.pos, (50, 60, 110), 170)          # ánh sáng quanh pháp sư
        col, vx, vy = AMBIENT[game.level]
        for p in self.amb:
            p[0] = (p[0] + (vx + math.sin(self.t + p[2]) * 12) * dt) % WW
            p[1] = (p[1] + vy * p[3] * dt) % WH
            self.glow((p[0], p[1]), col, p[4])
        for e in game.enemies:
            r = int(KINDS[e["kind"]][3])
            w.blit(shadow(self, r), (e["pos"][0] - r, e["pos"][1] + r * .6))
        orig_objects(self, game)
        for ring in self.rings:
            ring[1] += dt
            k = ring[1] / ring[3]
            if k <= 1.0:
                pygame.draw.circle(w, ring[2], ring[0], max(2, int(ring[4] * max(0.0, k))), max(1, int(7 * (1 - k))))
        self.rings = [r for r in self.rings if r[1] < r[3]]

    def cast(self, name, game):
        if game.cool.get(name, 0) > 0:
            return
        orig_cast(self, name, game)
        color, pos = SPELLS[name][2], game.pos.copy()
        if name == "mu ^":
            self.rings.append([pos, 0, color, .5, 260])
        elif name == "O":
            self.rings += [[pos, 0, color, .6, 70], [pos.copy(), -.15, color, .6, 70]]
        elif name == "V":
            for e in game.enemies:
                self.burst(e["pos"], (200, 240, 255), 25, 220)
                self.rings.append([e["pos"].copy(), 0, color, .4, 60])
        elif name == "L":
            for _ in range(28):
                self.parts.append([pos + np.random.uniform(-25, 25, 2), np.array([random.uniform(-20, 20), -random.uniform(60, 140)]),
                                   random.uniform(.6, 1.2), color])
        elif name == "tam giac":
            self.rings += [[pos.copy(), -i * .12, color, 1.0, 700] for i in range(3)]

    # ---------- pháp sư mới: áo choàng bay, mũ nhọn, quyền trượng nâng cao khi dùng chiêu ----------
    def mage(self, game, moving):
        w, d, t = self.world, pygame.draw, self.t
        x, y0 = float(game.pos[0]), float(game.pos[1])
        if x > self.lastx + .2:
            self.face = 1
        elif x < self.lastx - .2:
            self.face = -1
        self.lastx, f = x, self.face
        casting = game.cast_anim > 0
        cast_k = min(1.0, game.cast_anim / 0.55) if casting else 0.0
        y = y0 + math.sin(t * (12 if moving else 3)) * 3 - (5 * cast_k)
        sway = math.sin(t * (9 if moving else 2)) * 5 - (f * 12 if moving else 0) + (math.sin(t * 24) * 6 * cast_k)

        if casting:
            ccol = game.cast_color
            self.glow((x, y), ccol, int(95 + 35 * cast_k))
            d.ellipse(w, ccol, (x - 32 * cast_k, y0 + 12, 64 * cast_k, 16 * cast_k), 2)
        else:
            self.glow((x, y), (60, 80, 200), 55)

        d.ellipse(w, (10, 10, 18), (x - 18, y0 + 17, 36, 10))
        d.polygon(w, (38, 42, 125), [(x - 9, y - 8), (x + 9, y - 8), (x + 20 + sway, y + 26), (x + sway * .5, y + 32), (x - 20 + sway, y + 26)])
        d.polygon(w, (65, 75, 200), [(x, y - 12), (x - 18, y + 22), (x + 18, y + 22)])
        d.polygon(w, (95, 110, 235), [(x, y - 12), (x + f * 18, y + 22), (x, y + 22)])
        d.line(w, GOLD, (x - 14, y + 4), (x + 14, y + 4), 3)
        d.circle(w, (240, 200, 170), (x, y - 13), 9)
        for s in (-1, 1):
            eye_col = game.cast_color if casting else (30, 20, 40)
            d.circle(w, eye_col, (x + s * 3 + f * 2, y - 14), 2)
        d.ellipse(w, (80, 50, 170), (x - 17, y - 22, 34, 8))
        d.polygon(w, (110, 70, 210), [(x - 12, y - 19), (x + 12, y - 19), (x - f * 10 + math.sin(t * 3) * 2, y - 50)])
        d.circle(w, GOLD, (x + f, y - 28), 3)

        lift = 14 * cast_k
        sx = x + f * (22 + 4 * cast_k)
        sy_top = y - 24 - lift
        d.line(w, (150, 100, 60), (sx, sy_top + 2), (sx - f * 3 * cast_k, y + 22 - lift * 0.5), 4)
        orb_col = game.cast_color if casting else (100, 255, 230)
        self.glow((sx, sy_top), orb_col, int((20 + 26 * cast_k) * (1 + .2 * math.sin(t * 5))))
        d.circle(w, WHITE if casting else (210, 255, 245), (sx, sy_top), int(5 + 4 * cast_k))
        if casting:
            d.circle(w, game.cast_color, (sx, sy_top), int(14 + 10 * cast_k), 2)
        for i in range(3):
            a = t * (9 if casting else 4) + i * 2.09
            rr = 11 + 8 * cast_k
            d.circle(w, orb_col, (sx + math.cos(a) * rr, sy_top + math.sin(a) * rr), 3 if casting else 2)
        if moving:
            self.parts.append([np.array([x, y + 20]), np.array([random.uniform(-30, 30), 20.]), .4, (130, 150, 255)])
        if game.shield > 0:
            self.glow((x, y), (50, 120, 255), 60)
            for i in range(6):
                a = t * 3 + i * 1.047
                d.circle(w, (150, 200, 255), (x + 38 * math.cos(a), y + 38 * math.sin(a)), 5)
            d.circle(w, (90, 160, 255), (x, y), 38, 2)

    # ---------- quái & boss (dùng ảnh tách nền boss.png / quaithuong.png nếu có) ----------
    def enemy(self, e, game):
        w, d, kind, t = self.world, pygame.draw, e["kind"], self.t
        r, color = KINDS[kind][3:]
        x, y = e["pos"]
        frozen = e["frozen"] > 0
        if not frozen:
            y += math.sin(t * 6 + id(e) % 7) * 3
        rage = kind == "boss" and e["hp"] < e["max"] / 2
        boss_casting = kind == "boss" and e.get("skill") is not None
        if kind == "boss":
            b_idx = e.get("var", game.level) % 3
            base_glow = ((220, 90, 30), (80, 160, 230), (150, 30, 180))[b_idx]
            glow_col = (255, 60, 90) if boss_casting else ((230, 40, 60) if rage else base_glow)
            self.glow((x, y), glow_col, int(r * (2.6 if boss_casting else 2.2) + 6 * math.sin(t * 4)))
            if boss_casting:
                for ring_i in range(2):
                    rr = r * (1.4 + ring_i * 0.45) + math.sin(t * 14 + ring_i) * 6
                    d.circle(w, (255, 90, 130), (x, y), int(rr), 2)
        else:
            self.glow((x, y), tuple(c // 3 for c in color), int(r * 2))

        base_sp, sp_key = None, None
        if kind == "boss" and getattr(self, "boss_sprites", None):
            idx = min(e.get("var", game.level), len(self.boss_sprites) - 1)
            base_sp, sp_key = self.boss_sprites[idx], ("boss", idx)
        elif kind != "boss" and getattr(self, "mob_sprites", None):
            idx = e.get("var", 0) % len(self.mob_sprites)
            base_sp, sp_key = self.mob_sprites[idx], ("mob", idx)

        if base_sp is not None:
            flip = game.pos[0] < e["pos"][0]
            target_h = int(r * (3.6 if kind == "boss" else 3.2))
            ckey = (sp_key, target_h, flip, frozen, rage or boss_casting)
            sp = self.sprite_cache.get(ckey)
            if sp is None:
                sw, sh = base_sp.get_size()
                scale = target_h / max(sh, 1)
                sp = pygame.transform.smoothscale(base_sp, (max(8, int(sw * scale)), max(8, target_h)))
                if flip:
                    sp = pygame.transform.flip(sp, True, False)
                if frozen:
                    sp = sp.copy()
                    sp.fill((140, 215, 255, 255), special_flags=pygame.BLEND_RGBA_MULT)
                elif rage or boss_casting:
                    sp = sp.copy()
                    sp.fill((255, 130, 130, 255), special_flags=pygame.BLEND_RGBA_MULT)
                self.sprite_cache[ckey] = sp
            rect = sp.get_rect(center=(int(x), int(y - r * .25)))
            w.blit(sp, rect)
            bar_y = rect.top - 10
        else:
            if frozen:
                color = (150, 220, 255)
            if kind == "boss":
                for side in (-1, 1):
                    d.polygon(w, (230, 220, 200), [(x + side * 12, y - 32), (x + side * 46, y - 62), (x + side * 34, y - 18)])
            sides, spin = {"linh": (14, 0), "cung": (4, 0), "da": (6, 0), "boss": (16, t)}[kind]

            def poly(scale, ox=0, oy=0):
                pts = []
                for i in range(sides):
                    a = i * 6.283 / sides + spin
                    k = r * scale * (1.2 if kind in ("linh", "boss") and i % 2 else 1)
                    pts.append((x + ox + k * math.cos(a), y + oy + k * math.sin(a)))
                return pts

            d.polygon(w, (25, 15, 30), poly(1.12))
            d.polygon(w, color, poly(1))
            d.polygon(w, tuple(min(255, c + 60) for c in color), poly(.55, -r * .15, -r * .2))
            d.polygon(w, (25, 15, 30), poly(1), 2)
            look = game.pos - e["pos"]
            look = look / max(np.linalg.norm(look), 1) * 2
            for side in (-1, 1):
                eye = (x + side * r * .35, y - r * .15)
                self.glow(eye, (255, 50, 50), 9)
                d.circle(w, (255, 240, 230), eye, max(3, r // 6))
                d.circle(w, (120, 0, 0), (eye[0] + look[0], eye[1] + look[1]), max(2, r // 11))
            bar_y = y - r - 15

        if frozen:
            for i in range(6):
                a = i * 1.047 + .3
                d.polygon(w, (215, 245, 255), [(x + math.cos(a - .18) * r, y + math.sin(a - .18) * r),
                                               (x + math.cos(a) * (r + 12), y + math.sin(a) * (r + 12)),
                                               (x + math.cos(a + .18) * r, y + math.sin(a + .18) * r)])
        ratio = max(e["hp"], 0) / e["max"]
        d.rect(w, (20, 0, 10), (x - r - 1, bar_y, 2 * r + 2, 8), border_radius=4)
        if ratio > .02:
            d.rect(w, (int(255 - 195 * ratio), int(60 + 150 * ratio), 70), (x - r, bar_y + 1, 2 * r * ratio, 6), border_radius=3)

    # ---------- giao diện: bảng bo góc có viền sáng, thanh máu bóng ----------
    def panel(self, rect):
        x, y, pw, ph = (int(v) for v in rect)
        if pw <= 0 or ph <= 0:
            return
        s = self.pcache.get((pw, ph))
        if s is None:
            s = pygame.Surface((pw, ph), pygame.SRCALPHA)
            pygame.draw.rect(s, (10, 10, 28, 185), (0, 0, pw, ph), border_radius=10)
            if ph > 14 and pw > 14:
                pygame.draw.rect(s, (255, 255, 255, 18), (3, 3, pw - 6, min(ph // 2, 36)), border_radius=8)
            pygame.draw.rect(s, (150, 140, 220, 150), (0, 0, pw, ph), 2, border_radius=10)
            if len(self.pcache) < 300:
                self.pcache[(pw, ph)] = s
        self.screen.blit(s, (x, y))

    def bar(self, x, y, width, ratio, color, label):
        sc = self.screen
        pygame.draw.rect(sc, (14, 14, 26), (x, y, width, 22), border_radius=11)
        fw = int(width * min(max(ratio, 0), 1))
        if fw > 6:
            pygame.draw.rect(sc, tuple(int(c * .75) for c in color), (x, y, fw, 22), border_radius=11)
            pygame.draw.rect(sc, color, (x, y, fw, 15), border_radius=11)
            shine = pygame.Surface((max(fw - 8, 1), 6), pygame.SRCALPHA)
            pygame.draw.rect(shine, (255, 255, 255, 70), shine.get_rect(), border_radius=3)
            sc.blit(shine, (x + 4, y + 3))
        pygame.draw.rect(sc, (205, 205, 235), (x, y, width, 22), 2, border_radius=11)
        self.text(label, x + width / 2, y - 1, center=True)

    View.__init__, View.draw, View.hud, View.draw_lobby = init, draw, hud, draw_lobby
    View.objects, View.cast, View.mage, View.enemy = objects, cast, mage, enemy
    View.panel, View.bar = panel, bar

install(globals())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mouse", action="store_true", help="chơi bằng WASD + chuột")
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    if args.eval:
        return evaluate()
    cam = None if args.mouse else Camera(args.camera)
    if cam:
        cam.start()
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Pháp Sư Cuối Cùng")
    font = pygame.font.SysFont("segoeui,arial,dejavusans", 20)
    clock, samples = pygame.time.Clock(), load_samples()
    mouse, collect, label = [], False, "ngang"
    view, music = View(screen), Music()
    video = VideoPlayer(music)
    game = Game(play_intro_video=video.has_video("video_intro"))
    sfx, boss_sfx = SpellSFX(music), BossSFX(music)
    recent = collections.deque(maxlen=1)

    def text(s, x, y, color=(255, 255, 255)):
        screen.blit(font.render(s, True, color), (x, y))

    running = True
    while running:
        dt = min(clock.tick(60) / 1000, .05)
        finished = []
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and game.state == "lobby":
                if view.replay_btn.collidepoint(ev.pos):
                    game.state = "video_intro"
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_m:
                    music.toggle()
                elif game.state in ("video_intro", "video_ending"):
                    if ev.key in (pygame.K_SPACE, pygame.K_RETURN):
                        video.stop()
                        game.state = "lobby" if game.state == "video_intro" else "ending"
                elif ev.key == pygame.K_F1:
                    view.show = not view.show
                elif ev.key == pygame.K_TAB:
                    collect = not collect
                elif collect and pygame.K_0 <= ev.key <= pygame.K_8:
                    i = ev.key - pygame.K_0
                    label = NAMES[i - 1] if i else "none"
                elif not collect:
                    game.key(ev.key)
            elif args.mouse and ev.type == pygame.MOUSEBUTTONUP and mouse:
                finished.append((mouse, time.perf_counter()))
                mouse = []

        if game.state in ("video_intro", "video_ending"):
            music.update(game)
            if video.active_state != game.state:
                if not video.start(game.state):
                    game.state = "lobby" if game.state == "video_intro" else "ending"
            if game.state in ("video_intro", "video_ending"):
                if video.update():
                    video.draw(screen, font)
                    pygame.display.flip()
                    continue
                else:
                    game.state = "lobby" if game.state == "video_intro" else "ending"

        move = (0, 0)
        if cam:
            move = cam.move
            while not cam.done.empty():
                finished.append(cam.done.get())
            stroke = [(x / cam.aspect * W, y * H) for x, y in cam.stroke]
        else:
            k = pygame.key.get_pressed()
            move = (k[pygame.K_d] - k[pygame.K_a], k[pygame.K_s] - k[pygame.K_w])
            if pygame.mouse.get_pressed()[0]:
                x, y = pygame.mouse.get_pos()
                mouse.append((x / H, y / H))
            stroke = [(x * H, y * H) for x, y in mouse]
        for points, start in finished:
            if not valid(points):
                continue
            if collect:
                samples.append({"label": label, "points": points})
                with open(SAMPLES, "w", encoding="utf-8") as f:
                    json.dump(samples, f)
                continue
            name, score = recognize(points, samples)
            ms = (time.perf_counter() - start) * 1000
            recent.append(f"{name or 'không nhận ra'} | tin cậy {score:.2f} | trễ {ms:.0f} ms")
            with open(LOG, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([time.time(), name, round(score, 3), round(ms), round(clock.get_fps()), "mouse" if args.mouse else "camera"])
            view.record(name, score, ms)
            game.practice(name)
            if name and game.state == "play":
                if game.cool.get(name, 0) <= 0:
                    sfx.play(name)
                view.cast(name, game)
                game.cast(name)
        if not collect:
            game.update(dt, move)

        music.update(game)
        boss_sfx.update(game)
        chapter = CHAPTERS[game.level]
        view.draw(game, dt, move, stroke, clock.get_fps(), "chuột" if args.mouse else "camera")
        if cam and cam.frame is not None:
            screen.blit(pygame.surfarray.make_surface(cam.frame.swapaxes(0, 1)), (W - 250, 10))
        lines = {"story": [chapter[0], chapter[5], "Nhấn SPACE để bắt đầu"],
                 "upgrade": ["Chiến thắng! Chọn nâng cấp:", "1: Sức mạnh phép   2: Máu tối đa   3: Tốc độ"],
                 "lose": ["Bạn đã gục ngã.", "Nhấn SPACE để thử lại"],
                 "win": ["KẾT THÚC - THẾ GIỚI ĐÃ ĐƯỢC HỒI SINH!",
                         f"Hạ gục: {view.kills} quái   Tinh thể: {game.crystals}",
                         "Nhấn SPACE để chơi lại từ đầu   |   ESC để thoát"]}.get(game.state, [])
        if collect:
            lines = [f"THU DỮ LIỆU - nhãn: {label} ({sum(s['label'] == label for s in samples)} mẫu)",
                     "Phím 1-8 chọn phép, 0 = động tác vô nghĩa, TAB thoát"]
        if lines:
            view.panel((80, 205, W - 160, len(lines) * 34 + 30))
        for i, line in enumerate(lines):
            text(line, W // 2 - font.size(line)[0] // 2, 220 + i * 34)
        if game.state == "badge" and not collect:
            view.badge_menu(game)
        if game.dialog() and not collect:
            view.story(game)
        pygame.display.flip()
    video.stop()
    if cam:
        cam.running = False
        cam.join(timeout=1)
    pygame.quit()

if __name__ == "__main__":
    main()