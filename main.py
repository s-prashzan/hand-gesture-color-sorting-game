import math
import random
import time

import cv2
import cvzone
from cvzone.HandTrackingModule import HandDetector


CAM_W, CAM_H = 1280, 720

COLORS = {
    "red": (60, 60, 220),
    "green": (60, 200, 60),
    "blue": (220, 120, 40),
}
COLOR_NAMES = list(COLORS.keys())

BLOCK_SIZE = 100
BIN_W, BIN_H = 140, 100
PINCH_THRESHOLD = 70
GRAB_RADIUS = 80
DETECTION_CONF = 0.4
TRACKING_CONF = 0.4
SPAWN_DELAY = 2.0


class Block:
    def __init__(self, color_name, x, y):
        self.color_name = color_name
        self.x = x
        self.y = y
        self.grabbed = False

    @property
    def color(self):
        return COLORS[self.color_name]

    def contains(self, px, py):
        return math.hypot(px - self.x, py - self.y) < GRAB_RADIUS

    def draw(self, img):
        s = BLOCK_SIZE // 2
        c = self.color
        cv2.rectangle(img, (self.x - s, self.y - s), (self.x + s, self.y + s), c, cv2.FILLED)
        if self.grabbed:
            cv2.rectangle(img, (self.x - s, self.y - s), (self.x + s, self.y + s), (255, 255, 255), 3)


class Bin:
    def __init__(self, color_name, x, y):
        self.color_name = color_name
        self.x = x
        self.y = y

    @property
    def color(self):
        return COLORS[self.color_name]

    def contains(self, px, py):
        return (
            self.x - BIN_W // 2 < px < self.x + BIN_W // 2
            and self.y - BIN_H // 2 < py < self.y + BIN_H // 2
        )

    def draw(self, img):
        x1 = self.x - BIN_W // 2
        y1 = self.y - BIN_H // 2
        cv2.rectangle(img, (x1, y1), (x1 + BIN_W, y1 + BIN_H), self.color, 3)


class Game:
    def __init__(self):
        self.detector = HandDetector(
            staticMode=False,
            maxHands=1,
            modelComplexity=0,
            detectionCon=DETECTION_CONF,
            minTrackCon=TRACKING_CONF,
        )
        self.score = 0
        self.blocks = []
        self.grabbed = None
        self.pinching = False
        self.hand_detected = False
        self.last_spawn = time.time()
        self.bins = self._make_bins()
        self._spawn_start_blocks()

    def _make_bins(self):
        spacing = CAM_W // (len(COLOR_NAMES) + 1)
        return [Bin(name, spacing * (i + 1), CAM_H - 70) for i, name in enumerate(COLOR_NAMES)]

    def _spawn_start_blocks(self):
        for i, name in enumerate(COLOR_NAMES):
            x = 200 + i * 350
            y = 180
            self.blocks.append(Block(name, x, y))

    def spawn_block(self):
        name = random.choice(COLOR_NAMES)
        x = random.randint(120, CAM_W - 120)
        y = random.randint(100, CAM_H // 2)
        self.blocks.append(Block(name, x, y))

    def handle_hand(self, lm_list):
        index = lm_list[8][:2]
        thumb = lm_list[4][:2]
        dist, _, _ = self.detector.findDistance(index, thumb, None, scale=0)

        was_pinching = self.pinching
        self.pinching = dist < PINCH_THRESHOLD

        if self.pinching and not was_pinching and self.grabbed is None:
            for block in reversed(self.blocks):
                if block.contains(index[0], index[1]):
                    block.grabbed = True
                    self.grabbed = block
                    break

        if self.grabbed and self.pinching:
            self.grabbed.x = index[0]
            self.grabbed.y = index[1]

        if self.grabbed and was_pinching and not self.pinching:
            self._drop_block()

        return index

    def _drop_block(self):
        block = self.grabbed
        block.grabbed = False
        self.grabbed = None

        for b in self.bins:
            if b.contains(block.x, block.y):
                if b.color_name == block.color_name:
                    self.score += 1
                    if block in self.blocks:
                        self.blocks.remove(block)
                    self.spawn_block()
                return

    def update(self):
        now = time.time()
        if now - self.last_spawn >= SPAWN_DELAY and len(self.blocks) < 6:
            self.spawn_block()
            self.last_spawn = now

    def draw_hand(self, img, lm_list):
        index = lm_list[8][:2]
        cv2.circle(img, (index[0], index[1]), 10, (255, 255, 255), cv2.FILLED)
        if self.pinching:
            cv2.circle(img, (index[0], index[1]), 18, (0, 255, 180), 2)

        results = self.detector.results
        if results and results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                self.detector.mpDraw.draw_landmarks(
                    img, hand_lms, self.detector.mpHands.HAND_CONNECTIONS,
                )

    def draw(self, img):
        for b in self.bins:
            b.draw(img)
        for block in self.blocks:
            block.draw(img)

        cvzone.putTextRect(
            img, f"Score: {self.score}", (20, 20),
            scale=1.2, thickness=2, colorR=(255, 255, 255),
            font=cv2.FONT_HERSHEY_SIMPLEX, offset=8,
        )

        hint = "Hand tracked — pinch to grab" if self.hand_detected else "Show your hand to the camera"
        color = (80, 255, 120) if self.hand_detected else (80, 80, 255)
        cvzone.putTextRect(
            img, hint, (20, CAM_H - 50),
            scale=0.8, thickness=2, colorR=color,
            font=cv2.FONT_HERSHEY_SIMPLEX, offset=6,
        )

        cvzone.putTextRect(
            img, "Pinch blocks into matching color bins  |  Q to quit", (20, 60),
            scale=0.7, thickness=1, colorR=(200, 200, 200),
            font=cv2.FONT_HERSHEY_SIMPLEX, offset=4,
        )


def open_camera():
    for idx in range(3):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            continue
        for _ in range(15):
            cap.read()
        ok, frame = cap.read()
        if ok and frame is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            print(f"Webcam ready (index {idx})")
            return cap
        cap.release()
    raise RuntimeError("No webcam found.")


def main():
    cap = open_camera()
    game = Game()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        hands, frame = game.detector.findHands(frame, draw=False)
        game.hand_detected = bool(hands)

        if hands:
            lm = hands[0]["lmList"]
            game.handle_hand(lm)
        else:
            game.pinching = False
            if game.grabbed:
                game.grabbed.grabbed = False
                game.grabbed = None

        game.update()
        game.draw(frame)

        if hands:
            game.draw_hand(frame, hands[0]["lmList"])

        cv2.imshow("Gem Sort", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
