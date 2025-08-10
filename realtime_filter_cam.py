# realtime_filter_cam.py
# -------------------------------------------
# 요구사항
# - 실시간 웹캠 프레임 표시
# - g/s/c/e/b 키로 필터 변경 (원본은 0)
# - 숫자키 1,2,3: 하트/별/스마일 스티커 선택
# - 마우스로 클릭한 위치에 스티커 누적 합성
# - ESC 종료 시 화면 그대로 mp4로 저장
# -------------------------------------------

import cv2
import numpy as np
from datetime import datetime

# ========= 유틸: 스티커 생성 (BGRA, 알파 포함) =========

def make_heart(size=80, color=(40, 40, 255, 255)):
    """하트 스티커 (BGRA)"""
    w = h = size
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 마스크에 하트 모양 그리기
    mask = np.zeros((h, w), dtype=np.uint8)
    r = size // 4
    c1 = (size//2 - r, size//3)
    c2 = (size//2 + r, size//3)
    cv2.circle(mask, c1, r, 255, -1)
    cv2.circle(mask, c2, r, 255, -1)
    pts = np.array([
        [size//2 - 2*r, size//3],
        [size//2 + 2*r, size//3],
        [size//2, size - size//6]
    ], dtype=np.int32)
    cv2.fillConvexPoly(mask, pts, 255)

    # 색 채우기 + 알파 적용
    b,g,r,a = color
    img[:,:,:3] = (b,g,r)
    img[:,:,3] = mask
    return img

def make_star(size=80, color=(0, 215, 255, 255)):  # 금색 느낌 (BGR)
    """별 스티커 (BGRA)"""
    w = h = size
    img = np.zeros((h, w, 4), dtype=np.uint8)
    cx, cy = w//2, h//2
    R = size//2 - 4
    r = R*0.45

    angles = np.deg2rad(np.arange(0, 360, 36))
    pts = []
    for i, ang in enumerate(angles):
        rad = R if i % 2 == 0 else r
        x = int(cx + rad*np.cos(ang - np.pi/2))
        y = int(cy + rad*np.sin(ang - np.pi/2))
        pts.append([x, y])
    pts = np.array(pts, dtype=np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    b,g,r,a = color
    img[:,:,:3] = (b,g,r)
    img[:,:,3] = mask
    return img

def make_smile(size=80):
    """스마일 스티커 (BGRA)"""
    w = h = size
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 바탕: 노란 원
    center = (w//2, h//2)
    radius = size//2 - 4
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)

    # 채색
    img[:,:,:3] = (0, 255, 255)       # BGR(노란색)
    img[:,:,3] = mask

    # 눈/입은 알파 위에 검정색 도형을 직접 그리기(불투명)
    # 눈
    eye_r = max(2, size//12)
    eye_offset_x = size//6
    eye_offset_y = size//8
    cv2.circle(img, (center[0]-eye_offset_x, center[1]-eye_offset_y), eye_r, (0,0,0,255), -1)
    cv2.circle(img, (center[0]+eye_offset_x, center[1]-eye_offset_y), eye_r, (0,0,0,255), -1)
    # 입(호)
    start = (center[0]-size//6, center[1]+size//10)
    end   = (center[0]+size//6, center[1]+size//10)
    cv2.ellipse(img, center, (size//5, size//6), 0, 20, 160, (0,0,0,255), max(1, size//40))
    return img

def alpha_blend(dst_bgr, sticker_bgra, center_xy):
    """sticker_bgra를 dst_bgr에 center_xy 중심으로 알파 합성"""
    (H, W) = dst_bgr.shape[:2]
    (h, w) = sticker_bgra.shape[:2]
    cx, cy = center_xy

    x1 = max(0, cx - w//2)
    y1 = max(0, cy - h//2)
    x2 = min(W, cx + w//2)
    y2 = min(H, cy + h//2)

    sx1 = max(0, - (cx - w//2))
    sy1 = max(0, - (cy - h//2))
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    if x1 >= x2 or y1 >= y2:
        return

    roi = dst_bgr[y1:y2, x1:x2]
    sticker_roi = sticker_bgra[sy1:sy2, sx1:sx2]

    alpha = (sticker_roi[:,:,3:4] / 255.0)
    sticker_rgb = sticker_roi[:,:,:3].astype(np.float32)
    roi_float = roi.astype(np.float32)

    blended = alpha * sticker_rgb + (1 - alpha) * roi_float
    roi[:] = blended.astype(np.uint8)

# ========= 필터 =========

def apply_filter(frame, mode):
    if mode == '0':
        return frame
    elif mode == 'g':  # grayscale
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    elif mode == 's':  # sepia
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        out = cv2.transform(frame, kernel)
        return np.clip(out, 0, 255).astype(np.uint8)
    elif mode == 'c':  # cartoon
        g = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 7)
        edges = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(frame, 9, 200, 200)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_and(color, edges_bgr)
    elif mode == 'e':  # edge
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(g, 80, 160)
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return edges_bgr
    elif mode == 'b':  # blur
        return cv2.GaussianBlur(frame, (9,9), 0)
    else:
        return frame

# ========= 메인 =========

def main():
    # 윈도우/웹캠 준비
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows일 때 CAP_DSHOW가 안정적
    if not cap.isOpened():
        # 실패 시 기본 백엔드 재시도
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("웹캠을 열 수 없습니다. 다른 앱이 점유 중인지 확인하세요.")

    ok, frame0 = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("첫 프레임을 읽지 못했습니다.")

    H, W = frame0.shape[:2]

    # 비디오 저장 준비 (처음부터 '최종 합성 프레임'을 파일에 기록)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"output_{ts}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, 30.0, (W, H))
    if not out.isOpened():
        # mp4 실패 시 avi/XVID로 폴백
        out_path = f"output_{ts}.avi"
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(out_path, fourcc, 30.0, (W, H))
        if not out.isOpened():
            cap.release()
            raise RuntimeError("비디오 파일을 열 수 없습니다. 코덱을 확인하세요.")

    # 스티커 준비
    sticker_dict = {
        1: make_heart(80),
        2: make_star(80),
        3: make_smile(80),
    }
    current_sticker_key = 1
    placed = []  # [(x,y, sticker_bgra), ...]

    filter_mode = '0'  # '0','g','s','c','e','b'

    # 마우스 콜백
    def on_mouse(event, x, y, flags, param):
        nonlocal placed, current_sticker_key
        if event == cv2.EVENT_LBUTTONDOWN:
            sticker = sticker_dict[current_sticker_key]
            placed.append((x, y, sticker.copy()))
        elif event == cv2.EVENT_RBUTTONDOWN and placed:
            placed.pop()  # 우클릭: 마지막 스티커 제거(편의)

    win = "OpenCV 실시간 필터 캠 (ESC: 종료/저장)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    help_lines = [
        "[필터] 0:원본  g:그레이스케일  s:세피아  c:카툰  e:엣지  b:블러",
        "[스티커 선택] 1:하트  2:별  3:스마일   [마우스 좌클릭: 붙이기 / 우클릭: 마지막 제거]",
        "[종료/저장] ESC"
    ]

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 좌우반전(자연스러운 셀프뷰)
        frame = cv2.flip(frame, 1)

        # 필터 적용
        filtered = apply_filter(frame, filter_mode)

        # 스티커 합성
        composed = filtered.copy()
        for (x, y, st) in placed:
            alpha_blend(composed, st, (x, y))

        # UI 안내 텍스트
        ui = composed
        y0 = 24
        for line in help_lines:
            cv2.putText(ui, line, (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(ui, line, (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
            y0 += 22

        # 현재 상태 뱃지
        status = f"Filter:{filter_mode}  Sticker:{current_sticker_key}  (frames:{len(placed)})"
        cv2.rectangle(ui, (8, H-34), (8 + 360, H-8), (0,0,0), -1)
        cv2.putText(ui, status, (16, H-14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)

        cv2.imshow(win, ui)

        # 파일로 기록(필터/스티커가 적용된 최종 화면)
        out.write(ui)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key in (ord('0'),):
            filter_mode = '0'
        elif key in (ord('g'), ord('G')):
            filter_mode = 'g'
        elif key in (ord('s'), ord('S')):
            filter_mode = 's'
        elif key in (ord('c'), ord('C')):
            filter_mode = 'c'
        elif key in (ord('e'), ord('E')):
            filter_mode = 'e'
        elif key in (ord('b'), ord('B')):
            filter_mode = 'b'
        elif key in (ord('1'),):
            current_sticker_key = 1
        elif key in (ord('2'),):
            current_sticker_key = 2
        elif key in (ord('3'),):
            current_sticker_key = 3

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"[완료] 동영상 저장: {out_path}")

if __name__ == "__main__":
    main()
