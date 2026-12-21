#!/usr/bin/env python3
"""Color segmentation and 2-D principal-axis estimates, in image coordinates."""
from pathlib import Path
import cv2
import numpy as np
import json

ROOT = Path(__file__).resolve().parent.parent
COLORS = {
    'red': [((0, 85, 45), (10, 255, 255)), ((170, 85, 45), (179, 255, 255))],
    'yellow': [((15, 90, 55), (33, 255, 255))],
    'green': [((34, 65, 35), (90, 255, 255))],
    'blue': [((90, 65, 35), (130, 255, 255))],
}
DRAW = {'red': (70,70,240), 'yellow': (0,200,240), 'green': (60,205,60), 'blue': (255,125,30)}

def run(path):
    frame = cv2.imread(str(path))
    if frame is None: raise RuntimeError(f'Unable to read {path}')
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    annotated = frame.copy(); objects=[]
    kernel = np.ones((9,9), np.uint8)
    for name, ranges in COLORS.items():
        mask = np.zeros((h,w), np.uint8)
        for lo, hi in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if area < h*w*0.004: continue
            one = np.zeros((h,w), np.uint8); cv2.drawContours(one, [cnt], -1, 255, -1)
            ys,xs = np.where(one > 0)
            pts = np.column_stack((xs,ys)).astype(np.float64)
            mean,evec,evals = cv2.PCACompute2(pts, mean=None)
            cx,cy = mean[0]; major = evec[0]
            ratio = float(evals[0,0] / max(evals[1,0], 1e-9))
            angle = float(np.degrees(np.arctan2(major[1], major[0])) % 180)
            angle = round(angle, 1) if ratio >= 1.2 else None
            x,y,bw,bh = cv2.boundingRect(cnt)
            cv2.drawContours(annotated, [cnt], -1, DRAW[name], 4)
            cv2.circle(annotated, (round(cx),round(cy)), 6, (255,255,255), -1)
            if angle is not None:
                length = int(min(max(bw,bh)*0.32, 130))
                end = (round(cx + major[0]*length),round(cy + major[1]*length))
                start = (round(cx - major[0]*length),round(cy - major[1]*length))
                cv2.line(annotated, start, end, (255,255,255), 4)
            label=f'{name} ({int(cx)}, {int(cy)})' + (f' {angle:.0f}deg' if angle is not None else ' round')
            tx=max(0,x); ty=max(28,y-9)
            cv2.putText(annotated,label,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,0.75,(0,0,0),5,cv2.LINE_AA)
            cv2.putText(annotated,label,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,0.75,(255,255,255),2,cv2.LINE_AA)
            objects.append({'color':name,'center_xy_pixels':[round(cx,1),round(cy,1)],'area_px2':round(area), 'pca_axis_degrees_clockwise_from_right':angle,'pca_eigenvalue_ratio':round(ratio,2),'bbox_xywh':[x,y,bw,bh]})
    cv2.imwrite(str(ROOT/'hsv'/f'{path.stem}_hsv.jpg'),annotated)
    return {'image':path.name,'width':w,'height':h,'objects':objects}

if __name__=='__main__':
    result=[run(p) for p in sorted((ROOT/'images').glob('*.png'))]
    (ROOT/'hsv'/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))
