# -*- coding: utf-8 -*-
import numpy as np
import cv2

def draw_rgb(rgb_bgr, boxes, text=""):
    img = rgb_bgr.copy()
    for b in boxes:
        x1,y1,x2,y2 = b["bbox"]
        cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
    if text:
        cv2.putText(img, text, (16,36), cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,0),2)
    return img

def draw_inst(inst_bgra, boxes):
    H, W = inst_bgra.shape[0], inst_bgra.shape[1]
    vis = np.zeros((H, W, 3), np.uint8)
    R = inst_bgra[:,:,2].astype(np.int32)
    G = inst_bgra[:,:,1].astype(np.int32)
    B = inst_bgra[:,:,0].astype(np.int32)
    iid = ((G & 0xFF) << 8) | (B & 0xFF)
    VEHICLE_TAGS = {13,14,15,16,18,19}
    veh = np.isin(R, list(VEHICLE_TAGS))
    uniq = np.unique(iid[veh])
    for u in uniq:
        if u==0: continue
        color = (int((u*37)%255), int((u*57)%255), int((u*97)%255))
        vis[(iid==u)&veh] = color
    for b in boxes:
        x1,y1,x2,y2=b["bbox"]; cv2.rectangle(vis,(x1,y1),(x2,y2),(0,255,0),2)
    return vis
