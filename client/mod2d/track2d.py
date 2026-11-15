# -*- coding: utf-8 -*-
from typing import List, Dict

def box_iou(a, b):
    ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
    ix1,iy1=max(ax1,bx1),max(ay1,by1); ix2,iy2=min(ax2,bx2),min(ay2,by2)
    if ix2<ix1 or iy2<iy1: return 0.0
    inter=(ix2-ix1+1)*(iy2-iy1+1)
    aarea=(ax2-ax1+1)*(ay2-ay1+1); barea=(bx2-bx1+1)*(by2-by1+1)
    return inter/max(1.0,(aarea+barea-inter))

def bbox_to_cxcywh(b):
    x1,y1,x2,y2 = b
    return ( (x1+x2)/2.0, (y1+y2)/2.0, (x2-x1+1), (y2-y1+1) )

def cxcywh_to_bbox(c):
    cx,cy,w,h = c
    x1 = int(round(cx - w/2.0)); y1 = int(round(cy - h/2.0))
    x2 = int(round(cx + w/2.0)); y2 = int(round(cy + h/2.0))
    return [x1,y1,x2,y2]

class TinyTrackerCV:
    def __init__(self, ema_alpha=0.5, miss_tolerance=3, match_iou=0.25, vel_alpha=0.6):
        self.alpha = float(ema_alpha)
        self.vel_alpha = float(vel_alpha)
        self.miss_tol = int(miss_tolerance)
        self.match_iou_default = float(match_iou)
        self.match_iou = float(match_iou)
        self.tracks = {}; self.next_id = 1; self.allow_create = True

    def predict_track_bbox(self, tr, dt_pix=(0.0,0.0), W=1920, H=1080):
        vx = tr.get("vx", 0.0) + dt_pix[0]; vy = tr.get("vy", 0.0) + dt_pix[1]
        x1,y1,x2,y2 = tr["bbox"]
        x1 = int(round(x1 + vx)); x2 = int(round(x2 + vx))
        y1 = int(round(y1 + vy)); y2 = int(round(y2 + vy))
        x1 = max(0, min(W-1, x1)); x2 = max(0, min(W-1, x2))
        y1 = max(0, min(H-1, y1)); y2 = max(0, min(H-1, y2))
        if x2<x1: x1,x2=x2,x1
        if y2<y1: y1,y2=y2,y1
        return [x1,y1,x2,y2]

    def update(self, dets: List[Dict], W:int, H:int, yaw_dx_pix: float) -> List[Dict]:
        predicted_bboxes = {tid: self.predict_track_bbox(tr, dt_pix=(yaw_dx_pix,0.0), W=W, H=H)
                            for tid,tr in self.tracks.items()}
        unmatched = set(self.tracks.keys()); matches=[]
        for di, d in enumerate(dets):
            db = d["bbox"]; best_iou, best_tid = 0.0, None
            for tid in list(unmatched):
                tb = predicted_bboxes[tid]; iou = box_iou(tb, db)
                if iou > best_iou: best_iou, best_tid = iou, tid
            if best_tid is not None and best_iou >= self.match_iou:
                matches.append((best_tid, di)); unmatched.discard(best_tid)

        for tid, di in matches:
            d = dets[di]
            cx,cy,w,h = bbox_to_cxcywh(d["bbox"])
            pcx,pcy,pw,ph = bbox_to_cxcywh(predicted_bboxes[tid])
            a = self.alpha
            nx = a*cx + (1-a)*pcx; ny = a*cy + (1-a)*pcy
            nw = a*w  + (1-a)*pw;  nh = a*h  + (1-a)*ph
            nb = cxcywh_to_bbox((nx,ny,nw,nh))
            nb[0] = max(0, min(W-1, nb[0])); nb[2] = max(0, min(W-1, nb[2]))
            nb[1] = max(0, min(H-1, nb[1])); nb[3] = max(0, min(H-1, nb[3]))
            meas_vx = (cx - pcx); meas_vy = (cy - pcy)
            old_vx = self.tracks[tid].get("vx", 0.0); old_vy = self.tracks[tid].get("vy", 0.0)
            na = self.vel_alpha
            nvx = na*meas_vx + (1-na)*old_vx; nvy = na*meas_vy + (1-na)*old_vy

            self.tracks[tid]["prev_bbox"] = self.tracks[tid]["bbox"]
            self.tracks[tid]["bbox"] = nb
            self.tracks[tid]["vx"] = nvx; self.tracks[tid]["vy"] = nvy
            self.tracks[tid]["cls"]  = d["category_id"]
            self.tracks[tid]["last_seen"] = 0
            self.tracks[tid]["depth_est"] = float(d.get("depth_est",0.0))

        matched_det_idx = {di for _,di in matches}
        for di, d in enumerate(dets):
            if di in matched_det_idx: continue
            if not (self.allow_create or (not self.allow_create and d.get("category_id",0) in (1,2))):
                continue
            tid = self.next_id; self.next_id += 1
            self.tracks[tid] = dict(
                bbox=d["bbox"].copy(), prev_bbox=d["bbox"].copy(),
                cls=int(d["category_id"]), depth_est=float(d.get("depth_est",0.0)),
                last_seen=0, vx=0.0, vy=0.0
            )

        remove=[]
        for tid in self.tracks:
            if tid in [t for t,_ in matches]: continue
            self.tracks[tid]["last_seen"] = self.tracks[tid].get("last_seen",0)+1
            self.tracks[tid]["bbox"] = self.predict_track_bbox(self.tracks[tid], dt_pix=(yaw_dx_pix,0.0), W=W, H=H)
            if self.tracks[tid]["last_seen"] > self.miss_tol:
                remove.append(tid)
        for tid in remove: self.tracks.pop(tid, None)

        outs=[]
        for tid,tr in self.tracks.items():
            x1,y1,x2,y2 = tr["bbox"]
            if x2 < x1: x1,x2 = x2,x1
            if y2 < y1: y1,y2 = y2,y1
            outs.append(dict(
                tid=int(tid), bbox=[x1,y1,x2,y2], category_id=tr["cls"],
                inst_id=-1, area=(x2-x1+1)*(y2-y1+1),
                depth_est=tr.get("depth_est",0.0), last_seen=int(tr.get("last_seen",0))
            ))
        return outs
