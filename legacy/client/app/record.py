# -*- coding: utf-8 -*-
import os, json, cv2
from typing import List, Dict
import numpy as np

def ensure_dirs(root:str):
    os.makedirs(root, exist_ok=True)
    os.makedirs(os.path.join(root,"meta"), exist_ok=True)
    os.makedirs(os.path.join(root,"frames"), exist_ok=True)

def save_calib(root:str, fx, fy, width, height, fov):
    calib = dict(camera=dict(fx=fx, fy=fy, cx=width/2.0, cy=height/2.0,
                             width=width, height=height, fov=fov))
    with open(os.path.join(root,"meta","calib.json"),"w",encoding="utf-8") as f:
        json.dump(calib,f,ensure_ascii=False,indent=2)

def save_rgb(path:str, bgra:np.ndarray):
    if bgra is None: return
    bgr = bgra[:,:,:3]
    cv2.imwrite(path, bgr)

def save_gt2d_coco(path:str, boxes:List[Dict], W:int, H:int):
    anns=[]
    for i,b in enumerate(boxes,1):
        x1,y1,x2,y2=b["bbox"]
        anns.append(dict(
            id=i, image_id=1, category_id=b.get("category_id",0),
            bbox=[int(x1),int(y1),int(x2-x1+1),int(y2-y1+1)],
            area=int(b.get("area",(x2-x1+1)*(y2-y1+1))),
            iscrowd=0, inst_id=int(b.get("inst_id",-1)),
            depth_est=float(b.get("depth_est",0.0))
        ))
    data=dict(
        images=[dict(id=1,width=W,height=H,file_name="rgb.png")],
        annotations=anns,
        categories=[dict(id=0,name="vehicle"), dict(id=1,name="bicycle"), dict(id=2,name="motorcycle")]
    )
    with open(path,"w",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
