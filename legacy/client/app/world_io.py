# -*- coding: utf-8 -*-
import os, json, random
from typing import List, Optional
import carla

def ensure_map(client, current_world, map_name: str):
    if not map_name: return current_world
    try:
        cur = current_world.get_map().name
        if cur.endswith(map_name): return current_world
    except: pass
    print(f"[Map] load {map_name}")
    return client.load_world(map_name)

def spawn_ego_and_sensors(world, bp, cfg):
    spawns = world.get_map().get_spawn_points()
    if not spawns: raise RuntimeError("no spawn points")
    ego_bp = bp.find("vehicle.tesla.model3"); ego_bp.set_attribute("role_name","hero")
    ego = world.try_spawn_actor(ego_bp, spawns[0]) or world.spawn_actor(ego_bp, spawns[0])
    return ego

def spawn_npcs(world, bp, tm_port: int, num:int) -> List[carla.Actor]:
    spawns = world.get_map().get_spawn_points()
    if not spawns: return []
    veh_bps = [b for b in bp.filter("vehicle.*") if b.has_attribute("number_of_wheels")]
    random.shuffle(spawns)
    spawned=[]
    for sp in spawns[1:]:
        if len(spawned)>=num: break
        bpv = random.choice(veh_bps) if veh_bps else bp.find("vehicle.tesla.model3")
        try:
            v = world.try_spawn_actor(bpv, sp)
            if v is None: continue
            v.set_autopilot(True, tm_port)
            spawned.append(v)
        except: pass
    print(f"[NPC] Spawned {len(spawned)}/{num} vehicles (autopilot on).")
    return spawned

def clear_world_vehicles(world):
    try:
        actors = world.get_actors().filter("vehicle.*"); n=0
        for a in actors:
            try: a.destroy(); n+=1
            except: pass
        if n: print(f"[Clear] removed {n} vehicles.")
    except Exception as e:
        print("[Clear] vehicles fail:", e)

def record_one_step(world, ego: carla.Actor):
    et = ego.get_transform()
    step=dict(ego=dict(transform=dict(
        location=[et.location.x, et.location.y, et.location.z],
        rotation=[et.rotation.roll, et.rotation.pitch, et.rotation.yaw]
    )), npcs=[])
    for a in world.get_actors().filter("vehicle.*"):
        if a.id==ego.id: continue
        tr=a.get_transform()
        step["npcs"].append(dict(type=a.type_id, transform=dict(
            location=[tr.location.x,tr.location.y,tr.location.z],
            rotation=[tr.rotation.roll,tr.rotation.pitch,tr.rotation.yaw]
        )))
    return step

def load_route(path:str):
    with open(path,"r",encoding="utf-8") as f:
        return json.load(f)

def init_route_first_frame(world, bp, ego, steps):
    spawned=[]
    if not steps: return []
    first = steps[0]
    for n in first.get("npcs",[]):
        try:
            tpid=n.get("type","vehicle.tesla.model3")
            try: vbp=bp.find(tpid)
            except:
                bps=bp.filter(tpid); vbp=bps[0] if bps else bp.find("vehicle.tesla.model3")
            loc=n["transform"]["location"]; rot=n["transform"]["rotation"]
            tr=carla.Transform(carla.Location(*loc), carla.Rotation(roll=rot[0],pitch=rot[1],yaw=rot[2]))
            v=world.try_spawn_actor(vbp,tr)
            if v: spawned.append(v)
        except: pass
    try: ego.set_autopilot(False); ego.set_simulate_physics(False)
    except: pass
    for v in spawned:
        try: v.set_autopilot(False); v.set_simulate_physics(False)
        except: pass
    print(f"[Route-init] Spawned {len(spawned)} NPCs from route.")
    return spawned
