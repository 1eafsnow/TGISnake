from pathlib import Path
import sys
import argparse
import json
import math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tgi_snake.terrain import DEFAULT_OBSTACLES, add_terrain_arguments, terrain_from_args
from tgi_snake.model import write_scene,source_geometry
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_terrain_arguments(p)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--obstacles",type=int,default=DEFAULT_OBSTACLES)
    p.add_argument("--output",default="terrain.xml")
    args = p.parse_args()
    c = terrain_from_args(args, args.seed)
    write_scene(c,args.output)
    print(json.dumps(dict(length=c.length,mode=args.terrain_mode, bounds=[x.tolist() for x in c.bounds], goal=c.goal.tolist(),spawn_heading_deg=math.degrees(c.spawn_heading),walls=len(c.walls),obstacles=len(c.obstacles),
                          height=[b.height for b in c.obstacles],robot_contacts=len(source_geometry())),indent=2))
