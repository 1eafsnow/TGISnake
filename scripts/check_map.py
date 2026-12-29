from pathlib import Path
import sys
import argparse
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tgi_snake.terrain import Corridor
from tgi_snake.model import write_scene,source_geometry
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--obstacles",type=int,default=12)
    p.add_argument("--output",default="corridor.xml")
    args = p.parse_args()
    c = Corridor(args.seed,args.obstacles)
    write_scene(c,args.output)
    print(json.dumps(dict(length=c.length,width=1.0,walls=len(c.walls),obstacles=len(c.obstacles),
                          height=[b.height for b in c.obstacles],robot_contacts=len(source_geometry())),indent=2))
