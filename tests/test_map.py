import unittest
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from tgi_snake.terrain import Corridor,WIDTH
from tgi_snake.model import write_scene,source_geometry

class MapTests(unittest.TestCase):
    def test_maps(self):
        for seed in range(20):
            c = Corridor(seed,12)
            self.assertEqual(WIDTH,1.0)
            self.assertEqual(len(c.obstacles),12)
            self.assertTrue(np.all(np.abs(np.diff(c.headings))<=np.pi/2))
            self.assertTrue(np.all(np.diff(c.points[:,0])>0))
            self.assertTrue(all(.05<=b.height<=.20 for b in c.obstacles))
            self.assertAlmostEqual(float(c.project(c.goal)[0]),c.goal_station,places=4)
            self.assertTrue(np.allclose(c.project(c.points)[1],0))
    def test_scene(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"scene.xml"
            c=Corridor()
            write_scene(c,path)
            root=ET.parse(path).getroot()
            self.assertIsNotNone(root.find("./worldbody/geom[@name='floor']"))
            self.assertEqual(len(root.findall(".//joint")),4)
            self.assertEqual(len(source_geometry()),34)
            for m in root.findall("./asset/mesh"):
                self.assertTrue(Path(m.get("file")).exists())
            self.assertTrue(all(root.find(f".//geom[@name='{b.name}']") is not None for b in c.obstacles))

if __name__=="__main__":
    unittest.main()
