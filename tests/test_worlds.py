"""월드 생성 도구 테스트 (Gazebo 없이 실행): 표적 기체, 환경 프리셋, 하늘 감시 월드, 무작위 배치.

실행:  python3 -m unittest discover tests -v
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import aircraft  # noqa: E402
import bird  # noqa: E402
import environment  # noqa: E402
import gt_sensor  # noqa: E402
import location  # noqa: E402
import make_air_world  # noqa: E402
import scenery  # noqa: E402
import soak  # noqa: E402
import make_layout  # noqa: E402
import make_sky_world  # noqa: E402
import make_world  # noqa: E402

PLANE = """<?xml version="1.0"?><sdf version="1.9"><model name="plane">
  <include merge="true"><uri>model://wing</uri><pose>1 0 0 0 0 0</pose></include>
  <link name="base_link"><pose>0 0 0.5 0 0 0</pose>
    <visual name="body"><pose>0.2 0 0 0 0 0</pose><geometry><box><size>1 0.2 0.2</size></box></geometry>
      <material><script><uri>file://old.material</uri></script><diffuse>1 0 0 1</diffuse></material></visual>
    <collision name="c"><geometry><box><size>1 1 1</size></box></geometry></collision>
  </link>
  <joint name="hinge" type="revolute"><pose relative_to="base_link">0 1 0 0 0 0</pose><parent>base_link</parent><child>flap</child></joint>
  <link name="flap"><pose relative_to="hinge">0 0 0 0 0 1.5707963</pose>
    <visual name="flap"><pose>0.1 0 0 0 0 0</pose><geometry><mesh><uri>model://plane/meshes/flap.dae</uri></mesh></geometry></visual></link>
  <plugin filename="motor" name="motor"/>
</model></sdf>"""
WING = """<?xml version="1.0"?><sdf version="1.9"><model name="wing">
  <link name="wing"><visual name="w"><geometry><box><size>0.3 2 0.05</size></box></geometry></visual></link>
</model></sdf>"""


def fake_models(root: Path) -> Path:
    for name, text in (("plane", PLANE), ("wing", WING), ("x500", WING), ("rc_cessna", PLANE), ("advanced_plane", PLANE),
                       ("standard_vtol", PLANE), ("tiltrotor", PLANE)):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "model.sdf").write_text(text, encoding="utf-8")
    return root


class Aircraft(unittest.TestCase):
    def test_pose_math_round_trip(self):
        for rpy in ((0.3, -0.5, 1.2), (0, 0, 3.0), (-1.0, 0.4, -2.0)):
            back = aircraft.to_rpy(aircraft.rotation(*rpy))
            for a, b in zip(rpy, back):
                self.assertAlmostEqual(a, b, places=6)
        # 북쪽을 보는(90도 돈) 틀 안에서 앞으로 1m 는 바깥에서 y 로 1m
        pos, _ = aircraft.compose(aircraft.parse_pose("0 0 0 0 0 1.5707963"), aircraft.parse_pose("1 0 0 0 0 0"))
        self.assertAlmostEqual(pos[0], 0, places=5)
        self.assertAlmostEqual(pos[1], 1, places=5)

    def test_collects_only_visuals_with_resolved_poses(self):
        with tempfile.TemporaryDirectory() as d:
            visuals = aircraft.collect_visuals(fake_models(Path(d)), "plane")
        self.assertEqual(len(visuals), 3)                       # 포함된 날개 1 + 몸통 1 + 플랩 1 (충돌체·플러그인 제외)
        wing, body, flap = visuals
        self.assertEqual([round(v, 3) for v in wing["pose"][0]], [1, 0, 0])           # include 의 pose
        self.assertEqual([round(v, 3) for v in body["pose"][0]], [0.2, 0, 0.5])       # 링크 + 비주얼
        # 플랩: 몸통(0,0,0.5) -> 관절(+y 1m) -> 90도 돌아간 링크 -> 비주얼 0.1m 앞 = y 로 0.1m 더
        self.assertEqual([round(v, 3) for v in flap["pose"][0]], [0, 1.1, 0.5])
        self.assertIsNone(body["material"].find("script"))      # 옛 재질 스크립트는 뺀다
        self.assertIsNotNone(body["material"].find("diffuse"))

    def test_flying_model_is_valid_and_scaled(self):
        with tempfile.TemporaryDirectory() as d:
            visuals = aircraft.collect_visuals(fake_models(Path(d)), "plane")
        pose, linear, angular = aircraft.orbit((50, 0), 20, 30, 10)
        model = ET.fromstring(aircraft.flying_model_xml("t", visuals, pose, linear, angular, label=7, scale=2.0))
        self.assertEqual(len(model.findall("link/visual")), 3)
        self.assertEqual(model.findtext("link/gravity"), "false")
        self.assertIsNone(model.find("link/collision"))
        self.assertEqual(model.find("link/visual[@name='v1']/geometry/box/size").text, "2 0.4 0.4")
        self.assertEqual(model.find("link/visual[@name='v2']/geometry/mesh/scale").text, "2 2 2")
        self.assertEqual(model.find("link/visual[@name='v1']/pose").text.split()[0], "0.40000")   # 위치도 2배
        plugins = {p.get("filename"): p for p in model.findall("plugin")}
        self.assertEqual(plugins["gz-sim-label-system"].findtext("label"), "7")
        self.assertEqual(plugins["gz-sim-velocity-control-system"].findtext("initial_linear").split()[0], "10.0000")

    def test_orbit_starts_on_circle_heading_along_it(self):
        pose, linear, (_, _, yaw_rate) = aircraft.orbit((60, 10), 35, 22, 14, start_deg=90)
        x, y, z, _, _, heading = (float(v) for v in pose.split())
        self.assertAlmostEqual(math.hypot(x - 60, y - 10), 35, places=2)
        self.assertEqual(z, 22)
        self.assertAlmostEqual(heading, math.pi, places=4)       # 원의 맨 위(북쪽)에서 반시계로 돌면 서쪽을 본다
        self.assertAlmostEqual(yaw_rate, 14 / 35, places=5)
        _, _, clockwise = aircraft.orbit((60, 10), 35, 22, 14, start_deg=90, clockwise=True)
        self.assertAlmostEqual(clockwise[2], -14 / 35, places=5)

    def test_banked_turn_stays_level(self):
        """기울인 채 돌아도 위에서 본 회전 속도는 그대로여야 수평 원이 유지된다."""
        for clockwise in (False, True):
            pose, _, angular = aircraft.orbit((60, 10), 35, 22, 14, clockwise=clockwise, bank=True)
            roll = float(pose.split()[3])
            self.assertAlmostEqual(abs(roll), math.atan2(14 * 14, 9.81 * 35), places=4)
            self.assertEqual(roll > 0, clockwise)                 # 오른쪽으로 돌 때 오른쪽 날개가 내려간다
            rot = aircraft.rotation(roll, 0, 0)
            world = [sum(rot[i][k] * angular[k] for k in range(3)) for i in range(3)]
            self.assertAlmostEqual(world[0], 0, places=4)
            self.assertAlmostEqual(world[1], 0, places=4)
            self.assertAlmostEqual(world[2], (-1 if clockwise else 1) * 14 / 35, places=4)
        self.assertLessEqual(aircraft.bank_angle(40, 10), aircraft.MAX_BANK)

    def test_real_px4_models_if_installed(self):
        models = Path.home() / "PX4-Autopilot" / "Tools" / "simulation" / "gz" / "models"
        if not (models / "x500").is_dir():
            self.skipTest("PX4 가 설치되지 않은 환경")
        for name in ("x500", "rc_cessna", "standard_vtol"):
            self.assertGreater(len(aircraft.collect_visuals(models, name)), 3)


class Environment(unittest.TestCase):
    WORLD = """<sdf version="1.9"><world name="w">
    <scene><ambient>0.4 0.4 0.4 1</ambient><background>0.7 0.7 0.7 1</background></scene>
    <model name="ground_plane"><link name="link"><visual name="v"><geometry><plane/></geometry>
      <material><ambient>0.8 0.8 0.8 1</ambient><diffuse>0.8 0.8 0.8 1</diffuse></material></visual></link></model>
    <light name="sunUTC" type="directional"><direction>0 0.6 -0.8</direction><diffuse>0.9 0.9 0.9 1</diffuse></light>
    </world></sdf>"""

    def test_presets_are_complete(self):
        self.assertGreaterEqual(len(environment.names()), 5)
        for name in environment.names():
            p = environment.load(name)
            for key in ("sun_direction", "sun", "ambient", "background"):
                self.assertEqual(len(p[key]), 3, f"{name}.{key}")
            self.assertLess(p["sun_direction"][2], 0, f"{name}: 해가 지평선 아래")
        self.assertIsNone(environment.load("default"))
        with self.assertRaises(SystemExit):
            environment.load("없는프리셋")

    def test_apply_replaces_scene_sun_and_ground(self):
        out, missed = environment.apply(self.WORLD, environment.load("night"))
        self.assertEqual(missed, [])
        world = ET.fromstring(out).find("world")
        self.assertTrue(world.findtext("scene/ambient").startswith("0.035"))
        self.assertEqual(world.find("light").get("name"), "sunUTC")                    # 이름은 그대로
        self.assertTrue(world.findtext("light/diffuse").startswith("0.070"))
        self.assertTrue(world.findtext("model/link/visual/material/diffuse").startswith("0.300"))
        self.assertEqual(len(world.findall("scene")), 1)
        self.assertEqual(len(world.findall("light")), 1)

    def test_default_changes_nothing_and_missing_parts_are_reported(self):
        self.assertEqual(environment.apply(self.WORLD, None), (self.WORLD, []))
        _, missed = environment.apply("<sdf><world name='w'></world></sdf>", environment.load("dusk"))
        self.assertEqual(len(missed), 3)


class Location(unittest.TestCase):
    def test_presets_and_custom_coordinates(self):
        seoul = location.resolve("seoul")
        self.assertAlmostEqual(seoul["lat"], 37.56555)
        self.assertAlmostEqual(seoul["lon"], 126.97789)
        for name in location.names():                        # 한국 프리셋은 한반도 남쪽 범위 안에 있어야 한다
            p = location.resolve(name)
            if name != "zurich":
                self.assertTrue(33 <= p["lat"] <= 38.7 and 124.5 <= p["lon"] <= 131, name)
        self.assertEqual(location.resolve("36.35,127.38")["alt"], 0.0)
        self.assertEqual(location.resolve("36.35, 127.38, 60")["alt"], 60.0)
        self.assertIsNone(location.resolve("default"))
        self.assertIsNone(location.resolve(None))
        for bad in ("없는곳", "36.35", "136.0,127.0", "36,127,1,2"):
            with self.assertRaises(SystemExit):
                location.resolve(bad)

    def test_apply_replaces_or_inserts_world_origin(self):
        busan = location.resolve("busan")
        out = location.apply(Environment.WORLD.replace("</world>", """<spherical_coordinates>
            <latitude_deg>47.39</latitude_deg><longitude_deg>8.54</longitude_deg><elevation>488</elevation>
            </spherical_coordinates></world>"""), busan)
        world = ET.fromstring(out).find("world")
        self.assertEqual(len(world.findall("spherical_coordinates")), 1)
        self.assertEqual(world.findtext("spherical_coordinates/latitude_deg"), "35.1796")
        self.assertEqual(world.findtext("spherical_coordinates/world_frame_orientation"), "ENU")
        inserted = ET.fromstring(location.apply(Environment.WORLD, busan)).find("world")   # 좌표 항목이 없던 월드
        self.assertEqual(inserted.findtext("spherical_coordinates/longitude_deg"), "129.0756")
        self.assertEqual(location.apply(Environment.WORLD, None), Environment.WORLD)


class SkyWorld(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.models = fake_models(Path(self._tmp.name))
        self.config = json.loads((REPO / "config" / "sky.json").read_text(encoding="utf-8"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_default_config_builds_a_valid_world(self):
        xml, active = make_sky_world.build(self.config, self.models, "day", "3class")
        world = ET.fromstring(xml.encode()).find("world")
        names = [m.get("name") for m in world.findall("model")]
        self.assertIn("sky_cam", names)
        for t in self.config["targets"]:
            self.assertIn(t["name"], names)
        sensors = {s.get("type"): s for s in world.findall("model[@name='sky_cam']/link/sensor")}
        self.assertEqual(sensors["camera"].findtext("topic"), "sky_cam/image")
        self.assertEqual(sensors["boundingbox_camera"].findtext("topic"), "gt_boxes")
        # 두 센서의 화각과 해상도가 같아야 정답 박스가 영상과 맞는다
        self.assertEqual(sensors["camera"].findtext("camera/horizontal_fov"),
                         sensors["boundingbox_camera"].findtext("camera/horizontal_fov"))
        self.assertEqual(sensors["camera"].findtext("camera/image/width"),
                         sensors["boundingbox_camera"].findtext("camera/image/width"))
        self.assertEqual(list(active["groups"]), ["fixed_wing", "multirotor", "vtol"])   # 정제 데이터셋과 같은 순서
        self.assertEqual({o["group"] for o in active["objects"]}, {"fixed_wing", "multirotor", "vtol"})
        labels = [o["label"] for o in active["objects"]]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertNotIn("balloon", [o["name"] for o in active["objects"]])               # 방해 물체는 정답이 아니다

    def test_camera_looks_up(self):
        xml, _ = make_sky_world.build(self.config, self.models, "day", "3class")
        pose = ET.fromstring(xml.encode()).findtext("world/model[@name='sky_cam']/pose").split()
        self.assertLess(float(pose[4]), 0)          # 음수 pitch = 위를 봄

    def test_two_class_scheme_scores_vtol_as_fixed_wing(self):
        _, active = make_sky_world.build(self.config, self.models, "day", "2class")
        self.assertEqual(list(active["groups"]), ["fixed_wing", "multirotor"])
        self.assertIn("vtol", active["groups"]["fixed_wing"])
        self.assertEqual({o["group"] for o in active["objects"]}, {"fixed_wing", "multirotor"})

    def test_duplicate_labels_are_rejected(self):
        self.config["targets"][1]["label"] = self.config["targets"][0]["label"]
        with self.assertRaises(SystemExit):
            make_sky_world.build(self.config, self.models, "day", "3class")

    def test_random_targets_are_repeatable_and_in_front_of_camera(self):
        a, b, c = (make_sky_world.random_targets(10, s) for s in (3, 3, 4))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len({t["label"] for t in a}), 10)
        self.assertEqual({t["group"] for t in a}, {"fixed_wing", "multirotor", "vtol"})
        for t in a:
            self.assertGreater(t["center"][0], 15)                 # 카메라 앞쪽
            self.assertGreaterEqual(t["altitude"], 4)
            self.assertGreaterEqual(t["radius"], t["speed"] * 2.0 - 0.2)    # 급선회 금지 (반올림 여유)
        self.config["targets"] = a
        ET.fromstring(make_sky_world.build(self.config, self.models, "dusk", "3class")[0].encode())

    def test_approaching_targets_head_for_the_camera_and_arrive_in_turn(self):
        incoming = make_sky_world.random_approaches(4, seed=2, window=80, delay=0)
        self.assertEqual(incoming, make_sky_world.random_approaches(4, seed=2, window=80, delay=0))
        delayed = make_sky_world.random_approaches(4, seed=2, window=80, delay=30)
        self.assertAlmostEqual(math.hypot(*delayed[0]["start"]) / delayed[0]["speed"],
                               math.hypot(*incoming[0]["start"]) / incoming[0]["speed"] + 30, delta=0.5)
        arrivals = []
        for t in incoming:
            distance = math.hypot(*t["start"])
            arrivals.append(distance / t["speed"])
            heading = math.radians(t["heading_deg"])
            # 출발점에서 진행 방향으로 distance 만큼 가면 카메라 위(원점)여야 한다
            self.assertAlmostEqual(t["start"][0] + distance * math.cos(heading), 0, delta=0.5)
            self.assertAlmostEqual(t["start"][1] + distance * math.sin(heading), 0, delta=0.5)
            self.assertGreater(t["start"][0], 0)                    # 카메라 앞쪽에서 온다
        self.assertEqual(arrivals, sorted(arrivals))
        self.assertLess(arrivals[-1], 80)
        self.config["targets"] += incoming
        xml, active = make_sky_world.build(self.config, self.models, "day", "3class")
        ET.fromstring(xml.encode())
        kinds = {o["name"]: o["motion"]["type"] for o in active["objects"]}
        self.assertEqual(kinds[incoming[0]["name"]], "line")
        self.assertEqual(kinds["quad_near"], "orbit")

    def test_works_with_scoring_code(self):
        sys.path.insert(0, str(REPO / "src"))
        from truth import load_objects
        _, active = make_sky_world.build(self.config, self.models, "day", "3class")
        path = Path(self._tmp.name) / "active.json"
        path.write_text(json.dumps(active), encoding="utf-8")
        by_label, class_group = load_objects(path)
        self.assertEqual(by_label[31], {"name": "quad_near", "group": "multirotor"})
        self.assertEqual(class_group["airplane"], "fixed_wing")


class AirWorld(unittest.TestCase):
    """드론 시점 월드: 우리 드론 고도를 바꾸면 표적과 비행 경로가 함께 바뀌어야 한다."""

    DEFAULT = """<?xml version="1.0"?><sdf version="1.9"><world name="default">
      <scene><ambient>0.4 0.4 0.4 1</ambient></scene>
      <model name="ground_plane"><link name="link"><visual name="visual"><geometry><plane><normal>0 0 1</normal>
        <size>500 500</size></plane></geometry><material><ambient>1 1 1 1</ambient></material></visual></link></model>
      <light name="sun" type="directional"><direction>0 0 -1</direction></light></world></sdf>"""

    def build(self, altitude, place="busan"):
        config = json.loads(make_air_world.CONFIG.read_text(encoding="utf-8"))
        for t in config["targets"]:
            t["model"] = "plane"
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("plane", PLANE), ("wing", WING)):
                (Path(d) / name).mkdir()
                (Path(d) / name / "model.sdf").write_text(text, encoding="utf-8")
            xml, active = make_air_world.build(self.DEFAULT, config, Path(d), altitude, "day", "2class",
                                               location.resolve(place), Path(d) / "scenery")
        return config, ET.fromstring(xml).find("world"), active

    def test_targets_follow_our_altitude(self):
        for altitude in (20, 50):
            config, world, active = self.build(altitude)
            self.assertEqual(world.get("name"), "air")
            heights = {o["name"]: o["motion"]["altitude"] - altitude for o in active["objects"]}
            self.assertEqual(heights, {t["name"]: t["height"] for t in config["targets"]})
            self.assertEqual(make_air_world.hover_route(altitude)["legs"][0]["alt"], altitude)

    def test_look_route_sees_every_side_and_avoids_targets_around(self):
        from fly_route import build_waypoints
        points = build_waypoints(json.loads((make_air_world.REPO / "config" / "air_route_look.json").read_text(encoding="utf-8")))
        self.assertEqual({p["yaw"] for p in points}, {45.0 * i for i in range(8)})
        config = json.loads(make_air_world.CONFIG.read_text(encoding="utf-8"))
        data = scenery.load_map(make_air_world.REPO / config["scenery"]["map"], location.resolve("seoul"))
        targets = make_air_world.place_targets({**config, "targets": config["around"]}, 20)
        self.assertEqual(make_air_world.buried_targets(targets, data), [])
        for t in targets:
            for p in points:
                self.assertGreater(abs(t["radius"] - math.dist((p["east"], p["north"]), t["center"])), 5.0, t["name"])

    def test_moving_route_stays_away_from_targets(self):
        from fly_route import build_waypoints
        points = build_waypoints(json.loads((make_air_world.REPO / "config" / "air_route_move.json").read_text(encoding="utf-8")))
        config = json.loads(make_air_world.CONFIG.read_text(encoding="utf-8"))
        for t in make_air_world.place_targets(config, 20):
            for p in points:
                gap = math.dist((p["east"], p["north"]), t["center"]) - t["radius"]
                self.assertGreater(gap, 5.0, (t["name"], p))
        self.assertTrue(all(abs(p["yaw"] - 270) < 2 for p in points))        # 표적이 있는 서쪽을 계속 본다

    def test_targets_stay_above_ground_and_away_from_our_drone(self):
        config, _, active = self.build(5)
        for o in active["objects"]:
            m = o["motion"]
            self.assertGreaterEqual(m["altitude"], make_air_world.MIN_TARGET_ALTITUDE)
            self.assertGreater(math.hypot(*m["center"]) - m["radius"], 5.0)      # 원점에 뜬 우리 드론과 부딪히지 않게

    def test_vtol_scored_as_fixed_wing_and_seoul_origin(self):
        _, world, active = self.build(20, "seoul")
        self.assertEqual({o["group"] for o in active["objects"]}, {"fixed_wing", "multirotor", "bird"})
        self.assertAlmostEqual(float(world.findtext("spherical_coordinates/latitude_deg")), 37.56555)

    def test_birds_have_real_size_and_flap(self):
        points = [p for tris in bird.meshes().values() for tri in tris for p in tri]
        span, length = (max(p[i] for p in points) - min(p[i] for p in points) for i in (1, 0))
        self.assertTrue(1.2 < span < 1.5 and 0.5 < length < 0.7, (span, length))
        inner = [a for _, (a, _) in bird.keyframes(3.0)]
        self.assertTrue(min(inner) < -20 and max(inner) > 35)
        frames = bird.keyframes(3.0)
        self.assertEqual(frames[0][1], frames[-1][1])                  # 되풀이할 때 날개가 튀지 않게
        self.assertEqual([t for t, _ in frames], sorted(t for t, _ in frames))
        ET.fromstring(bird.collada(3.0).split("?>", 1)[1])

    def test_birds_are_scored_and_fly_a_closed_circle(self):
        config = json.loads(make_air_world.CONFIG.read_text(encoding="utf-8"))
        birds = [t for t in config["targets"] if t["group"] == "bird"]
        self.assertEqual({t["model"] for t in birds}, {"bird"})
        with tempfile.TemporaryDirectory() as d:
            for t in make_air_world.place_targets({**config, "targets": birds}, 20):
                actor = ET.fromstring(bird.actor_xml(t, Path(d)))
                self.assertTrue(Path(actor.findtext("skin/filename").removeprefix("file://")).is_file())
                self.assertEqual(actor.findtext("plugin/label"), str(t["label"]))
                poses = [[float(v) for v in p.text.split()] for p in actor.iter("pose")]
                self.assertAlmostEqual(math.dist(poses[0][:3], poses[-1][:3]), 0, places=2)
                self.assertAlmostEqual(math.hypot(poses[5][0] - t["center"][0], poses[5][1] - t["center"][1]), t["radius"], places=2)

    def test_scenery_leaves_target_area_open_and_is_repeatable(self):
        config, world, _ = self.build(20)
        cfg = config["scenery"]
        self.assertEqual({v.get("name") for v in world.findall("model[@name='scenery']/link/visual")},
                         {*scenery.COLORS, "hills"} - {"green", "water"})
        cx, cy, clear = cfg["clear"]
        town = scenery.town(cfg, cfg["seed"])
        for name, mesh in town.items():
            if mesh.triangles and name not in ("road", "marking"):
                nearest = min(math.hypot(p[0] - cx, p[1] - cy) for tri in mesh.triangles for p in tri)
                self.assertGreater(nearest, clear, name)
        for t in make_air_world.place_targets({**config, "heading_deg": 0}, 20):     # 표적의 궤도가 비워 둔 원 안에 들어간다
            self.assertLess(math.hypot(t["center"][0] - cx, t["center"][1] - cy) + t["radius"], clear, t["name"])
        self.assertEqual(town["leaf_dark"].triangles, scenery.town(cfg, cfg["seed"])["leaf_dark"].triangles)

    def test_scenery_faces_point_outward(self):
        """면의 앞뒤가 뒤집히면 화면에서 사라진다. 상자와 원뿔은 바깥, 산은 위를 봐야 한다."""
        def normal_z(tri):
            (ax, ay, _), (bx, by, _), (cx, cy, _) = tri
            return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        box = scenery.Mesh()
        box.box(0, 0, 0, 2, 2, 2)
        self.assertTrue(all(normal_z(t) > 0 for t in box.triangles[:2]))
        cone = scenery.Mesh()
        cone.cone(0, 0, 0, 1, 0, 1, 6)
        hills = scenery.hills({"inner": 800, "outer": 2200, "height": 200}, 1)
        self.assertTrue(all(normal_z(t) > 0 for t in cone.triangles + hills.triangles))


class SeoulMap(unittest.TestCase):
    """서울시청 실제 지도 배경."""

    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(make_air_world.CONFIG.read_text(encoding="utf-8"))
        cls.path = make_air_world.REPO / cls.config["scenery"]["map"]
        cls.data = scenery.load_map(cls.path, location.resolve("seoul"))

    def test_only_used_near_city_hall(self):
        self.assertIsNotNone(self.data)
        self.assertIsNone(scenery.load_map(self.path, location.resolve("busan")))
        self.assertIsNone(scenery.load_map(self.path, None))

    def test_known_landmarks(self):
        named = {b["name"]: b for b in self.data["buildings"] if b["name"]}
        self.assertAlmostEqual(named["롯데호텔서울"]["height"], 150, delta=5)
        x = sum(p[0] for p in named["서울특별시청"]["outline"]) / len(named["서울특별시청"]["outline"])
        y = sum(p[1] for p in named["서울특별시청"]["outline"]) / len(named["서울특별시청"]["outline"])
        self.assertTrue(80 < y < 200 and abs(x) < 80, (x, y))      # 광장 바로 북쪽

    def test_takeoff_and_targets_are_clear_of_buildings(self):
        self.assertEqual(scenery.tallest_near(self.data, 0, 0, 50), 0)
        for altitude in (20, 50, 120):
            self.assertEqual(make_air_world.buried_targets(
                make_air_world.place_targets(self.config, altitude), self.data), [])

    def test_roofs_are_complete(self):
        """오목한 건물도 지붕에 구멍이 없어야 한다: 삼각형 넓이의 합 = 다각형 넓이."""
        for b in self.data["buildings"]:
            o, mesh = b["outline"], scenery.Mesh()
            mesh.polygon(o, 0)
            area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(o, o[1:] + o[:1]))
            self.assertAlmostEqual(sum(scenery.turn(*t) for t in mesh.triangles), area, delta=0.02 * area)


class Soak(unittest.TestCase):
    """장시간 관찰 도구의 누수 계산."""

    def test_slope_per_hour(self):
        self.assertAlmostEqual(soak.slope_per_hour([(t, 1000 + t / 36) for t in range(0, 600, 10)]), 100, places=3)
        self.assertEqual(soak.slope_per_hour([(t, 1000) for t in range(0, 600, 10)]), 0)
        self.assertEqual(soak.slope_per_hour([(0, 1), (10, 5)]), 0)

    def test_speed_drop_is_visible(self):
        clock = [(t, t) for t in range(0, 301, 10)] + [(300 + t, 300 + t / 2) for t in range(10, 301, 10)]
        self.assertEqual(soak.speeds(clock), [(5, 1.0), (10, 0.5)])


class CameraPlacement(unittest.TestCase):
    MODEL = ('<model><link><visual><pose>9 9 9 0 0 0</pose></visual><sensor name="camera" type="camera"><pose>0 0 0 0 0 0</pose>'
             '<camera><horizontal_fov>1.7</horizontal_fov></camera></sensor></link></model>')

    def test_truth_sensor_moves_with_the_camera_and_can_be_restored(self):
        moved = gt_sensor.add(gt_sensor.set_forward(self.MODEL, 0.25), 10)
        self.assertEqual(moved.count("<pose>0.25 0 0 0 0 0</pose>"), 2)      # 카메라와 정답 센서
        self.assertEqual(gt_sensor.set_forward(gt_sensor.remove(moved), 0), self.MODEL)


class Layout(unittest.TestCase):
    def setUp(self):
        self.base = json.loads((REPO / "config" / "objects.json").read_text(encoding="utf-8"))
        self.route = json.loads((REPO / "config" / "route.json").read_text(encoding="utf-8"))

    def test_same_seed_same_layout(self):
        self.assertEqual(make_layout.generate(self.base, self.route, 3), make_layout.generate(self.base, self.route, 3))
        self.assertNotEqual(make_layout.generate(self.base, self.route, 3), make_layout.generate(self.base, self.route, 4))

    def test_layouts_keep_clear_of_the_flight_path(self):
        cx, cy = self.route["look_at"]
        outer = max(leg["radius"] for leg in self.route["legs"] if leg["type"] == "circle")
        for seed in range(12):
            layout = make_layout.generate(self.base, self.route, seed, vehicles=6, people=3, trees=5, buildings=6)
            scored = []
            for o in layout["objects"]:
                x, y = (float(v) for v in o["pose"].split()[:2])
                r = math.hypot(x - cx, y - cy)
                self.assertGreaterEqual(math.hypot(x, y), make_layout.CLEAR_HOME, f"seed {seed}: 이착륙 지점에 물체")
                if o.get("shape") or "tree" in o["name"]:
                    self.assertGreaterEqual(r, outer + 4, f"seed {seed}: 높은 물체가 비행 경로 근처에 있음")
                else:
                    self.assertLess(r, outer, f"seed {seed}: 낮은 물체가 원 밖에 있음")
                if o.get("group"):
                    scored.append((x, y))
            for i, a in enumerate(scored):
                for b in scored[i + 1:]:
                    self.assertGreaterEqual(math.hypot(a[0] - b[0], a[1] - b[1]), make_layout.SPACING - 0.2)
            labels = [o["label"] for o in layout["objects"] if o.get("label")]
            self.assertEqual(len(labels), len(set(labels)))
            self.assertEqual(sum(o.get("group") == "vehicle" for o in layout["objects"]), 6)
            self.assertEqual(sum(o.get("group") == "person" for o in layout["objects"]), 3)

    def test_layout_can_be_turned_into_a_world(self):
        layout = make_layout.generate(self.base, self.route, 1, buildings=3)
        world = ET.fromstring(f"<world>{make_world.fuel_xml(layout)}</world>")
        self.assertEqual(len(world.findall("model")), 3)                       # 건물은 도형
        self.assertEqual(len(world.findall("include")), len(layout["objects"]) - 3)
        labelled = [m for m in world.findall("include") if m.find("plugin") is not None]
        self.assertEqual(len(labelled), sum(1 for o in layout["objects"] if o.get("label")))


if __name__ == "__main__":
    unittest.main()
