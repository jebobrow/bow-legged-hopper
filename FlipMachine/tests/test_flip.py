"""Smoke tests for FlipMachine: python -m pytest tests (about a minute)."""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "flip"))
import config.flip_defaults  # noqa: F401

def test_model_builds():
    import mujoco
    from config.robot import load_config
    from model.builder import build_xml
    m = mujoco.MjModel.from_xml_string(build_xml(load_config(), dt=2e-4, string=True))
    assert m.body("upper").id > 0 and m.geom("arm_tip2").id > 0

def test_flip_from_hopping():
    os.chdir(os.path.join(ROOT, "flip"))
    from seq import Seq, NOMINAL, set_motor
    from seqctl import Policy
    set_motor()
    T = json.load(open("seq_nominalC.json"))["target"]
    r = Seq(dict(NOMINAL, axis="pitch")).go(Policy(json.load(open("seqmapsC_hop.json")), T, active=("D1", "D2")), 3.0, pre=2.0, hand="td3")
    assert 340 < r["flip_deg"] < 370
    assert r["fail"] is None
