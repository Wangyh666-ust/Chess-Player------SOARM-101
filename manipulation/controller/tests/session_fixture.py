"""Temporary inputs for device-free startup and game dispatch tests."""
from robot_calibration.collection.collect_robot_calibration import UNITS
from robot_calibration.records import ARM, JOINTS, write_json


def write_mock_session(directory):
    profile = directory / 'profile.json'
    limits = directory / 'limits.json'
    session = directory / 'mock-session.json'
    joints = {name: dict(sign=1, scale=1, offset_deg=0) for name in ARM}
    write_json(profile, dict(joint_order=list(ARM), joint_mapping=dict(joints=joints)))
    write_json(limits, dict(units=UNITS, limits=dict.fromkeys(JOINTS, [0, 1])))
    write_json(session, dict(profile=str(profile), limits=str(limits), hardware={},
                             initial=dict.fromkeys(JOINTS, 0)))
    return session
