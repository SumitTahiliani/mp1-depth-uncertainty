"""The val split must be room-disjoint from training and identical across runs.

    uv run pytest tests/test_split.py -v
"""
from pathlib import Path

from mp1.data import room_id, split_sync_scenes


def fake_pairs():
    scenes = ["kitchen_0028a", "kitchen_0028b", "bedroom_0001", "office_0003c",
              "office_0003d", "bathroom_0010", "study_0002", "cafe_0001a",
              "living_room_0019", "dining_room_0007", "home_office_0005", "classroom_0004"]
    return [(Path(f"/x/{s}/rgb_{i:05d}.jpg"), Path(f"/x/{s}/sync_depth_{i:05d}.png"))
            for s in scenes for i in range(50)]


def test_room_id_merges_sessions():
    assert room_id(Path("/x/kitchen_0028b/rgb_1.jpg")) == "kitchen_0028"
    assert room_id(Path("/x/living_room_0019/rgb_1.jpg")) == "living_room_0019"


def test_split_is_room_disjoint_and_deterministic():
    train, val, train_eval = split_sync_scenes(fake_pairs(), val_frac=0.25, seed=0,
                                               val_max_frames=40, train_eval_frames=10)
    train_rooms = {room_id(p[0]) for p in train}
    val_rooms = {room_id(p[0]) for p in val}
    assert val and not (train_rooms & val_rooms)        # no room on both sides
    assert len(val) <= 40 and len(train_eval) == 10
    assert set(train_eval) <= set(train)
    assert split_sync_scenes(fake_pairs(), 0.25, 0, 40, 10)[1] == val   # same split every run
