from futstats.models import Detection


def test_foot_point_is_bottom_center():
    d = Detection((10, 20, 30, 60), "player", 0.9)
    assert d.foot_point() == (20.0, 60.0)
