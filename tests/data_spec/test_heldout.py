"""The held-out layout does not overlap consumed documents."""

from common.data.spec import heldout as H


def test_legacy_after_used_layout_is_proven_against_every_plan_and_topup():
    plans_used = [{"de": 30}, {"de": 100}]
    topup_used = {"de": 130}
    held_ok = H.after_used_ranges(H.largest_consumed(plans_used + [topup_used]), docs=5)
    consumed = {"mid": {"de": H.StreamRange(0, 30)}, "large": {"de": H.StreamRange(0, 100)}, "topup": {"de": H.StreamRange(100, 130)}}
    assert held_ok["de"] == H.StreamRange(130, 135) and H.check_layout(held_ok, consumed) == []
    stale = H.after_used_ranges({"de": 100}, docs=5)
    problems = H.check_layout(stale, consumed)
    assert problems == ["topup/de: consumed [100, 130) overlaps held-out [100, 105)"]
    mid_only = H.after_used_ranges({"de": 30}, docs=5)
    assert any(p.startswith("large/de") for p in H.check_layout(mid_only, consumed))
