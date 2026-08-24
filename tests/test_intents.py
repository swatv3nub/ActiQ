"""Tests for intent classification and parameter extraction (spec §11, §19)."""

import datetime

from actiq.agent.intents import Intent, classify_intent, extract_params


def test_commute_intent():
    intent, domains = classify_intent("When should I leave for office to reach by 9 AM?")
    assert intent == Intent.COMMUTE
    assert "commute" in domains


def test_desk_intent():
    intent, _ = classify_intent("Do I have a desk booked today?")
    assert intent == Intent.DESK


def test_meeting_intent():
    intent, _ = classify_intent("What meetings do I have after lunch?")
    assert intent == Intent.MEETING


def test_team_intent():
    intent, _ = classify_intent("Who from my team is in the office today?")
    assert intent == Intent.TEAM


def test_knowledge_intent():
    intent, _ = classify_intent("What is the policy for visitor parking access?")
    assert intent == Intent.KNOWLEDGE


def test_mixed_intent_multi_domain():
    query = (
        "I need to reach the office by 9, have a meeting at 10, "
        "and want a desk near my team."
    )
    intent, domains = classify_intent(query)
    assert intent == Intent.MIXED
    assert {"commute", "meeting", "desk"} <= set(domains)


def test_general_intent_fallback():
    intent, _ = classify_intent("hello there")
    assert intent == Intent.GENERAL


def test_extract_arrive_by_time():
    params = extract_params("When should I leave to reach the office by 9 AM?")
    assert params.arrive_by == datetime.time(9, 0)


def test_extract_arrive_by_pm():
    params = extract_params("I want to arrive by 2:30 pm")
    assert params.arrive_by == datetime.time(14, 30)


def test_extract_after_lunch():
    params = extract_params("What meetings do I have after lunch?")
    assert params.after_time == datetime.time(13, 30)


def test_extract_desk_feature_and_near_team():
    params = extract_params("Find me a standing desk near my team before my 10 AM meeting")
    assert params.desk_feature == "standing_desk"
    assert params.near_team is True
    assert params.before_time == datetime.time(10, 0)


def test_target_date_defaults_to_today():
    params = extract_params("any commute question")
    assert params.target_date == datetime.date.today()
