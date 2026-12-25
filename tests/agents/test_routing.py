import pytest

from copilot.agents import routing


def S(route="internal_it", verdict="sufficient", rewrites=0, q="how do I vpn", **extra):
    return {"classification": {"route": route}, "private_grade": {"verdict": verdict, **extra},
            "rewrite_count": rewrites, "original_query": q}


@pytest.mark.parametrize("route,expected", [
    ("credential_request", "refuse_credential"), ("unrelated", "abstain"), ("internal_it", "private_retrieve"),
    ("sensitive", "private_retrieve"), ("both", "private_retrieve"), ("external_current", "private_retrieve")])
def test_after_classify(route, expected):
    assert routing.after_classify({"classification": {"route": route}}) == expected


@pytest.mark.parametrize("state,expected", [
    (S(), "generate_answer"),
    (S(verdict="insufficient"), "rewrite_query"),
    (S(verdict="partial"), "rewrite_query"),
    (S(verdict="insufficient", rewrites=2), "abstain"),
    (S(verdict="partial", rewrites=2), "generate_answer"),
    (S("external_current", "insufficient"), "external_search"),
    (S("external_current", "sufficient"), "external_search"),
    (S("both", "sufficient"), "external_search"),
    (S("both", "insufficient"), "external_search"),
    (S("sensitive", "insufficient", rewrites=2), "abstain"),
    (S("internal_it", "insufficient", rewrites=2, missing_is_public_product_knowledge=True), "external_search"),
    (S("internal_it", "insufficient", rewrites=2, company_specific_policy=True), "abstain"),
    (S("internal_it", "insufficient", rewrites=2, q="our internal policy on laptops"), "abstain"),
    # grader flag on the outside-world route no longer vetoes the web; the regex still does
    (S("external_current", "insufficient", company_specific_policy=True), "external_search"),
    (S("external_current", "sufficient", company_specific_policy=True), "external_search"),
    (S("external_current", "insufficient", q="our internal policy on Teams outages"), "abstain"),
    (S("external_current", "insufficient", company_specific_policy=True, q="our internal policy on Teams outages"), "abstain"),
    # the flag keeps blocking the other routes
    (S("sensitive", "insufficient", rewrites=2, company_specific_policy=True), "abstain"),
    (S("both", "insufficient", company_specific_policy=True), "abstain"),
])
def test_after_grade_private(state, expected):
    assert routing.after_grade_private(state, max_rewrites=2) == expected


def test_after_external():
    base = S("external_current", "insufficient")
    assert routing.after_external_search({**base, "external_results": [{"id": "W1"}]}) == "grade_external"
    assert routing.after_external_search({**base, "external_results": []}) == "abstain"
    assert routing.after_external_search({**S("both", "sufficient"), "external_results": []}) == "generate_answer"
    assert routing.after_grade_external({**base, "external_grade": {"accepted": ["W1"]}}) == "generate_answer"
    assert routing.after_grade_external({**base, "external_grade": {"accepted": []}}) == "abstain"
    assert routing.after_grade_external({**S("both", "partial"), "external_grade": {"accepted": []}}) == "generate_answer"


def test_after_validate():
    assert routing.after_validate({"validation": {"passed": True}}, 1) == "audit_log"
    assert routing.after_validate({"validation": {"passed": False}, "correction_count": 1}, 1) == "generate_answer"
    assert routing.after_validate({"validation": {"passed": False}, "correction_count": 2}, 1) == "abstain"
    assert routing.after_validate({"validation": {"passed": False}, "correction_count": 1}, 0) == "abstain"
