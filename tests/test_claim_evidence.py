from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"backend"))
import claim_evidence as ce
import workbench as w
from report_findings import findings


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(ce,"encode_texts",lambda inputs:None)
    monkeypatch.setattr(ce,"stance_scores",lambda pairs:None)


def test_headline_and_opinion_cannot_establish_claim():
    def provider(query):
        return [dict(title="Apollo 11 landed on the Moon.",url="https://example.org/news",source="Daily",kind="Headline")]
    result=ce.lookup("Apollo 11 landed on the Moon. In my opinion, exploration is worthwhile.",
                     [("news",provider)],lambda *a,**k:pytest.fail("Unexpected fetch"))
    assert [r["verdict"] for r in result["claims"]]==["Insufficient evidence","Unverifiable"]
    assert result["items"][0]["stance"]=="Unverified"
    assert "comparison" not in result["items"][0]


def test_origin_policy_and_redirects_are_checked():
    calls=[]
    def fetch(url, **kwargs):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return b"User-agent: *\nDisallow: /restricted",url
        kwargs["guard"](url)
        kwargs["guard"]("https://second.example/restricted")
    with pytest.raises(ValueError,match="restrictions"):
        ce.crawl("https://first.example/article",fetch)
    assert "https://second.example/robots.txt" in calls


def test_verified_rating_belongs_to_exact_claim_and_publisher(monkeypatch):
    text="The council approved bridge repairs."
    row=dict(title=text,source="FactCheck.org",url="https://www.factcheck.org/post",kind="Published fact-check excerpt")
    def page(source,fetch):
        return dict(source,link_status="retrieved",published="",passages=[text],reviews=[(text,"True")])
    monkeypatch.setattr(ce,"article",page)
    provider=lambda q:[row]
    assess=lambda claim:ce.lookup(claim,[("facts",provider)],None)["claims"][0]["verdict"]
    assert assess(text)=="Genuine"
    assert assess("The council never approved bridge repairs.")=="Insufficient evidence"
    row["url"]="https://other.example/article"
    assert assess(text)=="Insufficient evidence"


def test_coverage_prevents_whole_document_verdict():
    report=dict(mode="all",input_kind="text",signals=[w.signal("fake_news",.99,"article pattern")],
                evidence={"items":[],"claims":[{"verdict":"Fake"}],"coverage_limited":True})
    assert findings(report,"More than one claim.")["classification"]=="Insufficient evidence"


def test_provider_failure_and_missing_stance_have_explicit_states():
    def fail(query):
        raise OSError("unavailable")
    r=ce.lookup("The council approved bridge repairs.",[("news",fail)],None)
    assert r["providers"][0]["status"]=="unavailable"
    c=ce.comparison("The council approved bridge repairs.",["The council voted against bridge repairs."])
    assert c["assessment"]=="Inconclusive" and c["method"]=="semantic model unavailable"
