from qdrant_client.http.models import MatchAny, MatchValue

from sourceqa.retrieval.filters import build_payload_filter


def test_build_payload_filter_handles_scalar_and_list_values() -> None:
    payload_filter = build_payload_filter(
        {"topic": "deployments", "doc_type": ["guide", "runbook"]}
    )
    assert payload_filter is not None
    assert len(payload_filter.must) == 2
    assert isinstance(payload_filter.must[0].match, MatchValue)
    assert isinstance(payload_filter.must[1].match, MatchAny)
