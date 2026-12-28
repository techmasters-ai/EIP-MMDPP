"""The prose accepted for a scan type is the prose the schema tells the model to map."""

from typing import get_args

import pytest

from app.services.enum_support import (
    SCAN_TYPE_PHRASES,
    scan_type_is_described,
    scan_type_is_stated,
)
from ontology_bundles.air_defense_v3.extraction_schemas.radar_identity import RadarIdentityPass


def test_every_accepted_phrase_is_quoted_in_the_schema_description():
    record = get_args(RadarIdentityPass.model_fields["radar_systems"].annotation)[0]
    description = record.model_fields["scan_type"].description.casefold()
    for value, phrases in SCAN_TYPE_PHRASES.items():
        assert value in record.model_fields["scan_type"].description
        for phrase in phrases:
            assert f"'{phrase}'" in description, phrase


@pytest.mark.parametrize(
    "text",
    [
        "This model has no rotating antenna.",
        "It does not use a rotating antenna.",
        "A radar without a rotating antenna.",
        "A non-rotating antenna.",
        "The radar has no mechanically rotating antenna.",
        "It no longer uses a rotating antenna.",
        "It is not fitted with a rotating antenna.",
        "Радар без кругового обзора: no circular scan.",
    ],
)
def test_a_denied_scan_type_is_not_stated(text):
    assert not scan_type_is_described("CIRCULAR", text)
    assert not scan_type_is_stated("CIRCULAR", text)


@pytest.mark.parametrize(
    "text",
    [
        "No. 5 has a rotating antenna.",
        "It has no IFF. A rotating antenna is fitted.",
        "No, it uses a rotating antenna.",
    ],
)
def test_a_denial_of_something_else_does_not_count(text):
    assert scan_type_is_described("CIRCULAR", text)


@pytest.mark.parametrize(
    "text",
    [
        "A radar with no IFF but a rotating antenna.",
        "It has no IFF and a rotating antenna.",
        "There is no doubt the rotating antenna is used.",
        "Not only a rotating antenna but also a dish.",
    ],
)
def test_a_negator_that_refers_to_something_else_does_not_deny(text):
    assert scan_type_is_described("CIRCULAR", text)
