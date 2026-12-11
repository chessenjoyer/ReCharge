"""Shared readers and assertions for release checks. No training dependencies."""

import csv
import math

from soh.constants import (
    CHECK_RELEASE_EPSILON as EPSILON,
    CHECK_RELEASE_REPO as REPO,
    CHECK_RELEASE_SCOPES as SCOPES,
    MAX_ENSEMBLE_MODELS as MODEL_LIMIT,
    PROCESSED_RESULTS as ROOT,
)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def equal(left, right):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=EPSILON)
