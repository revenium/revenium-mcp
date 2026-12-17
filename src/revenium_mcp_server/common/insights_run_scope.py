"""What an Insights analysis run covers, shared by the tool's published descriptions and its own help."""

INSIGHTS_RUN_SCOPE = (
    "From platform release 2.30.0, Insights covers app and agent spend and leaves "
    "coding-assistant spend out, except assistant calls billed per call through a "
    "cloud provider; coding-assistant savings are on Priorities and each assistant's page."
)
"""Joined from the platform's descriptions of filterIncludeCodingAssistants and
filterIncludeCodingAssistantsForCostDetectors on POST /api/v2/insights/runs
(specs/openapi/isotope.json), which both read "Accepted for compatibility and ignored"."""
