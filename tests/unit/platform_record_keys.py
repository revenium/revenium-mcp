"""The key sets of real platform records, shared by the BACK-6964 round-trip tests.

Captured on dev by the functional audit of main b4bba1e2 (run
20261202-163019-9545) from the get, list, create and update answers of
get_customers, manage_customers, get_agents, manage_agents, get_cost_controls
and manage_cost_controls. Only key names are kept. Each tuple is one distinct
key set a record of that resource came back with; sending any such record back
whole as update data must pass ``ResourceFields.refuse_unknown``.
"""

from typing import Dict, Tuple

PLATFORM_RECORD_KEYS: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "users": (
        (
            "_links", "canAuthorReports", "canViewPromptData", "created", "defaultTeamId",
            "email", "firstName", "homepagePreference", "id", "label", "lastName",
            "navCustomization", "persona", "phoneNumber", "primaryUser", "resourceType",
            "roles", "scheduledForDeletionAt", "subscriberId", "teams", "tenant", "tenantId",
            "updated",
        ),
    ),
    "subscribers": (
        (
            "_links", "created", "email", "firstName", "id", "label", "lastName",
            "organizations", "phoneNumber", "primaryUser", "resourceType", "roles",
            "subscriberId", "tenant", "updated",
        ),
        (
            "_links", "created", "email", "firstName", "id", "label", "lastName",
            "organizations", "phoneNumber", "primaryUser", "resourceType", "subscriberId",
            "tenant", "updated",
        ),
    ),
    "organizations": (
        (
            "_links", "address1", "address2", "billingEmail", "billingPhoneNumber",
            "callCountElementDefinition", "city", "country", "created", "currency",
            "domainAliases", "elementDefinitionAutoDiscoveryEnabled", "emailAddress",
            "externalId", "id", "label", "logo", "metadata", "name", "parent", "phoneNumber",
            "postalCode", "remittanceInstructions", "resourceType", "sourceAutoDiscoveryEnabled",
            "state", "tenant", "types", "updated", "url",
        ),
        (
            "address1", "address2", "billingEmail", "billingPhoneNumber",
            "callCountElementDefinition", "city", "country", "created", "currency",
            "domainAliases", "elementDefinitionAutoDiscoveryEnabled", "emailAddress",
            "externalId", "id", "label", "logo", "metadata", "name", "parent", "phoneNumber",
            "postalCode", "remittanceInstructions", "resourceType", "sourceAutoDiscoveryEnabled",
            "state", "tenant", "types", "updated", "url",
        ),
    ),
    "teams": (
        (
            "_links", "accountConfiguration", "address1", "address2", "aiDataIngested",
            "billingEmail", "billingPhoneNumber", "callCountElementDefinition", "city",
            "country", "created", "currency", "domainAliases",
            "elementDefinitionAutoDiscoveryEnabled", "emailAddress", "externalId", "id",
            "invoiceHoldingPeriod", "invoiceHoldingPeriodCount", "isDemo", "label", "logo",
            "metadata", "name", "parent", "phoneNumber", "postalCode", "promptCaptureEnabled",
            "remittanceInstructions", "resourceType", "sourceAutoDiscoveryEnabled", "state",
            "tenant", "types", "updated", "url", "useV2InvoiceDataLoading", "userCount",
        ),
    ),
    "agents": (
        (
            "_links", "created", "description", "displayName", "id", "label", "metadata",
            "owner", "resourceType", "source", "team", "telemetryKey", "updated",
        ),
    ),
    "cost_controls": (
        (
            "_links", "action", "aiAnomaly", "created", "createdAs", "createdBy", "denyMessage",
            "description", "enabled", "filters", "groupBy", "hardLimit", "id", "label",
            "metricType", "modifiedAs", "modifiedBy", "name", "notificationChannelIds",
            "notificationEmails", "resourceType", "shadowMode", "team", "updated",
            "warnOnlyUntil", "warnThreshold", "windowType",
        ),
    ),
}
