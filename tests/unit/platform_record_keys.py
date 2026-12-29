"""The key sets of real platform records, shared by the BACK-6964 round-trip tests.

Captured on dev by the functional audit of main b4bba1e2 (run
20261202-163019-9545) from the get, list, create and update answers of
get_customers, manage_customers, get_agents, manage_agents, get_cost_controls
and manage_cost_controls. Only key names are kept. Each tuple is one distinct
key set a record of that resource came back with; sending any such record back
whole as update data must pass ``ResourceFields.refuse_unknown``.
"""

from typing import Any, Dict, Tuple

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

#: The key sets of real product, source, credential and usage meter records
#: (BACK-7681), captured on dev by the functional audit of 2026-12-17 (run
#: 20261217-091310-59219) from the get, list, create and update answers of
#: get_products, manage_products, get_sources, manage_sources, get_credentials,
#: manage_credentials, get_usage_meters and manage_usage_meters.
CATALOG_RECORD_KEYS: Dict[str, Tuple[Tuple[str, ...], ...]] = {
    "products": (
        (
            "_links", "apimConfigurationId", "apimGroupId", "audienceRestriction", "code",
            "comingSoon", "comingSoonText", "created", "description", "descriptionAsHTML",
            "displayPriority", "environment", "externalId", "externalLabel", "id",
            "invoiceManagement", "label", "logo", "meteringModels", "name",
            "notificationAddressesOnInvoice", "notifyClientOnInvoice",
            "notifyClientTrialAboutToExpire", "owner", "paymentConfigurationId",
            "paymentSource", "performanceDefinition", "plan", "portalId", "portalLabel",
            "preview", "pricingDescription", "pricingDescriptionAsHTML", "published",
            "resourceType", "shortDescription", "shortDescriptionAsHTML", "sourceConfiguration",
            "sources", "subscriptionAllowMidPeriodCancellation", "subscriptionCount",
            "syncedToGateway", "tags", "team", "terms", "tierQuotaNotificationThreshold",
            "updated", "version",
        ),
    ),
    "sources": (
        (
            "_links", "assetUsageIdentifier", "autoDiscoveryEnabled", "created", "description",
            "descriptionAsHTML", "devPortalLink", "environment", "externalId",
            "externalUsagePlanId", "id", "label", "logoURL", "metadata",
            "meteringElementDefinitions", "meteringId", "method", "name", "owner", "products",
            "resource", "resourceType", "sourceClassifications", "sourceType",
            "syncedWithApiGateway", "tags", "team", "type", "updated", "version",
        ),
    ),
    "credentials": (
        (
            "_links", "created", "externalId", "externalSecret", "id", "identityProvider",
            "label", "name", "organization", "resourceType", "subscriber", "subscriptions",
            "tags", "team", "updated",
        ),
    ),
    "usage_meters": (
        (
            "_links", "created", "description", "id", "isSystem", "label", "name",
            "resourceType", "team", "type", "updated",
        ),
    ),
}


#: The ids a credential write sends, and the record its answer shows each one as.
_CREDENTIAL_REFERENCES = {"subscriberId": "subscriber", "organizationId": "organization", "teamId": "team"}


def credential_as_answered(stored: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    """A credential update's answer in the shape the platform gives it, when it applies the body.

    Only keys of the captured record come back: the write-only ids return as the
    records they link, ``subscriptionIds`` as ``subscriptions``, and the label is
    set to the name (``CredentialResource.label``).
    """
    (record_keys,) = CATALOG_RECORD_KEYS["credentials"]
    answer = {**stored, **{key: value for key, value in body.items() if key in record_keys}}
    for sent_as, answered_as in _CREDENTIAL_REFERENCES.items():
        if body.get(sent_as) is not None:
            answer[answered_as] = {"id": body[sent_as]}
    if body.get("subscriptionIds") is not None:
        answer["subscriptions"] = [{"id": subscription_id} for subscription_id in body["subscriptionIds"]]
    answer["label"] = answer.get("name")
    return answer
