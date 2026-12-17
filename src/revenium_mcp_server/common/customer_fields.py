"""The required and optional fields, and the field values, the customer help names per resource type.

Read by the create schemas the customers tool, ``CustomerSchemaDiscovery`` and
``CapabilityDiscovery`` publish, so every capability answer names the same
required and optional fields, each one the platform's resource has. The create,
its dry run and validate refuse a required field that is absent before any
request, except where ``CUSTOMER_REQUIRED_FIELD_CONDITIONS`` says when the field
may be left out.

A subscriber's ``roles`` is never required of the caller: the subscriber
create always fills it. A user's ``firstName`` and ``roles`` are required, as the
platform's user create requires them, unless ``auto_generate`` fills them.
"""

from typing import Any, Dict

from ..models import UserRole

#: The customer resource types; every per-type table in this module and the write guards is keyed by these.
CUSTOMER_TYPES = ("users", "subscribers", "organizations", "teams")

USER_ROLES = tuple(role.value for role in UserRole)
DEFAULT_ROLE = UserRole.ROLE_API_CONSUMER.value
SUBSCRIBER_ROLES = (DEFAULT_ROLE,)
ORGANIZATION_TYPES = ("CONSUMER",)
DEFAULT_ORGANIZATION_CURRENCY = "USD"

USER_ROLE_NOTE = (
    f"roles takes the role the customer asks for, {DEFAULT_ROLE} or "
    f"{UserRole.ROLE_READ_ONLY.value}; grant {UserRole.ROLE_TENANT_ADMIN.value} only when "
    f"the customer explicitly asks for an administrator; with auto_generate on, an "
    f"omitted roles is set to {DEFAULT_ROLE}"
)
SUBSCRIBER_OTHER_ROLE_REFUSED = (
    "the platform ignores any other role sent for a subscriber, so a subscriber create or "
    "update naming another role is refused before anything is sent; to give a person "
    "another role, create a user (resource_type='users')"
)
SUBSCRIBER_ONE_ROLE_RULE = f"A subscriber has one role, {DEFAULT_ROLE}; {SUBSCRIBER_OTHER_ROLE_REFUSED}"
SUBSCRIBER_ROLE_NOTE = (
    f"An omitted roles is set to {DEFAULT_ROLE}, the only role a subscriber takes; "
    f"{SUBSCRIBER_OTHER_ROLE_REFUSED}"
)

CUSTOMER_REQUIRED_FIELDS = {
    "users": ("email", "firstName", "lastName", "roles"),
    "subscribers": ("email", "organizationIds"),
    "organizations": ("name",),
    "teams": ("name",),
}

USER_LAST_NAME_FROM_EMAIL = (
    "may be left out when auto_generate (on by default) can take it from the email: "
    "the part before @ has two or more words separated by . or _ (the first.last@ "
    "form, for example john.doe@acme.com)"
)

USER_FIRST_NAME_FROM_EMAIL = (
    "may be left out when auto_generate (on by default) can take it from the email: "
    "the email has a single @, and the first word before it becomes the first name "
    "(john.doe@acme.com gives John)"
)

USER_ROLES_FROM_AUTO_GENERATE = (
    f"may be left out while auto_generate is on (the default), which sets {DEFAULT_ROLE}"
)

CUSTOMER_REQUIRED_FIELD_CONDITIONS: Dict[str, Dict[str, str]] = {
    "users": {
        "firstName": USER_FIRST_NAME_FROM_EMAIL,
        "lastName": USER_LAST_NAME_FROM_EMAIL,
        "roles": USER_ROLES_FROM_AUTO_GENERATE,
    },
    "subscribers": {},
    "organizations": {},
    "teams": {},
}

CUSTOMER_OPTIONAL_FIELDS = {
    "users": (
        "phoneNumber",
        "teamIds",
        "homepagePreference",
        "primaryUser",
        "subscriberId",
        "canAuthorReports",
    ),
    "subscribers": ("firstName", "lastName", "roles", "phoneNumber", "subscriberId"),
    "organizations": (
        "externalId",
        "billingEmail",
        "billingPhoneNumber",
        "emailAddress",
        "phoneNumber",
        "address1",
        "address2",
        "city",
        "state",
        "postalCode",
        "country",
        "url",
        "logo",
        "currency",
        "remittanceInstructions",
        "domainAliases",
        "parentId",
        "types",
        "metadata",
        "sourceAutoDiscoveryEnabled",
        "elementDefinitionAutoDiscoveryEnabled",
    ),
    "teams": ("billingEmail", "emailAddress", "phoneNumber", "url", "currency", "parentId", "metadata"),
}

CUSTOMER_BUSINESS_RULES = (
    "Email addresses must be unique within the system",
    "Organization names should be unique within the team",
    f"Users require a firstName, which {USER_FIRST_NAME_FROM_EMAIL}",
    f"Users require a lastName, which {USER_LAST_NAME_FROM_EMAIL}",
    f"Users require roles, which {USER_ROLES_FROM_AUTO_GENERATE}",
    "A subscriber names the organizations it belongs to in organizationIds",
    SUBSCRIBER_ONE_ROLE_RULE,
    "A user names the teams it belongs to in teamIds",
    "With auto_generate on, an organization created without types or currency gets "
    f"{', '.join(ORGANIZATION_TYPES)} and {DEFAULT_ORGANIZATION_CURRENCY}",
    "Organizations can have hierarchical structures with parent-child relationships",
    "Teams can have hierarchical structures within a Revenium tenant (Enterprise accounts only)",
    "A field the resource does not have is refused before anything is sent",
)


def customer_create_schema(resource_type: str) -> Dict[str, Any]:
    """The required and optional create fields of a customer resource type, with when a required one may be left out."""
    return {
        "required": list(CUSTOMER_REQUIRED_FIELDS[resource_type]),
        "required_field_conditions": dict(CUSTOMER_REQUIRED_FIELD_CONDITIONS[resource_type]),
        "optional": list(CUSTOMER_OPTIONAL_FIELDS[resource_type]),
    }
