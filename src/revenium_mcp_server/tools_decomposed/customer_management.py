"""Consolidated customer management tool following MCP best practices.

This module consolidates enhanced_customer_tools.py + customer_tools.py into a single
tool with internal composition, following the proven alert/source management template.
"""

import json
from typing import TYPE_CHECKING, Any, Dict, List, NoReturn, Optional, Tuple, Union, cast

if TYPE_CHECKING:
    from ..auth.tenant_context import TenantContext

from loguru import logger
from mcp.types import EmbeddedResource, ImageContent, TextContent

from ..agent_friendly import UnifiedResponseFormatter
from ..auth.api_key_validator import key_state_refusal
from ..client import (
    PrHealthDigestSettingsPayload,
    PrHealthSettingsPayload,
    ReveniumAPIError,
    ReveniumClient,
)
from ..common.error_handling import (
    ErrorCodes,
    ToolError,
    create_structured_missing_parameter_error,
    create_structured_validation_error,
    raise_refusal,
)
from ..common.department_aliases import deprecated_aliases_note
from ..common.formatting import format_page_count_heading
from ..common.metadata_format import refuse_malformed_metadata
from ..common.one_line import PLATFORM_WARNING_MAX_LENGTH, one_line
from ..common.partial_update_handler import PartialUpdateHandler
from ..common.resource_fields import UNKNOWN_FIELDS_NOTE, ResourceFields
from ..common.sample_coverage import (
    describe_sample,
    distinct_ids_in_lists,
    platform_total,
    reference_id,
    share_of_sample,
)
from ..common.update_configs import UpdateConfigFactory
from ..common.customer_fields import (
    CUSTOMER_BUSINESS_RULES,
    CUSTOMER_REQUIRED_FIELD_CONDITIONS,
    CUSTOMER_REQUIRED_FIELDS,
    CUSTOMER_TYPES,
    DEFAULT_ORGANIZATION_CURRENCY,
    DEFAULT_ROLE,
    ORGANIZATION_TYPES,
    SUBSCRIBER_ONE_ROLE_RULE,
    SUBSCRIBER_ROLE_NOTE,
    SUBSCRIBER_ROLES,
    USER_FIRST_NAME_FROM_EMAIL,
    USER_LAST_NAME_FROM_EMAIL,
    USER_ROLE_NOTE,
    USER_ROLES_FROM_AUTO_GENERATE,
    USER_ROLES,
    customer_create_schema,
)
from ..common.customer_filters import (
    CUSTOMER_FILTER_MAPS,
    CUSTOMER_FILTERS_DESCRIPTION,
    customer_list_filters,
)
from ..common.validation import validate_pagination_params
from ..config_store import get_config_value
from ..introspection.metadata import (
    DependencyType,
    ResourceRelationship,
    ToolCapability,
    ToolDependency,
    ToolType,
    UsagePattern,
)
from .coding_assistant_billing_fields import (
    CODING_ASSISTANT_BILLING_READ_ONLY_NOTE,
    CODING_ASSISTANT_BILLING_SEMANTICS_NOTE,
    CODING_ASSISTANT_CONFIRMATION_NOTE,
    present_billing_fields,
)
from .cowork_org_links import (
    COWORK_ORG_FEATURE_GATE_NOTE,
    COWORK_ORG_LINK_EFFECT_NOTE,
    COWORK_ORG_LINK_MODES_NOTE,
    COWORK_ORG_LINK_STATES_NOTE,
    COWORK_ORG_TEAM_SCOPE_NOTE,
    COWORK_ORG_UNLINK_EFFECT_NOTE,
    COWORK_ORG_UNLINK_PREVIEW_NOTE,
    CoworkOrgLinkManager,
    format_cowork_org_links_text,
    format_link_result_text,
    format_unlink_result_text,
)
from .department_admins import (
    DEPARTMENT_ADMIN_ID_NOTE,
    DEPARTMENT_ADMIN_NAME_EFFECT_NOTE,
    DEPARTMENT_ADMIN_PREVIEW_NOTE,
    DEPARTMENT_ADMIN_REMOVE_EFFECT_NOTE,
    DEPARTMENT_ADMIN_VISIBILITY_NOTE,
    NAME_ACTION as NAME_DEPARTMENT_ADMIN,
    REMOVE_ACTION as REMOVE_DEPARTMENT_ADMIN,
    DepartmentTree,
    department_entry_id,
    format_name_admin_text,
    format_remove_admin_text,
    name_preview,
    name_result,
    raise_department_admin_error,
    remove_preview,
    remove_result,
    resolve_admin_person_id,
    unknown_department_error,
    validate_department_id,
)
from .directory_people import (
    DIRECTORY_SEARCH_ACCESS_NOTE,
    DIRECTORY_SEARCH_MATCH_NOTE,
    DIRECTORY_SEARCH_QUERY_NOTE,
    SEARCH_DIRECTORY_PEOPLE,
    DirectoryPeopleSearch,
    format_directory_people_text,
)
from .pr_health_digest_fields import (
    PR_HEALTH_DIGEST_ALERT_NOTE,
    PR_HEALTH_DIGEST_FIELDS,
    PR_HEALTH_DIGEST_FIELDS_NOTE,
    PR_HEALTH_DIGEST_NOT_ADOPTED_NOTE,
    PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE,
    collect_digest_updates,
    digest_input_schema_properties,
    present_digest_fields,
)
from .pr_health_settings_fields import (
    PR_HEALTH_FIELDS_NOTE,
    PR_HEALTH_OMITTED_FIELDS_NOTE,
    PR_HEALTH_OPTIONAL_FIELDS,
    collect_optional_updates,
    diverged_optional_fields,
    present_display_fields,
)
from .unified_tool_base import ToolBase


CUSTOMER_DATA_ARGUMENTS = {
    "organizations": "organization_data",
    "users": "user_data",
    "subscribers": "subscriber_data",
    "teams": "team_data",
}

CUSTOMER_ID_ARGUMENTS = {
    "organizations": "organization_id",
    "users": "user_id",
    "subscribers": "subscriber_id",
    "teams": "team_id",
}

#: The customer types a get may also find by email.
CUSTOMER_TYPES_FOUND_BY_EMAIL = ("users", "subscribers")

CUSTOMER_DATA_READERS = ("create", "update", "validate")


def customer_data_for(resource_type: Optional[str], arguments: Dict[str, Any]) -> Any:
    """The data argument resource_type names, else resource_data; never another type's."""
    data_argument = CUSTOMER_DATA_ARGUMENTS.get(resource_type or "")
    explicit_data = arguments.get(data_argument) if data_argument else None
    if explicit_data is not None:
        return explicit_data
    return arguments.get("resource_data")


def _validate_lookup_email(email: Any, action: str) -> str:
    """Validate that *email* is present and roughly email-shaped for a lookup action.

    The lookup-by-email API returns 404 for both unknown AND malformed emails, so a
    malformed address is indistinguishable from a genuine not-found. We therefore reject
    obviously non-email input client-side before making any request, producing a clear
    structured error instead of a misleading "not found".

    Returns the trimmed email on success; raises ToolError otherwise. The shape check is
    intentionally permissive (a single "@" with non-empty local and domain parts) — it is
    a boundary guard, not RFC 5322 validation.
    """
    if not isinstance(email, str) or not email.strip():
        raise create_structured_missing_parameter_error(
            parameter_name="email",
            action=action,
            examples={
                "usage": f"{action}(email='user@company.com')",
                "valid_formats": ["email should be a valid email address"],
                "example_values": ["joao@acme.com", "admin@company.com"],
            },
        )

    candidate: str = email.strip()
    local, sep, domain = candidate.partition("@")
    # partition splits on the FIRST @ only — a second @ would hide in `domain`,
    # so the single-@ claim needs an explicit count check.
    if not sep or not local or not domain or "@" in domain:
        raise create_structured_validation_error(
            message=f"Invalid email format: {candidate}",
            field="email",
            value=candidate,
            suggestions=[
                "Provide a valid email address with a local and domain part (e.g., 'joao@acme.com')",
                f"Use list(resource_type='...') to discover valid emails, then {action}(email=...)",
            ],
            examples={
                "usage": f"{action}(email='user@company.com')",
                "example_values": ["joao@acme.com", "admin@company.com"],
            },
        )

    return candidate


#: What the platform's user create requires once auto-generation has run, each with
#: the refusal that names it; UserResource holds firstName and lastName @NotBlank and
#: roles @NotEmpty on create.
USER_CREATE_REQUIREMENTS = (
    (
        "firstName",
        "A firstName is required to create a user, given as text. Add it as "
        'resource_data.firstName, for example {"firstName": "John"}. It '
        f"{USER_FIRST_NAME_FROM_EMAIL}.",
    ),
    (
        "lastName",
        "A lastName is required to create a user, given as text. Add it as "
        'resource_data.lastName, for example {"lastName": "Doe"}. It '
        f"{USER_LAST_NAME_FROM_EMAIL}.",
    ),
    (
        "roles",
        "roles is required to create a user. Add it as resource_data.roles, for "
        f'example {{"roles": ["{DEFAULT_ROLE}"]}}. It {USER_ROLES_FROM_AUTO_GENERATE}.',
    ),
)


def _user_requirement_unmet(resource_data: Dict[str, Any], field: str) -> bool:
    if field == "roles":
        return _roles_left_out(resource_data)
    name = resource_data.get(field)
    return not (isinstance(name, str) and name.strip())


def _refuse_incomplete_user_create(resource_data: Any) -> None:
    """Refuse a user create still missing a field the platform requires once auto-generation has run.

    A firstName or lastName that is not non-blank text counts as missing, as a create
    email that is not text does in ``_refuse_incomplete_person_create``.
    """
    if not isinstance(resource_data, dict):
        return
    missing = [
        (field, message)
        for field, message in USER_CREATE_REQUIREMENTS
        if _user_requirement_unmet(resource_data, field)
    ]
    if missing:
        raise_refusal(" ".join(message for _, message in missing), field=missing[0][0])


#: The customer types a create must name, with the noun and example name the refusal uses.
NAMED_CUSTOMER_TYPES = {
    "organizations": ("an organization", "Acme Corp"),
    "teams": ("a team", "Platform"),
}


def _refuse_non_object_data(resource_type: str, resource_data: Any) -> None:
    if not isinstance(resource_data, dict):
        named = NAMED_CUSTOMER_TYPES.get(resource_type)
        example = f'{{"name": "{named[1]}"}}' if named else '{"email": "john.doe@acme.com"}'
        raise_refusal(
            f"resource_data must be an object with the resource fields, for example {example}.",
            field="resource_data",
        )


def _refuse_incomplete_person_create(resource_type: str, resource_data: Any) -> None:
    """Refuse a user or subscriber create that lacks what the server cannot supply.

    The server never generates an email from a name and never picks an organization
    for a subscriber, so both are refused here with the guidance in the message text
    (only the message reaches the caller). Other resource types are left alone.
    """
    if resource_type not in ("users", "subscribers"):
        return

    _refuse_non_object_data(resource_type, resource_data)

    groups: List[str] = []
    field: Optional[str] = None

    email = resource_data.get("email")
    if not (isinstance(email, str) and email.strip()):
        noun = "user" if resource_type == "users" else "subscriber"
        groups.append(
            f"An email is required to create a {noun}, given as text. Add it as "
            'resource_data.email, for example {"email": "john.doe@acme.com"}. '
            "The server does not generate an email from a name."
        )
        field = "email"

    if resource_type == "subscribers":
        organization_ids = resource_data.get("organizationIds")
        if not (
            isinstance(organization_ids, list)
            and organization_ids
            and all(isinstance(o, str) and o.strip() for o in organization_ids)
        ):
            groups.append(
                "A subscriber must name the organization it belongs to. Add "
                "resource_data.organizationIds with one or more organization ids, "
                'for example {"organizationIds": ["<organization id>"]}. To find '
                "the id, call get_customers with action='list' and "
                "resource_type='organizations'. The server does not pick an "
                "organization for you."
            )
            field = field or "organizationIds"

    if groups:
        raise_refusal(" ".join(groups), field=field)


def _refuse_nameless_create(resource_type: str, resource_data: Any) -> None:
    """Refuse an organization or team create without a name given as text, which the platform rejects."""
    named = NAMED_CUSTOMER_TYPES.get(resource_type)
    if named is None or not isinstance(resource_data, dict):
        return
    name = resource_data.get("name")
    if not (isinstance(name, str) and name.strip()):
        noun, example = named
        raise_refusal(
            f"A name is required to create {noun}. Add it as text in "
            f'resource_data.name, for example {{"name": "{example}"}}.',
            field="name",
        )


def refuse_invalid_organization_create(resource_type: str, resource_data: Any) -> None:
    """Refuse an organization create whose metadata the platform would store lost."""
    if resource_type != "organizations" or not isinstance(resource_data, dict):
        return
    refuse_malformed_metadata(resource_data.get("metadata"))


CREATE_TYPE_EXAMPLES = (
    '{"action": "create", "resource_type": "organizations", "resource_data": {"name": "Company"}}',
    '{"action": "create", "resource_type": "subscribers", "resource_data": {"email": "user@company.com", "organizationIds": ["<organization id>"]}}',
)
UPDATE_TYPE_EXAMPLES = (
    "update(resource_type='users', user_id='user_123', user_data={...})",
    "update(resource_type='organizations', organization_id='org_456', organization_data={...})",
)


LIST_TYPE_EXAMPLES = (
    "list(resource_type='organizations')",
    "list(resource_type='subscribers')",
)
GET_TYPE_EXAMPLES = (
    "get(resource_type='organizations', organization_id='org_123')",
    "get(resource_type='subscribers', subscriber_id='sub_456')",
)
DELETE_TYPE_EXAMPLES = (
    "delete(resource_type='organizations', organization_id='org_123')",
    "delete(resource_type='subscribers', subscriber_id='sub_456')",
)
DEPARTMENT_ACTIONS_HINT = {
    "departments": "Departments have their own actions: list_departments(), search_directory_people(), delete_department_person(), clear_department_assignment(), name_department_admin(), remove_department_admin()"
}


def _refuse_unknown_customer_type(
    resource_type: str,
    example_calls: Tuple[str, ...] = CREATE_TYPE_EXAMPLES,
    further_examples: Optional[Dict[str, str]] = None,
) -> None:
    if resource_type in CUSTOMER_TYPES:
        return
    raise create_structured_validation_error(
        message=f"Unknown resource type: {resource_type}",
        field="resource_type",
        value=resource_type,
        suggestions=[
            "Use one of the supported resource types",
            "Check the resource_type parameter for typos",
            "Ensure the resource type is valid for customer management",
        ],
        examples={
            "valid_resource_types": list(CUSTOMER_TYPES),
            "usage": example_calls[0],
            "example_calls": list(example_calls),
            "billing_safety": "BILLING SAFETY: The correct resource type keeps each change on the customer record it is meant for",
            **(further_examples or {}),
        },
    )


def _names_from_email(email: str) -> Optional[List[str]]:
    """The words of an email's part before @, the way auto_generate reads a name from it.

    None when the text does not have exactly one @, which leaves the names unset;
    [] when the part before @ is empty, which makes the first name "User".
    """
    parts = email.split("@")
    if len(parts) != 2:
        return None
    return parts[0].replace(".", " ").replace("_", " ").title().split()


def auto_generated_customer_data(resource_data: Dict[str, Any], resource_type: str) -> Dict[str, Any]:
    """The create data with the fields auto_generate fills where the caller left them out."""
    result = resource_data.copy()

    if resource_type == "organizations" and "name" in result:
        result["currency"] = result.get("currency") or DEFAULT_ORGANIZATION_CURRENCY
        result["types"] = result.get("types") or list(ORGANIZATION_TYPES)
        if result.get("elementDefinitionAutoDiscoveryEnabled") is None:
            result["elementDefinitionAutoDiscoveryEnabled"] = True

    if resource_type in ("users", "subscribers"):
        names = _names_from_email(result["email"]) if "email" in result else None
        if names is not None:
            if _name_left_out(result, "firstName"):
                result["firstName"] = names[0] if names else "User"
            if _name_left_out(result, "lastName") and len(names) > 1:
                result["lastName"] = names[-1]

    if resource_type == "users" and _roles_left_out(result):
        result["roles"] = [DEFAULT_ROLE]

    return result


def _name_left_out(resource_data: Dict[str, Any], field: str) -> bool:
    """Whether a create gives no such name: absent, null or empty text, the only names auto_generate may fill."""
    return resource_data.get(field) in (None, "")


def _roles_left_out(resource_data: Dict[str, Any]) -> bool:
    """Whether a create names no role: roles absent, null or an empty list, the only roles a default may fill."""
    roles = resource_data.get("roles")
    return roles is None or roles == []


def _refuse_malformed_roles(resource_type: str, resource_data: Any) -> None:
    """Refuse a user or subscriber create whose roles is given but is not a list of role names.

    A default fills only a left-out roles, so a malformed one is refused rather than
    replaced by a role the caller never asked for.
    """
    if resource_type not in ("users", "subscribers") or not isinstance(resource_data, dict):
        return
    if _roles_left_out(resource_data):
        return
    roles = resource_data["roles"]
    if isinstance(roles, list) and all(isinstance(role, str) for role in roles):
        return
    raise_refusal(
        "resource_data.roles must be a list of role names given as text, for example "
        f'{{"roles": ["{DEFAULT_ROLE}"]}}, or be left out.',
        field="roles",
    )


def _refuse_roles_a_subscriber_cannot_have(resource_type: str, resource_data: Any) -> None:
    """Refuse a subscriber create or update whose roles is given and names a role outside SUBSCRIBER_ROLES.

    The platform stores every subscriber as an API consumer whatever roles the write
    sends and still answers it with success, so another role would read as granted.
    """
    if resource_type != "subscribers" or not isinstance(resource_data, dict):
        return
    if _roles_left_out(resource_data):
        return
    roles = resource_data["roles"]
    if isinstance(roles, list) and all(role in SUBSCRIBER_ROLES for role in roles):
        return
    raise_refusal(
        f"A subscriber has only the role {DEFAULT_ROLE}. The platform ignores any other role "
        "sent for a subscriber and stores the subscriber as an API consumer, so leave "
        f'resource_data.roles out or send {{"roles": ["{DEFAULT_ROLE}"]}}. To give a person '
        "another role, create a user instead (resource_type='users').",
        field="roles",
    )


def with_default_subscriber_role(subscriber_data: Dict[str, Any]) -> Dict[str, Any]:
    """The subscriber data with roles set to the one role a subscriber takes when the caller left it out.

    The only place a subscriber's role is filled, whatever auto_generate is, so the
    preview shows the roles the create sends.
    """
    if not _roles_left_out(subscriber_data):
        return subscriber_data
    return {**subscriber_data, "roles": [DEFAULT_ROLE]}


# Marketplace-settings support -------------------------------------------------

MARKETPLACE_OPERATIONS = ("add", "remove", "replace")

# Stated on every mutating response because this is not a passive setting: the
# API rewrites the provenance of already-recorded plugin skill usage to match
# the new list, so an accidental omission silently rewrites history.
MARKETPLACE_RECLASSIFICATION_NOTE = (
    "Changing this setting re-classifies existing plugin-sourced skill usage records: "
    "skills from marketplaces now listed as internal become ORGANIZATION, and skills "
    "from marketplaces no longer listed revert to THIRD_PARTY."
)

# The resource carries no version or ETag, so add/remove cannot make their read and
# their PUT atomic. Stated on every mutating response rather than hidden in the docs
# because the failure mode is silent: the losing writer's names simply disappear.
MARKETPLACE_CONCURRENCY_NOTE = (
    "The upstream settings resource offers no version or ETag, so the read-then-PUT this "
    "action performs is not atomic: a concurrent update can interleave and the last full "
    "PUT wins. Re-read with get_marketplace_settings to confirm the stored list."
)

# Raised into the response when the API's echoed list disagrees with what was sent,
# which is the only in-band evidence of a lost update this endpoint can give.
MARKETPLACE_DIVERGENCE_NOTE = (
    "The list the API stored differs from the list this action sent, so another update "
    "landed between the read and the write. The stored list is authoritative; re-read the "
    "settings and re-apply the intended change if it is still needed."
)


def _extract_marketplace_names(settings: Any) -> Optional[List[str]]:
    """Read internalMarketplaceNames out of a marketplace-settings payload.

    Returns None when the payload carries no usable array and the list itself when it
    does, keeping "the field was absent" separate from "the field was an empty list":
    an empty list is a legitimate state here (no marketplace is internal), so callers
    that need a fallback must branch on None rather than on falsiness.
    """
    if isinstance(settings, dict):
        names = settings.get("internalMarketplaceNames")
        if isinstance(names, list):
            return [str(name) for name in names]
    return None


# Not a create template: schema discovery only knows the create payloads, so the
# marketplace-settings action is injected alongside the teams examples by hand.
MARKETPLACE_SETTINGS_EXAMPLE = {
    "name": "Update Team Internal-Marketplace Settings",
    "description": "Mark Claude Code plugin marketplaces as internal (company-owned) for a team",
    "template": {
        "action": "update_marketplace_settings",
        "team_id": "jR2kmLs",
        "marketplace_names": ["acme-internal"],
        "operation": "add",
    },
    "note": MARKETPLACE_RECLASSIFICATION_NOTE,
}

# The example belongs to teams only, so an unfiltered request or an explicit teams
# request gets it and anything else does not.
MARKETPLACE_EXAMPLE_RESOURCE_TYPES = (None, "", "teams")


def _with_marketplace_example(
    payload: Dict[str, Any], resource_type: Optional[str]
) -> Dict[str, Any]:
    """Append the marketplace-settings example to *payload* when the filter allows it.

    Single guard for every return path of CustomerValidator.get_examples so an
    unrecognized resource_type cannot collect the teams-only example.
    """
    if resource_type not in MARKETPLACE_EXAMPLE_RESOURCE_TYPES:
        return payload
    examples = payload.setdefault("examples", [])
    if not isinstance(examples, list):
        return payload
    if MARKETPLACE_SETTINGS_EXAMPLE not in examples:
        examples.append(dict(MARKETPLACE_SETTINGS_EXAMPLE))
    return payload


def _one_line(value: Any) -> str:
    """Flatten an untrusted warning field to a single bounded line of text.

    The platform builds a warning message from values the caller supplied (the
    collision message interpolates the new team's name), and the rendered result
    is plain text an agent reads as status, so an embedded newline must not be
    able to fabricate a second "Warning:" line — or any other line — above the
    success banner; ``one_line`` flattens it and truncates it to
    ``PLATFORM_WARNING_MAX_LENGTH``.
    """
    return one_line(value, PLATFORM_WARNING_MAX_LENGTH)


# Non-blocking warnings the platform attaches to a successful create response
# (ResourceWarning: a stable `code` plus a plain-language `message`). Today only
# create_team raises them, as TEAM_NAME_COLLISION. They arrive inside the created
# resource, which the create branch renders as a raw JSON dump, so they get their
# own lines above it instead of being buried in the payload.
def _format_create_warnings(result: Any) -> str:
    """Render one line per platform warning carried by a create response.

    Returns an empty string when the response carries no usable warnings, so a
    create without warnings renders exactly as it did before. A malformed
    ``warnings`` value (not a list, entries without ``code``/``message``,
    non-string values) is tolerated rather than failing an otherwise successful
    create, and every field goes through ``_one_line`` so one warning is always
    exactly one line.
    """
    if not isinstance(result, dict):
        return ""
    warnings = result.get("warnings")
    if not isinstance(warnings, list):
        return ""

    lines: List[str] = []
    for warning in warnings:
        code = ""
        message = ""
        if isinstance(warning, dict):
            code = _one_line(warning.get("code") or "")
            message = _one_line(warning.get("message") or "")
        elif warning is not None:
            message = _one_line(warning)
        if code and message:
            lines.append(f"Warning: {code} - {message}")
        elif code or message:
            lines.append(f"Warning: {code or message}")

    if not lines:
        return ""
    return "\n".join(lines) + "\n\n"


def _dedupe_marketplace_names(names: List[str]) -> List[str]:
    """Drop duplicates while preserving first-seen order (the array is a set upstream)."""
    return list(dict.fromkeys(names))


def _validate_marketplace_names(value: Any, *, allow_empty: bool) -> List[str]:
    """Validate the marketplace_names argument and return the trimmed names."""
    if value is None:
        raise create_structured_missing_parameter_error(
            parameter_name="marketplace_names",
            action="update_marketplace_settings",
            examples={
                "usage": "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'])",
                "valid_formats": ["marketplace_names must be a list of marketplace name strings"],
                "example_values": [["acme-internal"], ["acme-internal", "revenium-tools"]],
                "operations": "operation='add' (default) merges into the current list, 'remove' subtracts, 'replace' overwrites it",
                "side_effect": MARKETPLACE_RECLASSIFICATION_NOTE,
            },
        )

    if not isinstance(value, list):
        raise create_structured_validation_error(
            message="marketplace_names must be a list of marketplace name strings",
            field="marketplace_names",
            value=value,
            suggestions=[
                "Pass a list even for a single marketplace, e.g. marketplace_names=['acme-internal']",
                "Use get_marketplace_settings(team_id=...) to see the current list first",
            ],
            examples={
                "usage": "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'])",
                "example_values": [["acme-internal"], ["acme-internal", "revenium-tools"]],
            },
        )

    if not value and not allow_empty:
        raise create_structured_validation_error(
            message="marketplace_names must name at least one marketplace",
            field="marketplace_names",
            value=value,
            suggestions=[
                "Name the marketplaces to add or remove",
                "To clear every internal marketplace, use operation='replace' with marketplace_names=[]",
            ],
            examples={
                "usage": "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'], operation='add')",
                "clear_all": "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=[], operation='replace')",
            },
        )

    cleaned: List[str] = []
    for name in value:
        if not isinstance(name, str) or not name.strip():
            raise create_structured_validation_error(
                message="marketplace_names entries must be non-empty marketplace name strings",
                field="marketplace_names",
                value=value,
                suggestions=[
                    "Remove empty or non-string entries from marketplace_names",
                    "Marketplace names are the Claude Code plugin marketplace identifiers",
                ],
                examples={
                    "usage": "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'])",
                    "example_values": [["acme-internal", "revenium-tools"]],
                },
            )
        cleaned.append(name.strip())

    return _dedupe_marketplace_names(cleaned)


def _validate_marketplace_operation(value: Any) -> str:
    """Validate the optional operation argument, defaulting to the non-destructive merge."""
    if value is None:
        return "add"
    if not isinstance(value, str) or value.strip().lower() not in MARKETPLACE_OPERATIONS:
        raise create_structured_validation_error(
            message=f"Unknown marketplace settings operation: {value}",
            field="operation",
            value=value,
            suggestions=[
                "Use operation='add' to merge names into the current list (default)",
                "Use operation='remove' to subtract names from the current list",
                "Use operation='replace' only when sending the complete intended list",
            ],
            examples={
                "valid_operations": list(MARKETPLACE_OPERATIONS),
                "usage": "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'], operation='add')",
            },
        )
    return value.strip().lower()


def _raise_team_settings_permission_error(
    error: ReveniumAPIError, team_id: str, action: str, *, settings_label: str
) -> None:
    """Translate the 403/404 every team-settings sub-resource answers the same way.

    Returns without raising for any other status so each caller keeps control of the
    failures that are specific to its own sub-resource.
    """
    if error.status_code == 403:
        raise ToolError(
            message=f"Insufficient permissions to manage {settings_label} for team {team_id}",
            error_code=ErrorCodes.API_AUTHORIZATION,
            field="team_id",
            value=team_id,
            suggestions=[
                # Not .capitalize(): that would lowercase the rest and turn "PR" into "Pr".
                f"{settings_label[0].upper()}{settings_label[1:]} require team-management "
                "permissions on the target team",
                "Ask a team administrator to run the change, or request team-management access",
                "Confirm the API key is scoped to the team you are targeting",
            ],
            examples={
                "usage": f"{action}(team_id='jR2kmLs')",
                "discover_teams": "list(resource_type='teams')",
            },
        )
    if error.status_code == 404:
        raise ToolError(
            message=f"Team not found for id: {team_id}",
            error_code=ErrorCodes.RESOURCE_NOT_FOUND,
            field="team_id",
            value=team_id,
            suggestions=[
                "Verify the team ID exists using list(resource_type='teams')",
                "Check if the team was recently deleted",
            ],
            examples={"usage": f"{action}(team_id='jR2kmLs')"},
        )


def _raise_marketplace_settings_error(
    error: ReveniumAPIError, team_id: str, action: str
) -> NoReturn:
    """Translate the marketplace-settings failures an agent can act on; re-raise the rest."""
    _raise_team_settings_permission_error(
        error, team_id, action, settings_label="marketplace settings"
    )
    if error.status_code == 409:
        # The only concurrency signal the endpoint documents; without it a lost update
        # would surface as a generic API failure the caller cannot act on.
        raise ToolError(
            message=(
                f"Marketplace settings for team {team_id} changed concurrently - "
                "re-read the settings and retry"
            ),
            error_code=ErrorCodes.RESOURCE_CONFLICT,
            field="team_id",
            value=team_id,
            suggestions=[
                f"Re-read the current list with get_marketplace_settings(team_id='{team_id}')",
                "Re-apply the intended change against the list you just read",
                MARKETPLACE_CONCURRENCY_NOTE,
            ],
            examples={
                "usage": f"{action}(team_id='jR2kmLs')",
                "re_read": f"get_marketplace_settings(team_id='{team_id}')",
            },
        )
    raise error


# PR-health settings support ---------------------------------------------------

# Mirrors the platform's @Min/@Max on both threshold fields. Catching an out-of-range
# value here gives the caller the actual constraint instead of an opaque upstream 400.
PR_HEALTH_MIN_THRESHOLD_DAYS = 1
PR_HEALTH_MAX_THRESHOLD_DAYS = 365

# snake_case tool argument -> camelCase API field, in the order the API declares them.
PR_HEALTH_THRESHOLD_FIELDS = (("aging_days", "agingDays"), ("rotting_days", "rottingDays"))

# Stated on every PR-health settings response because the two words invert the signal
# if read as age: the platform classifies by days since the PR's last provider-side
# activity, so an old but actively-updated PR is neither aging nor rotting.
PR_HEALTH_SEMANTICS_NOTE = (
    "agingDays and rottingDays count days of INACTIVITY - days since the pull request's "
    "last provider-side activity - not the age of the pull request. An old but actively "
    "updated PR is neither aging nor rotting. Draft PRs are counted separately and "
    "excluded from both."
)

# Why the update action reads before it writes. The failure mode is a rejected write,
# not a silent reset: both fields are non-nullable with no server-side defaults.
PR_HEALTH_FULL_REPLACEMENT_NOTE = (
    "The upstream PUT takes both thresholds or neither: agingDays and rottingDays are "
    "non-nullable with no server-side defaults, so a body carrying only one of them fails "
    "deserialization and the API answers 400. This action therefore reads the current pair "
    "first and sends the complete merged pair."
)

# The same gap the marketplace settings have: the resource carries no version or
# ETag, so the read the merge depends on and the PUT that follows it cannot be made
# atomic. Stated on every mutating response rather than buried in the docs because
# the failure mode is silent - the losing writer sees a threshold it never sent.
PR_HEALTH_CONCURRENCY_NOTE = (
    "The upstream settings resource offers no version or ETag, so the read-then-PUT this "
    "action performs is not atomic: a concurrent update can interleave and the last full "
    "PUT wins. Re-read with get_pr_health_settings to confirm the stored thresholds."
)

# Raised into the response when the API's echo disagrees with what was sent, which is
# the only in-band evidence of a lost update this endpoint can give.
PR_HEALTH_DIVERGENCE_NOTE = (
    "The settings the API stored differ from the values this action sent, so another "
    "update landed between the read and the write. The stored values are authoritative; "
    "re-read the settings and re-apply the intended change if it is still needed."
)

# The settings are not inert - they reshape every count in the report.
PR_HEALTH_REPORT_NOTE = (
    "These thresholds reshape every figure in the PR-health report; run "
    "get_business_analytics get_pr_health afterwards to see the new classification "
    "(the report echoes the thresholds it used)."
)


def _extract_pr_health_thresholds(settings: Any) -> Dict[str, Optional[int]]:
    """Read agingDays/rottingDays out of a PR-health settings payload.

    A field that is absent or not a plain int comes back as None rather than as the
    platform's 14/30 defaults: those defaults are the server's to apply, and inventing
    them here would report a threshold the platform never confirmed - and, on the write
    path, silently rewrite a threshold the caller never named. Bools are ints in Python,
    so they are excluded explicitly.
    """
    thresholds: Dict[str, Optional[int]] = {}
    payload = settings if isinstance(settings, dict) else {}
    for _, camel in PR_HEALTH_THRESHOLD_FIELDS:
        value = payload.get(camel)
        thresholds[camel] = None if isinstance(value, bool) or not isinstance(value, int) else value
    return thresholds


def _validate_pr_health_threshold(value: Any, *, snake: str, action: str) -> int:
    """Validate one threshold against the server's @Min(1)/@Max(365) bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise create_structured_validation_error(
            message=f"{snake} must be a whole number of days",
            field=snake,
            value=value,
            suggestions=[
                f"Pass an integer between {PR_HEALTH_MIN_THRESHOLD_DAYS} and {PR_HEALTH_MAX_THRESHOLD_DAYS}",
                "Thresholds are counted in whole days of inactivity, so fractions and strings are rejected",
            ],
            examples={
                "usage": f"{action}(team_id='jR2kmLs', aging_days=14, rotting_days=30)",
                "valid_range": f"{PR_HEALTH_MIN_THRESHOLD_DAYS}-{PR_HEALTH_MAX_THRESHOLD_DAYS} days",
            },
        )
    if not PR_HEALTH_MIN_THRESHOLD_DAYS <= value <= PR_HEALTH_MAX_THRESHOLD_DAYS:
        raise create_structured_validation_error(
            message=(
                f"{snake} must be between {PR_HEALTH_MIN_THRESHOLD_DAYS} and "
                f"{PR_HEALTH_MAX_THRESHOLD_DAYS} days"
            ),
            field=snake,
            value=value,
            suggestions=[
                f"The platform enforces {PR_HEALTH_MIN_THRESHOLD_DAYS} <= {snake} <= {PR_HEALTH_MAX_THRESHOLD_DAYS}",
                "Use get_pr_health_settings(team_id=...) to see the thresholds in force",
            ],
            examples={
                "usage": f"{action}(team_id='jR2kmLs', aging_days=14, rotting_days=30)",
                "valid_range": f"{PR_HEALTH_MIN_THRESHOLD_DAYS}-{PR_HEALTH_MAX_THRESHOLD_DAYS} days",
            },
        )
    # int(): the guards above already prove this is a plain int, but they do not
    # narrow the Any the caller handed in.
    return int(value)


def _raise_pr_health_settings_error(
    error: ReveniumAPIError, team_id: str, action: str
) -> NoReturn:
    """Translate the PR-health settings failures an agent can act on; re-raise the rest."""
    _raise_team_settings_permission_error(
        error, team_id, action, settings_label="PR health settings"
    )
    raise error


def _raise_pr_health_digest_error(
    error: ReveniumAPIError, team_id: str, action: str
) -> NoReturn:
    """Translate the PR-health digest failures an agent can act on; re-raise the rest."""
    _raise_team_settings_permission_error(
        error, team_id, action, settings_label="PR health digest settings"
    )
    raise error
# Attribution identity policy and verified domains ------------------------------

# The strict policy the platform substitutes when a team has never stored a choice.
# Named rather than inlined so the "is this a real choice or the default?" test has
# exactly one definition.
ATTRIBUTION_POLICY_STRICT_DEFAULT = "VERIFIED_DOMAIN_ONLY"

# Documentation only - deliberately NOT a validation gate. A client-side copy of an
# upstream enum is what keeps DEPARTMENT unreachable on the alert surface today; the
# policy value is sent verbatim and the API rejects an unknown one with a 400 that
# names it.
ATTRIBUTION_POLICY_KNOWN_VALUES = (
    "VERIFIED_DOMAIN_ONLY",
    "ALLOW_SELF_ASSERTED_UNVERIFIED",
)

ATTRIBUTION_POLICY_MEANINGS = {
    "VERIFIED_DOMAIN_ONLY": (
        "Coding-assistant identity assertions are honoured only when the asserted email "
        "domain is on the team's verified-domain list; an assertion from any other "
        "domain is not attributed to that identity."
    ),
    "ALLOW_SELF_ASSERTED_UNVERIFIED": (
        "Coding-assistant identity assertions are honoured from any domain, verified or "
        "not, so usage attributes to the asserted identity with no domain check."
    ),
}

# Stated on every read because the wire cannot distinguish the two cases: the platform
# answers with the strict policy when nothing is stored, so a value read here can be a
# default nobody chose rather than a decision somebody made.
ATTRIBUTION_POLICY_EFFECTIVE_NOTE = (
    "This is the EFFECTIVE policy - the rule in force right now - not proof that anyone "
    "configured it. The platform substitutes the strict "
    f"{ATTRIBUTION_POLICY_STRICT_DEFAULT} when the team has never stored a choice, and "
    "the response is identical either way. Record the decision explicitly with "
    "update_attribution_identity_policy(team_id=..., policy=...) if it matters that it "
    "was made."
)

# The policy is checked against the verified-domain list, so neither half is readable
# on its own: a strict policy with an empty list rejects every assertion.
ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE = (
    f"Under {ATTRIBUTION_POLICY_STRICT_DEFAULT} the accepted domains are exactly the "
    "ones list_verified_domains reports, so a strict policy over an empty list rejects "
    "every coding-assistant identity assertion. Read both together."
)

# Sent through verbatim, so the response says what actually left this tool.
ATTRIBUTION_POLICY_VERBATIM_NOTE = (
    "The policy value is sent to the platform verbatim: this tool keeps no local copy of "
    "the accepted values, so a value the platform adds later works here without a client "
    "change, and an unrecognized value is rejected upstream rather than here."
)

ATTRIBUTION_POLICY_PRIVILEGE_NOTE = (
    "Reading and changing the attribution identity policy both require an ORGANIZATION "
    "administrator on the target team - the platform gates the GET and the PUT on the "
    "same organization-management privilege."
)

VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE = (
    "Listing and removing verified domains require a TENANT administrator. The read is "
    "gated as well as the write, so a 403 on the listing is a permissions answer, never "
    "an empty domain list."
)

# The asymmetry that a generic permissions message would hide: this one privilege is
# not grantable to a customer at all, so telling an org admin to "ask for access"
# would send them after something that does not exist for them.
VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE = (
    "Adding a verified domain requires a PLATFORM administrator (Revenium operations). A "
    "tenant or organization administrator is always denied, and no tenant-side "
    "permission grant changes that - this is by design, not a misconfiguration. The "
    "platform does not verify domain ownership, so an unverified add could claim any "
    "unclaimed business domain and route that domain's future signups to the claiming "
    "tenant. Ask Revenium operations to add the domain."
)

# PUT here adds one domain; the marketplace-settings PUT it resembles replaces a list.
VERIFIED_DOMAIN_ADD_SEMANTICS_NOTE = (
    "This adds a single domain. Unlike the internal-marketplace settings, the "
    "verified-domain PUT is not a list replacement - existing domains are untouched, and "
    "removing one is a separate remove_verified_domain call."
)

# Why source/joinPolicy are reported but not accepted.
VERIFIED_DOMAIN_FIXED_FIELDS_NOTE = (
    "source and joinPolicy are set by the platform, not by the caller: an "
    "administrator-created mapping is recorded with source ADMIN and joinPolicy REQUEST. "
    "They are reported on reads and cannot be passed to add_verified_domain."
)

# Surfaced when the endpoint answers with something other than the documented bare
# array, so an empty result is never mistaken for "no verified domains".
VERIFIED_DOMAIN_UNEXPECTED_SHAPE_NOTE = (
    "The verified-domains endpoint answered with an unexpected payload shape instead of "
    "the documented JSON array, so no domains could be read. Retry, and report the "
    "tenant if it persists - this is an upstream contract change, not an empty list."
)


def _describe_attribution_policy(policy: Optional[str]) -> str:
    """Explain a policy value in plain language, without gating on the known set."""
    if policy is None:
        return (
            "The platform did not report a policy value, so the rule in force is unknown; "
            "retry the read before acting on it."
        )
    known = ATTRIBUTION_POLICY_MEANINGS.get(policy)
    if known:
        return known
    return (
        f"'{policy}' is not a value this tool has a description for - the platform "
        "accepted or returned it, so treat the platform documentation as authoritative."
    )


def _extract_attribution_policy(payload: Any) -> Optional[str]:
    """Read the policy field out of an attribution-identity-policy payload.

    Returns None when the field is absent or not a non-empty string, keeping "the
    platform did not say" separate from any particular value - inventing the strict
    default here would report a rule the platform never confirmed.
    """
    if not isinstance(payload, dict):
        return None
    value = payload.get("policy")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _validate_policy_value(value: Any, action: str) -> str:
    """Validate the policy argument as a non-empty string and return it unchanged.

    Shape only: the accepted VALUES are the platform's to police. A local enum check
    would turn every future policy value into an MCP-side outage.
    """
    if value is None:
        raise create_structured_missing_parameter_error(
            parameter_name="policy",
            action=action,
            examples={
                "usage": f"{action}(team_id='jR2kmLs', policy='{ATTRIBUTION_POLICY_STRICT_DEFAULT}')",
                "known_values": list(ATTRIBUTION_POLICY_KNOWN_VALUES),
                "meanings": dict(ATTRIBUTION_POLICY_MEANINGS),
                "verbatim": ATTRIBUTION_POLICY_VERBATIM_NOTE,
            },
        )
    if not isinstance(value, str) or not value.strip():
        raise create_structured_validation_error(
            message="policy must be a non-empty policy name string",
            field="policy",
            value=value,
            suggestions=[
                "Pass the policy name as a string, e.g. "
                f"policy='{ATTRIBUTION_POLICY_STRICT_DEFAULT}'",
                "Read the policy in force first with get_attribution_identity_policy(team_id=...)",
                ATTRIBUTION_POLICY_VERBATIM_NOTE,
            ],
            examples={
                "usage": f"{action}(team_id='jR2kmLs', policy='{ATTRIBUTION_POLICY_STRICT_DEFAULT}')",
                "known_values": list(ATTRIBUTION_POLICY_KNOWN_VALUES),
            },
        )
    return value.strip()


def _validate_verified_domain(value: Any, action: str) -> str:
    """Validate the domain argument for the verified-domain actions.

    A boundary guard, not domain-name validation: the platform owns the format rules.
    What is rejected here is input that cannot be a domain at all - a non-string, a
    blank, an address with a local part, or embedded whitespace - because each of
    those would otherwise reach the API as a silently wrong identifier.
    """
    if value is None:
        raise create_structured_missing_parameter_error(
            parameter_name="domain",
            action=action,
            examples={
                "usage": f"{action}(team_id='jR2kmLs', domain='acme.com')",
                "valid_formats": ["domain is a bare email domain, without a local part or an @"],
                "example_values": ["acme.com", "engineering.acme.com"],
                "discover_domains": "list_verified_domains(team_id='jR2kmLs')",
            },
        )
    candidate = value.strip() if isinstance(value, str) else value
    if not isinstance(candidate, str) or not candidate:
        raise create_structured_validation_error(
            message="domain must be a non-empty email domain string",
            field="domain",
            value=value,
            suggestions=[
                "Pass the bare domain, e.g. domain='acme.com'",
                "Use list_verified_domains(team_id=...) to see the domains already recorded",
            ],
            examples={
                "usage": f"{action}(team_id='jR2kmLs', domain='acme.com')",
                "example_values": ["acme.com", "engineering.acme.com"],
            },
        )
    if "@" in candidate or any(character.isspace() for character in candidate):
        raise create_structured_validation_error(
            message=f"domain must be a bare email domain, not an address: {candidate}",
            field="domain",
            value=candidate,
            suggestions=[
                "Drop the local part and the @ - 'joao@acme.com' is recorded as 'acme.com'",
                "Domains carry no whitespace",
            ],
            examples={
                "usage": f"{action}(team_id='jR2kmLs', domain='acme.com')",
                "example_values": ["acme.com", "engineering.acme.com"],
            },
        )
    return candidate


def _normalize_verified_domain(entry: Any) -> Optional[Dict[str, Any]]:
    """Project one upstream verified-domain entry onto the three fields it carries.

    Returns None for anything that is not a JSON object carrying a usable domain, so a
    malformed entry is skipped rather than crashing the whole listing.
    """
    if not isinstance(entry, dict):
        return None
    domain = entry.get("domain")
    if not isinstance(domain, str) or not domain.strip():
        return None
    return {
        "domain": domain.strip(),
        # Absent is reported as unknown rather than guessed: ADMIN is only the default
        # for administrator-created mappings, and the list can carry others.
        "source": entry.get("source") if isinstance(entry.get("source"), str) else "unknown",
        "joinPolicy": (
            entry.get("joinPolicy") if isinstance(entry.get("joinPolicy"), str) else "unknown"
        ),
    }


def _raise_team_settings_privileged_error(
    error: ReveniumAPIError,
    team_id: str,
    action: str,
    *,
    settings_label: str,
    privilege_summary: str,
    suggestions: List[str],
) -> None:
    """Map a 403 to the privilege THIS action actually needs, then fall through.

    The team-settings sub-resources do not share one privilege: the policy pair is
    organization-gated, the verified-domain listing and removal are tenant-gated, and
    the verified-domain add is platform-gated and ungrantable to a customer. A single
    "you lack permission" would hide which of the three is missing - and, for the add,
    whether the caller could ever obtain it. The 404 mapping IS shared, so it is
    delegated rather than restated.
    """
    if error.status_code == 403:
        raise ToolError(
            message=f"{privilege_summary} is required to {settings_label} for team {team_id}",
            error_code=ErrorCodes.API_AUTHORIZATION,
            field="team_id",
            value=team_id,
            suggestions=suggestions,
            examples={
                "usage": f"{action}(team_id='{team_id}')",
                "discover_teams": "list(resource_type='teams')",
            },
        )
    _raise_team_settings_permission_error(
        error, team_id, action, settings_label=settings_label
    )


def _raise_attribution_policy_error(
    error: ReveniumAPIError, team_id: str, action: str
) -> NoReturn:
    """Translate the attribution-policy failures an agent can act on; re-raise the rest."""
    _raise_team_settings_privileged_error(
        error,
        team_id,
        action,
        settings_label="manage the attribution identity policy",
        privilege_summary="An organization administrator",
        suggestions=[
            ATTRIBUTION_POLICY_PRIVILEGE_NOTE,
            "Ask an organization administrator to run the call, or request "
            "organization-management access on this team",
            "Confirm the API key is scoped to the team you are targeting",
        ],
    )
    raise error


def _raise_verified_domain_error(
    error: ReveniumAPIError, team_id: str, action: str, domain: Optional[str] = None
) -> NoReturn:
    """Translate the verified-domain failures an agent can act on; re-raise the rest.

    add_verified_domain is split out because its 403 is not a missing grant: the
    privilege belongs to Revenium operations and a customer administrator cannot be
    given it, so the message has to name the escalation path rather than an access
    request.
    """
    if action == "add_verified_domain":
        _raise_team_settings_privileged_error(
            error,
            team_id,
            action,
            settings_label="add a verified domain",
            privilege_summary="A Revenium platform administrator",
            suggestions=[
                VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE,
                "Do not request this permission from your tenant or organization "
                "administrator - it is not theirs to grant; open a request with Revenium "
                "operations instead",
                "list_verified_domains and remove_verified_domain need only a tenant "
                "administrator, so a 403 on those is a different, grantable problem",
            ],
        )
    else:
        # The DELETE's 404 is ambiguous: the shared team-settings mapping reads
        # every 404 as "team not found", but removing a domain that is not on
        # the list also answers 404 - with a body that says which it was
        # ("Verified domain not found"). Reporting that as a missing TEAM sends
        # the caller to verify an id that is fine (live-caught on dev,
        # 2026-08-28). Only the upstream's own wording routes here, so a real
        # missing team still maps below.
        # str(error) IS error.message: ReveniumAPIError always sets it and
        # passes it to Exception.__init__.
        if action == "remove_verified_domain" and error.status_code == 404 and (
            "verified domain" in str(error).lower()
        ):
            domain_text = f"'{domain}' " if domain else ""
            raise ToolError(
                message=(
                    f"Domain {domain_text}is not on team {team_id}'s verified-domain "
                    "list, so there is nothing to remove"
                ),
                error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                field="domain",
                value=domain,
                suggestions=[
                    "Use list_verified_domains(team_id=...) to see the domains "
                    "currently recorded",
                    "Domains are matched exactly as stored - check for a typo or "
                    "a subdomain difference",
                ],
                examples={
                    "usage": f"list_verified_domains(team_id='{team_id}')",
                },
            )
        _raise_team_settings_privileged_error(
            error,
            team_id,
            action,
            settings_label="manage the team's verified domains",
            privilege_summary="A tenant administrator",
            suggestions=[
                VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE,
                "Ask a tenant administrator to run the call, or request tenant "
                "domain-settings access",
                "Confirm the API key is scoped to the team you are targeting",
            ],
        )
    raise error


# Department lookup -------------------------------------------------

# BACK-2767 one-place rule: the upstream DepartmentResponse carries `id` and `parentId`
# as JSON numbers, but every DEPARTMENT consumer downstream (insight-run filters,
# department cost controls, group previews) sends the value as a STRING. The
# number-to-string conversion is defined here and nowhere else, so every consumer
# inherits one rule instead of each re-deriving its own.
DEPARTMENT_ID_STRING_NOTE = (
    "department ids are returned as strings because that is the form the DEPARTMENT "
    "dimension expects wherever it is filtered on (insights, cost controls, groups); "
    "the upstream API stores them as numbers."
)

# Surfaced on the response when the endpoint answers with something other than the
# documented flat array, so an empty result is never mistaken for "no departments".
DEPARTMENT_UNEXPECTED_SHAPE_NOTE = (
    "The departments endpoint answered with an unexpected payload shape instead of the "
    "documented JSON array, so no units could be read. Retry, and report the tenant if "
    "it persists - this is an upstream contract change, not an empty organization."
)
DEPARTMENT_FEATURE_FLAG_NOTE = (
    "Departments are gated by the per-tenant org-unit-attribution-enabled feature "
    "flag, which is OFF by default. A 403 from this listing means the flag is not "
    "enabled for the tenant — the whole DEPARTMENT dimension family (department "
    "cost controls, insight-run filters, group previews) is unavailable until "
    "Revenium enables it. This is a tenant-configuration state, not a "
    "permissions problem with your key."
)
DEPARTMENT_PERSON_DELETE_NOTE = (
    "Deleting a directory person closes their open department assignment effective "
    "now, removes every email mapping that points at them and deletes the person, in "
    "one transaction. Assignment history is kept, so usage recorded before the "
    "removal stays attributed to the department. Re-importing the same email later "
    "creates a new person."
)
DEPARTMENT_ASSIGNMENT_CLEAR_NOTE = (
    "Clearing an assignment closes the person's open primary department assignment "
    "effective now. The person and their email mappings stay, usage recorded before "
    "stays attributed to the department, and the call succeeds whether or not an "
    "assignment was open."
)
DEPARTMENT_REMOVAL_BUDGET_NOTE = (
    "A DEPARTMENT cost control caps whoever is attributed to the department when it "
    "evaluates, so from now on this person's usage no longer counts toward, or is "
    "capped by, that department's budget."
)
# Decision (BACK-3948): the department CSV import stays UI-only, and so do its
# history corrections (rewriteHistory, rewriteFrom, absent, previewVersion), the
# import history (GET /v2/api/departments/imports) and the undo
# (POST /v2/api/departments/imports/{importId}/undo). Corrections, history and undo
# need department-past-correction-enabled, which is off in prod, and BACK-3927 hides
# the history and the undo from the public API reference, so a customer's key has
# nothing to call. The undo would stay out even then: it rewrites people's
# department history, and the import it reverses is itself UI-only. Indexed under
# `exclusions` in .claude/commands/mcp-api-exclusions.yaml. Revisit when
# department-past-correction-enabled is on in prod.
DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE = (
    "CSV import of departments and memberships stays outside the MCP: run it in the "
    "Revenium UI. That includes its removeMissing switch, which ends the assignment "
    "of everyone missing from the file, and the membershipsRemoved / removalsSkipped "
    "counters the import reports. The history-correcting switches (rewriteHistory, "
    "rewriteFrom, absent, previewVersion), the department import history and the "
    "undo of an import are UI-only too: this tool cannot rewrite anyone's past "
    "departments, list past imports or undo one."
)
# Decision (BACK-6893): of the people-directory surface the platform added, the MCP
# adopts only the people search (search_directory_people). Marking people as left
# (PUT /v2/api/departments/departures/bulk), its undo (DELETE
# /v2/api/departments/departures) and the department tree import (POST
# /v2/api/departments/tree/import) stay in the Revenium UI. A mark covers up to 500
# people at once and ends their department admin roles, which an undo does not give
# back; the tree import is a multipart upload of an .xlsx or CSV file that a tool call
# has no file to send for. Indexed under `decision_exclusions` in
# .claude/commands/mcp-api-exclusions.yaml. Revisit when users ask to record
# departures from an assistant and an undo restores what the mark ended.
DEPARTMENT_DEPARTURES_EXCLUSION_NOTE = (
    "Marking people as left the company, undoing that mark, and importing the "
    "department tree from a file stay in the Revenium UI: this tool cannot record a "
    "departure or create, rename or move departments."
)


DEPARTMENT_ACTION_ALIASES_NOTE = deprecated_aliases_note(
    "list_departments", "delete_department_person", "clear_department_assignment"
)


def department_id_to_filter_value(unit_id: Any) -> Optional[str]:
    """Convert an upstream department id to the string a DEPARTMENT filter expects.

    Single definition of BACK-2767's number-to-string rule (see DEPARTMENT_ID_STRING_NOTE).
    Returns None for a missing id, which is a legitimate value for `parentId` on a
    root unit.
    """
    if unit_id is None or isinstance(unit_id, bool):
        # bool is an int subclass; a boolean is never an id, so it is not "converted".
        return None
    if isinstance(unit_id, float) and unit_id.is_integer():
        # JSON numbers can decode as floats; 173.0 is the id 173, not "173.0".
        return str(int(unit_id))
    text = str(unit_id).strip()
    return text or None


def _normalize_department(unit: Any) -> Optional[Dict[str, Any]]:
    """Project one upstream department onto the fields name-to-id resolution needs.

    Returns None for anything that is not a JSON object so a malformed entry is
    skipped rather than crashing the whole listing.
    """
    if not isinstance(unit, dict):
        return None
    # The whole point of this listing is handing an agent a value it can paste
    # into a DEPARTMENT filter. The server contract types id as a number, so an
    # entry whose id is missing or does not read as one is malformed — rendering
    # it (as id=None or an arbitrary string) would invite copying an unusable
    # value. parentId stays permissive: None is legitimate on a root unit.
    unit_id = department_entry_id(unit.get("id"))
    if unit_id is None:
        return None
    return {
        "name": unit.get("name"),
        "id": department_id_to_filter_value(unit_id),
        "parentId": department_id_to_filter_value(unit.get("parentId")),
        "path": unit.get("path"),
        "source": unit.get("source"),
        "externalRef": unit.get("externalRef"),
    }


def _format_departments_text(result: Dict[str, Any]) -> str:
    """Render the department listing so a name can be grepped straight to its id."""
    units: List[Dict[str, Any]] = result.get("departments") or []
    team_id = result.get("team_id")
    scope = f" for team {team_id}" if team_id else ""

    if not units:
        text = f"No departments found{scope}.\n\n"
        if result.get("warning"):
            text += f"WARNING: {result['warning']}\n\n"
        else:
            text += (
                "An organization with no departments defined answers this way. Departments "
                "are created in the Revenium UI or imported there; this action is "
                "read-only and cannot create them.\n\n"
            )
        return text + json.dumps(result, indent=2)

    text = f"Found {len(units)} department(s){scope}:\n\n"
    if result.get("warning"):
        text = f"WARNING: {result['warning']}\n\n" + text
    # One line per unit, name first, so `list_departments` output greps by department name.
    for unit in units:
        text += (
            f"- {unit.get('name')} | id={unit.get('id')} | "
            f"parentId={unit.get('parentId')} | path={unit.get('path')} | "
            f"source={unit.get('source')}\n"
        )
    text += f"\nNote: {DEPARTMENT_ID_STRING_NOTE}\n\n"
    return text + json.dumps(result, indent=2)


def _department_feature_disabled_error(team_id: Optional[str], action: str) -> ToolError:
    return ToolError(
        message="Departments are not enabled for this tenant",
        error_code=ErrorCodes.API_AUTHORIZATION,
        field="team_id",
        value=team_id or "(ambient team)",
        suggestions=[
            DEPARTMENT_FEATURE_FLAG_NOTE,
            "Ask Revenium to enable department attribution for this "
            f"tenant, then retry {action}.",
        ],
    )


def _department_removal_forbidden_error(
    error: ReveniumAPIError, team_id: Optional[str], action: str
) -> ToolError:
    """A removal 403 has two causes the answer alone cannot tell apart, so name both.

    The guidance is in the message itself because only the message reaches the caller.
    """
    causes = (
        "Two causes give this answer: department attribution is not enabled for this "
        "organization, or this key is not allowed to change departments."
    )
    tell_apart = (
        "Run list_departments(team_id=...) for the same team. If it lists departments, "
        f"they are enabled and this key may not run {action}. If it also answers 403, "
        "ask Revenium to enable department attribution."
    )
    return ToolError(
        message=f"The platform refused this department change (403). {causes} {tell_apart}",
        error_code=ErrorCodes.API_AUTHORIZATION,
        field="team_id",
        value=team_id or "(ambient team)",
        suggestions=[str(error.message), causes, tell_apart],
    )


def _optional_team_id(arguments: Dict[str, Any]) -> Optional[str]:
    team_id = arguments.get("team_id")
    return team_id.strip() if isinstance(team_id, str) and team_id.strip() else None


def _removal_team_id(arguments: Dict[str, Any], action: str) -> Optional[str]:
    """Team scope for a removal: absent means the ambient team, anything supplied must be usable.

    Stricter than _optional_team_id on purpose: a blank team_id silently falling
    back to the ambient team would run a confirmed DELETE against a team the
    caller never named.
    """
    team_id = arguments.get("team_id")
    if team_id is None:
        return None
    if isinstance(team_id, str) and team_id.strip():
        return team_id.strip()
    raise create_structured_validation_error(
        message=f"Invalid team_id: {team_id!r}",
        field="team_id",
        value=team_id,
        suggestions=[
            "team_id must be a non-empty Revenium team hashid string",
            "Omit team_id entirely to use the ambient team from the auth config",
        ],
        examples={"usage": f"{action}(team_id='jR2kmLs')"},
    )


def _validate_person_id(value: Any, action: str) -> int:
    """Accept a directory person id as a positive int or a digit string."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str) and value.strip().isdecimal() and int(value.strip()) > 0:
        return int(value.strip())
    raise create_structured_validation_error(
        message=f"Invalid person_id: {value!r}",
        field="person_id",
        value=value,
        suggestions=[
            "person_id is the numeric directory person id (e.g. 97), not a user or "
            "subscriber hashid",
            f"Or address the person by email instead: {action}(email='ash@acme.com')",
        ],
        examples={"usage": f"{action}(person_id=97)"},
    )


def _describe_removal_target(result: Dict[str, Any]) -> str:
    if result.get("person_id") is not None:
        return f"directory person {result['person_id']}"
    return f"the directory person for {result['email']}"


def _removal_call_example(result: Dict[str, Any]) -> str:
    identifier = (
        f"person_id={result['person_id']}"
        if result.get("person_id") is not None
        else f"email='{result['email']}'"
    )
    team = f", team_id='{result['team_id']}'" if result.get("team_id") else ""
    return f"{result['action']}({identifier}{team})"


def _raise_department_removal_error(
    error: ReveniumAPIError, action: str, team_id: Optional[str], target: Dict[str, Any]
) -> NoReturn:
    """Translate the removal routes' documented 4xx answers into caller guidance."""
    if error.status_code == 403:
        raise _department_removal_forbidden_error(error, team_id, action)
    field, value = (
        ("person_id", target["person_id"])
        if target.get("person_id") is not None
        else ("email", target.get("email"))
    )
    upstream = str(error.message)
    if error.status_code == 404:
        raise _department_removal_not_found_error(upstream, team_id, field, value)
    if error.status_code == 400 and field == "email":
        raise ToolError(
            message=f"Email {value} does not resolve to exactly one directory person",
            error_code=ErrorCodes.VALIDATION_ERROR,
            field="email",
            value=value,
            suggestions=[upstream, _AMBIGUOUS_EMAIL_HINTS[action]],
        )
    raise error


_AMBIGUOUS_EMAIL_HINTS = {
    "delete_department_person": (
        "delete_department_person(person_id=...) addresses one directory person exactly"
    ),
    "clear_department_assignment": (
        "The email must resolve to exactly one directory person, and there is no "
        "id-addressed clear route: fix the directory's email mapping first, or delete "
        "the person with delete_department_person(person_id=...)"
    ),
}

_ALREADY_REMOVED_HINT = (
    "The person may already be gone - removed by an earlier attempt or another "
    "administrator - or belong to another team"
)
_AMBIENT_TEAM_HINT = "Check team_id; omitted, the ambient team from the auth config is used"


def _department_removal_not_found_error(
    upstream: str, team_id: Optional[str], person_field: str, person_value: Any
) -> ToolError:
    """Attribute a removal 404 to the person or the team from upstream's own message.

    The documented person 404s read "Directory person ... not found" and "Person
    not found in current organization"; an unknown team reads "Organization not
    found for ID". Any mention of a person wins; a message naming neither is not
    guessed at.
    """
    text = upstream.lower()
    team_value = team_id or "(ambient team)"
    if "person" in text:
        field, value = person_field, person_value
        suggestions = [_ALREADY_REMOVED_HINT, _AMBIENT_TEAM_HINT]
    elif "organization" in text or "team" in text:
        field, value, suggestions = "team_id", team_value, [_AMBIENT_TEAM_HINT]
    else:
        field, value = None, None
        suggestions = [
            f"Either {person_field}={person_value!r} or team_id={team_value!r} was not found",
            _ALREADY_REMOVED_HINT,
            _AMBIENT_TEAM_HINT,
        ]
    return ToolError(
        message=f"Not found: {upstream}",
        error_code=ErrorCodes.RESOURCE_NOT_FOUND,
        field=field,
        value=value,
        suggestions=suggestions,
    )


_REMOVAL_HEADLINES = {
    "delete_department_person": ("Delete {target}", "Deleted {target}"),
    "clear_department_assignment": (
        "Clear the department assignment of {target}",
        "Cleared the department assignment of {target}",
    ),
}


def _format_department_removal_text(result: Dict[str, Any]) -> str:
    """Render a removal preview or its confirmation; the 204 carries no payload to show."""
    preview_headline, done_headline = _REMOVAL_HEADLINES[result["action"]]
    target = _describe_removal_target(result)
    team_id = result.get("team_id")
    scope = f"team {team_id}" if team_id else "the ambient team"
    if result.get("dry_run"):
        return (
            f"**Dry run - {preview_headline.format(target=target)} in {scope}**\n\n"
            f"{result['effect']}\n\n{DEPARTMENT_REMOVAL_BUDGET_NOTE}\n\n"
            "No request was sent. To apply, repeat the call without dry_run:\n"
            f"`{_removal_call_example(result)}`"
        )
    return (
        f"{done_headline.format(target=target)} in {scope}.\n\n{result['effect']}\n\n"
        + json.dumps(result, indent=2)
    )


class BaseManager:
    """Base class for customer resource managers with shared functionality."""

    def __init__(self, client: ReveniumClient) -> None:
        """Initialize base manager with client and common components."""
        self.client = client
        # Initialize partial update handler and config factory
        self.update_handler = PartialUpdateHandler()
        self.update_config_factory = UpdateConfigFactory(self.client)

    def _populate_call_count_element_definition(self, resource: Dict[str, Any]) -> None:
        """Populate undefined fields in callCountElementDefinition structure.

        Args:
            resource: Customer resource dictionary (organization, user, etc.)
        """
        if "callCountElementDefinition" in resource:
            call_count_def = resource["callCountElementDefinition"]
            if isinstance(call_count_def, dict):
                # Fix undefined resourceType
                if call_count_def.get("resourceType") == "undefined" or not call_count_def.get(
                    "resourceType"
                ):
                    call_count_def["resourceType"] = "meteringElementDefinition"

                # Fix undefined label
                if call_count_def.get("label") == "undefined" or not call_count_def.get("label"):
                    # Try to create a meaningful label from available data
                    element_id = call_count_def.get("id", "Unknown")
                    resource_name = resource.get(
                        "name", resource.get("label", resource.get("email", "Unknown"))
                    )
                    call_count_def["label"] = f"Call Count for {resource_name} ({element_id})"

    def _populate_call_count_definitions_in_list(self, resources: List[Dict[str, Any]]) -> None:
        """Populate undefined fields in callCountElementDefinition for a list of resources.

        Args:
            resources: List of customer resource dictionaries
        """
        for resource in resources:
            if isinstance(resource, dict):
                self._populate_call_count_element_definition(resource)


REPORT_AUTHORING_FIELD = "canAuthorReports"
REPORT_AUTHORING_NOTE = (
    "canAuthorReports (true or false): whether a Read Only user (ROLE_READ_ONLY) may create "
    "saved reports and edit and delete the ones they created. It opens no other write and has "
    "no effect on any other role. Only modifiable by Account Administrators; omit it to leave "
    "it unchanged. Needs platform release v2.29.0; the user a create or update answers with "
    "shows canAuthorReports once the platform stores it."
)

# The committed contract snapshot predates canAuthorReports (platform release
# v2.29.0) and a user's read-only department (BACK-6013), which the users list
# returns in a tenant with departments on, and omits a subscriber's roles, which
# create sends on every subscriber. The platform's SubscriberResource and
# TeamResource mark primaryUser, isDemo, useV2InvoiceDataLoading,
# accountConfiguration and the write-only accountConfigurationId hidden, so no
# published contract lists them, yet every subscriber or team read from dev
# carries the read ones (tests/unit/platform_record_keys.py).
CUSTOMER_FIELDS = {
    "users": ResourceFields(
        "a user", "UserResource", contract_omits=(REPORT_AUTHORING_FIELD, "department")
    ),
    "subscribers": ResourceFields(
        "a subscriber", "SubscriberResource", contract_omits=("roles", "primaryUser")
    ),
    "organizations": ResourceFields("an organization", "OrganizationResource"),
    "teams": ResourceFields(
        "a team",
        "TeamResource",
        contract_omits=(
            "isDemo",
            "useV2InvoiceDataLoading",
            "accountConfiguration",
            "accountConfigurationId",
        ),
    ),
}


def refuse_unknown_customer_fields(resource_type: str, resource_data: Any) -> None:
    """Refuse a create, update or validate naming a field the resource type does not have.

    Runs ahead of the dry-run branches, so a preview refuses what the write refuses.
    """
    CUSTOMER_FIELDS[resource_type].refuse_unknown(resource_data)


def checked_customer_update(resource_type: str, resource_data: Any) -> None:
    """Run every check an update runs on its data, in its order.

    The update, its dry run and a direct update_<type> call all reach their verdict here.
    """
    refuse_unknown_customer_fields(resource_type, resource_data)
    _refuse_roles_a_subscriber_cannot_have(resource_type, resource_data)


def checked_customer_create(
    resource_type: str, resource_data: Any, *, auto_generate: bool
) -> Dict[str, Any]:
    """Run every check a create runs, in its order, and return the data it would send.

    The create, its dry run and validate all reach their verdict here, so none of them
    accepts what another refuses. An unknown field is named before a missing one, a
    roles that is not a list of role names before a role a subscriber cannot have, and
    the user firstName, lastName and roles check runs after auto_generate, which can fill them.
    """
    _refuse_unknown_customer_type(resource_type)
    _refuse_non_object_data(resource_type, resource_data)
    refuse_unknown_customer_fields(resource_type, resource_data)
    _refuse_incomplete_person_create(resource_type, resource_data)
    _refuse_malformed_roles(resource_type, resource_data)
    _refuse_roles_a_subscriber_cannot_have(resource_type, resource_data)
    _refuse_nameless_create(resource_type, resource_data)
    refuse_invalid_organization_create(resource_type, resource_data)
    if auto_generate:
        resource_data = auto_generated_customer_data(resource_data, resource_type)
    if resource_type == "subscribers":
        resource_data = with_default_subscriber_role(resource_data)
    if resource_type == "users":
        _refuse_incomplete_user_create(resource_data)
    return cast(Dict[str, Any], resource_data)


class UserManager(BaseManager):
    """Internal manager for user operations."""

    async def list_users(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List users with pagination."""
        arguments = validate_pagination_params(arguments, action="list users")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = customer_list_filters(
            arguments.get("filters"), "users", action="list_users"
        )

        response = await self.client.get_users(page=page, size=size, **filters)
        users = self.client._extract_embedded_data(response)
        page_info = self.client._extract_pagination_info(response)

        # Fix undefined values in callCountElementDefinition structures
        self._populate_call_count_definitions_in_list(users)

        return {
            "action": "list",
            "resource_type": "users",
            "users": users,
            "pagination": page_info,
            "page": page,
            "total_records": platform_total(page_info),
            "total_found": len(users),
        }

    async def get_user(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get specific user by ID or email."""
        user_id = arguments.get("user_id")
        email = arguments.get("email")

        try:
            if user_id:
                user = await self.client.get_user_by_id(user_id)
                # Fix undefined values in callCountElementDefinition structure
                self._populate_call_count_element_definition(user)
                return user
            elif email:
                user = await self.client.get_user_by_email(email)
                # Fix undefined values in callCountElementDefinition structure
                self._populate_call_count_element_definition(user)
                return user
        except ReveniumAPIError as e:
            if e.status_code == 404:
                identifier = user_id or email
                raise ToolError(
                    message=f"User not found for {'id' if user_id else 'email'}: {identifier}",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="user_id" if user_id else "email",
                    value=identifier,
                    suggestions=[
                        "Verify the user ID/email exists using list(resource_type='users')",
                        "Check if the user was recently deleted",
                        "Use get_examples() to see valid user ID/email formats",
                    ],
                )
            elif e.status_code == 400:
                identifier = user_id or email
                field_type = "id" if user_id else "email"
                raise ToolError(
                    message=f"Invalid user {field_type} format: {identifier}",
                    error_code=ErrorCodes.VALIDATION_ERROR,
                    field="user_id" if user_id else "email",
                    value=identifier,
                    suggestions=[
                        "User IDs should be 6-character alphanumeric strings (e.g., 'XLnk1P')" if user_id else "Email should be a valid email address format",
                        "Use list(resource_type='users') to see valid user IDs/emails",
                        "Check the format - IDs should not contain special characters" if user_id else "Check the email format",
                    ],
                )
            else:
                # Re-raise other API errors as-is
                raise
        else:
            raise create_structured_missing_parameter_error(
                parameter_name="user_id or email",
                action="get user",
                examples={
                    "usage": "get(resource_type='users', user_id='user_123') or get(resource_type='users', email='user@company.com')",
                    "valid_formats": [
                        "user_id should be a string identifier",
                        "email should be a valid email address",
                    ],
                    "example_values": ["user_123", "admin@company.com"],
                },
            )

    async def lookup_user(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Look up a user by exact email match (lookup-by-email endpoint)."""
        email = _validate_lookup_email(arguments.get("email"), action="lookup_user")

        try:
            user = await self.client.lookup_user_by_email(email)
        except ReveniumAPIError as e:
            if e.status_code == 404:
                raise ToolError(
                    message=f"User not found for email: {email}",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="email",
                    value=email,
                    suggestions=[
                        "Verify the email is correct and belongs to a user (a person who signs in to Revenium)",
                        "Use list(resource_type='users') to browse existing users",
                        "If you meant an API consumer, try lookup_subscriber(email=...) instead",
                    ],
                )
            # 5xx and other API errors propagate unchanged
            raise

        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(user)
        return user

    async def create_user(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new user after the checks every create runs."""
        user_data = arguments.get("user_data")

        if not user_data:
            raise create_structured_missing_parameter_error(
                parameter_name="user_data",
                action="create user",
                examples={
                    "usage": "create(resource_type='users', user_data={'email': 'user@company.com', 'firstName': 'John', 'lastName': 'Doe'})",
                    "required_fields": list(CUSTOMER_REQUIRED_FIELDS["users"]),
                    "required_field_conditions": dict(
                        CUSTOMER_REQUIRED_FIELD_CONDITIONS["users"]
                    ),
                    "example_data": {
                        "email": "user@company.com",
                        "firstName": "John",
                        "lastName": "Doe",
                        "roles": ["ROLE_API_CONSUMER"],
                    },
                    "billing_safety": "🔒 BILLING SAFETY: User creation establishes billing relationships and access permissions",
                    "role_requirement": USER_ROLE_NOTE,
                },
            )

        checked = checked_customer_create(
            "users", user_data, auto_generate=arguments.get("auto_generate", True)
        )
        return await self.send_checked_create({**arguments, "user_data": checked})

    async def send_checked_create(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Send a user create whose data ``checked_customer_create`` returned."""
        user_data = arguments["user_data"]

        # Add required fields from client environment
        if "teamIds" not in user_data:
            user_data["teamIds"] = [self.client.team_id]
        if "ownerId" not in user_data:
            owner_id = get_config_value("REVENIUM_OWNER_ID")
            if owner_id:
                user_data["ownerId"] = owner_id
            else:
                # Skip ownerId if not available - let API handle default
                logger.warning(
                    "REVENIUM_OWNER_ID not available from configuration store, API will use default owner"
                )

        result = await self.client.create_user(user_data)
        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(result)
        return result

    async def update_user(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing user after the checks every update runs."""
        checked_customer_update("users", arguments.get("user_data"))
        return await self.send_checked_update(arguments)

    async def send_checked_update(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Send a user update, through PartialUpdateHandler, whose data ``checked_customer_update`` passed."""
        user_id = arguments.get("user_id")
        user_data = arguments.get("user_data")

        # Basic parameter validation (PartialUpdateHandler will provide detailed errors)
        if not user_id:
            raise create_structured_missing_parameter_error(
                parameter_name="user_id",
                action="update user",
                examples={
                    "usage": "update(resource_type='users', user_id='user_123', user_data={'firstName': 'Updated', 'lastName': 'Name'})",
                    "note": "Now supports partial updates - only provide fields you want to change",
                    "billing_safety": "🔒 BILLING SAFETY: User updates can affect billing relationships",
                },
            )

        if not user_data:
            raise create_structured_missing_parameter_error(
                parameter_name="user_data",
                action="update user",
                examples={
                    "usage": "update(resource_type='users', user_id='user_123', user_data={'firstName': 'Updated', 'lastName': 'Name'})",
                    "partial_update": "Only provide the fields you want to update",
                    "updatable_fields": ["firstName", "lastName", "email", "roles", REPORT_AUTHORING_FIELD],
                    REPORT_AUTHORING_FIELD: REPORT_AUTHORING_NOTE,
                    "billing_safety": "🔒 BILLING SAFETY: Partial updates preserve existing user configuration while changing specific fields",
                },
            )

        # Get update configuration for users
        config = self.update_config_factory.get_config("customers", customer_type="user")

        # Use PartialUpdateHandler for the update operation
        result = await self.update_handler.update_with_merge(
            resource_id=user_id, partial_data=user_data, config=config, action_context="update user"
        )

        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(result)
        return result

    async def delete_user(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Delete user."""
        user_id = arguments.get("user_id")
        if not user_id:
            raise create_structured_missing_parameter_error(
                parameter_name="user_id",
                action="delete user",
                examples={
                    "usage": "delete(resource_type='users', user_id='user_123')",
                    "valid_format": "User ID should be a string identifier",
                    "example_ids": ["user_123", "admin_456", "employee_789"],
                    "warning": "This action permanently removes the user from the organization",
                    "billing_safety": "🔒 BILLING SAFETY: User deletion affects billing relationships permanently",
                },
            )

        result = await self.client.delete_user(user_id)
        return result


class SubscriberManager(BaseManager):
    """Internal manager for subscriber operations."""

    async def list_subscribers(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List subscribers with pagination."""
        arguments = validate_pagination_params(arguments, action="list subscribers")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = customer_list_filters(
            arguments.get("filters"), "subscribers", action="list_subscribers"
        )

        response = await self.client.get_subscribers(page=page, size=size, **filters)
        subscribers = self.client._extract_embedded_data(response)
        page_info = self.client._extract_pagination_info(response)

        # Fix undefined values in callCountElementDefinition structures
        self._populate_call_count_definitions_in_list(subscribers)

        # Enhance all subscriber responses to show enforced roles
        enhanced_subscribers = [self._enhance_subscriber_response(sub) for sub in subscribers]

        return {
            "action": "list",
            "resource_type": "subscribers",
            "subscribers": enhanced_subscribers,
            "pagination": page_info,
            "page": page,
            "total_records": platform_total(page_info),
            "total_found": len(enhanced_subscribers),
        }

    async def get_subscriber(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get specific subscriber by ID or email."""
        subscriber_id = arguments.get("subscriber_id")
        email = arguments.get("email")

        try:
            if subscriber_id:
                subscriber = await self.client.get_subscriber_by_id(subscriber_id)
                # Fix undefined values in callCountElementDefinition structure
                self._populate_call_count_element_definition(subscriber)
                # Enhance response to show enforced role for transparency
                return self._enhance_subscriber_response(subscriber)
            elif email:
                subscriber = await self.client.get_subscriber_by_email(email)
                # Fix undefined values in callCountElementDefinition structure
                self._populate_call_count_element_definition(subscriber)
                # Enhance response to show enforced role for transparency
                return self._enhance_subscriber_response(subscriber)
        except ReveniumAPIError as e:
            if e.status_code == 404:
                identifier = subscriber_id or email
                raise ToolError(
                    message=f"Subscriber not found for {'id' if subscriber_id else 'email'}: {identifier}",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="subscriber_id" if subscriber_id else "email",
                    value=identifier,
                    suggestions=[
                        "Verify the subscriber ID/email exists using list(resource_type='subscribers')",
                        "Check if the subscriber was recently deleted",
                        "Use get_examples() to see valid subscriber ID/email formats",
                    ],
                )
            elif e.status_code == 400:
                identifier = subscriber_id or email
                field_type = "id" if subscriber_id else "email"
                raise ToolError(
                    message=f"Invalid subscriber {field_type} format: {identifier}",
                    error_code=ErrorCodes.VALIDATION_ERROR,
                    field="subscriber_id" if subscriber_id else "email",
                    value=identifier,
                    suggestions=[
                        "Subscriber IDs should be 6-character alphanumeric strings (e.g., 'XLnk1P')" if subscriber_id else "Email should be a valid email address format",
                        "Use list(resource_type='subscribers') to see valid subscriber IDs/emails",
                        "Check the format - IDs should not contain special characters" if subscriber_id else "Check the email format",
                    ],
                )
            else:
                # Re-raise other API errors as-is
                raise
        else:
            raise create_structured_missing_parameter_error(
                parameter_name="subscriber_id or email",
                action="get subscriber",
                examples={
                    "usage": "get(resource_type='subscribers', subscriber_id='sub_123') or get(resource_type='subscribers', email='subscriber@company.com')",
                    "valid_formats": [
                        "subscriber_id should be a string identifier",
                        "email should be a valid email address",
                    ],
                    "example_values": ["sub_123", "subscriber@company.com"],
                },
            )

    async def lookup_subscriber(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Look up a subscriber by exact email match (lookup-by-email endpoint)."""
        email = _validate_lookup_email(arguments.get("email"), action="lookup_subscriber")

        try:
            subscriber = await self.client.lookup_subscriber_by_email(email)
        except ReveniumAPIError as e:
            if e.status_code == 404:
                raise ToolError(
                    message=f"Subscriber not found for email: {email}",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="email",
                    value=email,
                    suggestions=[
                        "Verify the email is correct and belongs to a subscriber (API consumer)",
                        "Use list(resource_type='subscribers') to browse existing subscribers",
                        "If you meant a person who signs in to Revenium, try lookup_user(email=...) instead",
                    ],
                )
            # 5xx and other API errors propagate unchanged
            raise

        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(subscriber)
        # Enhance response to show enforced role for transparency
        return self._enhance_subscriber_response(subscriber)

    async def create_subscriber(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new subscriber after the checks every create runs."""
        subscriber_data = arguments.get("subscriber_data")
        if not subscriber_data:
            raise create_structured_missing_parameter_error(
                parameter_name="subscriber_data",
                action="create subscriber",
                examples={
                    "usage": "create(resource_type='subscribers', subscriber_data={'email': 'subscriber@company.com', 'firstName': 'John', 'lastName': 'Doe', 'organizationIds': ['org_id_123'], 'roles': ['ROLE_API_CONSUMER']})",
                    "required_fields": list(CUSTOMER_REQUIRED_FIELDS["subscribers"]),
                    "example_data": {
                        "email": "subscriber@company.com",
                        "firstName": "John",
                        "lastName": "Doe",
                        "subscriberId": "unique_id_123",
                        "organizationIds": ["org_id_123"],
                        "roles": ["ROLE_API_CONSUMER"],
                    },
                    "role_requirement": SUBSCRIBER_ROLE_NOTE,
                    "helper": "Use resolve_organization_name_to_id() to get organization ID from name",
                    "billing_safety": "🔒 BILLING INTEGRATION: Subscriber creation establishes billing identity and subscription relationships",
                },
            )

        checked = checked_customer_create(
            "subscribers", subscriber_data, auto_generate=arguments.get("auto_generate", True)
        )
        return await self.send_checked_create({**arguments, "subscriber_data": checked})

    async def send_checked_create(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Send a subscriber create whose data ``checked_customer_create`` returned."""
        subscriber_data = arguments["subscriber_data"]

        # Add required fields from client environment
        if "teamId" not in subscriber_data:
            subscriber_data["teamId"] = self.client.team_id
        if "ownerId" not in subscriber_data:
            owner_id = get_config_value("REVENIUM_OWNER_ID")
            if owner_id:
                subscriber_data["ownerId"] = owner_id
            else:
                # Skip ownerId if not available - let API handle default
                logger.warning(
                    "REVENIUM_OWNER_ID not available from configuration store, API will use default owner"
                )

        try:
            result = await self.client.create_subscriber(subscriber_data)
            # Fix undefined values in callCountElementDefinition structure
            self._populate_call_count_element_definition(result)
            # Enhance response to show enforced role for transparency
            return self._enhance_subscriber_response(result)
        except ReveniumAPIError as e:
            if e.status_code == 400:
                # Handle organization ID validation errors specifically
                if "Failed to decode hashed Id" in str(e):
                    # Extract the invalid organization ID
                    import re
                    id_match = re.search(r"Failed to decode hashed Id: \[([^\]]+)\]", str(e))
                    invalid_id = id_match.group(1) if id_match else "unknown"

                    raise ToolError(
                        message=f"Invalid organization ID format: {invalid_id}",
                        error_code=ErrorCodes.VALIDATION_ERROR,
                        field="organizationIds",
                        value=invalid_id,
                        suggestions=[
                            "First use list action with resource_type='organizations' to get valid organization ID",
                            "Organization IDs should be 6-character alphanumeric strings (e.g., '6PV2LR')",
                            "Replace placeholder values like 'org_id_123' with actual organization IDs",
                            "Check the ID format - it should not contain special characters",
                        ],
                        examples={
                            "get_valid_ids": "list(resource_type='organizations')",
                            "correct_format": "organizationIds: ['6PV2LR']",
                            "common_mistake": "Don't use placeholder values like 'org_id_123'",
                        }
                    )
                else:
                    # Handle other 400 errors
                    raise ToolError(
                        message=f"Invalid subscriber data: {str(e)}",
                        error_code=ErrorCodes.VALIDATION_ERROR,
                        field="subscriber_data",
                        suggestions=[
                            "Check all required fields are provided",
                            "Ensure organizationIds contains valid organization IDs",
                            "Verify email format is correct",
                            "Use get_examples() to see valid subscriber data format",
                        ],
                    )
            elif e.status_code == 404:
                raise ToolError(
                    message="Required resources not found for subscriber creation",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    suggestions=[
                        "Ensure the organization exists before creating subscriber",
                        "Use list(resource_type='organizations') to verify organization IDs",
                    ],
                )
            else:
                # Re-raise other API errors as-is
                raise

    async def update_subscriber(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing subscriber after the checks every update runs."""
        checked_customer_update("subscribers", arguments.get("subscriber_data"))
        return await self.send_checked_update(arguments)

    async def send_checked_update(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Send a subscriber update, through PartialUpdateHandler, whose data ``checked_customer_update`` passed."""
        subscriber_id = arguments.get("subscriber_id")
        subscriber_data = arguments.get("subscriber_data")

        # Basic parameter validation (PartialUpdateHandler will provide detailed errors)
        if not subscriber_id:
            raise create_structured_missing_parameter_error(
                parameter_name="subscriber_id",
                action="update subscriber",
                examples={
                    "usage": "update(resource_type='subscribers', subscriber_id='sub_123', subscriber_data={'firstName': 'Jane'})",
                    "note": "Now supports partial updates - only provide fields you want to change",
                    "billing_safety": "🔒 BILLING SAFETY: Subscriber updates can affect billing identity and subscription relationships",
                },
            )

        if not subscriber_data:
            raise create_structured_missing_parameter_error(
                parameter_name="subscriber_data",
                action="update subscriber",
                examples={
                    "usage": "update(resource_type='subscribers', subscriber_id='sub_123', subscriber_data={'firstName': 'Jane'})",
                    "partial_update": "Only provide the fields you want to update",
                    "updatable_fields": [
                        "firstName",
                        "lastName",
                        "email",
                        "organizationIds",
                    ],
                    "role_behavior": SUBSCRIBER_ONE_ROLE_RULE,
                    "billing_safety": "🔒 BILLING SAFETY: Partial updates preserve existing subscriber configuration while changing specific fields",
                },
            )

        # Get update configuration for subscribers
        config = self.update_config_factory.get_config("customers", customer_type="subscriber")

        # Use PartialUpdateHandler for the update operation
        result = await self.update_handler.update_with_merge(
            resource_id=subscriber_id,
            partial_data=subscriber_data,
            config=config,
            action_context="update subscriber",
        )

        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(result)
        # Enhance response to show enforced role for transparency
        result = self._enhance_subscriber_response(result)
        return result

    def _enhance_subscriber_response(self, subscriber_data: Dict[str, Any]) -> Dict[str, Any]:
        """Enhance subscriber response to show enforced role for transparency.

        Since the backend API doesn't return the roles field for subscribers,
        but we know all subscribers must have ROLE_API_CONSUMER, we add this
        field to the response for consistency and transparency.

        Args:
            subscriber_data: Raw subscriber data from API

        Returns:
            Enhanced subscriber data with roles field
        """
        if isinstance(subscriber_data, dict):
            # Check if this is a subscriber by looking for subscriberId field
            if "subscriberId" in subscriber_data and subscriber_data["subscriberId"] is not None:
                # Only add roles if not already present
                if "roles" not in subscriber_data:
                    subscriber_data = subscriber_data.copy()
                    subscriber_data["roles"] = [DEFAULT_ROLE]
        return subscriber_data

    async def delete_subscriber(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Delete subscriber."""
        subscriber_id = arguments.get("subscriber_id")
        if not subscriber_id:
            raise create_structured_missing_parameter_error(
                parameter_name="subscriber_id",
                action="delete subscriber",
                examples={
                    "usage": "delete(resource_type='subscribers', subscriber_id='sub_123')",
                    "valid_format": "Subscriber ID should be a string identifier",
                    "example_ids": ["sub_123", "subscriber_456", "customer_789"],
                    "warning": "This action permanently removes the subscriber from the organization",
                    "billing_safety": "🔒 BILLING SAFETY: Subscriber deletion permanently affects billing identity and subscription relationships",
                },
            )

        result = await self.client.delete_subscriber(subscriber_id)
        return result


class OrganizationManager(BaseManager):
    """Internal manager for organization operations."""

    async def list_organizations(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List organizations with pagination."""
        arguments = validate_pagination_params(arguments, action="list organizations")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = customer_list_filters(
            arguments.get("filters"), "organizations", action="list_organizations"
        )

        response = await self.client.get_organizations(page=page, size=size, **filters)
        organizations = self.client._extract_embedded_data(response)
        page_info = self.client._extract_pagination_info(response)

        # Fix undefined values in callCountElementDefinition structures
        self._populate_call_count_definitions_in_list(organizations)

        return {
            "action": "list",
            "resource_type": "organizations",
            "organizations": organizations,
            "pagination": page_info,
            "page": page,
            "total_records": platform_total(page_info),
            "total_found": len(organizations),
        }

    async def get_organization(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get specific organization by ID."""
        organization_id = arguments.get("organization_id")
        if not organization_id:
            raise create_structured_missing_parameter_error(
                parameter_name="organization_id",
                action="get organization",
                examples={
                    "usage": "get(resource_type='organizations', organization_id='org_123')",
                    "valid_format": "Organization ID should be a string identifier",
                    "example_ids": ["org_123", "company_456", "enterprise_789"],
                },
            )

        try:
            organization = await self.client.get_organization_by_id(organization_id)
        except ReveniumAPIError as e:
            if e.status_code == 404:
                raise ToolError(
                    message=f"Organization not found for id: {organization_id}",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="organization_id",
                    value=organization_id,
                    suggestions=[
                        "Verify the organization ID exists using list(resource_type='organizations')",
                        "Check if the organization was recently deleted",
                        "Use get_examples() to see valid organization ID formats",
                    ],
                )
            elif e.status_code == 400:
                raise ToolError(
                    message=f"Invalid organization ID format: {organization_id}",
                    error_code=ErrorCodes.VALIDATION_ERROR,
                    field="organization_id",
                    value=organization_id,
                    suggestions=[
                        "Organization IDs should be 6-character alphanumeric strings (e.g., '6PV2LR')",
                        "Use list(resource_type='organizations') to see valid organization IDs",
                        "Check the ID format - it should not contain special characters",
                    ],
                )
            else:
                # Re-raise other API errors as-is
                raise

        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(organization)

        return organization

    async def create_organization(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new organization after the checks every create runs."""
        organization_data = arguments.get("organization_data")
        if not organization_data:
            raise create_structured_missing_parameter_error(
                parameter_name="organization_data",
                action="create organization",
                examples={
                    "usage": "create(resource_type='organizations', organization_data={'name': 'Acme Corp'})",
                    "required_fields": list(CUSTOMER_REQUIRED_FIELDS["organizations"]),
                    "example_data": {
                        "name": "Acme Corp",
                        "externalId": "acme-001",
                        "billingEmail": "billing@acme.com",
                    },
                    "billing_safety": "🔒 BILLING SAFETY: Organization creation establishes primary billing entity and customer hierarchy",
                    "api_requirements": "API requires tenantId and metadata fields - these are auto-populated from environment. parentId is optional: omit it for a top-level organization, or set it to an existing organization id to nest one.",
                },
            )

        checked = checked_customer_create(
            "organizations", organization_data, auto_generate=arguments.get("auto_generate", True)
        )
        return await self.send_checked_create({**arguments, "organization_data": checked})

    async def send_checked_create(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Send an organization create whose data ``checked_customer_create`` returned."""
        organization_data = arguments["organization_data"]

        organization_data["tenantId"] = owning_account(
            organization_data, self.client.auth_config, "organizations"
        )

        if organization_data.get("metadata") is None:
            # API requires metadata field, even if empty
            organization_data["metadata"] = ""

        result = await self.client.create_organization(organization_data)
        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(result)
        return result

    async def update_organization(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing organization after the checks every update runs."""
        checked_customer_update("organizations", arguments.get("organization_data"))
        return await self.send_checked_update(arguments)

    async def send_checked_update(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Send an organization update, through PartialUpdateHandler, whose data ``checked_customer_update`` passed."""
        organization_id = arguments.get("organization_id")
        organization_data = arguments.get("organization_data")

        # Basic parameter validation (PartialUpdateHandler will provide detailed errors)
        if not organization_id:
            raise create_structured_missing_parameter_error(
                parameter_name="organization_id",
                action="update organization",
                examples={
                    "usage": "update(resource_type='organizations', organization_id='org_123', organization_data={'name': 'Updated Corp'})",
                    "note": "Now supports partial updates - only provide fields you want to change",
                    "billing_safety": "🔒 BILLING SAFETY: Organization updates can affect billing entity configuration and customer hierarchy",
                },
            )

        if not organization_data:
            raise create_structured_missing_parameter_error(
                parameter_name="organization_data",
                action="update organization",
                examples={
                    "usage": "update(resource_type='organizations', organization_id='org_123', organization_data={'name': 'Updated Corp'})",
                    "partial_update": "Only provide the fields you want to update",
                    "updatable_fields": ["name", "externalId", "billingEmail", "currency", "parentId", "metadata"],
                    "metadata": "Send metadata as a string of name=value pairs separated by commas, such as 'region=eu, tier=gold'; it replaces the organization's editable metadata keys. A comma always ends a value",
                    "billing_safety": "🔒 BILLING SAFETY: Partial updates preserve existing organization configuration while changing specific fields",
                },
            )

        # Get update configuration for organizations
        config = self.update_config_factory.get_config("customers", customer_type="organization")

        # Use PartialUpdateHandler for the update operation
        result = await self.update_handler.update_with_merge(
            resource_id=organization_id,
            partial_data=organization_data,
            config=config,
            action_context="update organization",
        )

        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(result)
        return result

    async def delete_organization(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Delete organization."""
        organization_id = arguments.get("organization_id")
        if not organization_id:
            raise create_structured_missing_parameter_error(
                parameter_name="organization_id",
                action="delete organization",
                examples={
                    "usage": "delete(resource_type='organizations', organization_id='org_123')",
                    "valid_format": "Organization ID should be a string identifier",
                    "example_ids": ["org_123", "company_456", "enterprise_789"],
                    "warning": "This action permanently removes the organization and all associated data",
                    "billing_safety": "🔒 BILLING SAFETY: Organization deletion permanently removes billing entity and all customer relationships",
                },
            )

        result = await self.client.delete_organization(organization_id)
        return result


ACCOUNT_OWNED_CREATES = {"organizations": "organization", "teams": "team"}


def owning_account(customer_data: Dict[str, Any], auth_config: Any, resource_type: str) -> str:
    """The account (tenantId) an organization or team create names: the data's, else this server's.

    The platform authorizes these creates against that account, so a team id is never sent in its place.
    """
    account = customer_data.get("tenantId") or auth_config.tenant_id
    if account:
        return str(account)
    noun = ACCOUNT_OWNED_CREATES[resource_type]
    raise ToolError(
        message=(
            f"Cannot create the {noun}: this server does not know the ID of the account that "
            "owns it (tenantId). REVENIUM_TENANT_ID is not set and was not discovered from the "
            "API key. Set resource_data.tenantId to the account's ID, or set REVENIUM_TENANT_ID, "
            "and retry. Nothing was sent."
        ),
        error_code=ErrorCodes.MISSING_PARAMETER,
        field="tenantId",
        value=None,
    )


TEAM_CREATE_AUTHORITY = (
    "The platform creates a team only for a login that can manage the account the team "
    "belongs to: `ROLE_TENANT_ADMIN`, or `ROLE_ORG_ADMIN` on a team in that account. "
    "A read-only login cannot create one, and the account named must be the login's own."
)
CODELESS_REFUSAL_KEY_NOTE = (
    " A 403 that names no code can also be the platform refusing the API key itself "
    "(revoked or unknown): if other calls with this key are refused too, check the key."
)


def _named_platform_code(error: ReveniumAPIError) -> Optional[str]:
    code = error.platform_code
    return code if isinstance(code, str) and code else None


def _platform_answer(error: ReveniumAPIError) -> str:
    code = _named_platform_code(error)
    named_code = f", code {code}" if code else ""
    return f"HTTP {error.status_code}{named_code}: {error.platform_message}"


def _team_create_refusal(
    error: ReveniumAPIError, account_id: str, caller_named_account: bool
) -> ToolError:
    answer = _platform_answer(error)
    if key_state_refusal(error.platform_message) is not None:
        return ToolError(
            message=(
                f"The platform refused to create the team because of the API key ({answer}). "
                "The key itself is refused, not this account's roles: reactivate or replace "
                "the key, then retry. Nothing was created."
            ),
            error_code=ErrorCodes.API_AUTHENTICATION,
            field="resource_type",
            value="teams",
        )
    key_note = "" if _named_platform_code(error) else CODELESS_REFUSAL_KEY_NOTE
    suggestions = [
        "Ask someone with ROLE_TENANT_ADMIN on this account to create the team, "
        "or run the call with their API key or sign-in",
    ]
    if caller_named_account:
        suggestions.append(
            f"resource_data set tenantId to '{account_id}': if that is not this login's own "
            "account, leave tenantId out so the create names this server's account"
        )
    return ToolError(
        message=(
            f"The platform refused to create the team ({answer}). Nothing was created. "
            f"This create named account '{account_id}' (tenantId, the ID of the account "
            f"that owns this team). {TEAM_CREATE_AUTHORITY}{key_note}"
        ),
        error_code=ErrorCodes.API_AUTHORIZATION,
        field="resource_type",
        value="teams",
        suggestions=suggestions,
    )


def _customer_create_preview(
    resource_data: Dict[str, Any], auto_generate: bool, headline: str, note: str = ""
) -> str:
    """The dry-run answer of a customer create: ``headline`` says what would be sent, ``note`` adds to it."""
    return (
        "🧪 **DRY RUN MODE - Customer Creation**\n\n"
        f"{headline}\n"
        f"**Auto-Generate Mode:** {auto_generate}\n"
        f"**Resource Data:** {json.dumps(resource_data, indent=2)}\n\n"
        f"{note}"
        "**Dry Run:** True (no actual creation performed)\n\n"
        "**Tip:** Remove dry_run parameter to perform actual creation"
    )


def _create_preview(
    resource_type: str, resource_data: Dict[str, Any], auto_generate: bool, account_id: Optional[str]
) -> str:
    if resource_type != "teams":
        return _customer_create_preview(
            resource_data, auto_generate, f"✅ **Would create {resource_type.rstrip('s')}:**"
        )
    return _customer_create_preview(
        resource_data,
        auto_generate,
        f"**Would send a create for this team in account '{account_id}' (tenantId):**",
        f"**The platform decides whether the team is created.** {TEAM_CREATE_AUTHORITY} "
        "Any other login gets 403, which this preview cannot check in advance.\n\n",
    )


class TeamManager(BaseManager):
    """Internal manager for team operations."""

    async def list_teams(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List teams with pagination."""
        arguments = validate_pagination_params(arguments, action="list teams")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = customer_list_filters(
            arguments.get("filters"), "teams", action="list_teams"
        )

        response = await self.client.get_teams(page=page, size=size, **filters)
        teams = self.client._extract_embedded_data(response)
        page_info = self.client._extract_pagination_info(response)

        # Fix undefined values in callCountElementDefinition structures
        self._populate_call_count_definitions_in_list(teams)

        return {
            "action": "list",
            "resource_type": "teams",
            "teams": teams,
            "pagination": page_info,
            "page": page,
            "total_records": platform_total(page_info),
            "total_found": len(teams),
        }

    async def get_team(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get specific team by ID."""
        team_id = arguments.get("team_id")
        if not team_id:
            raise create_structured_missing_parameter_error(
                parameter_name="team_id",
                action="get team",
                examples={
                    "usage": "get(resource_type='teams', team_id='team_123')",
                    "valid_format": "Team ID should be a string identifier",
                    "example_ids": ["team_123", "dev_team_456", "support_789"],
                },
            )

        try:
            team = await self.client.get_team_by_id(team_id)
        except ReveniumAPIError as e:
            if e.status_code == 404:
                raise ToolError(
                    message=f"Team not found for id: {team_id}",
                    error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                    field="team_id",
                    value=team_id,
                    suggestions=[
                        "Verify the team ID exists using list(resource_type='teams')",
                        "Check if the team was recently deleted",
                        "Use get_examples() to see valid team ID formats",
                    ],
                )
            elif e.status_code == 400:
                raise ToolError(
                    message=f"Invalid team ID format: {team_id}",
                    error_code=ErrorCodes.VALIDATION_ERROR,
                    field="team_id",
                    value=team_id,
                    suggestions=[
                        "Team IDs should be 6-character alphanumeric strings (e.g., 'XLnk1P')",
                        "Use list(resource_type='teams') to see valid team IDs",
                        "Check the ID format - it should not contain special characters",
                    ],
                )
            else:
                # Re-raise other API errors as-is
                raise

        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(team)

        return team

    async def create_team(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Create a new team after the checks every create runs."""
        team_data = arguments.get("team_data")
        if not team_data:
            raise create_structured_missing_parameter_error(
                parameter_name="team_data",
                action="create team",
                examples={
                    "usage": "create(resource_type='teams', team_data={'name': 'Development Team'})",
                    "required_fields": list(CUSTOMER_REQUIRED_FIELDS["teams"]),
                    "example_data": {"name": "Development Team"},
                    "billing_safety": "🔒 BILLING SAFETY: Team creation affects organizational structure and access control for billing",
                },
            )

        checked = checked_customer_create(
            "teams", team_data, auto_generate=arguments.get("auto_generate", True)
        )
        return await self.send_checked_create({**arguments, "team_data": checked})

    async def send_checked_create(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Send a team create whose data ``checked_customer_create`` returned."""
        team_data = arguments["team_data"]

        caller_named_account = bool(team_data.get("tenantId"))
        team_data["tenantId"] = owning_account(team_data, self.client.auth_config, "teams")
        if "teamId" not in team_data:
            team_data["teamId"] = self.client.team_id
        if "ownerId" not in team_data:
            owner_id = get_config_value("REVENIUM_OWNER_ID")
            if owner_id:
                team_data["ownerId"] = owner_id
            else:
                # Skip ownerId if not available - let API handle default
                logger.warning(
                    "REVENIUM_OWNER_ID not available from configuration store, API will use default owner"
                )

        try:
            result = await self.client.create_team(team_data)
        except ReveniumAPIError as error:
            if error.status_code == 403:
                raise _team_create_refusal(
                    error, team_data["tenantId"], caller_named_account
                ) from error
            raise
        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(result)
        return result

    # Decision (BACK-3956): the demo switch (PUT /v2/api/teams/{teamId}/settings/demo)
    # is not adopted, and isDemo is not added to the team update body, where the spec
    # marks it read-only and names the switch as the only way to set it. BACK-3927
    # narrows the switch's gate to Revenium platform admins and hides it from the
    # public API reference; this tool's callers are organisation users, so the call
    # could only answer 403. get_team keeps returning isDemo as the API reports it.
    # Indexed under `decision_exclusions` in .claude/commands/mcp-api-exclusions.yaml.
    # Revisit if the gate opens to organisation admins again.
    async def update_team(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing team after the checks every update runs."""
        checked_customer_update("teams", arguments.get("team_data"))
        return await self.send_checked_update(arguments)

    async def send_checked_update(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Send a team update, through PartialUpdateHandler, whose data ``checked_customer_update`` passed."""
        team_id = arguments.get("team_id")
        team_data = arguments.get("team_data")

        # Basic parameter validation (PartialUpdateHandler will provide detailed errors)
        if not team_id:
            raise create_structured_missing_parameter_error(
                parameter_name="team_id",
                action="update team",
                examples={
                    "usage": "update(resource_type='teams', team_id='team_123', team_data={'name': 'Updated Team'})",
                    "note": "Now supports partial updates - only provide fields you want to change",
                    "billing_safety": "🔒 BILLING SAFETY: Team updates can affect organizational structure and access control",
                },
            )

        if not team_data:
            raise create_structured_missing_parameter_error(
                parameter_name="team_data",
                action="update team",
                examples={
                    "usage": "update(resource_type='teams', team_id='team_123', team_data={'name': 'Updated Team'})",
                    "partial_update": "Only provide the fields you want to update",
                    "updatable_fields": ["name", "billingEmail", "metadata"],
                    "billing_safety": "🔒 BILLING SAFETY: Partial updates preserve existing team configuration while changing specific fields",
                },
            )

        # Get update configuration for teams
        config = self.update_config_factory.get_config("customers", customer_type="team")

        # Use PartialUpdateHandler for the update operation
        result = await self.update_handler.update_with_merge(
            resource_id=team_id, partial_data=team_data, config=config, action_context="update team"
        )

        # Fix undefined values in callCountElementDefinition structure
        self._populate_call_count_element_definition(result)
        return result

    async def delete_team(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Delete team."""
        team_id = arguments.get("team_id")
        if not team_id:
            raise create_structured_missing_parameter_error(
                parameter_name="team_id",
                action="delete team",
                examples={
                    "usage": "delete(resource_type='teams', team_id='team_123')",
                    "valid_format": "Team ID should be a string identifier",
                    "example_ids": ["team_123", "dev_team_456", "support_789"],
                    "warning": "This action permanently removes the team and all associated data",
                    "billing_safety": "🔒 BILLING SAFETY: Team deletion permanently affects organizational structure and access control",
                },
            )

        result = await self.client.delete_team(team_id)
        return result

    def _require_team_id(self, arguments: Dict[str, Any], action: str) -> str:
        """Return the team_id required by the team-settings actions."""
        team_id = arguments.get("team_id")
        if not isinstance(team_id, str) or not team_id.strip():
            raise create_structured_missing_parameter_error(
                parameter_name="team_id",
                action=action,
                examples={
                    "usage": f"{action}(team_id='jR2kmLs')",
                    "valid_format": "Team ID should be a Revenium hashid string",
                    "discover_teams": "list(resource_type='teams')",
                },
            )
        return team_id.strip()

    async def _read_marketplace_names(self, team_id: str, action: str) -> List[str]:
        """Read the team's current internal-marketplace list."""
        try:
            settings = await self.client.get_team_marketplace_settings(team_id)
        except ReveniumAPIError as e:
            _raise_marketplace_settings_error(e, team_id, action)
        names = _extract_marketplace_names(settings)
        # The read schema marks the array required, but a team that has never configured
        # marketplaces can answer without it; on a read both shapes mean "nothing internal".
        return [] if names is None else names

    async def get_marketplace_settings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get the team's internal (company-owned) plugin marketplace settings."""
        action = "get_marketplace_settings"
        team_id = self._require_team_id(arguments, action)

        names = await self._read_marketplace_names(team_id, action)

        return {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "internalMarketplaceNames": names,
            "total_found": len(names),
            "classification": "Plugin-sourced skills from these marketplaces classify as ORGANIZATION; skills from any other marketplace classify as THIRD_PARTY.",
        }

    async def update_marketplace_settings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Change the team's internal (company-owned) plugin marketplace settings.

        The upstream PUT replaces internalMarketplaceNames wholesale, so every operation
        reads the current list first and sends the merged result: a bare PUT carrying one
        name would drop the rest and re-classify their skills.
        """
        action = "update_marketplace_settings"
        team_id = self._require_team_id(arguments, action)
        operation = _validate_marketplace_operation(arguments.get("operation"))
        names = _validate_marketplace_names(
            arguments.get("marketplace_names"), allow_empty=operation == "replace"
        )

        current = await self._read_marketplace_names(team_id, action)

        if operation == "add":
            merged = current + [name for name in names if name not in current]
        elif operation == "remove":
            merged = [name for name in current if name not in names]
        else:
            merged = names

        try:
            updated = await self.client.update_team_marketplace_settings(
                team_id, {"internalMarketplaceNames": merged}
            )
        except ReveniumAPIError as e:
            _raise_marketplace_settings_error(e, team_id, action)

        # The API echoes the stored resource. An echoed empty list is a real end state,
        # so only an absent field falls back to the list we sent.
        echoed = _extract_marketplace_names(updated)
        applied = merged if echoed is None else echoed

        result: Dict[str, Any] = {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "operation": operation,
            "previous_internalMarketplaceNames": current,
            "requested_internalMarketplaceNames": merged,
            "internalMarketplaceNames": applied,
            "added": [name for name in applied if name not in current],
            "removed": [name for name in current if name not in applied],
            "reclassification_warning": MARKETPLACE_RECLASSIFICATION_NOTE,
            "concurrency_note": MARKETPLACE_CONCURRENCY_NOTE,
        }

        # Membership, not order: the upstream array is a set, so only a difference in
        # which names are stored evidences an interleaved write.
        if echoed is not None and set(echoed) != set(merged):
            result["divergence_warning"] = MARKETPLACE_DIVERGENCE_NOTE
            result["unexpectedly_present"] = [
                name for name in applied if name not in merged
            ]
            result["unexpectedly_absent"] = [
                name for name in merged if name not in applied
            ]

        return result

    # Decision (BACK-3949): the developer-experience policy is not adopted, neither
    # the reads (GET /v2/api/ai/experience-policy/{teamId}, .../catalog, .../machines)
    # nor the save (PUT /v2/api/ai/experience-policy/{teamId}), although they sit
    # beside these team-scoped settings. The panel behind them,
    # developer-experience-panel-enabled, is off in prod, and BACK-3927 hides the
    # whole controller from the public API reference, so a customer's key has
    # nothing to call. The reads are the status-line script's machine protocol, and
    # the save drops every section it is not sent, so a careless write would reset
    # developers' status lines. Indexed under `decision_exclusions` in
    # .claude/commands/mcp-api-exclusions.yaml. Revisit when
    # developer-experience-panel-enabled is on in prod.
    async def _read_pr_health_settings(self, team_id: str, action: str) -> Dict[str, Any]:
        """Read the team's current PR-health settings payload."""
        try:
            settings = await self.client.get_team_pr_health_settings(team_id)
        except ReveniumAPIError as e:
            _raise_pr_health_settings_error(e, team_id, action)
        return settings if isinstance(settings, dict) else {}

    async def get_pr_health_settings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get the team's PR-health settings: the thresholds and the stored filters."""
        action = "get_pr_health_settings"
        team_id = self._require_team_id(arguments, action)

        settings = await self._read_pr_health_settings(team_id, action)
        thresholds = _extract_pr_health_thresholds(settings)

        return {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "agingDays": thresholds["agingDays"],
            "rottingDays": thresholds["rottingDays"],
            **present_display_fields(settings),
            "threshold_bounds": (
                f"{PR_HEALTH_MIN_THRESHOLD_DAYS}-{PR_HEALTH_MAX_THRESHOLD_DAYS} days, "
                "with agingDays lower than rottingDays"
            ),
            "semantics": PR_HEALTH_SEMANTICS_NOTE,
            "field_semantics": PR_HEALTH_FIELDS_NOTE,
            "report_impact": PR_HEALTH_REPORT_NOTE,
        }

    async def update_pr_health_settings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Change the team's PR-health thresholds, cutoff date, exclusions or patterns.

        The upstream PUT deserializes both thresholds or none, so a caller who names only
        one threshold (or none) gets the missing half read-merged from the current
        settings; the local bounds and ordering checks run before the write so the
        platform's constraints arrive as guidance rather than as an upstream 400. The
        other fields are sent only when supplied (PR_HEALTH_OMITTED_FIELDS_NOTE).

        The read and the PUT cannot be made atomic - the resource carries no version or
        ETag - so the response states that (PR_HEALTH_CONCURRENCY_NOTE) and compares the
        echoed settings against the values sent, raising divergence_warning and naming the
        fields that came back different. Neither prevents an interleaving between the
        read and the write; they make one visible after the fact.
        """
        action = "update_pr_health_settings"
        team_id = self._require_team_id(arguments, action)

        supplied: Dict[str, int] = {}
        for snake, camel in PR_HEALTH_THRESHOLD_FIELDS:
            if arguments.get(snake) is not None:
                supplied[camel] = _validate_pr_health_threshold(
                    arguments.get(snake), snake=snake, action=action
                )
        optional_updates = collect_optional_updates(arguments)

        if not supplied and not optional_updates:
            raise create_structured_missing_parameter_error(
                parameter_name="aging_days",
                action=action,
                examples={
                    "usage": f"{action}(team_id='jR2kmLs', aging_days=14, rotting_days=30)",
                    "valid_formats": [
                        "aging_days and rotting_days are whole days of inactivity, "
                        f"{PR_HEALTH_MIN_THRESHOLD_DAYS}-{PR_HEALTH_MAX_THRESHOLD_DAYS}",
                        *(f"{spec.snake}: {spec.description}" for spec in PR_HEALTH_OPTIONAL_FIELDS),
                    ],
                    "partial_update": PR_HEALTH_OMITTED_FIELDS_NOTE,
                    "ordering": "aging_days must be lower than rotting_days",
                    "semantics": PR_HEALTH_SEMANTICS_NOTE,
                },
            )

        current_settings = await self._read_pr_health_settings(team_id, action)
        current = _extract_pr_health_thresholds(current_settings)
        merged: Dict[str, int] = {}
        for snake, camel in PR_HEALTH_THRESHOLD_FIELDS:
            value = supplied.get(camel, current[camel])
            if value is None:
                # The read could not supply the half the caller left out. Substituting the
                # platform's default here would rewrite a threshold nobody asked to change.
                raise create_structured_missing_parameter_error(
                    parameter_name=snake,
                    action=action,
                    examples={
                        "usage": f"{action}(team_id='jR2kmLs', aging_days=14, rotting_days=30)",
                        "why": (
                            f"The current {camel} could not be read from the team's settings, "
                            "so it cannot be carried over - send both thresholds"
                        ),
                        "full_replacement": PR_HEALTH_FULL_REPLACEMENT_NOTE,
                    },
                )
            merged[camel] = value

        if merged["agingDays"] >= merged["rottingDays"]:
            raise create_structured_validation_error(
                message=(
                    f"aging_days ({merged['agingDays']}) must be lower than "
                    f"rotting_days ({merged['rottingDays']})"
                ),
                field="aging_days",
                value=merged["agingDays"],
                suggestions=[
                    "A PR becomes aging first and rotting later, so the aging threshold is the smaller number",
                    "The ordering applies to the merged pair, not only to the values you passed - "
                    "check the stored threshold with get_pr_health_settings(team_id=...)",
                    "Send both thresholds together when you need to cross the current values",
                ],
                examples={
                    "usage": f"{action}(team_id='jR2kmLs', aging_days=14, rotting_days=30)",
                    "current_pair": dict(current),
                    "rejected_pair": dict(merged),
                },
            )

        body = cast(PrHealthSettingsPayload, {**merged, **optional_updates})
        try:
            updated = await self.client.update_team_pr_health_settings(team_id, body)
        except ReveniumAPIError as e:
            _raise_pr_health_settings_error(e, team_id, action)

        # The API echoes the stored resource; that is what actually landed. A field the
        # echo omits falls back to the value sent rather than to a fabricated default.
        echoed = _extract_pr_health_thresholds(updated)
        applied = {
            camel: merged[camel] if echoed[camel] is None else echoed[camel]
            for _, camel in PR_HEALTH_THRESHOLD_FIELDS
        }

        result: Dict[str, Any] = {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "previous_agingDays": current["agingDays"],
            "previous_rottingDays": current["rottingDays"],
            "requested_agingDays": merged["agingDays"],
            "requested_rottingDays": merged["rottingDays"],
            "agingDays": applied["agingDays"],
            "rottingDays": applied["rottingDays"],
            **present_display_fields(updated),
            "read_merged": sorted(
                camel for _, camel in PR_HEALTH_THRESHOLD_FIELDS if camel not in supplied
            ),
            "updated_fields": sorted([*supplied, *optional_updates]),
            "previous_settings": {
                camel: current_settings.get(camel) for camel in optional_updates
            },
            "omitted_fields_note": PR_HEALTH_OMITTED_FIELDS_NOTE,
            "full_replacement_note": PR_HEALTH_FULL_REPLACEMENT_NOTE,
            "concurrency_note": PR_HEALTH_CONCURRENCY_NOTE,
            "semantics": PR_HEALTH_SEMANTICS_NOTE,
            "report_impact": PR_HEALTH_REPORT_NOTE,
        }

        # Per field, because either half can be the one an interleaved write moved: the
        # read-merged half is the obvious casualty, but a supplied half can be overwritten
        # too. An absent echo is unknown rather than changed, so it is not divergence.
        divergence_detail: Dict[str, Dict[str, Any]] = {
            camel: {"sent": merged[camel], "stored": applied[camel]}
            for _, camel in PR_HEALTH_THRESHOLD_FIELDS
            if echoed[camel] is not None and echoed[camel] != merged[camel]
        }
        divergence_detail.update(diverged_optional_fields(optional_updates, updated))
        if divergence_detail:
            result["divergence_warning"] = PR_HEALTH_DIVERGENCE_NOTE
            result["diverged_fields"] = list(divergence_detail)
            result["divergence_detail"] = divergence_detail

        return result

    # Decision (BACK-3951): the digest settings are read and updated here, but neither
    # the preview (GET /v2/api/teams/{id}/settings/pr-health/digest/preview) nor the
    # test send (POST /v2/api/teams/{id}/settings/pr-health/digest/test) is wrapped.
    # The test send delivers real Slack and email messages, to destinations a caller
    # can name in the body, and the preview exists to check a message before sending
    # it. Indexed under `decision_exclusions` in
    # .claude/commands/mcp-api-exclusions.yaml.
    async def get_pr_health_digest_settings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get the team's PR-health weekly digest and rotting alert settings."""
        action = "get_pr_health_digest_settings"
        team_id = self._require_team_id(arguments, action)

        try:
            settings = await self.client.get_team_pr_health_digest_settings(team_id)
        except ReveniumAPIError as e:
            _raise_pr_health_digest_error(e, team_id, action)

        return {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            **present_digest_fields(settings),
            "field_semantics": PR_HEALTH_DIGEST_FIELDS_NOTE,
            "not_available": PR_HEALTH_DIGEST_NOT_ADOPTED_NOTE,
        }

    async def update_pr_health_digest_settings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Change the team's PR-health digest settings, sending only the fields named.

        The upstream PUT is a partial update (PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE), so
        the body carries exactly the caller's fields and nothing is read first: merging
        a read into the body would overwrite whatever another writer stored in between.
        """
        action = "update_pr_health_digest_settings"
        team_id = self._require_team_id(arguments, action)
        body = collect_digest_updates(arguments)

        if not body:
            raise create_structured_missing_parameter_error(
                parameter_name="digest_enabled",
                action=action,
                examples={
                    "usage": (
                        f"{action}(team_id='jR2kmLs', digest_enabled=true, "
                        "timezone='America/New_York', email_addresses=['eng-leads@acme.com'])"
                    ),
                    "valid_formats": [
                        f"{field.snake}: {field.description}" for field in PR_HEALTH_DIGEST_FIELDS
                    ],
                    "partial_update": PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE,
                },
            )

        try:
            updated = await self.client.update_team_pr_health_digest_settings(
                team_id, cast(PrHealthDigestSettingsPayload, body)
            )
        except ReveniumAPIError as e:
            _raise_pr_health_digest_error(e, team_id, action)

        return {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "sent": body,
            **present_digest_fields(updated),
            "partial_update": PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE,
            "alert_semantics": PR_HEALTH_DIGEST_ALERT_NOTE,
            "field_semantics": PR_HEALTH_DIGEST_FIELDS_NOTE,
        }

    # Decision (BACK-3945): only the read of the coding-assistant billing settings is
    # adopted. Neither the per-provider confirm
    # (PUT /v2/api/teams/{id}/settings/coding-assistant-filter/providers/{provider})
    # nor the whole-settings save (PUT /v2/api/teams/{id}/settings/coding-assistant-filter)
    # is wrapped: both decide whether an assistant's usage counts as real spend or as an
    # estimate in every report, and a team's billing mode is changed in the app, not by
    # an agent. Indexed under `decision_exclusions` in
    # .claude/commands/mcp-api-exclusions.yaml.
    async def get_coding_assistant_billing_settings(
        self, arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Read which coding assistants the team pays for at real API rates."""
        action = "get_coding_assistant_billing_settings"
        team_id = self._require_team_id(arguments, action)

        try:
            settings = await self.client.get_team_coding_assistant_filter_settings(team_id)
        except ReveniumAPIError as e:
            _raise_team_settings_permission_error(
                e, team_id, action, settings_label="coding-assistant billing settings"
            )
            raise

        return {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            **present_billing_fields(settings),
            "billing_semantics": CODING_ASSISTANT_BILLING_SEMANTICS_NOTE,
            "confirmation_semantics": CODING_ASSISTANT_CONFIRMATION_NOTE,
            "read_only": CODING_ASSISTANT_BILLING_READ_ONLY_NOTE,
        }


    async def get_attribution_identity_policy(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Read the policy in force for coding-assistant identity assertions.

        Reported as the EFFECTIVE policy rather than a configured one: the platform
        answers with the strict default when the team has never stored a choice, and
        the two are identical on the wire (ATTRIBUTION_POLICY_EFFECTIVE_NOTE).
        """
        action = "get_attribution_identity_policy"
        team_id = self._require_team_id(arguments, action)

        try:
            payload = await self.client.get_team_attribution_identity_policy(team_id)
        except ReveniumAPIError as e:
            _raise_attribution_policy_error(e, team_id, action)

        policy = _extract_attribution_policy(payload)

        return {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "effective_policy": policy,
            "policy_meaning": _describe_attribution_policy(policy),
            "effective_policy_note": ATTRIBUTION_POLICY_EFFECTIVE_NOTE,
            "set_explicitly": (
                f"update_attribution_identity_policy(team_id='{team_id}', "
                f"policy='{ATTRIBUTION_POLICY_STRICT_DEFAULT}')"
            ),
            "verified_domains_link": ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE,
            "permissions": ATTRIBUTION_POLICY_PRIVILEGE_NOTE,
        }

    async def update_attribution_identity_policy(
        self, arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Set the policy for coding-assistant identity assertions.

        The resource is a single required field, so there is nothing to read-merge:
        the PUT is complete by construction. The value is sent verbatim and the
        platform, not this tool, decides whether it is acceptable.
        """
        action = "update_attribution_identity_policy"
        team_id = self._require_team_id(arguments, action)
        policy = _validate_policy_value(arguments.get("policy"), action)

        try:
            updated = await self.client.update_team_attribution_identity_policy(
                team_id, policy
            )
        except ReveniumAPIError as e:
            _raise_attribution_policy_error(e, team_id, action)

        # The API echoes the stored resource; that is what actually landed. An echo
        # that carries no usable policy falls back to the value sent rather than to a
        # fabricated default.
        echoed = _extract_attribution_policy(updated)
        applied = policy if echoed is None else echoed

        result: Dict[str, Any] = {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "requested_policy": policy,
            "policy": applied,
            "policy_meaning": _describe_attribution_policy(applied),
            "verbatim_note": ATTRIBUTION_POLICY_VERBATIM_NOTE,
            "verified_domains_link": ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE,
            "permissions": ATTRIBUTION_POLICY_PRIVILEGE_NOTE,
        }

        # An echoed value different from the one sent is the only in-band evidence the
        # write did not land as asked, so it is surfaced instead of being smoothed over.
        if echoed is not None and echoed != policy:
            result["divergence_warning"] = (
                f"The platform stored '{echoed}', not the '{policy}' this action sent. "
                "The stored value is authoritative; re-read with "
                "get_attribution_identity_policy before relying on the change."
            )

        return result

    async def list_verified_domains(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List the email domains this team has recorded as verified."""
        action = "list_verified_domains"
        team_id = self._require_team_id(arguments, action)

        # Typed as Any on purpose: the client's return annotation promises a list, but
        # that promise is a cast over an untyped JSON body, so the shape check below is
        # a real runtime guard rather than dead code.
        try:
            response: Any = await self.client.list_team_verified_domains(team_id)
        except ReveniumAPIError as e:
            _raise_verified_domain_error(e, team_id, action)

        warning: Optional[str] = None
        if isinstance(response, list):
            raw_domains: List[Any] = response
        else:
            # The endpoint is documented as a bare array - not a HAL page - so anything
            # else is an upstream contract change, and reporting it beats rendering a
            # silent empty list.
            raw_domains = []
            warning = VERIFIED_DOMAIN_UNEXPECTED_SHAPE_NOTE

        domains: List[Dict[str, Any]] = []
        skipped = 0
        for raw in raw_domains:
            normalized = _normalize_verified_domain(raw)
            if normalized is None:
                skipped += 1
                continue
            domains.append(normalized)

        # A response where every entry was malformed is an upstream contract or data
        # failure, not a team without verified domains - and the difference matters,
        # because an empty list under the strict policy rejects every assertion.
        if skipped and not warning:
            warning = (
                f"{skipped} of {len(raw_domains)} entries in the verified-domains "
                "response were malformed (not an object, or no usable domain) and were "
                "skipped. "
            ) + (
                "No valid domains remained - treat this as an upstream data or contract "
                "problem, not as a team without verified domains."
                if not domains
                else "The listing below covers only the well-formed entries."
            )

        result: Dict[str, Any] = {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "verified_domains": domains,
            "total_found": len(domains),
            "fixed_fields": VERIFIED_DOMAIN_FIXED_FIELDS_NOTE,
            "policy_link": ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE,
            "add_permissions": VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE,
            "permissions": VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE,
        }
        if warning:
            result["warning"] = warning
        if skipped:
            result["skipped_malformed_entries"] = skipped
        return result

    async def add_verified_domain(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Add one email domain to the team's verified-domain list.

        Platform-administrator-only upstream; a tenant or organization administrator
        gets a 403 that says so rather than a generic permissions message
        (VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE).
        """
        action = "add_verified_domain"
        team_id = self._require_team_id(arguments, action)
        domain = _validate_verified_domain(arguments.get("domain"), action)

        try:
            added = await self.client.add_team_verified_domain(team_id, domain)
        except ReveniumAPIError as e:
            _raise_verified_domain_error(e, team_id, action)

        # The API echoes the stored resource, which is where source/joinPolicy come
        # from; when it echoes nothing usable, only the domain that was sent is known.
        normalized = _normalize_verified_domain(added)

        return {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "domain": domain,
            "verified_domain": normalized,
            "add_semantics": VERIFIED_DOMAIN_ADD_SEMANTICS_NOTE,
            "fixed_fields": VERIFIED_DOMAIN_FIXED_FIELDS_NOTE,
            "policy_link": ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE,
            "permissions": VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE,
        }

    async def remove_verified_domain(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Remove one email domain from the team's verified-domain list."""
        action = "remove_verified_domain"
        team_id = self._require_team_id(arguments, action)
        domain = _validate_verified_domain(arguments.get("domain"), action)

        try:
            await self.client.remove_team_verified_domain(team_id, domain)
        except ReveniumAPIError as e:
            _raise_verified_domain_error(e, team_id, action, domain=domain)

        return {
            "action": action,
            "resource_type": "teams",
            "team_id": team_id,
            "domain": domain,
            "removed": True,
            "re_add_warning": VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE,
            "policy_link": ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE,
            "permissions": VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE,
        }


class DepartmentManager(BaseManager):
    """Internal manager for departments and their memberships.

    Departments themselves are created and CSV-imported in the Revenium UI; the MCP
    lists them (BACK-2767), detaches people from them (BACK-3353) and names or
    removes their admins (BACK-5501); each of those writes previews with
    dry_run=true and sends nothing.
    """

    async def list_departments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """List the active departments, optionally scoped to one team."""
        team_id = _optional_team_id(arguments)

        # Typed as Any on purpose: the client's return annotation promises a list, but
        # that promise is a cast over an untyped JSON body, so the shape check below is
        # a real runtime guard rather than dead code.
        try:
            response: Any = await self.client.get_departments(team_id)
        except ReveniumAPIError as e:
            # The whole DepartmentController is behind the default-OFF
            # org-unit-attribution-enabled feature flag, so a 403 here usually
            # means "not enabled for this tenant", not "bad credentials" —
            # surface that instead of a raw permission error.
            if e.status_code == 403:
                raise _department_feature_disabled_error(team_id, "list_departments")
            raise

        warning: Optional[str] = None
        if isinstance(response, list):
            raw_units: List[Any] = response
        else:
            # The endpoint is documented as a flat array; anything else is an upstream
            # contract change, and reporting it beats rendering a silent empty list.
            raw_units = []
            warning = DEPARTMENT_UNEXPECTED_SHAPE_NOTE

        units: List[Dict[str, Any]] = []
        skipped = 0
        for raw in raw_units:
            normalized = _normalize_department(raw)
            if normalized is None:
                skipped += 1
                continue
            units.append(normalized)

        # A response where every entry was malformed is an upstream contract or
        # data failure, not an organization without departments — the legitimate
        # -empty explanation must never conceal it.
        if skipped and not warning:
            warning = (
                f"{skipped} of {len(raw_units)} entries in the department response "
                "were malformed (not an object, or no usable numeric id) and were "
                "skipped. "
            ) + (
                "No valid departments remained — treat this as an upstream data or "
                "contract problem, not as an organization without departments."
                if not units
                else "The listing below covers only the well-formed entries."
            )

        result: Dict[str, Any] = {
            "action": "list_departments",
            "resource_type": "departments",
            "team_id": team_id,
            "departments": units,
            "total_found": len(units),
            "id_type_note": DEPARTMENT_ID_STRING_NOTE,
        }
        if warning:
            result["warning"] = warning
        if skipped:
            result["skipped_malformed_entries"] = skipped
        return result

    async def delete_department_person(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Delete one directory person, addressed by person_id or by email."""
        action = "delete_department_person"
        team_id = _removal_team_id(arguments, action)
        person = self._person_identifier(arguments, action)
        result = self._removal_result(
            action, "department_persons", team_id, DEPARTMENT_PERSON_DELETE_NOTE,
            **({"person_id": person} if isinstance(person, int) else {"email": person}),
        )
        if arguments.get("dry_run"):
            return {**result, "dry_run": True}

        try:
            if isinstance(person, int):
                await self.client.delete_department_person(person, team_id)
            else:
                await self.client.delete_department_person_by_email(person, team_id)
        except ReveniumAPIError as e:
            _raise_department_removal_error(e, action, team_id, result)
        return {**result, "deleted": True}

    async def clear_department_assignment(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Close the open primary department assignment of the person an email resolves to."""
        action = "clear_department_assignment"
        team_id = _removal_team_id(arguments, action)
        email = _validate_lookup_email(arguments.get("email"), action)
        result = self._removal_result(
            action, "department_assignments", team_id, DEPARTMENT_ASSIGNMENT_CLEAR_NOTE,
            email=email,
        )
        if arguments.get("dry_run"):
            return {**result, "dry_run": True}

        try:
            await self.client.clear_department_assignment_by_email(email, team_id)
        except ReveniumAPIError as e:
            _raise_department_removal_error(e, action, team_id, result)
        return {**result, "cleared": True}

    async def name_department_admin(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Name the directory person with this email an admin of one department."""
        action = NAME_DEPARTMENT_ADMIN
        team_id = _removal_team_id(arguments, action)
        department_id = validate_department_id(arguments.get("department_id"), action)
        email = _validate_lookup_email(arguments.get("email"), action)
        tree = await self._read_department_tree(team_id, action)
        if arguments.get("dry_run"):
            return name_preview(tree, team_id, department_id, email)
        self._require_known_department(tree, team_id, department_id)

        try:
            response = await self.client.add_department_admin(department_id, email, team_id)
        except ReveniumAPIError as e:
            self._raise_admin_write_error(e, action, team_id, department_id, email=email)
        return name_result(tree, team_id, department_id, email, response)

    async def remove_department_admin(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """End one person's naming as a department admin, then re-read whether they still are."""
        action = REMOVE_DEPARTMENT_ADMIN
        team_id = _removal_team_id(arguments, action)
        department_id = validate_department_id(arguments.get("department_id"), action)
        person = self._person_identifier(arguments, action)
        person_id, email = (person, None) if isinstance(person, int) else (None, person)
        tree = await self._read_department_tree(team_id, action)
        if arguments.get("dry_run"):
            return remove_preview(tree, team_id, department_id, person_id, email)
        self._require_known_department(tree, team_id, department_id)
        if person_id is None:
            person_id = resolve_admin_person_id(tree, team_id, department_id, cast(str, email))

        try:
            await self.client.remove_department_admin(department_id, person_id, team_id)
        except ReveniumAPIError as e:
            self._raise_admin_write_error(e, action, team_id, department_id, person_id=person_id)

        try:
            after = DepartmentTree.from_response(await self.client.get_departments(team_id))
        except ReveniumAPIError as e:
            return remove_result(
                tree, None, team_id, department_id, person_id, email, reread_error=str(e.message)
            )
        return remove_result(tree, after, team_id, department_id, person_id, email)

    async def _read_department_tree(self, team_id: Optional[str], action: str) -> DepartmentTree:
        try:
            return DepartmentTree.from_response(await self.client.get_departments(team_id))
        except ReveniumAPIError as e:
            if e.status_code == 403:
                raise _department_feature_disabled_error(team_id, action)
            raise

    @staticmethod
    def _require_known_department(
        tree: DepartmentTree, team_id: Optional[str], department_id: int
    ) -> None:
        if tree.readable and tree.get(department_id) is None:
            raise unknown_department_error(team_id, department_id)

    @staticmethod
    def _raise_admin_write_error(
        error: ReveniumAPIError,
        action: str,
        team_id: Optional[str],
        department_id: int,
        *,
        email: Optional[str] = None,
        person_id: Optional[int] = None,
    ) -> NoReturn:
        if error.status_code == 403:
            raise _department_removal_forbidden_error(error, team_id, action)
        raise_department_admin_error(
            error, action, team_id, department_id, email=email, person_id=person_id
        )

    @staticmethod
    def _person_identifier(
        arguments: Dict[str, Any], action: str
    ) -> Union[int, str]:
        """Resolve exactly one of person_id (int) or email (str), one per upstream route."""
        raw_person_id = arguments.get("person_id")
        raw_email = arguments.get("email")
        if raw_person_id is not None and raw_email is not None:
            raise create_structured_validation_error(
                message="Pass either person_id or email, not both",
                field="person_id",
                value=raw_person_id,
                suggestions=[
                    "person_id addresses one directory person exactly; email is resolved "
                    "to a person upstream",
                    f"{action}(person_id=97) or "
                    f"{action}(email='ash@acme.com')",
                ],
            )
        if raw_person_id is not None:
            return _validate_person_id(raw_person_id, action)
        if raw_email is None:
            raise create_structured_missing_parameter_error(
                parameter_name="person_id",
                action=action,
                examples={
                    "usage": f"{action}(person_id=97)",
                    "by_email": f"{action}(email='ash@acme.com')",
                },
            )
        return _validate_lookup_email(raw_email, action)

    @staticmethod
    def _removal_result(
        action: str,
        resource_type: str,
        team_id: Optional[str],
        effect: str,
        *,
        person_id: Optional[int] = None,
        email: Optional[str] = None,
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "action": action,
            "resource_type": resource_type,
            "team_id": team_id,
            "effect": effect,
        }
        if person_id is not None:
            result["person_id"] = person_id
        if email is not None:
            result["email"] = email
        return result


class CustomerValidator:
    """Internal manager for customer validation and schema discovery with UCM integration."""

    def __init__(self, ucm_integration_helper=None) -> None:
        """Initialize customer validator.

        Args:
            ucm_integration_helper: UCM integration helper for capability management
        """
        self.ucm_helper = ucm_integration_helper

        try:
            from ..schema_discovery import CustomerSchemaDiscovery

            self.schema_discovery = CustomerSchemaDiscovery()
        except ImportError:
            logger.warning("CustomerSchemaDiscovery not available, using fallback")
            self.schema_discovery = None

    async def get_capabilities(self) -> Dict[str, Any]:
        """Get customer capabilities using UCM or fallback."""
        if self.ucm_helper:
            try:
                return await self.ucm_helper.ucm.get_capabilities("customers")
            except Exception as e:
                logger.warning(f"UCM capabilities failed, using fallback: {e}")

        # Fallback to schema discovery or hardcoded values
        if self.schema_discovery:
            return self.schema_discovery.get_customer_capabilities()

        # Final fallback to conservative hardcoded values
        return {
            "resource_types": list(CUSTOMER_TYPES),
            "user_roles": list(USER_ROLES),
            "organization_types": list(ORGANIZATION_TYPES),
            "schemas": {
                resource_type: customer_create_schema(resource_type)
                for resource_type in CUSTOMER_TYPES
            },
            "validation_rules": {
                "email": {"type": "string", "format": "email"},
                "firstName": {"type": "string", "min_length": 1, "max_length": 255},
                "lastName": {"type": "string", "min_length": 1, "max_length": 255},
            },
            "id_parameter_requirements": {
                "CRITICAL": "Customer management uses DIFFERENT ID parameters than other tools",
                "organizations": "Uses REVENIUM_TENANT_ID (tenantId parameter)",
                "subscribers": "Uses REVENIUM_TENANT_ID (tenantId parameter)",
                "teams": "Uses REVENIUM_TENANT_ID (tenantId parameter)",
                "users": "Uses REVENIUM_TEAM_ID (teamId parameter)",
                "troubleshooting": {
                    "404_tenant_not_found": "Check REVENIUM_TENANT_ID environment variable",
                    "403_forbidden": "Check REVENIUM_API_KEY environment variable",
                    "parameter_confusion": "Customer management requires BOTH REVENIUM_TEAM_ID and REVENIUM_TENANT_ID",
                },
            },
            "business_rules": list(CUSTOMER_BUSINESS_RULES),
        }

    def get_examples(self, resource_type: Optional[str] = None) -> Dict[str, Any]:
        """Get customer examples."""
        # Define static examples as fallback
        static_examples = {
            "users": {
                "name": "Create User",
                "description": "Create a new user account",
                "template": {
                    "email": "user@example.com",
                    "firstName": "John",
                    "lastName": "Doe",
                    "roles": ["ROLE_API_CONSUMER"],
                },
                "note": USER_ROLE_NOTE,
            },
            "subscribers": {
                "name": "Create Subscriber",
                "description": "Create a new subscriber in the organizations organizationIds names",
                "template": {
                    "email": "subscriber@example.com",
                    "firstName": "Jane",
                    "lastName": "Smith",
                    "subscriberId": "unique_subscriber_id_123",
                    "organizationIds": ["org_id_123"],
                    "roles": ["ROLE_API_CONSUMER"],
                },
                "note": f"First use list action with resource_type='organizations' to get valid organization ID, then replace 'org_id_123' with actual ID. {SUBSCRIBER_ROLE_NOTE}",
            },
            "organizations": {
                "name": "Create Organization",
                "description": "Create a new organization (tenantId and metadata are auto-populated)",
                "template": {
                    "name": "Acme Corporation",
                    "externalId": "acme-001",
                    "billingEmail": "billing@acme.com",
                },
                "note": "Required API fields (tenantId, metadata) are automatically added from environment. parentId is optional: omit it for a top-level organization, or set it to an existing organization id to nest one.",
            },
            "teams": {
                "name": "Create Team",
                "description": "Create a new team",
                "template": {"name": "Development Team"},
                "note": (
                    "The team is still created when the platform returns a warning "
                    "(for example TEAM_NAME_COLLISION, when another organization in the "
                    "tenant already uses the name); each warning is called out on its own "
                    "line above the created team."
                ),
            },
        }

        # Try schema discovery first if available
        if self.schema_discovery:
            try:
                schema_examples = self.schema_discovery.get_customer_examples(resource_type)
                # Check if schema discovery returned useful examples
                if (
                    schema_examples
                    and schema_examples.get("examples")
                    and len(schema_examples["examples"]) > 0
                ):
                    # If requesting all examples or subscribers specifically, ensure subscriber examples are included
                    if not resource_type or resource_type == "subscribers":
                        # Add our static subscriber example to ensure organizationIds is shown
                        if "examples" not in schema_examples:
                            schema_examples["examples"] = []
                        # Check if subscriber example with organizationIds already exists
                        has_proper_subscriber = any(
                            "organizationIds" in str(ex.get("template", {}))
                            for ex in schema_examples["examples"]
                        )
                        if not has_proper_subscriber:
                            # Insert our subscriber example at the beginning for visibility
                            schema_examples["examples"].insert(0, static_examples["subscribers"])
                    return _with_marketplace_example(schema_examples, resource_type)
            except Exception:
                # Fall back to static examples if schema discovery fails
                pass

        # Use static examples as fallback
        if resource_type and resource_type in static_examples:
            return _with_marketplace_example(
                {"examples": [static_examples[resource_type]]}, resource_type
            )

        return _with_marketplace_example(
            {"examples": list(static_examples.values())}, resource_type
        )

    async def validate_configuration(
        self,
        resource_type: str,
        resource_data: Dict[str, Any],
        dry_run: bool = True,
        auto_generate: bool = True,
    ) -> Dict[str, Any]:
        """Refuse what the create refuses, through its own checks, then answer with the schema's warnings and next steps."""
        if not self.schema_discovery:
            # No fallbacks - force proper UCM integration
            raise ToolError(
                message="Customer validation unavailable - no schema discovery integration",
                error_code=ErrorCodes.VALIDATION_ERROR,
                field="schema_discovery",
                value="missing",
                suggestions=[
                    "Ensure customer management is initialized with proper schema discovery",
                    "Use customer management validation to check your configuration",
                    "Check that the customer management service is properly configured",
                    "Verify API connectivity and authentication",
                ],
                examples={
                    "validation_commands": "Get validation rules: get_customers(action='get_capabilities')",
                    "validate_config": "Validate configuration: get_customers(action='validate', resource_type='organizations', resource_data={...})",
                    "alternative": "Use API validation during create/update operations",
                },
            )

        checked_customer_create(resource_type, resource_data, auto_generate=auto_generate)
        advice = self.schema_discovery.customer_create_advice(resource_data, resource_type)
        return {
            "valid": True,
            "errors": [],
            "warnings": advice["warnings"],
            "suggestions": [
                {
                    "type": "success",
                    "message": f"{resource_type.title()} configuration is valid and ready for creation",
                    "next_steps": advice["next_steps"],
                }
            ],
            "dry_run": dry_run,
            "resource_type": resource_type,
        }

    def get_roles(self) -> Dict[str, Any]:
        """Get available roles by resource type."""
        return {
            "roles_by_resource_type": {
                "users": {
                    "available_roles": [
                        {
                            "name": "ROLE_API_CONSUMER",
                            "description": "API consumer role for programmatic access",
                            "permissions": ["API access", "Resource consumption"],
                            "usage": "For users or services that consume APIs programmatically",
                        },
                        {
                            "name": "ROLE_TENANT_ADMIN",
                            "description": "Organization administrator: full access to the whole organization",
                            "permissions": [
                                "Full tenant management",
                                "User management",
                                "Resource creation/modification",
                            ],
                            "usage": "Grant only when the customer explicitly asks for an administrator",
                        },
                        {
                            "name": "ROLE_READ_ONLY",
                            "description": "Read Only user",
                            "permissions": ["Read access"],
                            "usage": "For people who only read; canAuthorReports also lets one author saved reports",
                        },
                    ],
                    "role_requirements": [
                        USER_ROLE_NOTE,
                        "Multiple roles can be assigned to a single user",
                        "Role names are case-sensitive and must match exactly",
                    ],
                },
                "subscribers": {
                    "available_roles": [
                        {
                            "name": "ROLE_API_CONSUMER",
                            "description": "API consumer role for programmatic access (the only role a subscriber has)",
                            "permissions": ["API access", "Resource consumption"],
                            "usage": "Every subscriber has this role and no other",
                        }
                    ],
                    "role_requirements": [SUBSCRIBER_ROLE_NOTE],
                },
            },
            "examples": {
                "api_user": {
                    "resource_type": "users",
                    "roles": ["ROLE_API_CONSUMER"],
                    "use_case": "Service account for API access",
                },
                "subscriber": {
                    "resource_type": "subscribers",
                    "roles": ["ROLE_API_CONSUMER"],
                    "use_case": "Subscriber for billing and API access",
                },
            },
            "important_note": f"Subscribers can only have ROLE_API_CONSUMER. {SUBSCRIBER_ROLE_NOTE}.",
        }


class CustomerAnalytics:
    """Internal processor for customer analytics."""

    def __init__(self, client: ReveniumClient) -> None:
        """Initialize analytics processor."""
        self.client = client

    def _page_records(self, response: Any) -> Tuple[List[Dict[str, Any]], Optional[int]]:
        resources = self.client._extract_embedded_data(response)
        return resources, platform_total(self.client._extract_pagination_info(response))

    @staticmethod
    def _count_with_parent(resources: List[Dict[str, Any]]) -> int:
        return sum(1 for r in resources if reference_id(r, "parent", "parentId"))

    async def analyze_customers(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze customer data."""
        resource_type = arguments.get("resource_type", "organizations")
        page = arguments.get("page", 0)
        size = arguments.get("size", 100)  # Get more for analysis
        # An unknown resource_type falls through to the branch below, which
        # names it; validating its filters first would bury that message.
        filters = (
            customer_list_filters(
                arguments.get("filters"), str(resource_type), action=f"analyze {resource_type}"
            )
            if str(resource_type) in CUSTOMER_FILTER_MAPS
            else {}
        )

        if resource_type == "users":
            response = await self.client.get_users(page=page, size=size, **filters)
            resources, total_resources = self._page_records(response)
            analytics = {
                "resource_type": resource_type,
                "total_users": total_resources,
                "sample": describe_sample(page, len(resources), total_resources),
                "teams_represented": distinct_ids_in_lists(resources, "teamIds"),
            }

        elif resource_type == "subscribers":
            response = await self.client.get_subscribers(page=page, size=size, **filters)
            resources, total_resources = self._page_records(response)
            analytics = {
                "resource_type": resource_type,
                "total_subscribers": total_resources,
                "sample": describe_sample(page, len(resources), total_resources),
                "organizations_represented": distinct_ids_in_lists(
                    resources, "organizationIds"
                ),
            }

        elif resource_type == "organizations":
            response = await self.client.get_organizations(page=page, size=size, **filters)
            resources, total_resources = self._page_records(response)
            hierarchical = self._count_with_parent(resources)
            analytics = {
                "resource_type": resource_type,
                "total_organizations": total_resources,
                "sample": describe_sample(page, len(resources), total_resources),
                "hierarchical_organizations": hierarchical,
                "hierarchical_rate_in_sample": share_of_sample(hierarchical, len(resources)),
            }

        elif resource_type == "teams":
            response = await self.client.get_teams(page=page, size=size, **filters)
            resources, total_resources = self._page_records(response)
            hierarchical = self._count_with_parent(resources)
            analytics = {
                "resource_type": resource_type,
                "total_teams": total_resources,
                "sample": describe_sample(page, len(resources), total_resources),
                "hierarchical_teams": hierarchical,
                "hierarchical_rate_in_sample": share_of_sample(hierarchical, len(resources)),
            }

        else:
            raise create_structured_validation_error(
                message=f"Unknown resource type for analysis: {resource_type}",
                field="resource_type",
                value=resource_type,
                suggestions=[
                    "Use one of the supported resource types for analytics",
                    "Check the resource_type parameter for typos",
                    "Ensure the resource type is valid for customer analytics",
                ],
                examples={
                    "valid_resource_types": list(CUSTOMER_TYPES),
                    "usage": "get_analytics(resource_type='users', ...)",
                    "analytics_types": [
                        "user_activity",
                        "subscription_metrics",
                        "organization_growth",
                    ],
                },
            )

        return analytics


class CustomerManagement(ToolBase):
    """Consolidated customer management tool with internal composition."""

    tool_name = "manage_customers"
    tool_description = "Customer lifecycle management: organizations (customers), subscribers (API consumers), users (people who sign in to Revenium), teams (groups). Key actions: list, get, create, update, delete. Use get_capabilities() for complete action list."
    business_category = "Core Business Management Tools"
    tool_type = ToolType.CRUD
    tool_version = "2.0.0"

    def __init__(self, ucm_helper=None) -> None:
        """Initialize consolidated customer management.

        Args:
            ucm_helper: UCM integration helper for capability management
        """
        super().__init__(ucm_helper)
        self.formatter = UnifiedResponseFormatter("manage_customers")
        self.validator = CustomerValidator(ucm_helper)

    async def handle_action(
        self,
        action: str,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle customer management actions with intelligent routing."""
        try:
            # Get client and initialize managers
            client = await self.get_client(ctx=ctx)
            user_manager = UserManager(client)
            subscriber_manager = SubscriberManager(client)
            organization_manager = OrganizationManager(client)
            team_manager = TeamManager(client)
            department_manager = DepartmentManager(client)
            cowork_org_link_manager = CoworkOrgLinkManager(client)
            analytics_processor = CustomerAnalytics(client)

            # Handle introspection actions
            if action == "get_tool_metadata":
                metadata = await self.get_tool_metadata()
                return [TextContent(type="text", text=json.dumps(metadata.to_dict(), indent=2))]

            # Get resource type for routing
            resource_type = arguments.get("resource_type", "organizations")

            # Route to appropriate manager based on resource type and action
            if action == "list":
                _refuse_unknown_customer_type(
                    resource_type, LIST_TYPE_EXAMPLES, DEPARTMENT_ACTIONS_HINT
                )
                list_resources = {
                    "users": user_manager.list_users,
                    "subscribers": subscriber_manager.list_subscribers,
                    "organizations": organization_manager.list_organizations,
                    "teams": team_manager.list_teams,
                }[resource_type]
                result = await list_resources(arguments)

                return [
                    TextContent(
                        type="text",
                        text=format_page_count_heading(
                            resource_type,
                            len(result[resource_type]),
                            result["pagination"],
                            result["page"],
                        )
                        + "\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "get":
                _refuse_unknown_customer_type(resource_type, GET_TYPE_EXAMPLES)
                get_resource = {
                    "users": user_manager.get_user,
                    "subscribers": subscriber_manager.get_subscriber,
                    "organizations": organization_manager.get_organization,
                    "teams": team_manager.get_team,
                }[resource_type]
                identifier = arguments.get(CUSTOMER_ID_ARGUMENTS[resource_type])
                if resource_type in CUSTOMER_TYPES_FOUND_BY_EMAIL:
                    identifier = identifier or arguments.get("email")
                result = await get_resource(arguments)

                return [
                    TextContent(
                        type="text",
                        text=f"{resource_type.title()} details for {identifier}:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "lookup_user":
                result = await user_manager.lookup_user(arguments)
                return [
                    TextContent(
                        type="text",
                        text=f"User details for {str(arguments.get('email') or '').strip()}:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "lookup_subscriber":
                result = await subscriber_manager.lookup_subscriber(arguments)
                return [
                    TextContent(
                        type="text",
                        text=f"Subscriber details for {str(arguments.get('email') or '').strip()}:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "create":
                resource_data = customer_data_for(resource_type, arguments)
                auto_generate = arguments.get("auto_generate", True)
                dry_run = arguments.get("dry_run", False)

                if not resource_data:
                    raise create_structured_missing_parameter_error(
                        parameter_name="resource_data",
                        action="create",
                        examples={
                            "usage": "create(resource_type='organizations', resource_data={'name': 'Acme Corp', 'externalId': 'acme-001'})",
                            "valid_resource_types": list(CUSTOMER_TYPES),
                        },
                    )

                resource_data = checked_customer_create(
                    resource_type, resource_data, auto_generate=auto_generate
                )

                account = (
                    owning_account(resource_data, client.auth_config, resource_type)
                    if resource_type in ACCOUNT_OWNED_CREATES
                    else None
                )
                if dry_run:
                    return [
                        TextContent(
                            type="text",
                            text=_create_preview(resource_type, resource_data, auto_generate, account),
                        )
                    ]

                create_resource = {
                    "users": user_manager.send_checked_create,
                    "subscribers": subscriber_manager.send_checked_create,
                    "organizations": organization_manager.send_checked_create,
                    "teams": team_manager.send_checked_create,
                }[resource_type]
                result = await create_resource(
                    {**arguments, CUSTOMER_DATA_ARGUMENTS[resource_type]: resource_data}
                )

                return [
                    TextContent(
                        type="text",
                        text=_format_create_warnings(result)
                        + f"{resource_type.title()} created successfully:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "update":
                _refuse_unknown_customer_type(resource_type, UPDATE_TYPE_EXAMPLES)
                checked_customer_update(
                    resource_type, customer_data_for(resource_type, arguments)
                )
                identifier = arguments.get(CUSTOMER_ID_ARGUMENTS[resource_type])
                dry_run = arguments.get("dry_run", False)
                if dry_run:
                    resource_data = customer_data_for(resource_type, arguments)
                    return [
                        TextContent(
                            type="text",
                            text="🧪 **DRY RUN MODE - Customer Update**\n\n"
                            f"✅ **Would update {resource_type.rstrip('s')}:** {identifier}\n"
                            f"**Changes:** {json.dumps(resource_data, indent=2)}\n\n"
                            f"**Dry Run:** True (no actual update performed)",
                        )
                    ]

                update_resource = {
                    "users": user_manager.send_checked_update,
                    "subscribers": subscriber_manager.send_checked_update,
                    "organizations": organization_manager.send_checked_update,
                    "teams": team_manager.send_checked_update,
                }[resource_type]
                result = await update_resource(arguments)

                return [
                    TextContent(
                        type="text",
                        text=f"{resource_type.title()} {identifier} updated successfully:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "delete":
                _refuse_unknown_customer_type(resource_type, DELETE_TYPE_EXAMPLES)
                identifier = arguments.get(CUSTOMER_ID_ARGUMENTS[resource_type])
                dry_run = arguments.get("dry_run", False)
                if dry_run:
                    return [
                        TextContent(
                            type="text",
                            text="🧪 **DRY RUN MODE - Customer Deletion**\n\n"
                            f"⚠️ **Would delete {resource_type.rstrip('s')}:** {identifier}\n\n"
                            "**Dry Run:** True (no actual deletion performed)\n\n"
                            f"⚠️ **Warning:** This action cannot be undone in real mode",
                        )
                    ]

                delete_resource = {
                    "users": user_manager.delete_user,
                    "subscribers": subscriber_manager.delete_subscriber,
                    "organizations": organization_manager.delete_organization,
                    "teams": team_manager.delete_team,
                }[resource_type]
                result = await delete_resource(arguments)

                return [
                    TextContent(
                        type="text",
                        text=f"{resource_type.title()} {identifier} deleted successfully:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            # Team internal-marketplace settings (a sub-resource of teams)
            elif action == "get_marketplace_settings":
                result = await team_manager.get_marketplace_settings(arguments)
                return [
                    TextContent(
                        type="text",
                        text=f"Internal marketplace settings for team {result['team_id']}:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "update_marketplace_settings":
                result = await team_manager.update_marketplace_settings(arguments)
                # A divergence between the sent and the stored list is a lost-update
                # signal, so it leads the rendered text instead of sitting in the JSON.
                divergence = result.get("divergence_warning")
                text = f"Internal marketplace settings updated for team {result['team_id']}:\n\n"
                if divergence:
                    text += f"WARNING: {divergence}\n\n"
                return [
                    TextContent(
                        type="text",
                        text=text
                        + json.dumps(result, indent=2)
                        + f"\n\n{MARKETPLACE_RECLASSIFICATION_NOTE}",
                    )
                ]

            # Team PR-health threshold settings (a sub-resource of teams)
            elif action == "get_pr_health_settings":
                result = await team_manager.get_pr_health_settings(arguments)
                return [
                    TextContent(
                        type="text",
                        text=f"PR health settings for team {result['team_id']}:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "update_pr_health_settings":
                result = await team_manager.update_pr_health_settings(arguments)
                text = f"PR health settings updated for team {result['team_id']}:\n\n"
                # A divergence between what was sent and what was stored is a lost-update
                # signal, so it leads the rendered text instead of sitting in the JSON.
                pr_divergence = result.get("divergence_warning")
                if pr_divergence:
                    text += f"WARNING: {pr_divergence}\n\n"
                if result.get("read_merged"):
                    # Naming what was carried over keeps the write auditable: the caller
                    # sent one threshold but a complete pair reached the API.
                    text += (
                        "Read-merged from the current settings (the PUT takes both fields): "
                        + ", ".join(result["read_merged"])
                        + "\n\n"
                    )
                return [
                    TextContent(
                        type="text",
                        text=text
                        + json.dumps(result, indent=2)
                        + f"\n\n{PR_HEALTH_REPORT_NOTE}",
                    )
                ]

            elif action == "get_pr_health_digest_settings":
                result = await team_manager.get_pr_health_digest_settings(arguments)
                return [
                    TextContent(
                        type="text",
                        text=f"PR health digest settings for team {result['team_id']}:\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]

            elif action == "update_pr_health_digest_settings":
                result = await team_manager.update_pr_health_digest_settings(arguments)
                return [
                    TextContent(
                        type="text",
                        text=f"PR health digest settings updated for team {result['team_id']}"
                        + f" (sent: {', '.join(result['sent'])}):\n\n"
                        + json.dumps(result, indent=2)
                        + f"\n\n{PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE}",
                    )
                ]

            elif action == "get_coding_assistant_billing_settings":
                result = await team_manager.get_coding_assistant_billing_settings(arguments)
                return [
                    TextContent(
                        type="text",
                        text=f"Coding-assistant billing settings for team {result['team_id']}:\n\n"
                        + json.dumps(result, indent=2)
                        + f"\n\n{CODING_ASSISTANT_BILLING_READ_ONLY_NOTE}",
                    )
                ]
            # Team attribution identity policy (a sub-resource of teams)
            elif action == "get_attribution_identity_policy":
                result = await team_manager.get_attribution_identity_policy(arguments)
                return [
                    TextContent(
                        type="text",
                        text=(
                            "Effective attribution identity policy for team "
                            f"{result['team_id']}:\n\n"
                        )
                        + json.dumps(result, indent=2)
                        + f"\n\n{ATTRIBUTION_POLICY_EFFECTIVE_NOTE}",
                    )
                ]

            elif action == "update_attribution_identity_policy":
                result = await team_manager.update_attribution_identity_policy(arguments)
                text = (
                    "Attribution identity policy updated for team "
                    f"{result['team_id']}:\n\n"
                )
                # A stored value different from the value sent means the write did not
                # land as asked, so it leads the rendered text instead of sitting in
                # the JSON.
                policy_divergence = result.get("divergence_warning")
                if policy_divergence:
                    text += f"WARNING: {policy_divergence}\n\n"
                return [
                    TextContent(
                        type="text",
                        text=text
                        + json.dumps(result, indent=2)
                        + f"\n\n{ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE}",
                    )
                ]

            # Team verified domains (a sub-resource of teams)
            elif action == "list_verified_domains":
                result = await team_manager.list_verified_domains(arguments)
                text = f"Verified domains for team {result['team_id']}:\n\n"
                # An unreadable listing must not be mistaken for an empty one - under
                # the strict policy the two have opposite consequences.
                domain_warning = result.get("warning")
                if domain_warning:
                    text += f"WARNING: {domain_warning}\n\n"
                return [
                    TextContent(
                        type="text",
                        text=text
                        + json.dumps(result, indent=2)
                        + f"\n\n{ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE}",
                    )
                ]

            elif action == "add_verified_domain":
                result = await team_manager.add_verified_domain(arguments)
                return [
                    TextContent(
                        type="text",
                        text=(
                            f"Verified domain {result['domain']} added to team "
                            f"{result['team_id']}:\n\n"
                        )
                        + json.dumps(result, indent=2)
                        + f"\n\n{VERIFIED_DOMAIN_ADD_SEMANTICS_NOTE}",
                    )
                ]

            elif action == "remove_verified_domain":
                result = await team_manager.remove_verified_domain(arguments)
                return [
                    TextContent(
                        type="text",
                        text=(
                            f"Verified domain {result['domain']} removed from team "
                            f"{result['team_id']}:\n\n"
                        )
                        + json.dumps(result, indent=2)
                        + f"\n\n{VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE}",
                    )
                ]

            elif action == "list_cowork_org_links":
                result = await cowork_org_link_manager.list_links(arguments)
                return [TextContent(type="text", text=format_cowork_org_links_text(result))]

            elif action == "link_cowork_org":
                result = await cowork_org_link_manager.link(arguments)
                return [TextContent(type="text", text=format_link_result_text(result))]

            elif action == "unlink_cowork_org":
                result = await cowork_org_link_manager.unlink(arguments)
                return [TextContent(type="text", text=format_unlink_result_text(result))]

            elif action == "list_departments":
                result = await department_manager.list_departments(arguments)
                return [TextContent(type="text", text=_format_departments_text(result))]

            elif action == SEARCH_DIRECTORY_PEOPLE:
                result = await DirectoryPeopleSearch(client).search(arguments)
                return [TextContent(type="text", text=format_directory_people_text(result))]

            elif action == "delete_department_person":
                result = await department_manager.delete_department_person(arguments)
                return [TextContent(type="text", text=_format_department_removal_text(result))]

            elif action == "clear_department_assignment":
                result = await department_manager.clear_department_assignment(arguments)
                return [TextContent(type="text", text=_format_department_removal_text(result))]

            elif action == NAME_DEPARTMENT_ADMIN:
                result = await department_manager.name_department_admin(arguments)
                return [TextContent(type="text", text=format_name_admin_text(result))]

            elif action == REMOVE_DEPARTMENT_ADMIN:
                result = await department_manager.remove_department_admin(arguments)
                return [TextContent(type="text", text=format_remove_admin_text(result))]

            # Analytics operations
            elif action == "analyze":
                result = await analytics_processor.analyze_customers(arguments)
                return [
                    TextContent(
                        type="text",
                        text=f"**Customer Analytics for {resource_type.title()}**\n\n"
                        + json.dumps(result, indent=2),
                    )
                ]


            # Validation and discovery operations
            elif action == "get_capabilities":
                capabilities = await self.validator.get_capabilities()
                return self._format_capabilities_response(capabilities)

            elif action == "get_examples":
                examples = self.validator.get_examples(arguments.get("resource_type"))
                return self._format_examples_response(examples)

            elif action == "validate":
                resource_type = arguments.get("resource_type", "organizations")
                resource_data = customer_data_for(resource_type, arguments)

                if not resource_data:
                    raise create_structured_missing_parameter_error(
                        parameter_name="resource_data",
                        action="validate",
                        examples={
                            "usage": "validate(resource_type='organizations', resource_data={'name': 'Acme Corp', 'externalId': 'acme-001'})",
                            "valid_resource_types": list(CUSTOMER_TYPES),
                            "example_data": {
                                "organizations": {"name": "Acme Corp", "externalId": "acme-001"},
                                "subscribers": {
                                    "email": "subscriber@company.com",
                                    "firstName": "John",
                                    "lastName": "Doe",
                                    "organizationIds": ["<organization id>"],
                                },
                            },
                            "billing_safety": "🔒 BILLING SAFETY: Validation ensures customer data integrity for billing operations",
                        },
                    )

                dry_run = arguments.get("dry_run", True)
                result = await self.validator.validate_configuration(
                    resource_type,
                    resource_data,
                    dry_run,
                    auto_generate=arguments.get("auto_generate", True),
                )
                return self._format_validation_response(result)

            elif action == "get_roles":
                roles = self.validator.get_roles()
                return self._format_roles_response(roles)

            elif action == "get_agent_summary":
                return await self._handle_get_agent_summary()

            else:
                # Use structured error for unknown action
                raise ToolError(
                    message=f"Unknown action '{action}' is not supported",
                    error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                    field="action",
                    value=action,
                    suggestions=[
                        "Use get_capabilities() to see all available actions and requirements",
                        "Check the action name for typos",
                        "Use get_examples() to see working examples",
                        "For customer management, specify both action and resource_type",
                    ],
                    examples={
                        "basic_actions": ["list", "get", "create", "update", "delete"],
                        "lookup_actions": ["lookup_user", "lookup_subscriber"],
                        "team_settings_actions": [
                            "get_marketplace_settings",
                            "update_marketplace_settings",
                            "get_pr_health_settings",
                            "update_pr_health_settings",
                            "get_pr_health_digest_settings",
                            "update_pr_health_digest_settings",
                            "get_coding_assistant_billing_settings",
                            "get_attribution_identity_policy",
                            "update_attribution_identity_policy",
                            "list_verified_domains",
                            "add_verified_domain",
                            "remove_verified_domain",
                        ],
                        "cowork_org_link_actions": [
                            "list_cowork_org_links",
                            "link_cowork_org",
                            "unlink_cowork_org",
                        ],
                        "department_actions": [
                            "list_departments",
                            SEARCH_DIRECTORY_PEOPLE,
                            "delete_department_person",
                            "clear_department_assignment",
                            NAME_DEPARTMENT_ADMIN,
                            REMOVE_DEPARTMENT_ADMIN,
                        ],
                        "analysis_actions": ["analyze"],
                        "discovery_actions": [
                            "get_capabilities",
                            "get_examples",
                            "get_agent_summary",
                        ],
                        "validation_actions": ["validate", "get_roles"],
                        "metadata_actions": ["get_tool_metadata"],
                        "resource_types": list(CUSTOMER_TYPES),
                        "example_usage": {
                            "list_organizations": "list(resource_type='organizations')",
                            "create_organization": "create(resource_type='organizations', organization_data={...})",
                            "get_subscriber": "get(resource_type='subscribers', subscriber_id='sub_123')",
                            "lookup_subscriber": "lookup_subscriber(email='joao@acme.com')",
                            "lookup_user": "lookup_user(email='admin@acme.com')",
                            "list_departments": "list_departments()",
                            SEARCH_DIRECTORY_PEOPLE: "search_directory_people(query='ada')",
                            "delete_department_person": "delete_department_person(person_id=97)",
                            "clear_department_assignment": "clear_department_assignment(email='ash@acme.com')",
                            NAME_DEPARTMENT_ADMIN: "name_department_admin(department_id=173, email='ash@acme.com', dry_run=true)",
                            REMOVE_DEPARTMENT_ADMIN: "remove_department_admin(department_id=173, person_id=97, dry_run=true)",
                            "get_marketplace_settings": "get_marketplace_settings(team_id='jR2kmLs')",
                            "update_marketplace_settings": "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'], operation='add')",
                            "get_pr_health_settings": "get_pr_health_settings(team_id='jR2kmLs')",
                            "update_pr_health_settings": "update_pr_health_settings(team_id='jR2kmLs', aging_days=14, rotting_days=30)",
                            "get_pr_health_digest_settings": "get_pr_health_digest_settings(team_id='jR2kmLs')",
                            "update_pr_health_digest_settings": "update_pr_health_digest_settings(team_id='jR2kmLs', digest_enabled=true, timezone='America/New_York', email_addresses=['eng-leads@acme.com'])",
                            "get_coding_assistant_billing_settings": "get_coding_assistant_billing_settings(team_id='jR2kmLs')",
                            "get_attribution_identity_policy": "get_attribution_identity_policy(team_id='jR2kmLs')",
                            "update_attribution_identity_policy": "update_attribution_identity_policy(team_id='jR2kmLs', policy='ALLOW_SELF_ASSERTED_UNVERIFIED')",
                            "list_verified_domains": "list_verified_domains(team_id='jR2kmLs')",
                            "add_verified_domain": "add_verified_domain(team_id='jR2kmLs', domain='acme.com')",
                            "remove_verified_domain": "remove_verified_domain(team_id='jR2kmLs', domain='acme.com')",
                            "list_cowork_org_links": "list_cowork_org_links()",
                            "link_cowork_org": "link_cowork_org(claude_org_uuid='0f8e1a2b-3c4d-4e5f-8a9b-0c1d2e3f4a5b', dry_run=true)",
                            "unlink_cowork_org": "unlink_cowork_org(link_id='aB3dE5f', dry_run=true)",
                        },
                    },
                )

        except ToolError as e:
            logger.error(f"Tool error in manage_customers: {e}")
            # Re-raise ToolError to be handled by standardized_tool_execution
            raise e
        except ReveniumAPIError as e:
            logger.error(f"Revenium API error in manage_customers: {e}")
            # Re-raise ReveniumAPIError to be handled by standardized_tool_execution
            raise e
        except Exception as e:
            logger.error(f"Unexpected error in manage_customers: {e}")
            return self.format_error_response(e, "manage_customers")

    def _format_capabilities_response(
        self, capabilities: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Format capabilities response."""
        result_text = "# **Customer Management Capabilities**\n\n"

        # CRITICAL: Parameter Organization (prevents agent confusion)
        result_text += "## **🔧 Parameter Organization** \n\n"
        result_text += "**Creation fields** must be nested in `resource_data` container:\n"
        result_text += "```json\n"
        result_text += '{"action": "create", "resource_type": "organizations", "resource_data": {"name": "Company Name"}}\n'
        result_text += "```\n\n"
        result_text += f"{UNKNOWN_FIELDS_NOTE} A dry run and validate refuse it the same way.\n\n"
        result_text += "**Top-level parameters** for tool behavior:\n"
        result_text += "- `action` - What operation to perform (default: get_capabilities)\n"
        result_text += "- `resource_type` - Type of customer resource (users, organizations, subscribers, teams)\n"
        result_text += "- `resource_id` - For get/update/delete operations\n"
        result_text += "- `auto_generate` - Enable smart defaults (default: true)\n"
        result_text += "- `dry_run` - Preview without creating (optional)\n"
        result_text += "- `page`, `size` - For list operations\n"
        result_text += f"- `filters` - {CUSTOMER_FILTERS_DESCRIPTION}\n\n"

        result_text += "## **Resource Types**\n"
        for resource_type in capabilities.get("resource_types", []):
            result_text += f"- `{resource_type}`\n"

        # Add role information with resource-specific restrictions
        if capabilities.get("user_roles"):
            result_text += "\n## **Roles by Resource Type** (VERIFIED API CAPABILITIES)\n"
            result_text += "### Users\n"
            for role in capabilities.get("user_roles", []):
                if role == "ROLE_TENANT_ADMIN":
                    result_text += (
                        f"- `{role}` (administrator with full access to the whole "
                        "organization; grant only when the customer explicitly asks "
                        "for an administrator)\n"
                    )
                else:
                    result_text += f"- `{role}`\n"
            result_text += "### Subscribers\n"
            for role in SUBSCRIBER_ROLES:
                result_text += f"- `{role}` ({SUBSCRIBER_ROLE_NOTE})\n"

        # Add organization types if available (VERIFIED API CAPABILITIES)
        if capabilities.get("organization_types"):
            result_text += "\n## **Organization Types** (VERIFIED API CAPABILITIES)\n"
            for org_type in capabilities.get("organization_types", []):
                result_text += f"- `{org_type}`\n"

        result_text += "\n## **Field Requirements by Resource Type**\n"

        schemas = capabilities.get("schemas", {})
        for resource_type in capabilities.get("resource_types", []):
            schema = schemas.get(resource_type, {})
            if schema:
                if resource_type == "organizations":
                    result_text += f"### {resource_type.title()} (the names of customeres or internal business units)\n"
                elif resource_type == "teams":
                    result_text += f"### {resource_type.title()} (a concept for a group of users within a Revenium tenant)\n  Note: non-enterprise accounts (the majority, can have only a single team)\n"
                else:
                    result_text += f"### {resource_type.title()}\n"
                result_text += "**Required Fields**:\n"
                conditions = schema.get("required_field_conditions", {})
                for field in schema.get("required", []):
                    condition = f" ({conditions[field]})" if field in conditions else ""
                    result_text += f"- `{field}`{condition}\n"
                result_text += "**Optional Fields**:\n"
                for field in schema.get("optional", []):
                    result_text += f"- `{field}`\n"
                result_text += "\n"

        result_text += "## **Team Internal-Marketplace Settings**\n"
        result_text += "Which Claude Code plugin marketplaces a team treats as internal (company-owned).\n\n"
        result_text += "- `get_marketplace_settings(team_id='jR2kmLs')` - read the current `internalMarketplaceNames` list\n"
        result_text += "- `update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'], operation='add')` - `add` (default) merges into the current list, `remove` subtracts, `replace` overwrites\n"
        result_text += f"- **Side effect**: {MARKETPLACE_RECLASSIFICATION_NOTE}\n"
        result_text += "- Updates require team-management permissions on the target team\n"
        result_text += f"- **Limitation**: {MARKETPLACE_CONCURRENCY_NOTE}\n\n"

        result_text += "## **Team PR-Health Settings**\n"
        result_text += "The team PR-health settings: the aging/rotting inactivity thresholds, the cutoff date and excluded repositories that narrow which pull requests the report counts, the automation patterns that put matching pull requests in the automation bucket, and the assisted-only default view for pricing and listing AI-assisted pull requests.\n\n"
        result_text += "- `get_pr_health_settings(team_id='jR2kmLs')` - read the effective `agingDays` / `rottingDays` plus `assistedOnly`, `automationPatterns`, `builtInAutomationPatterns`, `cutoffDate`, `cutoffDateIsDefault`, `defaultCountsSince`, `defaultCutoffDate` and `excludedRepos`\n"
        result_text += "- `update_pr_health_settings(team_id='jR2kmLs', aging_days=14, rotting_days=30)` - name one threshold and the other is read-merged from the current settings\n"
        result_text += "- `update_pr_health_settings(team_id='jR2kmLs', excluded_repos=['acme/legacy-app'], cutoff_date='2025-03-01')` - also accepts `automation_patterns` and `assisted_only`\n"
        result_text += f"- **Omitted fields**: {PR_HEALTH_OMITTED_FIELDS_NOTE}\n"
        result_text += f"- **Semantics**: {PR_HEALTH_SEMANTICS_NOTE}\n"
        result_text += f"- **Fields**: {PR_HEALTH_FIELDS_NOTE}\n"
        result_text += f"- **Bounds**: {PR_HEALTH_MIN_THRESHOLD_DAYS}-{PR_HEALTH_MAX_THRESHOLD_DAYS} days each, with `aging_days` lower than `rotting_days`\n"
        result_text += f"- **Why both fields are sent**: {PR_HEALTH_FULL_REPLACEMENT_NOTE}\n"
        result_text += "- Updates require team-management permissions on the target team\n"
        result_text += f"- **Limitation**: {PR_HEALTH_CONCURRENCY_NOTE}\n"
        result_text += f"- **Downstream**: {PR_HEALTH_REPORT_NOTE}\n\n"
        result_text += "## **Team PR-Health Digest**\n"
        result_text += "The team's weekly PR-health digest and weekday rotting alert: whether each is on, when it goes out and the Slack channels and email addresses it goes to.\n\n"
        result_text += "- `get_pr_health_digest_settings(team_id='jR2kmLs')` - read the switches, schedule, destinations, `nextSendAt` / `nextAlertAt` and the last send's outcome\n"
        result_text += "- `update_pr_health_digest_settings(team_id='jR2kmLs', digest_enabled=true, timezone='America/New_York', email_addresses=['eng-leads@acme.com'])` - also accepts `rotting_alert_enabled`, `day_of_week`, `hour_of_day` and `slack_configuration_ids`\n"
        result_text += f"- **Partial update**: {PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE}\n"
        result_text += f"- **Fields**: {PR_HEALTH_DIGEST_FIELDS_NOTE}\n"
        result_text += f"- **Rotting alert**: {PR_HEALTH_DIGEST_ALERT_NOTE}\n"
        result_text += f"- **Not available**: {PR_HEALTH_DIGEST_NOT_ADOPTED_NOTE}\n\n"
        result_text += "## **Team Coding-Assistant Billing Settings**\n"
        result_text += "Which coding assistants the team pays for at real API rates, and which pricing modes someone has confirmed.\n\n"
        result_text += "- `get_coding_assistant_billing_settings(team_id='jR2kmLs')` - read `apiRateProviders`, `spendSources` (when the platform returns it), `confirmedProviders`, `needsReview`, `classificationSource`, `confidence` and `persistence`\n"
        result_text += f"- **Semantics**: {CODING_ASSISTANT_BILLING_SEMANTICS_NOTE}\n"
        result_text += f"- **Confirmation**: {CODING_ASSISTANT_CONFIRMATION_NOTE}\n"
        result_text += f"- **Read-only**: {CODING_ASSISTANT_BILLING_READ_ONLY_NOTE}\n\n"
        result_text += "## **Team Attribution Identity Policy**\n"
        result_text += "Whether coding-assistant identity assertions from unverified email domains are honoured.\n\n"
        result_text += "- `get_attribution_identity_policy(team_id='jR2kmLs')` - read the **effective** policy in force\n"
        result_text += "- `update_attribution_identity_policy(team_id='jR2kmLs', policy='ALLOW_SELF_ASSERTED_UNVERIFIED')` - set it explicitly\n"
        result_text += f"- **Known values**: {', '.join(ATTRIBUTION_POLICY_KNOWN_VALUES)} - {ATTRIBUTION_POLICY_VERBATIM_NOTE}\n"
        result_text += f"- **Effective vs configured**: {ATTRIBUTION_POLICY_EFFECTIVE_NOTE}\n"
        result_text += f"- **Permissions**: {ATTRIBUTION_POLICY_PRIVILEGE_NOTE}\n\n"

        result_text += "## **Team Verified Domains**\n"
        result_text += "The email domains the strict attribution policy is checked against.\n\n"
        result_text += "- `list_verified_domains(team_id='jR2kmLs')` - every recorded `domain` with its `source` and `joinPolicy`\n"
        result_text += "- `add_verified_domain(team_id='jR2kmLs', domain='acme.com')` - add ONE domain\n"
        result_text += "- `remove_verified_domain(team_id='jR2kmLs', domain='acme.com')` - remove ONE domain\n"
        result_text += f"- **Not a list replacement**: {VERIFIED_DOMAIN_ADD_SEMANTICS_NOTE}\n"
        result_text += f"- **Fixed fields**: {VERIFIED_DOMAIN_FIXED_FIELDS_NOTE}\n"
        result_text += f"- **Permissions (list/remove)**: {VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE}\n"
        result_text += f"- **Permissions (add)**: {VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE}\n"
        result_text += f"- **Together**: {ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE}\n\n"

        result_text += "## **Team Claude Organization Links (Cowork)**\n"
        result_text += "The Claude organizations whose Cowork activity routes to the team.\n\n"
        result_text += "- `list_cowork_org_links()` - every organization the team knows, with its `state` and, when linked, its link id and the name shown in Cowork in place of Revenium, if one is set\n"
        result_text += "- `link_cowork_org(claude_org_uuid='0f8e1a2b-3c4d-4e5f-8a9b-0c1d2e3f4a5b')` or `link_cowork_org(credential_id='cred_123')` - link ONE organization\n"
        result_text += "- `unlink_cowork_org(link_id='aB3dE5f')` - remove ONE link\n"
        result_text += "- **Preview**: with `dry_run=true` both writes only show what would change; no write is sent\n"
        result_text += f"- **States**: {COWORK_ORG_LINK_STATES_NOTE}\n"
        result_text += f"- **Link modes**: {COWORK_ORG_LINK_MODES_NOTE}\n"
        result_text += f"- **Link**: {COWORK_ORG_LINK_EFFECT_NOTE}\n"
        result_text += f"- **Unlink**: {COWORK_ORG_UNLINK_EFFECT_NOTE}\n"
        result_text += f"- **Before unlinking**: {COWORK_ORG_UNLINK_PREVIEW_NOTE}\n"
        result_text += f"- **Team**: {COWORK_ORG_TEAM_SCOPE_NOTE}\n"
        result_text += f"- **Availability**: {COWORK_ORG_FEATURE_GATE_NOTE}\n\n"

        result_text += "## **Departments**\n"
        result_text += "Resolve a department name to the id the `DEPARTMENT` filter dimension expects, and detach people from departments.\n\n"
        result_text += "- `list_departments()` - every active department for the caller's team/organization\n"
        result_text += "- `list_departments(team_id='jR2kmLs')` - restrict the listing to one team\n"
        result_text += "- Each department reports `name`, `id`, `parentId`, `path` (materialized ancestor-id path, e.g. `/12/40/173/`) and `source`\n"
        result_text += f"- **Types**: {DEPARTMENT_ID_STRING_NOTE}\n"
        result_text += "- `search_directory_people(query='ada')` - find people by the start of their email or name, with their department\n"
        result_text += f"- **Search**: {DIRECTORY_SEARCH_MATCH_NOTE} {DIRECTORY_SEARCH_QUERY_NOTE}\n"
        result_text += f"- **Search access**: {DIRECTORY_SEARCH_ACCESS_NOTE}\n"
        result_text += "- `delete_department_person(person_id=97)` or `delete_department_person(email='ash@acme.com')` - delete one directory person\n"
        result_text += "- `clear_department_assignment(email='ash@acme.com')` - end one person's primary assignment, keeping the person\n"
        result_text += "- **Preview**: with `dry_run=true` both removals only show what would change; no request is sent\n"
        result_text += f"- **Delete**: {DEPARTMENT_PERSON_DELETE_NOTE}\n"
        result_text += f"- **Clear**: {DEPARTMENT_ASSIGNMENT_CLEAR_NOTE}\n"
        result_text += f"- **Budgets**: {DEPARTMENT_REMOVAL_BUDGET_NOTE}\n"
        result_text += "- `name_department_admin(department_id=173, email='ash@acme.com')` - name ONE person an admin of a department\n"
        result_text += "- `remove_department_admin(department_id=173, person_id=97)` or `remove_department_admin(department_id=173, email='ash@acme.com')` - remove ONE admin\n"
        result_text += f"- **Admin access**: {DEPARTMENT_ADMIN_VISIBILITY_NOTE}\n"
        result_text += f"- **Before naming or removing**: {DEPARTMENT_ADMIN_PREVIEW_NOTE}\n"
        result_text += f"- **Name**: {DEPARTMENT_ADMIN_NAME_EFFECT_NOTE}\n"
        result_text += f"- **Remove**: {DEPARTMENT_ADMIN_REMOVE_EFFECT_NOTE}\n"
        result_text += f"- **Ids**: {DEPARTMENT_ADMIN_ID_NOTE}\n"
        result_text += "- Departments are created, renamed and deleted in the Revenium UI; this tool cannot change the departments themselves\n"
        result_text += f"- **CSV import**: {DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE}\n"
        result_text += f"- **Departures and tree import**: {DEPARTMENT_DEPARTURES_EXCLUSION_NOTE}\n"
        result_text += f"- **Renamed**: {DEPARTMENT_ACTION_ALIASES_NOTE}\n\n"

        result_text += "## **Business Rules**\n"
        for rule in capabilities.get("business_rules", []):
            result_text += f"- {rule}\n"

        result_text += "\n## **Next Steps**\n"
        result_text += "1. Use `get_roles()` to see detailed user role information\n"
        result_text += "2. Use `get_examples(resource_type='...')` to see working templates\n"
        result_text += (
            "3. Use `validate(resource_type='...', ...data={...})` to test configurations\n"
        )
        result_text += "4. Use `create(resource_type='...', ...data={...})` to create resources\n"

        return [TextContent(type="text", text=result_text)]

    def _format_examples_response(
        self, examples: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Format examples response."""
        result_text = "# **Customer Management Examples**\n\n"

        if "error" in examples:
            # Handle error case by raising proper exception instead of string formatting
            available_types = examples.get("available_types", [])
            raise create_structured_validation_error(
                message=examples["error"],
                field="examples",
                value=examples.get("type", "unknown"),
                suggestions=[
                    (
                        f"Available types: {', '.join(available_types)}"
                        if available_types
                        else "Check input parameters"
                    ),
                    "Use get_examples() to see all available example types",
                    "Verify the example type is supported for customer management",
                    "Check the spelling of the example type parameter",
                ],
                examples={
                    "available_types": available_types,
                    "usage": "get_examples(example_type='basic')",
                    "common_types": ["basic", "advanced", "validation"],
                },
            )

        for i, example in enumerate(examples.get("examples", []), 1):
            result_text += f"## **Example {i}: {example['name']}**\n\n"
            result_text += f"**Description**: {example['description']}\n\n"

            if example.get("note"):
                result_text += f"**⚠️ Important**: {example['note']}\n\n"

            result_text += "**Template**:\n```json\n"
            result_text += json.dumps(example["template"], indent=2)
            result_text += "\n```\n\n"

        result_text += "## **Usage**\n"
        result_text += "Copy any template above and modify it for your needs, then use the appropriate create action.\n"

        return [TextContent(type="text", text=result_text)]

    def _format_validation_response(
        self, validation_result: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Format validation response."""
        result_text = "# **Customer Validation Results**\n\n"

        if validation_result["valid"]:
            result_text += "✅ **Validation Successful**\n\n"
            result_text += "Your customer configuration is valid and ready for creation!\n\n"
        else:
            # Handle validation failure by raising proper exception instead of string formatting
            errors = validation_result.get("errors", [])
            if errors:
                first_error = errors[0]
                raise create_structured_validation_error(
                    message=first_error.get("error", "Validation failed"),
                    field=first_error.get("field", "unknown"),
                    value=first_error.get("value", "validation_error"),
                    suggestions=[
                        first_error.get("suggestion", "Check input parameters"),
                        "Verify all required fields are provided",
                        "Check data types and formats",
                        "Ensure resource type and data compatibility",
                    ],
                    examples={
                        "common_issues": [
                            "Missing required fields",
                            "Invalid data format",
                            "Type mismatch",
                        ],
                        "validation_tips": [
                            "Check field requirements",
                            "Verify data types",
                            "Ensure proper formatting",
                        ],
                        "retry_guidance": "Fix the identified issues and retry the operation",
                        "billing_safety": "🔒 BILLING SAFETY: Validation prevents customer data corruption that could affect billing",
                    },
                )
            else:
                raise create_structured_validation_error(
                    message="Validation failed",
                    field="validation",
                    value="validation_failed",
                    suggestions=[
                        "Check input parameters for correct format and values",
                        "Ensure all required fields are provided",
                        "Verify resource type and data compatibility",
                        "Use get_capabilities() to see validation requirements",
                    ],
                    examples={
                        "common_issues": [
                            "Missing required fields",
                            "Invalid data format",
                            "Unsupported resource type",
                        ],
                        "validation_tips": [
                            "Check field types",
                            "Verify required vs optional fields",
                            "Ensure data consistency",
                        ],
                        "retry_guidance": "Fix the identified issues and try the validation again",
                        "billing_safety": "🔒 BILLING SAFETY: Validation ensures customer data integrity for billing operations",
                    },
                )

        if validation_result.get("warnings"):
            result_text += "⚠️ **Warnings**:\n"
            for warning in validation_result["warnings"]:
                result_text += f"- {warning}\n"
            result_text += "\n"

        if validation_result.get("suggestions"):
            result_text += "**Suggestions**:\n"
            for suggestion in validation_result["suggestions"]:
                if isinstance(suggestion, dict):
                    result_text += (
                        f"- **{suggestion.get('type', 'info')}**: {suggestion.get('message', '')}\n"
                    )
                    if suggestion.get("next_steps"):
                        for step in suggestion["next_steps"]:
                            result_text += f"  - {step}\n"
                else:
                    result_text += f"- {suggestion}\n"
            result_text += "\n"

        result_text += f"**Dry Run**: {validation_result.get('dry_run', True)}\n"

        return [TextContent(type="text", text=result_text)]

    def _format_roles_response(
        self, roles: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Format roles response."""
        result_text = "# 👤 **Roles by Resource Type**\n\n"

        if roles.get("important_note"):
            result_text += f"## **⚠️ IMPORTANT**\n{roles['important_note']}\n\n"

        roles_by_type = roles.get("roles_by_resource_type", {})

        for resource_type, type_info in roles_by_type.items():
            result_text += f"## **{resource_type.title()} Roles**\n"

            result_text += "### Available Roles\n"
            for role in type_info.get("available_roles", []):
                result_text += f"#### `{role['name']}`\n"
                result_text += f"**Description**: {role['description']}\n\n"
                result_text += "**Permissions**:\n"
                for permission in role.get("permissions", []):
                    result_text += f"- {permission}\n"
                result_text += f"\n**Usage**: {role['usage']}\n\n"

            result_text += "### Requirements\n"
            for requirement in type_info.get("role_requirements", []):
                result_text += f"- {requirement}\n"
            result_text += "\n"

        result_text += "## **Examples by Resource Type**\n"
        for example_name, example_data in roles.get("examples", {}).items():
            result_text += f"### {example_name.replace('_', ' ').title()}\n"
            result_text += f"**Resource Type**: `{example_data['resource_type']}`\n"
            result_text += f"**Roles**: `{example_data['roles']}`\n"
            result_text += f"**Use Case**: {example_data['use_case']}\n\n"

        result_text += "## **Usage Examples**\n"
        result_text += "### User Creation (with roles)\n"
        result_text += "```json\n"
        result_text += "{\n"
        result_text += '  "email": "user@example.com",\n'
        result_text += '  "firstName": "John",\n'
        result_text += '  "lastName": "Doe",\n'
        result_text += '  "roles": ["ROLE_API_CONSUMER"]\n'
        result_text += "}\n"
        result_text += "```\n\n"

        result_text += "### Subscriber Creation\n"
        result_text += "```json\n"
        result_text += "{\n"
        result_text += '  "email": "subscriber@example.com",\n'
        result_text += '  "firstName": "Jane",\n'
        result_text += '  "lastName": "Doe",\n'
        result_text += '  "organizationIds": ["org_id_123"],  // First use list action to get valid org ID\n'
        result_text += '  "roles": ["ROLE_API_CONSUMER"]\n'
        result_text += "}\n"
        result_text += "```\n\n"

        result_text += "## **Next Steps**\n"
        result_text += "1. Choose appropriate roles based on user access needs\n"
        result_text += (
            "2. Use `get_examples(resource_type='users')` to see complete user templates\n"
        )
        result_text += "3. Use `validate(resource_type='users', user_data={...})` to test user configurations\n"
        result_text += (
            "4. Use `create(resource_type='users', user_data={...})` to create users with roles\n"
        )

        return [TextContent(type="text", text=result_text)]

    async def _handle_get_agent_summary(
        self,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle getting agent summary for customer management."""
        logger.info("Getting agent summary for customer management")
        self.formatter.start_timing()

        # Define key capabilities
        key_capabilities = [
            "Manage multiple customer resource types (users, subscribers, organizations, teams)",
            "Hierarchies through parentId: organizations nest under organizations and teams under teams",
            "Customer analytics",
            "Cross-resource validation and business rule enforcement",
            "Bulk customer operations and data management",
            "Integration with subscriptions, products, and alerts",
        ]

        # Define common use cases with examples
        common_use_cases = [
            {
                "title": "List Users",
                "description": "View all user accounts with pagination",
                "example": "list(resource_type='users', page=0, size=10)",
            },
            {
                "title": "Create Organization",
                "description": "Set up a new customer organization",
                "example": "create(resource_type='organizations', organization_data={'name': 'Acme Corp', 'externalId': 'acme-001'})",
            },
            {
                "title": "Manage Teams",
                "description": "Create and manage teams",
                "example": "create(resource_type='teams', team_data={'name': 'Dev Team'})",
            },
            {
                "title": "Look Up a Person by Email",
                "description": "Resolve an email to a subscriber/user, then filter costs by the returned subscriber to answer 'what did joao@acme.com spend'",
                "example": "lookup_subscriber(email='joao@acme.com')",
            },
            {
                "title": "Mark a Plugin Marketplace as Internal",
                "description": "Add a Claude Code plugin marketplace to a team's internal list so its skills classify as ORGANIZATION instead of THIRD_PARTY",
                "example": "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'], operation='add')",
            },
            {
                "title": "Tune the PR-Health Thresholds",
                "description": "Change how many days of inactivity make an open pull request aging or rotting for a team, reshaping every figure in the PR-health report",
                "example": "update_pr_health_settings(team_id='jR2kmLs', aging_days=14, rotting_days=30)",
            },
            {
                "title": "Exclude a Repository from PR Health",
                "description": "Leave repositories out of every PR-health figure for a team; the list replaces the stored one, and the thresholds and other settings stay as they are",
                "example": "update_pr_health_settings(team_id='jR2kmLs', excluded_repos=['acme/legacy-app'])",
            },
            {
                "title": "Send the PR-Health Digest to the Team Leads",
                "description": "Switch on the weekly PR-health digest and say where and when it goes; only the fields named change",
                "example": "update_pr_health_digest_settings(team_id='jR2kmLs', digest_enabled=true, timezone='America/New_York', email_addresses=['eng-leads@acme.com'])",
            },
            {
                "title": "See How the Team Pays for Each Coding Assistant",
                "description": "Read which coding assistants count as real spend at API rates and which pricing modes are still unconfirmed",
                "example": "get_coding_assistant_billing_settings(team_id='jR2kmLs')",
            },
            {
                "title": "Loosen the Attribution Identity Policy",
                "description": "Accept coding-assistant identity assertions from unverified domains, instead of only from the team's verified-domain list",
                "example": "update_attribution_identity_policy(team_id='jR2kmLs', policy='ALLOW_SELF_ASSERTED_UNVERIFIED')",
            },
            {
                "title": "See Which Domains the Strict Policy Accepts",
                "description": "List the team's verified domains - under VERIFIED_DOMAIN_ONLY these are the only domains whose identity assertions are honoured",
                "example": "list_verified_domains(team_id='jR2kmLs')",
            },
            {
                "title": "See Which Claude Organizations Route Cowork Activity to the Team",
                "description": "List every Claude organization the team knows and whether its Cowork activity routes to this team",
                "example": "list_cowork_org_links()",
            },
            {
                "title": "Customer Analytics",
                "description": "Count one page of customers and the teams, organizations or parents they reference",
                "example": "analyze(resource_type='users', filters={'query': 'acme'})",
            },
            {
                "title": "Update Customer Data",
                "description": "Modify customer information and settings",
                "example": "update(resource_type='users', user_id='user_123', user_data={'lastName': 'Doe'})",
            },
        ]

        # Define quick start steps
        quick_start_steps = [
            "Call get_capabilities() to understand customer resource types and field requirements",
            "Use get_roles() to discover available user roles for proper user creation",
            "Use get_examples(resource_type='...') to see working customer templates",
            "Validate configurations with validate(resource_type='...', ...data={...}, dry_run=True)",
            "Create customers with create(resource_type='...', ...data={...})",
            "Analyze customer data with analyze(resource_type='...')",
            "Manage hierarchies through organizations and teams",
        ]

        # Define next actions
        next_actions = [
            "Try: get_capabilities() - See all customer resource types and field requirements",
            "Try: get_roles() - Discover available user roles to avoid trial-and-error",
            "Try: get_examples(resource_type='users') - Get working user templates",
            "Try: list(resource_type='organizations', page=0, size=5) - View existing organizations",
            "Try: analyze(resource_type='users') - Get customer analytics",
        ]

        return self.formatter.format_agent_summary_response(
            description="Comprehensive customer lifecycle management for the Revenium platform including users, subscribers, organizations, and teams with hierarchical structures and analytics",
            key_capabilities=key_capabilities,
            common_use_cases=common_use_cases,
            quick_start_steps=quick_start_steps,
            next_actions=next_actions,
        )

    # Metadata Provider Implementation
    async def _get_tool_capabilities(self) -> List[ToolCapability]:
        """Get customer tool capabilities."""
        return [
            ToolCapability(
                name="Multi-Resource Customer Management",
                description="Manage users, subscribers, organizations, and teams",
                parameters={
                    "resource_type": "str (users, subscribers, organizations, teams)",
                    "list": {
                        "page": "int",
                        "size": "int",
                        "filters": f"dict. {CUSTOMER_FILTERS_DESCRIPTION}",
                    },
                    "get": {
                        "user_id": "str",
                        "subscriber_id": "str",
                        "organization_id": "str",
                        "team_id": "str",
                    },
                    "create": {
                        "user_data": "dict",
                        "subscriber_data": "dict",
                        "organization_data": "dict",
                        "team_data": "dict",
                    },
                    "update": {"resource_id": "str", "resource_data": "dict"},
                    "delete": {"resource_id": "str"},
                },
                examples=[
                    "list(resource_type='users', page=0, size=10)",
                    "get(resource_type='organizations', organization_id='org_123')",
                    "create(resource_type='users', user_data={'email': 'user@example.com', 'firstName': 'John', 'lastName': 'Doe'})",
                ],
                limitations=[
                    "Requires valid API authentication",
                    "Some operations depend on the caller's role",
                    "Deletion may affect related resources",
                ],
            ),
            ToolCapability(
                name="Lookup by Email",
                description=(
                    "Resolve a person to their user or subscriber record by exact email match. "
                    "Common workflow: resolve the email first with lookup_subscriber, then filter "
                    "costs by the returned subscriber id/organization (e.g., business_analytics or "
                    "manage_metering) to answer 'what did joao@acme.com spend'."
                ),
                parameters={
                    "lookup_user": {"email": "str (required)"},
                    "lookup_subscriber": {"email": "str (required)"},
                },
                examples=[
                    "lookup_subscriber(email='joao@acme.com')",
                    "lookup_user(email='admin@acme.com')",
                ],
                limitations=[
                    "email must be a valid email address (validated before the API call)",
                    "Exact match only — no partial/fuzzy matching; use list to browse",
                    "Unknown email returns a structured not-found naming the email",
                ],
            ),
            ToolCapability(
                name="Team Internal-Marketplace Settings",
                description=(
                    "Read and change which Claude Code plugin marketplaces a team treats as "
                    "internal (company-owned). Plugin-sourced skills from those marketplaces "
                    "classify as ORGANIZATION rather than THIRD_PARTY, so the update action "
                    "re-classifies existing skill usage records to match the new list."
                ),
                parameters={
                    "get_marketplace_settings": {"team_id": "str (required)"},
                    "update_marketplace_settings": {
                        "team_id": "str (required)",
                        "marketplace_names": "list[str] (required)",
                        "operation": "str (add | remove | replace, default add)",
                    },
                },
                examples=[
                    "get_marketplace_settings(team_id='jR2kmLs')",
                    "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['acme-internal'], operation='add')",
                    "update_marketplace_settings(team_id='jR2kmLs', marketplace_names=['old-marketplace'], operation='remove')",
                ],
                limitations=[
                    "Updates require team-management permissions on the target team",
                    "The upstream PUT is a full replacement, so add/remove read the current list and send the merged result",
                    "operation='replace' overwrites the whole list — omitted names lose their ORGANIZATION classification",
                    MARKETPLACE_CONCURRENCY_NOTE,
                    "When the stored list comes back different from the list sent, the response carries divergence_warning naming what the interleaved write changed",
                ],
            ),
            ToolCapability(
                name="Team PR-Health Settings",
                description=(
                    "Read and change the team's PR-health settings: the agingDays and "
                    "rottingDays thresholds (how many days of INACTIVITY, not age, make an "
                    "open pull request aging or rotting), the cutoffDate, the excludedRepos, "
                    "the custom automationPatterns and the assistedOnly default view for AI-assisted pull requests; reads also "
                    "echo builtInAutomationPatterns, cutoffDateIsDefault, defaultCountsSince and defaultCutoffDate. "
                    "The thresholds, cutoffDate and excludedRepos reshape the PR-health report, which is read "
                    "with get_business_analytics get_pr_health."
                ),
                parameters={
                    "get_pr_health_settings": {"team_id": "str (required)"},
                    "update_pr_health_settings": {
                        "team_id": "str (required)",
                        "aging_days": f"int ({PR_HEALTH_MIN_THRESHOLD_DAYS}-{PR_HEALTH_MAX_THRESHOLD_DAYS}, optional; read-merged when omitted)",
                        "rotting_days": f"int ({PR_HEALTH_MIN_THRESHOLD_DAYS}-{PR_HEALTH_MAX_THRESHOLD_DAYS}, optional; read-merged when omitted)",
                        **{spec.snake: spec.description for spec in PR_HEALTH_OPTIONAL_FIELDS},
                    },
                },
                examples=[
                    "get_pr_health_settings(team_id='jR2kmLs')",
                    "update_pr_health_settings(team_id='jR2kmLs', aging_days=14, rotting_days=30)",
                    "update_pr_health_settings(team_id='jR2kmLs', rotting_days=21)",
                    "update_pr_health_settings(team_id='jR2kmLs', excluded_repos=['acme/legacy-app'])",
                    "update_pr_health_settings(team_id='jR2kmLs', cutoff_date='2025-03-01', assisted_only=true)",
                ],
                limitations=[
                    "Updates require team-management permissions on the target team",
                    "At least one of aging_days, rotting_days, assisted_only, automation_patterns, cutoff_date or excluded_repos is required",
                    f"Both thresholds are bounded to {PR_HEALTH_MIN_THRESHOLD_DAYS}-{PR_HEALTH_MAX_THRESHOLD_DAYS} days and aging_days must be lower than rotting_days",
                    PR_HEALTH_OMITTED_FIELDS_NOTE,
                    "builtInAutomationPatterns, cutoffDateIsDefault, defaultCountsSince and defaultCutoffDate are read-only here; clearing the team's cutoff date is not exposed (without one, counts start at defaultCountsSince)",
                    PR_HEALTH_FULL_REPLACEMENT_NOTE,
                    PR_HEALTH_CONCURRENCY_NOTE,
                    "When a stored threshold or optional setting comes back different from the value sent, the response carries divergence_warning naming the fields the interleaved write changed, with the sent and stored values in divergence_detail (excludedRepos is compared ignoring order and case, as the platform sorts and matches it case-insensitively)",
                    PR_HEALTH_SEMANTICS_NOTE,
                ],
            ),
            ToolCapability(
                name="Team PR-Health Digest",
                description=(
                    "Read and change the team's weekly PR-health digest and weekday rotting "
                    "alert: the two switches, the day, hour and timezone they go out at, and "
                    "the Slack channel connections and email addresses they go to. Reads also "
                    "echo slackChannels, rottingDays, nextSendAt, nextAlertAt and the last "
                    "send's outcome."
                ),
                parameters={
                    "get_pr_health_digest_settings": {"team_id": "str (required)"},
                    "update_pr_health_digest_settings": {
                        "team_id": "str (required)",
                        **{field.snake: field.description for field in PR_HEALTH_DIGEST_FIELDS},
                    },
                },
                examples=[
                    "get_pr_health_digest_settings(team_id='jR2kmLs')",
                    "update_pr_health_digest_settings(team_id='jR2kmLs', digest_enabled=true, timezone='America/New_York', email_addresses=['eng-leads@acme.com'])",
                    "update_pr_health_digest_settings(team_id='jR2kmLs', day_of_week='FRIDAY', hour_of_day=16)",
                    "update_pr_health_digest_settings(team_id='jR2kmLs', email_addresses=[])",
                ],
                limitations=[
                    "At least one digest field is required for an update",
                    PR_HEALTH_DIGEST_PARTIAL_UPDATE_NOTE,
                    PR_HEALTH_DIGEST_ALERT_NOTE,
                    PR_HEALTH_DIGEST_NOT_ADOPTED_NOTE,
                ],
            ),
            ToolCapability(
                name="Team Coding-Assistant Billing Settings",
                description=(
                    "Read which coding assistants the team pays for at real API rates "
                    "(apiRateProviders), which pricing modes someone has confirmed "
                    "(confirmedProviders) and whether any still need review."
                ),
                parameters={
                    "get_coding_assistant_billing_settings": {"team_id": "str (required)"},
                },
                examples=["get_coding_assistant_billing_settings(team_id='jR2kmLs')"],
                limitations=[
                    CODING_ASSISTANT_BILLING_READ_ONLY_NOTE,
                    "The deprecated enabled, defaultProviders and allowUserOverride fields are not rendered",
                ],
            ),
            ToolCapability(
                name="Team Attribution Identity Policy",
                description=(
                    "Read and set the rule that decides whether a coding assistant's "
                    "identity assertion is honoured when it comes from an email domain "
                    "nobody has verified. The read reports the EFFECTIVE policy: the "
                    "platform substitutes the strict VERIFIED_DOMAIN_ONLY when the team "
                    "has never stored a choice, so a strict answer can mean 'nobody "
                    "decided' rather than 'somebody chose strict'."
                ),
                parameters={
                    "get_attribution_identity_policy": {"team_id": "str (required)"},
                    "update_attribution_identity_policy": {
                        "team_id": "str (required)",
                        "policy": (
                            "str (required - sent verbatim; known values "
                            + ", ".join(ATTRIBUTION_POLICY_KNOWN_VALUES)
                            + ")"
                        ),
                    },
                },
                examples=[
                    "get_attribution_identity_policy(team_id='jR2kmLs')",
                    "update_attribution_identity_policy(team_id='jR2kmLs', policy='ALLOW_SELF_ASSERTED_UNVERIFIED')",
                    "update_attribution_identity_policy(team_id='jR2kmLs', policy='VERIFIED_DOMAIN_ONLY')",
                ],
                limitations=[
                    ATTRIBUTION_POLICY_PRIVILEGE_NOTE,
                    ATTRIBUTION_POLICY_EFFECTIVE_NOTE,
                    ATTRIBUTION_POLICY_VERBATIM_NOTE,
                    ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE,
                ],
            ),
            ToolCapability(
                name="Team Verified Domains",
                description=(
                    "List, add and remove the email domains the attribution identity "
                    "policy is checked against. The add is a platform-operations action "
                    "rather than a customer one, because the platform does not verify "
                    "ownership: an unverified add could claim any unclaimed business "
                    "domain and route its future signups."
                ),
                parameters={
                    "list_verified_domains": {"team_id": "str (required)"},
                    "add_verified_domain": {
                        "team_id": "str (required)",
                        "domain": "str (required - one bare email domain, e.g. 'acme.com')",
                    },
                    "remove_verified_domain": {
                        "team_id": "str (required)",
                        "domain": "str (required - one bare email domain)",
                    },
                },
                examples=[
                    "list_verified_domains(team_id='jR2kmLs')",
                    "add_verified_domain(team_id='jR2kmLs', domain='acme.com')",
                    "remove_verified_domain(team_id='jR2kmLs', domain='acme.com')",
                ],
                limitations=[
                    VERIFIED_DOMAIN_ADD_PLATFORM_ADMIN_NOTE,
                    VERIFIED_DOMAIN_TENANT_PRIVILEGE_NOTE,
                    VERIFIED_DOMAIN_ADD_SEMANTICS_NOTE,
                    VERIFIED_DOMAIN_FIXED_FIELDS_NOTE,
                    "Adding a domain records an administrator's assertion - the platform "
                    "performs no DNS or ownership check",
                    ATTRIBUTION_POLICY_DOMAIN_LINK_NOTE,
                ],
            ),
            ToolCapability(
                name="Team Claude Organization Links (Cowork)",
                description=(
                    "List, link and unlink the Claude organizations whose Cowork "
                    "activity routes to the team. Both writes preview with "
                    "dry_run=true."
                ),
                parameters={
                    "list_cowork_org_links": {"team_id": "str (optional)"},
                    "link_cowork_org": {
                        "team_id": "str (optional)",
                        "claude_org_uuid": "str (one of claude_org_uuid or credential_id)",
                        "credential_id": "str (one of claude_org_uuid or credential_id)",
                    },
                    "unlink_cowork_org": {
                        "team_id": "str (optional)",
                        "link_id": "str (required - the link id list_cowork_org_links reports)",
                    },
                },
                examples=[
                    "list_cowork_org_links()",
                    "link_cowork_org(claude_org_uuid='0f8e1a2b-3c4d-4e5f-8a9b-0c1d2e3f4a5b', dry_run=true)",
                    "link_cowork_org(credential_id='cred_123')",
                    "unlink_cowork_org(link_id='aB3dE5f', dry_run=true)",
                    "unlink_cowork_org(link_id='aB3dE5f')",
                ],
                limitations=[
                    COWORK_ORG_FEATURE_GATE_NOTE,
                    COWORK_ORG_TEAM_SCOPE_NOTE,
                    COWORK_ORG_LINK_STATES_NOTE,
                    COWORK_ORG_LINK_MODES_NOTE,
                    COWORK_ORG_LINK_EFFECT_NOTE,
                    COWORK_ORG_UNLINK_EFFECT_NOTE,
                    COWORK_ORG_UNLINK_PREVIEW_NOTE,
                ],
            ),
            ToolCapability(
                name="Department Lookup and Membership Removal",
                description=(
                    "List the organization's active departments to resolve a "
                    "department name to the id the DEPARTMENT dimension expects. DEPARTMENT is "
                    "accepted as a filter dimension by insight runs, department cost "
                    "controls and group previews, and this is the only action that produces "
                    "the id those filters take. Detach a person from their department by "
                    "deleting the directory person or clearing only their assignment, and "
                    "name or remove a department's admins; every one of these writes takes "
                    "dry_run=true to preview what would change."
                ),
                parameters={
                    "list_departments": {
                        "team_id": "str (optional - defaults to the caller's team/organization)"
                    },
                    SEARCH_DIRECTORY_PEOPLE: {
                        "query": "str (required - the start of an email, a name or a last name)",
                        "team_id": "str (optional - defaults to the ambient team)",
                    },
                    "delete_department_person": {
                        "person_id": "int (numeric directory person id) - or email, not both",
                        "email": "str (resolved to one directory person upstream) - or person_id",
                        "team_id": "str (optional - defaults to the ambient team)",
                        "dry_run": "bool (optional - true previews the deletion and sends nothing)",
                    },
                    "clear_department_assignment": {
                        "email": "str (required)",
                        "team_id": "str (optional - defaults to the ambient team)",
                        "dry_run": "bool (optional - true previews the change and sends nothing)",
                    },
                    NAME_DEPARTMENT_ADMIN: {
                        "department_id": "int (required - the id list_departments returns)",
                        "email": "str (required - a person in the team's directory)",
                        "team_id": "str (optional - defaults to the ambient team)",
                        "dry_run": "bool (optional - true names the subtree the person would see and sends nothing)",
                    },
                    REMOVE_DEPARTMENT_ADMIN: {
                        "department_id": "int (required - the id list_departments returns)",
                        "person_id": "int (the admin's directory person id) - or email, not both",
                        "email": "str (resolved against the department's admins) - or person_id",
                        "team_id": "str (optional - defaults to the ambient team)",
                        "dry_run": "bool (optional - true lists the admins and the subtree the person would lose)",
                    },
                },
                examples=[
                    "list_departments()",
                    "list_departments(team_id='jR2kmLs')",
                    "search_directory_people(query='ada')",
                    "delete_department_person(person_id=97)",
                    "delete_department_person(email='ash@acme.com')",
                    "clear_department_assignment(email='ash@acme.com')",
                    "name_department_admin(department_id=173, email='ash@acme.com', dry_run=true)",
                    "remove_department_admin(department_id=173, person_id=97, dry_run=true)",
                ],
                limitations=[
                    "Departments themselves are created, renamed and deleted in the Revenium UI, not through this tool",
                    DEPARTMENT_CSV_IMPORT_EXCLUSION_NOTE,
                    DEPARTMENT_DEPARTURES_EXCLUSION_NOTE,
                    DIRECTORY_SEARCH_MATCH_NOTE,
                    DIRECTORY_SEARCH_ACCESS_NOTE,
                    DEPARTMENT_PERSON_DELETE_NOTE,
                    DEPARTMENT_ASSIGNMENT_CLEAR_NOTE,
                    DEPARTMENT_REMOVAL_BUDGET_NOTE,
                    DEPARTMENT_ADMIN_VISIBILITY_NOTE,
                    DEPARTMENT_ADMIN_PREVIEW_NOTE,
                    DEPARTMENT_ADMIN_NAME_EFFECT_NOTE,
                    DEPARTMENT_ADMIN_REMOVE_EFFECT_NOTE,
                    "Only active departments are returned",
                    DEPARTMENT_ID_STRING_NOTE,
                    DEPARTMENT_ACTION_ALIASES_NOTE,
                    "Hierarchy is expressed by parentId and the materialized path (e.g. /12/40/173/, ancestors first, department last)",
                ],
            ),
            ToolCapability(
                name="Customer Analytics",
                description="Analyze customer data",
                parameters={
                    "analyze": {
                        "resource_type": "str",
                        "filters": f"dict. {CUSTOMER_FILTERS_DESCRIPTION}",
                    },
                },
                examples=[
                    "analyze(resource_type='users', filters={'query': 'acme'})",
                ],
            ),
            ToolCapability(
                name="Hierarchical Management",
                description="Manage organizational hierarchies and team structures",
                parameters={
                    "organization_id": "str",
                    "team_id": "str",
                    "resource_data.parentId": "str (an organization's parent organization id, or a team's parent team id)",
                },
                examples=[
                    "An organization or a team names its parent in parentId",
                    "A subscriber names its organizations in organizationIds",
                    "A user names its teams in teamIds",
                ],
            ),
        ]

    async def _get_supported_actions(self) -> List[str]:
        """Get supported actions."""
        return [
            "list",
            "get",
            "lookup_user",
            "lookup_subscriber",
            "create",
            "update",
            "delete",
            "get_marketplace_settings",
            "update_marketplace_settings",
            "get_pr_health_settings",
            "update_pr_health_settings",
            "get_pr_health_digest_settings",
            "update_pr_health_digest_settings",
            "get_coding_assistant_billing_settings",
            "get_attribution_identity_policy",
            "update_attribution_identity_policy",
            "list_verified_domains",
            "add_verified_domain",
            "remove_verified_domain",
            "list_cowork_org_links",
            "link_cowork_org",
            "unlink_cowork_org",
            "list_departments",
            SEARCH_DIRECTORY_PEOPLE,
            "delete_department_person",
            "clear_department_assignment",
            NAME_DEPARTMENT_ADMIN,
            REMOVE_DEPARTMENT_ADMIN,
            "analyze",
            "get_capabilities",
            "get_examples",
            "get_roles",
            "validate",
            "get_agent_summary",
            "get_tool_metadata",
        ]

    async def _get_input_schema(self) -> Dict[str, Any]:
        """Context7 single source of truth for manage_customers schema."""
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": await self._get_supported_actions()},
                "resource_type": {
                    "type": "string",
                    "description": (
                        "Which customer resource the action targets (users, "
                        "subscribers, organizations, teams); inferred from context "
                        "when omitted"
                    ),
                },
                "resource_data": {
                    "type": "object",
                    "description": (
                        "The resource fields for create/update. Organizations and "
                        "teams need name. Users and subscribers need email. Users "
                        "need a firstName, which " + USER_FIRST_NAME_FROM_EMAIL
                        + "; a lastName, which " + USER_LAST_NAME_FROM_EMAIL
                        + "; and roles, which " + USER_ROLES_FROM_AUTO_GENERATE
                        + ". Subscribers also need "
                        "organizationIds (use list with resource_type='organizations' "
                        "to find ids). There is no top-level name parameter. Users also "
                        "take " + REPORT_AUTHORING_NOTE + " " + UNKNOWN_FIELDS_NOTE
                        + " A dry run and validate refuse it the same way."
                    ),
                },
                "team_id": {
                    "type": "string",
                    "description": (
                        "Optional team scope for list_departments, "
                        "search_directory_people, "
                        "delete_department_person, clear_department_assignment, "
                        "name_department_admin, remove_department_admin and "
                        "the three Claude organization link actions; omitted, the "
                        "ambient team from the auth config (or, for list_departments, "
                        "the caller's own organization) is used. "
                        "Required by every team-settings action, which addresses "
                        "the team explicitly"
                    ),
                },
                "email": {
                    "type": "string",
                    "description": (
                        "Email for lookup_user / lookup_subscriber, the person "
                        "to remove for delete_department_person (instead of "
                        "person_id) and clear_department_assignment, the person to "
                        "name for name_department_admin, and the admin to remove for "
                        "remove_department_admin (instead of person_id)"
                    ),
                },
                "query": {
                    "type": "string",
                    "description": (
                        "The start of a person's email, name or last name for "
                        "search_directory_people. " + DIRECTORY_SEARCH_QUERY_NOTE
                    ),
                },
                "person_id": {
                    "type": "integer",
                    "description": (
                        "Numeric directory person id for delete_department_person "
                        "and remove_department_admin; pass either person_id or "
                        "email, not both"
                    ),
                },
                "department_id": {
                    "type": "integer",
                    "description": (
                        "Numeric department id, as list_departments returns it, for "
                        "name_department_admin and remove_department_admin"
                    ),
                },
                "policy": {
                    "type": "string",
                    "description": (
                        "The attribution identity policy for "
                        "update_attribution_identity_policy. Sent verbatim - no local "
                        "enum gates it - so a value the platform adds later works "
                        "without a client change. Known values: "
                        + ", ".join(ATTRIBUTION_POLICY_KNOWN_VALUES)
                    ),
                },
                "domain": {
                    "type": "string",
                    "description": (
                        "One bare email domain (e.g. 'acme.com') for "
                        "add_verified_domain / remove_verified_domain. Each call "
                        "carries a single domain; the add is not a list replacement"
                    ),
                },
                "claude_org_uuid": {
                    "type": "string",
                    "description": (
                        "Claude organization uuid (8-4-4-4-12) for link_cowork_org. "
                        + COWORK_ORG_LINK_MODES_NOTE
                    ),
                },
                "credential_id": {
                    "type": "string",
                    "description": (
                        "Id of one of the team's Claude Enterprise credentials for "
                        "link_cowork_org, instead of claude_org_uuid"
                    ),
                },
                "link_id": {
                    "type": "string",
                    "description": (
                        "The link id list_cowork_org_links reports for a LINKED "
                        "organization; required by unlink_cowork_org"
                    ),
                },
                "filters": {"type": "object", "description": CUSTOMER_FILTERS_DESCRIPTION},
                **digest_input_schema_properties(),
                # Note: ownerId, teamId system-managed for customer resources
                # Note: resource_type determined from context
            },
            # `action` alone is genuinely universal. The old top-level `name` was
            # fiction relative to the runtime surface: the registered closure only
            # accepts `resource_data`, and the create handlers read the name from
            # inside it — so requiring (or even declaring) a top-level name steered
            # metadata-driven clients into calls the tool cannot accept. The create
            # requirement is expressed conditionally against the container the
            # closure actually takes.
            "required": ["action"],
            "allOf": [
                # The create requirement is per resource type, matching the
                # runtime exactly: organizations/teams key on name, while
                # users/subscribers key on email (auto-generation derives
                # firstName from the email prefix) and the server never makes
                # an email up from a name. Requiring name globally
                # forced email-based creates to invent one; requiring only the
                # container blessed empty payloads that failed at execution.
                {
                    "if": {
                        "properties": {"action": {"const": "create"}},
                        "required": ["action"],
                    },
                    "then": {
                        "required": ["resource_data"],
                        "properties": {
                            "resource_data": {"type": "object", "minProperties": 1}
                        },
                    },
                },
                # Omitted resource_type is not neutral: handle_action defaults it
                # to organizations, so an untyped create is an organization create
                # and must carry name like an explicit one.
                {
                    "if": {
                        "properties": {"action": {"const": "create"}},
                        "required": ["action"],
                        "not": {"required": ["resource_type"]},
                    },
                    "then": {
                        "properties": {
                            "resource_data": {"type": "object", "required": ["name"]}
                        }
                    },
                },
                {
                    "if": {
                        "properties": {
                            "action": {"const": "create"},
                            "resource_type": {"enum": ["organizations", "teams"]},
                        },
                        "required": ["action", "resource_type"],
                    },
                    "then": {
                        "properties": {
                            "resource_data": {"type": "object", "required": ["name"]}
                        }
                    },
                },
                {
                    "if": {
                        "properties": {
                            "action": {"const": "create"},
                            "resource_type": {"enum": ["users", "subscribers"]},
                        },
                        "required": ["action", "resource_type"],
                    },
                    "then": {
                        "properties": {
                            "resource_data": {
                                "type": "object",
                                "required": ["email"],
                            }
                        }
                    },
                },
                # A subscriber is filed under the organizations it names; the
                # server never picks one, so organizationIds is a real requirement.
                {
                    "if": {
                        "properties": {
                            "action": {"const": "create"},
                            "resource_type": {"const": "subscribers"},
                        },
                        "required": ["action", "resource_type"],
                    },
                    "then": {
                        "properties": {
                            "resource_data": {
                                "type": "object",
                                "required": ["organizationIds"],
                                "properties": {
                                    "organizationIds": {
                                        "type": "array",
                                        "minItems": 1,
                                        # \S: the runtime refuses blank ids too
                                        "items": {
                                            "type": "string",
                                            "minLength": 1,
                                            "pattern": "\\S",
                                        },
                                    }
                                },
                            }
                        }
                    },
                },
            ],
        }

    async def _get_tool_dependencies(self) -> List[ToolDependency]:
        """Get tool dependencies."""
        # Removed circular dependencies - customers work independently
        # Business relationships are documented in resource_relationships instead
        # Only keep non-circular dependencies that represent actual technical needs
        return [
            ToolDependency(
                tool_name="manage_alerts",
                dependency_type=DependencyType.ENHANCES,
                description="Organizations and teams can configure alerts",
                conditional=True,
            )
        ]

    async def _get_resource_relationships(self) -> List[ResourceRelationship]:
        """Get resource relationships."""
        return [
            ResourceRelationship(
                resource_type="subscriptions",
                relationship_type="creates",
                description="Users and organizations can have subscriptions",
                cardinality="1:N",
                optional=True,
            ),
            ResourceRelationship(
                resource_type="products",
                relationship_type="creates",
                description="Organizations can own products",
                cardinality="1:N",
                optional=True,
            ),
            ResourceRelationship(
                resource_type="sources",
                relationship_type="manages",
                description="Teams can manage data sources",
                cardinality="1:N",
                optional=True,
            ),
            ResourceRelationship(
                resource_type="alerts",
                relationship_type="configures",
                description="Organizations and teams can configure alerts",
                cardinality="1:N",
                optional=True,
            ),
        ]

    async def _get_usage_patterns(self) -> List[UsagePattern]:
        """Get usage patterns."""
        return [
            UsagePattern(
                pattern_name="Customer Discovery",
                description="Explore customer data across different resource types",
                frequency=0.9,
                typical_sequence=["list", "get"],
                common_parameters={"resource_type": "users", "page": 0, "size": 20},
                success_indicators=["Customers listed successfully", "Customer details retrieved"],
            ),
            UsagePattern(
                pattern_name="Organization Setup",
                description="Create and configure organizational structures",
                frequency=0.6,
                typical_sequence=["create", "get", "analyze"],
                common_parameters={"resource_type": "organizations"},
                success_indicators=["Organization created", "Structure configured"],
            ),
            UsagePattern(
                pattern_name="User Management",
                description="Manage user accounts and roles",
                frequency=0.8,
                typical_sequence=["list", "get", "update"],
                common_parameters={"resource_type": "users"},
                success_indicators=["Users managed successfully", "Roles updated"],
            ),
            UsagePattern(
                pattern_name="Customer Analytics",
                description="Analyze customer metrics",
                frequency=0.5,
                typical_sequence=["analyze"],
                common_parameters={"filters": {"query": "acme"}},
                success_indicators=["Analytics generated"],
            ),
        ]

    async def _get_agent_summary(self) -> str:
        """Get agent summary."""
        return """**Customer Management Tool**

Comprehensive customer lifecycle management for the Revenium platform. Handle users, subscribers, organizations, and teams with hierarchical structures and analytics capabilities.

**Key Features:**
• Multi-resource customer management (Users, Subscribers, Organizations, Teams)
• Hierarchical organizational structures
• Customer analytics
• Integration with subscriptions, products, and alerts
• Agent-friendly error handling and guidance"""

    async def _get_quick_start_guide(self) -> List[str]:
        """Get quick start guide."""
        return [
            "Start with get_capabilities() to understand customer resource types",
            "Use get_examples(resource_type='...') to see working customer templates",
            "List customers with list(resource_type='users') or other resource types",
            "Create customers with create(resource_type='...', ...data={...})",
            "Analyze customer data with analyze()",
            "Manage hierarchies through organizations and teams",
        ]


# Create consolidated instance
# Module-level instantiation removed to prevent UCM warnings during import
# customer_management = CustomerManagement(ucm_helper=None)
