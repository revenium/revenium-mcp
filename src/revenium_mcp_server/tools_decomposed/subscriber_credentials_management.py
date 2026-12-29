"""Enhanced subscriber credentials management tool with comprehensive business context.

This module provides comprehensive subscriber credential management operations
including CRUD operations, enhanced NLP support, dry run capabilities, and
extensive business context for product managers managing billing automation.

Ownership note (BACK-2958): the credentials-by-organization read
(``list_by_organization``) lives here, not in ``manage_customers``. The answer
it returns is a list of credential resources — the same shape ``list`` and
``get`` return, obfuscated by the same ``obfuscate_credentials_list``, paged by
the same validator — and an organization id is only the scope it is asked for.
``manage_customers`` owns the organization entity and is where a caller
discovers that id (``list``/``get`` on ``resource_type='organizations'``, or
``resolve_organization_name_to_id`` here); putting the credential listing there
too would split one resource's read surface across two tools.
"""

import json
import operator
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Awaitable, Callable, ClassVar, Dict, List, Optional, Set, Union

if TYPE_CHECKING:
    from ..auth.tenant_context import TenantContext

from loguru import logger
from mcp.types import EmbeddedResource, ImageContent, TextContent

from ..agent_friendly import UnifiedResponseFormatter
from ..business_context.credential_business_context import CredentialBusinessContext
from ..auth import AuthenticationError
from ..client import OrganizationNameUnresolvedError, ReveniumClient, ReveniumAPIError
from ..common.error_handling import (
    ErrorCodes,
    ToolError,
    create_resource_not_found_error,
    create_structured_missing_parameter_error,
    create_structured_validation_error,
)
from ..common.resource_fields import UNKNOWN_FIELDS_NOTE, ResourceFields
from ..common.update_readback import (
    comparable_fields,
    describe_difference,
    raise_unapplied,
    unapplied_fields,
)
from ..common.validation import apply_filter_allowlist, validate_pagination_params
from ..dry_run.credential_dry_run import CredentialDryRunValidator
from ..hierarchy import (
    get_cross_tier_validator,
    get_entity_lookup_service,
    get_hierarchy_navigation_service,
)
from ..hierarchy.navigation_service import incomplete_lookup_suggestions
from ..introspection.metadata import ToolCapability, ToolType
from ..log_context import redact_secret_fields
from ..nlp.credential_nlp_processor import CredentialIntent, CredentialNLPProcessor
from ..common.security_utils import obfuscate_credentials_list, obfuscate_credential_data
from ..common.credential_external_fields import (
    EXTERNAL_FIELDS_ON_UPDATE,
    EXTERNAL_ID,
    EXTERNAL_SECRET,
    PLATFORM_MASK_PREFIX,
    refuse_masked_create_values,
    stored_fields_to_resend,
    without_unchanged_external_fields,
)
from .credential_business_handler import CredentialBusinessHandler
from .credential_documentation_handler import CredentialDocumentationHandler
from .unified_tool_base import ToolBase

# snake_case filter name -> camelCase query parameter, bounded to what the
# endpoint declares. Verified 2026-08-28 against hypercurrent origin/develop
# CredentialController.list: @RequestParam query / teamId / type plus a
# Pageable (page, size, sort). teamId and page/size are set by the client, so
# what remains is the caller-settable set.
_CREDENTIAL_FILTER_MAP: Dict[str, str] = {
    "query": "query",
    "type": "type",
    "sort": "sort",
}

# Filter surface of GET /v2/api/credentials/by-organization/{organizationId}
# (BACK-2958). Verified 2026-09-03 against the committed snapshot: the
# operation declares organizationId (path), query, page, size and sort, and
# nothing else. `type` is absent here on purpose — it is declared on the
# team-scoped list, not on this one, and forwarding it would be a filter that
# silently does not narrow.
_CREDENTIAL_BY_ORGANIZATION_FILTER_MAP: Dict[str, str] = {
    "query": "query",
    "sort": "sort",
}

_CREATE_CONFIRMED_KEY = "create_confirmed"
_UPDATE_MESSAGE_KEY = "update_message"
_UPDATE_DONE = "Credential update completed successfully"

CREDENTIAL_FIELDS = ResourceFields("a credential", "CredentialResource")
# A create resolves a subscriber email or an organization name to the id it sends.
CREDENTIAL_CREATE_FIELDS = replace(
    CREDENTIAL_FIELDS,
    tool_aliases={"subscriber_email": "subscriberId", "organization_name": "organizationId"},
)

# CredentialResource_Write.tags in the platform contract.
_TAGS_UPDATE_RULE = (
    "On update, a non-empty list replaces the tags and an empty or missing list keeps them."
)
# The platform answers a credential's external id and secret masked, so neither reads back as sent.
_MASKED_IN_ANSWERS = frozenset({EXTERNAL_ID, EXTERNAL_SECRET})


def _refuse_clearing_stored_tags(
    credential_id: str, changes: Dict[str, Any], stored: Dict[str, Any]
) -> None:
    """Refuse an update that empties the tags of a credential that has some; the platform keeps them."""
    if "tags" not in changes or changes["tags"] or not stored.get("tags"):
        return
    raise create_structured_validation_error(
        message=(
            f"The tags of credential {credential_id} cannot be cleared this way: the platform "
            f'keeps {stored["tags"]!r} ("{_TAGS_UPDATE_RULE}"), so nothing was sent or changed.'
        ),
        field="credential_data.tags",
        value=changes["tags"],
        suggestions=[
            "Leave tags out of credential_data to change the other fields",
            "Send a non-empty list of tags to replace the stored ones",
        ],
    )


# CredentialResource.label in the platform contract.
_LABEL_RULE = "A display label. Set automatically to the credential's name."
# The ids a credential update sends, and the record its answer shows each one as.
_REFERENCES_ANSWERED_AS = {
    "subscriberId": "subscriber",
    "organizationId": "organization",
    "teamId": "team",
    "subscriptionIds": "subscriptions",
}


def _label_replaced_by_name(changes: Dict[str, Any]) -> bool:
    return "label" in changes and "name" in changes and changes["label"] != changes["name"]


class _LabelOutcome(Enum):
    """What an answer shows for a label sent beside a different name."""

    UPDATED = "updated"
    REPLACED_BY_NAME = "replaced"
    UNCONFIRMED = "unconfirmed"
    KEPT = "kept"


def _label_outcome(changes: Dict[str, Any], shown: Dict[str, Any]) -> Optional[_LabelOutcome]:
    """None when the update sent no label beside a different name.

    The platform's rule accounts for an answer showing the name; any other label is a value it kept.
    """
    if not _label_replaced_by_name(changes):
        return None
    if "label" not in shown:
        return _LabelOutcome.UNCONFIRMED
    if shown["label"] == changes["label"]:
        return _LabelOutcome.UPDATED
    if shown["label"] == changes["name"]:
        return _LabelOutcome.REPLACED_BY_NAME
    return _LabelOutcome.KEPT


def _checked_changes(changes: Dict[str, Any], sent: Dict[str, Any]) -> Dict[str, Any]:
    """The changes an update sent whose value an answer can confirm.

    A record read back whole carries fields the platform sets itself (``updated``,
    ``created``, ``id``); the body leaves them out, so only what was sent is checked.
    The platform answers the external id and secret masked, and replaces a label
    sent beside a different name with the name, so neither is checked.
    """
    unchecked = _MASKED_IN_ANSWERS | ({"label"} if _label_replaced_by_name(changes) else set())
    return {
        field: value
        for field, value in comparable_fields(changes).items()
        if field not in unchecked and sent.get(field) == value
    }


def _answer_by_sent_names(answer: Any) -> Dict[str, Any]:
    """The answer with each id the update sends shown under the name it was sent as."""
    if not isinstance(answer, dict):
        return {}
    shown = dict(answer)
    for sent_as, answered_as in _REFERENCES_ANSWERED_AS.items():
        if answer.get(sent_as) is None and answered_as in answer:
            shown[sent_as] = _shown_reference(answer, sent_as, answered_as)
    return shown


def _shown_reference(answer: Dict[str, Any], sent_as: str, answered_as: str) -> Any:
    if sent_as != "subscriptionIds":
        return _returned_value(answer, sent_as, answered_as)
    linked = _linked_subscription_ids(answer)
    return None if linked is None else sorted(linked, key=str)


def _unconfirmed_update_note(credential_id: str, unconfirmed: List[str]) -> str:
    answered_as = ", ".join(_REFERENCES_ANSWERED_AS.get(field, field) for field in unconfirmed)
    return (
        f"Credential update sent, but not confirmed for {', '.join(unconfirmed)}: the platform's "
        f"answer does not show {answered_as}. Use 'get' with credential_id='{credential_id}' to "
        "see what the credential stores."
    )


def _label_replaced_note(sent_label: Any, stored_label: Any) -> str:
    return (
        f"The label {sent_label!r} was not stored: the platform sets a credential's label to its "
        f'name ("{_LABEL_RULE}"), so the label is {stored_label!r}.'
    )


@dataclass(frozen=True)
class _UpdateOutcome:
    """What an update's answer confirms, leaves unconfirmed, or shows replaced, and the text saying so."""

    message: str
    updated_fields: List[str]
    unconfirmed_fields: List[str]
    replaced_fields: List[str]


def _requested_changes(changes: Dict[str, Any], stored: Dict[str, Any]) -> Set[str]:
    """The fields sent with a value the credential did not hold before the update.

    A record read back whole and sent again carries its stored values; those ask for nothing.
    """
    before = _answer_by_sent_names(stored)
    differing = unapplied_fields(changes, before)
    return {field for field in changes if field not in before or field in differing}


def _update_outcome(
    credential_id: str,
    changes: Dict[str, Any],
    stored: Dict[str, Any],
    sent: Dict[str, Any],
    answer: Any,
) -> _UpdateOutcome:
    """Raises for a change the answer shows another value for."""
    checked = _checked_changes(changes, sent)
    shown = _answer_by_sent_names(answer)
    label = _label_outcome(changes, shown)
    differences = list(unapplied_fields(checked, shown).values())
    if label is _LabelOutcome.KEPT:
        differences.append(describe_difference("label", changes["label"], shown["label"]))
    if differences:
        raise_unapplied("credential", credential_id, differences)
    requested = _requested_changes(changes, stored)
    updated = [field for field in checked if field in requested and field in shown]
    updated += [
        field
        for field in sorted(_MASKED_IN_ANSWERS & requested)
        if sent.get(field) == changes[field]
    ]
    unconfirmed = [field for field in checked if field in requested and field not in shown]
    replaced: List[str] = []
    label_note: List[str] = []
    if "label" in requested:
        if label is _LabelOutcome.UNCONFIRMED:
            unconfirmed.append("label")
        elif label is _LabelOutcome.UPDATED:
            updated.append("label")
        elif label is _LabelOutcome.REPLACED_BY_NAME:
            replaced.append("label")
            label_note.append(_label_replaced_note(changes["label"], shown["label"]))
    if unconfirmed:
        message = " ".join([_unconfirmed_update_note(credential_id, unconfirmed), *label_note])
    elif label_note:
        message = " ".join(["Credential update completed.", *label_note])
    else:
        message = _UPDATE_DONE
    return _UpdateOutcome(message, updated, unconfirmed, replaced)


def _raise_if_lookup_incomplete(
    navigation_result: Any, message: str, field: str, value: str
) -> None:
    if navigation_result.incomplete is True:
        raise ToolError(
            message=message,
            error_code=ErrorCodes.API_ERROR,
            field=field,
            value=value,
            suggestions=incomplete_lookup_suggestions(navigation_result),
        )


def _existing_credential_error(existing: Dict[str, Any]) -> ToolError:
    existing_id = existing.get("id", "unknown")
    return ToolError(
        message=(
            f"Credential already existed: the platform returned the existing credential "
            f"{existing_id} with this external ID, so nothing was created"
        ),
        error_code=ErrorCodes.RESOURCE_CONFLICT,
        field="credential_data.externalId",
        suggestions=[
            f"Use 'get' with credential_id='{existing_id}' to read the existing credential",
            f"Use 'update' with credential_id='{existing_id}' to change it",
            "Send a different externalId to create a new credential",
        ],
        context={"existing_credential": existing},
    )


def _not_a_create_request_error(intent: CredentialIntent) -> ToolError:
    return create_structured_validation_error(
        message=(
            f"The text was not read as a request to create a credential (read as: {intent.value}), "
            f"so nothing was sent and no credential was created"
        ),
        field="text",
        suggestions=[
            "Leave out text and send label, subscriberId, organizationId, externalId and "
            "externalSecret in credential_data",
        ],
    )


def _unconfirmed_create_message(credential_id: str) -> str:
    return (
        f"Credential create could not be confirmed: the platform returned credential "
        f"{credential_id}, but its answer carries nothing to tell a new credential from an "
        f"existing one with this external ID that kept its old settings"
    )


def _unconfirmed_create_next_steps(credential_id: str) -> List[str]:
    return [
        f"Use 'get' with credential_id='{credential_id}' to check its name, subscriber, "
        "organization and subscriptions",
        f"Use 'update' with credential_id='{credential_id}' to apply the secret and "
        "subscriptions you sent, whichever case this is",
        "Do not create it again with this externalId: the platform answers a repeat "
        "with the existing credential",
    ]


def _returned_value(returned: Dict[str, Any], key: str, nested: str) -> Any:
    value = returned.get(key)
    if value is not None:
        return value
    nested_record = returned.get(nested)
    return nested_record.get("id") if isinstance(nested_record, dict) else None


def _shown_secret(sent_secret: Any, returned: Dict[str, Any]) -> Optional[str]:
    """The secret the answer shows in full, or None when there is none to compare.

    Other than the secret sent, a value starting with the platform's mask
    prefix (``...``, as it shows external IDs) is a display token, not the
    stored secret.
    """
    secret = returned.get("externalSecret")
    if not isinstance(secret, str) or not secret:
        return None
    if secret != sent_secret and secret.startswith(PLATFORM_MASK_PREFIX):
        return None
    return secret


def _requested_subscription_ids(sent: Dict[str, Any]) -> Optional[Set[Any]]:
    sent_ids = sent.get("subscriptionIds")
    return set(sent_ids) if isinstance(sent_ids, list) and sent_ids else None


def _linked_subscription_ids(returned: Dict[str, Any]) -> Optional[Set[Any]]:
    """The subscription ids the answer links, or None when it shows no list to compare."""
    linked = returned.get("subscriptions")
    if not isinstance(linked, list):
        return None
    return {entry.get("id") for entry in linked if isinstance(entry, dict)}


class CreateVerdict(Enum):
    CREATED = "created"
    EXISTING_RETURNED = "existing_returned"
    UNCONFIRMED = "unconfirmed"


@dataclass(frozen=True)
class _ComparedField:
    """One thing a create sent, beside what the answer shows of it (None when it shows nothing)."""

    sent: Any
    shown: Any
    confirms_a_create: bool = False
    agrees: Callable[[Any, Any], bool] = operator.eq

    def contradicts(self) -> bool:
        return self.sent is not None and self.shown is not None and not self.agrees(self.sent, self.shown)

    def leaves_unconfirmed(self) -> bool:
        return self.confirms_a_create and self.sent is not None and self.shown is None


def _compared_create_fields(sent: Dict[str, Any], returned: Dict[str, Any]) -> List[_ComparedField]:
    """Each field a true create returns as sent.

    The platform sets a credential's label to its name, so a label sent beside a
    different name is not what comes back: the name is compared, falling back to
    the label on either side only when no name is there.

    A repeat create that sends the kept credential's name, subscriber and
    organization shows nothing apart on them, so only the secret and the
    subscription links can tell a new credential from a kept one. A create is
    confirmed only when the answer shows the secret and, when the call sent
    subscriptions, their links; a call that sent none is confirmed by the
    secret alone.
    """
    sent_secret = sent.get("externalSecret")
    return [
        _ComparedField(sent.get("name", sent.get("label")), returned.get("name") or returned.get("label")),
        _ComparedField(sent.get("subscriberId"), _returned_value(returned, "subscriberId", "subscriber")),
        _ComparedField(sent.get("organizationId"), _returned_value(returned, "organizationId", "organization")),
        _ComparedField(sent_secret, _shown_secret(sent_secret, returned), confirms_a_create=True),
        _ComparedField(
            _requested_subscription_ids(sent),
            _linked_subscription_ids(returned),
            confirms_a_create=True,
            agrees=set.issubset,
        ),
    ]


def _create_verdict(sent: Dict[str, Any], returned: Any) -> CreateVerdict:
    """Whether the record the platform returned for a create is the one sent.

    The platform answers a create whose external ID already exists with the
    existing credential, unchanged, instead of an error; it masks external IDs,
    so the external ID cannot be compared.
    """
    if not isinstance(returned, dict):
        return CreateVerdict.UNCONFIRMED
    fields = _compared_create_fields(sent, returned)
    if any(field.contradicts() for field in fields):
        return CreateVerdict.EXISTING_RETURNED
    if any(field.leaves_unconfirmed() for field in fields):
        return CreateVerdict.UNCONFIRMED
    return CreateVerdict.CREATED


class CredentialsHierarchyManager:
    """Manager for credentials hierarchy operations using the hierarchy services."""

    def __init__(self, client: ReveniumClient):
        """Initialize hierarchy manager with client."""
        self.client = client
        self.formatter = UnifiedResponseFormatter("manage_credentials")
        self.navigation_service = get_hierarchy_navigation_service(client)
        self.lookup_service = get_entity_lookup_service(client)
        self.validator = get_cross_tier_validator(client)

    async def get_subscription_details(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get subscription details for a given credential."""
        start_time = time.time()

        credential_id = arguments.get("credential_id")
        if not credential_id:
            raise create_structured_missing_parameter_error(
                parameter_name="credential_id",
                action="get subscription details for credential",
                examples={
                    "usage": "get_subscription_details(credential_id='cred_123')",
                    "valid_format": "Credential ID should be a string identifier",
                    "example_ids": ["cred_123", "api_key_456", "secret_789"],
                    "hierarchy_context": "HIERARCHY: Find the subscription that owns this credential",
                },
            )

        # Use hierarchy navigation service to find the subscription
        navigation_result = await self.navigation_service.get_subscription_for_credential(
            credential_id
        )

        if not navigation_result.success:
            message = f"Failed to get subscription for credential {credential_id}: {navigation_result.error_message}"
            _raise_if_lookup_incomplete(navigation_result, message, "credential_id", credential_id)
            raise ToolError(
                message=message,
                error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                field="credential_id",
                value=credential_id,
                suggestions=[
                    "Verify the credential ID exists using get(credential_id='...')",
                    "Use list() to see all available credentials",
                    "Check if the credential has a valid subscription association",
                ],
            )

        timing_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "action": "get_subscription_details",
            "credential_id": credential_id,
            "data": (
                navigation_result.related_entities[0] if navigation_result.related_entities else {}
            ),
            "navigation_path": navigation_result.navigation_path,
            "metadata": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "response_time_ms": timing_ms,
                "hierarchy_level": "credentials → subscriptions",
                "subscription_found": len(navigation_result.related_entities) > 0,
            },
        }

    async def get_product_details(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Get product details for a given credential through its subscription."""
        start_time = time.time()

        credential_id = arguments.get("credential_id")
        if not credential_id:
            raise create_structured_missing_parameter_error(
                parameter_name="credential_id",
                action="get product details for credential",
                examples={
                    "usage": "get_product_details(credential_id='cred_123')",
                    "valid_format": "Credential ID should be a string identifier",
                    "example_ids": ["cred_123", "api_key_456", "secret_789"],
                    "hierarchy_context": "HIERARCHY: Find the product through credential → subscription → product",
                },
            )

        # Get the full hierarchy for this credential
        navigation_result = await self.navigation_service.get_full_hierarchy(
            "credentials", credential_id
        )

        if not navigation_result.success:
            message = f"Failed to get hierarchy for credential {credential_id}: {navigation_result.error_message}"
            _raise_if_lookup_incomplete(navigation_result, message, "credential_id", credential_id)
            raise ToolError(
                message=message,
                error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                field="credential_id",
                value=credential_id,
                suggestions=[
                    "Verify the credential ID exists using get(credential_id='...')",
                    "Use list() to see all available credentials",
                    "Check if the credential has a subscription with a valid product",
                ],
            )

        # Extract product from the hierarchy
        hierarchy_data = (
            navigation_result.related_entities[0] if navigation_result.related_entities else {}
        )
        products = hierarchy_data.get("products", [])
        product = products[0] if products else {}

        timing_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "action": "get_product_details",
            "credential_id": credential_id,
            "data": product,
            "navigation_path": navigation_result.navigation_path,
            "metadata": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "response_time_ms": timing_ms,
                "hierarchy_level": "credentials → subscriptions → products",
                "product_found": bool(product),
                "subscription_found": bool(hierarchy_data.get("subscriptions", [])),
            },
        }


class SubscriberCredentialsManagement(ToolBase):
    """Enhanced subscriber credentials management with comprehensive business context and capabilities."""

    tool_name: ClassVar[str] = "manage_credentials"
    tool_description: ClassVar[str] = (
        "Subscriber credential management for billing identity. Key actions: list, create, update, delete, validate. Use get_capabilities() for complete action list."
    )
    business_category: ClassVar[str] = "Core Business Management Tools"
    tool_type: ClassVar[ToolType] = ToolType.CRUD
    tool_version: ClassVar[str] = "1.0.0"

    def __init__(self, ucm_helper=None, client=None):
        """Initialize enhanced subscriber credentials management tool."""
        super().__init__(ucm_helper)
        # Stored as ToolBase.client for two cases:
        #   (a) test injection (tests pass client=mock_client to the constructor)
        #   (b) the legacy no-ctx path where get_client(ctx=None) returns self.client
        # All production paths that receive a real ctx create a fresh per-request
        # client via get_client(ctx=ctx) and bypass this field.
        self.client: Optional[ReveniumClient] = client
        self.formatter = UnifiedResponseFormatter("manage_credentials")

        # Initialize enhanced capabilities
        self.nlp_processor = CredentialNLPProcessor()
        # NOTE: dry_run_validator is now built per-request inside handle_action so it
        # uses the same ctx-scoped client as the rest of the request.
        self.business_context = CredentialBusinessContext()

        # Initialize handlers for modular functionality
        self.business_handler = CredentialBusinessHandler()
        self.documentation_handler = CredentialDocumentationHandler()

    async def _get_input_schema(self) -> Dict[str, Any]:
        """Context7 single source of truth for manage_credentials schema."""
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": await self._get_supported_actions(),
                    "description": "Action to perform - get_capabilities for full guidance, create for new credentials",
                },
                # Core credential fields (required for create)
                "label": {
                    "type": "string",
                    "description": "Display name for the credential - required for create",
                },
                "subscriberId": {
                    "type": "string",
                    "description": "ID of the subscriber - required for create",
                },
                "organizationId": {
                    "type": "string",
                    "description": "ID of the organization - required for create, and required for list_by_organization (organization_id is accepted as an alias)",
                },
                "externalId": {
                    "type": "string",
                    "description": f"External credential identifier - required for create. {EXTERNAL_FIELDS_ON_UPDATE}",
                },
                "externalSecret": {
                    "type": "string",
                    "description": f"Secret/password for the credential - required for create. {EXTERNAL_FIELDS_ON_UPDATE}",
                },
                # Optional credential fields
                "name": {
                    "type": "string",
                    "description": "Internal name (defaults to label if not provided). Also used as organization name for resolve_organization_name_to_id action.",
                },
                "tags": {"type": "array", "description": "List of tags for categorization"},
                "subscriptionIds": {
                    "type": "array",
                    "description": "List of subscription IDs to associate",
                },
                # Management fields
                "credential_id": {
                    "type": "string",
                    "description": "Credential ID for get/update/delete operations",
                },
                "filters": {
                    "type": "object",
                    "description": "Narrows a listing. Valid keys: query, sort, type for list; query, sort for list_by_organization",
                },
                "credential_data": {
                    "type": "object",
                    "description": "Credential data object for create/update operations. " + UNKNOWN_FIELDS_NOTE,
                },
                # Resolver fields
                "email": {
                    "type": "string",
                    "description": "Email address for resolve_subscriber_email_to_id action",
                },
                # Note: Full field list available in get_capabilities() and get_examples()
            },
            "required": [
                "action"
            ],  # Context7: User-centric - only action required, other fields depend on action
            "additionalProperties": True,  # Context7: Allow all supported fields for maximum flexibility
        }

    async def handle_action(
        self,
        action: str,
        arguments: Dict[str, Any],
        *,
        ctx: Optional["TenantContext"] = None,
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        """Handle subscriber credentials management actions."""
        try:
            logger.info(f"Handling subscriber credentials action: {action}")

            # Acquire ctx-scoped client and per-request dry-run validator
            client = await self.get_client(ctx=ctx)
            dry_run_validator = CredentialDryRunValidator(client)

            # Initialize hierarchy manager
            hierarchy_manager = CredentialsHierarchyManager(client)

            # Route to appropriate handler
            if action == "list":
                result = await self._list_credentials(arguments, client=client)
            elif action == "list_by_organization":
                result = await self._list_credentials_by_organization(arguments, client=client)
            elif action == "get":
                result = await self._get_credential(arguments, client=client)
            elif action == "create":
                result = await self._create_credential(arguments, client=client, dry_run_validator=dry_run_validator)
            elif action == "update":
                result = await self._update_credential(arguments, client=client)
            elif action == "delete":
                result = await self._delete_credential(arguments, client=client)
            elif action == "get_capabilities":
                result = await self.documentation_handler.get_capabilities(arguments)
                # Result is now formatted markdown text, wrap in TextContent
                from mcp.types import TextContent
                return [TextContent(type="text", text=result)]
            elif action == "get_examples":
                result = await self.documentation_handler.get_examples(arguments)
                # Result is now formatted markdown text, wrap in TextContent
                from mcp.types import TextContent
                return [TextContent(type="text", text=result)]
            elif action == "validate":
                # For validate action, determine operation type from context
                # If credential_id is provided, assume UPDATE validation, otherwise CREATE
                if arguments.get("credential_id"):
                    arguments["operation_type"] = "update"
                    CREDENTIAL_FIELDS.refuse_unknown(
                        arguments.get("credential_data"), container="credential_data"
                    )
                else:
                    arguments["operation_type"] = "create"
                    CREDENTIAL_CREATE_FIELDS.refuse_unknown(
                        arguments.get("credential_data"), container="credential_data"
                    )
                result = await self.documentation_handler.validate_credential_data(arguments)
            elif action == "get_agent_summary":
                result = await self.documentation_handler.get_agent_summary(arguments)
            elif action == "parse_natural_language":
                result = await self.documentation_handler.parse_natural_language(arguments)
            elif action == "get_business_guidance":
                result = await self.business_handler.get_business_guidance(arguments)
            elif action == "get_onboarding_checklist":
                result = await self.business_handler.get_onboarding_checklist(arguments)
            elif action == "get_troubleshooting_guide":
                result = await self.business_handler.get_troubleshooting_guide(arguments)
            elif action == "analyze_billing_impact":
                result = await self.business_handler.analyze_billing_impact(arguments)
            # Handle hierarchy actions
            elif action == "get_subscription_details":
                result = await hierarchy_manager.get_subscription_details(arguments)
                import json

                from mcp.types import TextContent

                return [
                    TextContent(
                        type="text",
                        text=f"**Subscription Details for Credential {result['credential_id']}**\n\n{json.dumps(result, indent=2)}",
                    )
                ]
            elif action == "get_product_details":
                result = await hierarchy_manager.get_product_details(arguments)
                import json

                from mcp.types import TextContent

                return [
                    TextContent(
                        type="text",
                        text=f"**Product Details for Credential {result['credential_id']}**\n\n{json.dumps(result, indent=2)}",
                    )
                ]
            elif action == "resolve_subscriber_email_to_id":
                email = arguments.get("email")
                if not email:
                    raise ToolError(
                        message="Missing required 'email' parameter for resolve_subscriber_email_to_id",
                        error_code=ErrorCodes.MISSING_PARAMETER,
                        field="email",
                        value=None,
                        suggestions=["Provide an email address: resolve_subscriber_email_to_id(email='user@company.com')"],
                    )
                from mcp.types import TextContent
                try:
                    subscriber_id = await client.resolve_subscriber_email_to_id(email)
                except (ToolError, AuthenticationError):
                    raise
                except Exception as e:
                    raise ToolError(
                        message=f"Failed to resolve subscriber email: {e}",
                        error_code=ErrorCodes.API_ERROR,
                        field="email",
                        value=email,
                        suggestions=["Check your API connection and try again"],
                    )
                if not subscriber_id:
                    raise ToolError(
                        message=f"No subscriber found with email: {email}",
                        error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                        field="email",
                        value=email,
                        suggestions=[
                            "Check the spelling of the email address",
                            "List subscribers with get_customers list(resource_type='subscribers')",
                        ],
                    )
                return [TextContent(type="text", text=f"**Resolved Subscriber**\n\n- **Email:** {email}\n- **Subscriber ID:** {subscriber_id}")]
            elif action == "resolve_organization_name_to_id":
                org_name = arguments.get("name")
                if not org_name:
                    raise ToolError(
                        message="Missing required 'name' parameter for resolve_organization_name_to_id",
                        error_code=ErrorCodes.MISSING_PARAMETER,
                        field="name",
                        value=None,
                        suggestions=["Provide an organization name: resolve_organization_name_to_id(name='Company Name')"],
                    )
                from mcp.types import TextContent
                try:
                    org_id = await client.resolve_organization_name_to_id(org_name)
                except (ToolError, AuthenticationError):
                    raise
                except OrganizationNameUnresolvedError as e:
                    raise ToolError(
                        message=e.message,
                        error_code=ErrorCodes.INVALID_PARAMETER,
                        field="name",
                        value=org_name,
                        suggestions=["Pass organizationId instead of the name"],
                    )
                except Exception as e:
                    raise ToolError(
                        message=f"Failed to resolve organization name: {e}",
                        error_code=ErrorCodes.API_ERROR,
                        field="name",
                        value=org_name,
                        suggestions=["Check your API connection and try again"],
                    )
                if not org_id:
                    raise ToolError(
                        message=f"No organization found with name: {org_name}",
                        error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                        field="name",
                        value=org_name,
                        suggestions=[
                            "Check the spelling; the name must match exactly",
                            "List organizations with get_customers list(resource_type='organizations')",
                        ],
                    )
                return [TextContent(type="text", text=f"**Resolved Organization**\n\n- **Name:** {org_name}\n- **Organization ID:** {org_id}")]
            else:
                raise ToolError(
                    message=f"Unknown action '{action}' is not supported",
                    error_code=ErrorCodes.ACTION_NOT_SUPPORTED,
                    field="action",
                    value=action,
                    suggestions=[
                        "Use one of the supported actions: list, get, create, update, delete",
                        "Use get_capabilities() to see all available actions",
                        "Use get_examples() to see usage examples",
                        "Check the action name for typos",
                    ],
                    examples={
                        "supported_actions": [
                            "list",
                            "list_by_organization",
                            "get",
                            "create",
                            "update",
                            "delete",
                            "get_capabilities",
                            "get_examples",
                            "validate",
                            "get_subscription_details",
                            "get_product_details",
                            "resolve_subscriber_email_to_id",
                            "resolve_organization_name_to_id",
                        ],
                        "example_usage": {
                            "list": "list(page=0, size=20)",
                            "list_by_organization": "list_by_organization(organizationId='ORGANIZATION_ID_FROM_LIST')",
                            "get": "get(credential_id='cred_123')",
                            "create": "create(credential_data={...})",
                            "update": "update(credential_id='cred_123', credential_data={...})",
                            "delete": "delete(credential_id='cred_123')",
                            "get_subscription_details": "get_subscription_details(credential_id='cred_123')",
                            "get_product_details": "get_product_details(credential_id='cred_123')",
                            "resolve_subscriber_email_to_id": "resolve_subscriber_email_to_id(email='user@company.com')",
                            "resolve_organization_name_to_id": "resolve_organization_name_to_id(name='Company Name')",
                        },
                    },
                )

            # Format response using unified formatter based on action type
            if action in ("list", "list_by_organization"):
                return self.formatter.format_list_response(
                    items=result.get("credentials", []),
                    action=action,
                    page=result.get("pagination", {}).get("number", 0),
                    size=result.get("pagination", {}).get("size", 20),
                    total_pages=result.get("pagination", {}).get("totalPages", 1),
                    total_items=result.get("pagination", {}).get("totalElements"),
                )
            elif action == "get":
                return self.formatter.format_item_response(
                    item=result,
                    item_id=result.get("id", "unknown"),
                    action="get",
                    next_steps=[
                        "Use 'update' action to modify this credential",
                        "Use 'delete' action to remove this credential",
                        "Use 'list' action to see all credentials",
                    ],
                )
            elif action in ["create", "update", "delete"]:
                return self._format_write_result(action, result)
            else:
                # For other actions like validate, get_agent_summary, etc.
                # Convert dict responses to TextContent for MCP compatibility
                if isinstance(result, dict):
                    import json

                    from mcp.types import TextContent

                    text = json.dumps(result, indent=2)
                    return [TextContent(type="text", text=text)]
                else:
                    return result

        except ToolError:
            # Re-raise ToolError exceptions without modification
            # This preserves helpful error messages with specific suggestions
            raise
        except ReveniumAPIError as e:
            # Convert API errors to proper ToolError format (Layer 4 -> Layer 1)
            logger.error(f"API error in subscriber credentials management: {e}")

            # Map specific API errors to appropriate error codes
            if e.status_code == 400:
                if "Failed to decode hashed Id" in str(e.message) or "Invalid Credential ID" in str(e.message):
                    # Extract the invalid ID from the arguments
                    invalid_id = arguments.get("credential_id", "INVALID_ID")
                    raise ToolError(
                        message=f"Invalid credential ID: '{invalid_id}' is not a valid credential identifier",
                        error_code=ErrorCodes.INVALID_PARAMETER,
                        field="credential_id",
                        value=invalid_id,
                        suggestions=[
                            "Use list() to see all available credential IDs",
                            "Copy the ID exactly from the list results",
                            "Credential IDs are short alphanumeric codes like 'X5oon5', 'mvMYRv', 'GlkRbv'",
                            "Check that you're using the correct ID for the credential you want to access",
                        ],
                    )
                else:
                    raise ToolError(
                        message=f"Invalid request: {e.message}",
                        error_code=ErrorCodes.INVALID_PARAMETER,
                        field="request_data",
                        value=action,
                        suggestions=[
                            "Check that all required parameters are provided",
                            "Verify parameter formats match expected values",
                            "Use get_examples() to see correct usage patterns",
                        ],
                    )
            elif e.status_code == 404:
                raise create_resource_not_found_error(
                    resource_type="credential",
                    resource_id=arguments.get("credential_id", "unknown"),
                    suggestions=[
                        f"Use list() to find valid credential IDs for the '{action}' action",
                        "Credential IDs are short alphanumeric codes (e.g., X5oon5, mvMYRv, GlkRbv)",
                        "Verify the credential ID is correct and the credential has not been deleted",
                    ],
                )
            else:
                raise ToolError(
                    message=f"API error: {e.message}",
                    error_code=ErrorCodes.API_ERROR,
                    field="api_request",
                    value=f"HTTP {e.status_code}",
                    suggestions=[
                        "Check your API credentials and permissions",
                        "Verify the request parameters are correct",
                        "Try the operation again after a brief delay",
                    ],
                )
        except PermissionError:
            # Auth failures must fail closed — never mask as a tool-error envelope.
            raise
        except Exception as e:
            logger.error(f"Unexpected error in subscriber credentials management: {e}")
            raise ToolError(
                message=f"Unexpected error in {action} operation: {str(e)}",
                error_code=ErrorCodes.PROCESSING_ERROR,
                field="operation",
                value=action,
                suggestions=[
                    f"Error type: {type(e).__name__}",
                    "Check that all required parameters are provided",
                    "Use get_examples() to see correct usage patterns",
                    "Try the operation again",
                ],
            )

    def _format_write_result(
        self, action: str, result: Dict[str, Any]
    ) -> List[Union[TextContent, ImageContent, EmbeddedResource]]:
        if result.get("dry_run"):
            validity = "valid" if result.get("ready_to_proceed") else "not valid"
            heading = f"Credential {action} preview (dry run): {validity}; nothing was created"
            return [
                TextContent(type="text", text=f"**{heading}**\n\n{json.dumps(result, indent=2)}")
            ]
        if result.get(_CREATE_CONFIRMED_KEY) is False:
            credential_id = result.get("id", "unknown")
            return self.formatter.format_success_response(
                message=_unconfirmed_create_message(credential_id),
                data=result,
                next_steps=_unconfirmed_create_next_steps(credential_id),
                action=action,
            )
        message = result.get(_UPDATE_MESSAGE_KEY, f"Credential {action} completed successfully")
        data = {key: value for key, value in result.items() if key != _UPDATE_MESSAGE_KEY}
        return self.formatter.format_success_response(message=message, data=data, action=action)

    async def _list_credentials(self, arguments: Dict[str, Any], *, client: ReveniumClient) -> Dict[str, Any]:
        """List subscriber credentials with pagination."""
        # BACK-1270 (items #4 + #5): reject malformed / out-of-range page|size
        # at the tool boundary before they reach the API client. Closes the
        # Pydantic leak (#5) and the size=0/MAX_INT silent-accept (#4).
        arguments = validate_pagination_params(arguments, action="list_credentials")
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = apply_filter_allowlist(
            arguments.get("filters"), _CREDENTIAL_FILTER_MAP, action="list_credentials"
        )

        response = await client.get_credentials(page=page, size=size, **filters)
        credentials = client._extract_embedded_data(response)
        page_info = client._extract_pagination_info(response)

        # SECURITY: Obfuscate sensitive fields in credentials before returning to user
        # This prevents API keys and secrets from being exposed in tool outputs
        obfuscated_credentials = obfuscate_credentials_list(credentials)

        return {
            "action": "list",
            "resource_type": "subscriber_credentials",
            "credentials": obfuscated_credentials,
            "pagination": page_info,
            "total_found": len(credentials),
        }

    async def _list_credentials_by_organization(
        self, arguments: Dict[str, Any], *, client: ReveniumClient
    ) -> Dict[str, Any]:
        """List the credentials one organization holds (BACK-2958).

        Scoped by the organization in the path rather than by the caller's
        team, so it answers "what does this organization hold" — a question the
        team-scoped ``list`` cannot answer.
        """
        organization_id = arguments.get("organization_id") or arguments.get("organizationId")
        if not organization_id:
            raise create_structured_missing_parameter_error(
                parameter_name="organizationId",
                action="list credentials by organization",
                examples={
                    "usage": "list_by_organization(organizationId='OQNBA6J')",
                    "valid_format": "Organization ID should be a string identifier",
                    "how_to_find_it": (
                        "get_customers(action='list', resource_type='organizations'), "
                        "or resolve_organization_name_to_id(name='Acme Inc')"
                    ),
                },
            )

        arguments = validate_pagination_params(
            arguments, action="list_credentials_by_organization"
        )
        page = arguments.get("page", 0)
        size = arguments.get("size", 20)
        filters = apply_filter_allowlist(
            arguments.get("filters"),
            _CREDENTIAL_BY_ORGANIZATION_FILTER_MAP,
            action="list_credentials_by_organization",
        )

        response = await client.get_credentials_by_organization(
            str(organization_id), page=page, size=size, **filters
        )
        credentials = client._extract_embedded_data(response)
        page_info = client._extract_pagination_info(response)

        # SECURITY: same obfuscation the team-scoped listing applies — this
        # path returns the identical credential resources and must not become
        # the way external ids and secrets leak.
        obfuscated_credentials = obfuscate_credentials_list(credentials)

        return {
            "action": "list_by_organization",
            "resource_type": "subscriber_credentials",
            "organization_id": organization_id,
            "credentials": obfuscated_credentials,
            "pagination": page_info,
            "total_found": len(credentials),
        }

    async def _get_credential(self, arguments: Dict[str, Any], *, client: ReveniumClient) -> Dict[str, Any]:
        """Get specific credential by ID."""
        credential_id = arguments.get("credential_id")
        if not credential_id:
            raise create_structured_missing_parameter_error(
                parameter_name="credential_id",
                action="get credential",
                examples={
                    "usage": "get(credential_id='cred_123')",
                    "valid_format": "Credential ID should be a string identifier",
                    "example_ids": ["cred_123", "api_key_456", "secret_789"],
                },
            )

        credential = await client.get_credential_by_id(credential_id)

        # SECURITY: Obfuscate sensitive fields in credential before returning to user
        # This prevents API keys and secrets from being exposed in tool outputs
        obfuscated_credential = obfuscate_credential_data(credential)

        return obfuscated_credential

    @staticmethod
    async def _resolve_for_create(
        raw_value: Any,
        *,
        field: str,
        record: str,
        key: str,
        resolver: Callable[[str], Awaitable[Optional[str]]],
    ) -> str:
        """Turn a create's subscriber_email or organization_name into an id, or refuse.

        Every outcome other than a found id stops the create before the dry
        run or the POST: a credential attached to the wrong subscriber or
        organization bills the wrong customer.
        """
        value = raw_value.strip() if isinstance(raw_value, str) else ""
        if not value:
            raise ToolError(
                message=f"{field} is empty; give the {record} {key} or pass its id",
                error_code=ErrorCodes.MISSING_PARAMETER,
                field=field,
                value=raw_value,
                suggestions=[f"Provide a non-empty {field}, or pass the {record} id instead"],
            )
        try:
            resolved_id = await resolver(value)
        except (PermissionError, ToolError, AuthenticationError):
            raise
        except OrganizationNameUnresolvedError as e:
            raise ToolError(
                message=f"{e.message}; no credential was created",
                error_code=ErrorCodes.INVALID_PARAMETER,
                field=field,
                value=value,
                suggestions=["Pass organizationId instead of organization_name"],
            )
        except Exception as e:
            reason = getattr(e, "message", None) or str(e)
            raise ToolError(
                message=(
                    f"The {record} lookup for {key} '{value}' failed, "
                    f"so no credential was created: {reason}"
                ),
                error_code=ErrorCodes.API_ERROR,
                field=field,
                value=value,
                suggestions=[
                    f"Retry, or pass the {record} id directly instead of {field}",
                ],
            )
        if not resolved_id:
            raise ToolError(
                message=f"No {record} found with {key}: {value}; the credential was not created",
                error_code=ErrorCodes.RESOURCE_NOT_FOUND,
                field=field,
                value=value,
                suggestions=[
                    f"Check the spelling of the {record} {key}",
                    f"List {record}s with get_customers list(resource_type='{record}s')",
                ],
            )
        return resolved_id

    async def _create_credential(self, arguments: Dict[str, Any], *, client: ReveniumClient, dry_run_validator: CredentialDryRunValidator) -> Dict[str, Any]:
        """Create new subscriber credential with enhanced NLP and dry run support."""
        CREDENTIAL_CREATE_FIELDS.refuse_unknown(
            arguments.get("credential_data"), container="credential_data"
        )
        # Check for natural language input first
        text_input = arguments.get("text") or arguments.get("description")
        dry_run = arguments.get("dry_run", False)

        if text_input:
            # Process natural language input
            nlp_result = await self.nlp_processor.process_natural_language(text_input)

            if nlp_result.intent != CredentialIntent.CREATE:
                raise _not_a_create_request_error(nlp_result.intent)

            # Extract credential data from NLP result
            credential_data = self.nlp_processor.extract_credential_data(nlp_result)

            # Merge with any explicitly provided credential_data
            if arguments.get("credential_data"):
                credential_data.update(arguments["credential_data"])
        else:
            credential_data = arguments.get("credential_data")

        # Context7 Fix: Build credential_data from individual parameters if credential_data not provided
        if not credential_data:
            # Check if individual parameters are provided (from MCP signature)
            individual_params = {}
            param_fields = [
                "label",
                "subscriberId",
                "organizationId",
                "externalId",
                "externalSecret",
                "name",
                "tags",
                "subscriptionIds",
            ]

            for field in param_fields:
                if field in arguments and arguments[field] is not None:
                    individual_params[field] = arguments[field]

            if individual_params:
                credential_data = individual_params
                logger.info(
                    f"Context7: Built credential_data from individual parameters: {list(individual_params.keys())}"
                )

        if not credential_data:
            raise create_structured_missing_parameter_error(
                parameter_name="credential_data or individual parameters",
                action="create credential",
                examples={
                    "usage_object": "create(credential_data={'label': 'API Key', 'subscriberId': 'sub_123', 'organizationId': 'org_456', 'externalId': '***YOUR_KEY***', 'externalSecret': '***YOUR_SECRET***'})",
                    "usage_individual": "create(label='API Key', subscriberId='sub_123', organizationId='org_456', externalId='***YOUR_KEY***', externalSecret='***YOUR_SECRET***')",
                    "nlp_usage": "create(text='Create API key for john@company.com at TechCorp with secret abc123')",
                    "required_fields": [
                        "label",
                        "subscriberId",
                        "organizationId",
                        "externalId",
                        "externalSecret",
                    ],
                    "example_data": {
                        "label": "Production API Key",
                        "name": "Production API Key",
                        "subscriberId": "sub_123",
                        "organizationId": "org_456",
                        "externalId": "***YOUR_API_KEY***",
                        "externalSecret": "***YOUR_SECRET***",
                        "tags": ["production", "api"],
                        "subscriptionIds": ["subscription_789"],
                    },
                    "field_mapping": {
                        "label": "Display name for the credential",
                        "name": "Internal name (typically same as label)",
                        "subscriberId": "ID of the subscriber (use resolve_subscriber_email_to_id if needed)",
                        "organizationId": "ID of the organization (use resolve_organization_name_to_id if needed)",
                        "externalId": "External credential identifier",
                        "externalSecret": "Secret/password for the credential",
                        "tags": "Optional array of tags for categorization",
                        "subscriptionIds": "Optional array of subscription IDs to associate",
                    },
                    "billing_safety": "🔒 BILLING SAFETY: Credential creation establishes authentication for billing and usage tracking",
                    "dry_run_option": "Use dry_run=true to validate without creating",
                },
            )

        # The execution path may run a failed call again with these same arguments.
        credential_data = dict(credential_data)
        refuse_masked_create_values(credential_data)

        if "subscriber_email" in credential_data:
            credential_data["subscriberId"] = await self._resolve_for_create(
                credential_data.pop("subscriber_email"),
                field="subscriber_email",
                record="subscriber",
                key="email",
                resolver=client.resolve_subscriber_email_to_id,
            )

        if "organization_name" in credential_data:
            credential_data["organizationId"] = await self._resolve_for_create(
                credential_data.pop("organization_name"),
                field="organization_name",
                record="organization",
                key="name",
                resolver=client.resolve_organization_name_to_id,
            )

        # Perform dry run validation if requested
        if dry_run:
            dry_run_result = await dry_run_validator.validate_create_operation(credential_data)

            # Get business impact analysis
            business_impact = self.business_context.get_billing_impact_explanation(
                "create", credential_data
            )

            # Convert validation issues to dictionaries
            validation_issues = []
            for issue in dry_run_result.validation_issues:
                validation_issues.append(
                    {
                        "severity": issue.severity.value,
                        "field": issue.field,
                        "message": issue.message,
                        "suggestion": issue.suggestion,
                        "business_impact": issue.business_impact,
                    }
                )

            # Convert billing impact to dictionary
            billing_impact_dict = {
                "affected_subscriptions": dry_run_result.billing_impact.affected_subscriptions,
                "metering_impact": dry_run_result.billing_impact.metering_impact,
                "cost_implications": dry_run_result.billing_impact.cost_implications,
                "automation_risk": dry_run_result.billing_impact.automation_risk,
                "recommendations": dry_run_result.billing_impact.recommendations,
            }

            return {
                "action": "create",
                "dry_run": True,
                "validation_result": {
                    "operation": dry_run_result.operation,
                    "valid": dry_run_result.valid,
                    "validation_issues": validation_issues,
                    "billing_impact": billing_impact_dict,
                    "confidence_score": dry_run_result.confidence_score,
                    "next_steps": dry_run_result.next_steps,
                },
                "business_impact": business_impact,
                "preview_data": dry_run_result.preview_data,
                "ready_to_proceed": dry_run_result.valid,
                "next_steps": dry_run_result.next_steps,
            }

        # Validate required fields
        required_fields = [
            "label",
            "subscriberId",
            "organizationId",
            "externalId",
            "externalSecret",
        ]
        missing_fields = [
            field
            for field in required_fields
            if field not in credential_data or not credential_data[field]
        ]

        if missing_fields:
            raise create_structured_validation_error(
                message=f"Missing required fields for credential creation: {', '.join(missing_fields)}",
                field="credential_data",
                value=f"missing: {', '.join(missing_fields)}",
                suggestions=[
                    "Provide all required fields: label, subscriberId, organizationId, externalId, externalSecret",
                    "Use resolve_subscriber_email_to_id() to get subscriberId from email",
                    "Use resolve_organization_name_to_id() to get organizationId from name",
                    "Ensure all required fields have non-empty values",
                    "Use dry_run=true to validate before creating",
                ],
                examples={
                    "required_fields": required_fields,
                    "helper_methods": {
                        "resolve_subscriber": "await client.resolve_subscriber_email_to_id('user@company.com')",
                        "resolve_organization": "await client.resolve_organization_name_to_id('Company Name')",
                    },
                },
            )

        # Set name to label if not provided
        if "name" not in credential_data:
            credential_data["name"] = credential_data["label"]

        # Ensure teamId is set
        if "teamId" not in credential_data:
            credential_data["teamId"] = client.team_id

        # Create the credential
        result = await client.create_credential(credential_data)

        # SECURITY: Obfuscate sensitive fields in created credential before returning to user
        # This prevents API keys and secrets from being exposed in tool outputs
        obfuscated_result = obfuscate_credential_data(result)
        verdict = _create_verdict(credential_data, result)
        if verdict is CreateVerdict.EXISTING_RETURNED:
            raise _existing_credential_error(obfuscated_result)

        # Add business context to result
        obfuscated_result["business_context"] = self.business_context.get_billing_impact_explanation(
            "create", credential_data
        )
        if verdict is CreateVerdict.UNCONFIRMED:
            obfuscated_result[_CREATE_CONFIRMED_KEY] = False

        return obfuscated_result

    async def _update_credential(self, arguments: Dict[str, Any], *, client: ReveniumClient) -> Dict[str, Any]:
        """Update existing subscriber credential using custom merge logic.

        This implementation uses a custom read-modify-write pattern similar to the working
        alerts tool, bypassing PartialUpdateHandler to ensure reliable partial updates.
        """
        credential_id = arguments.get("credential_id")
        credential_data = arguments.get("credential_data")

        # Basic parameter validation
        if not credential_id:
            raise create_structured_missing_parameter_error(
                parameter_name="credential_id",
                action="update credential",
                examples={
                    "usage": "update(credential_id='cred_123', credential_data={'label': 'Updated API Key'})",
                    "note": "✅ Supports partial updates - only provide fields you want to change",
                    "partial_example": "Only the 'label' field will be updated, all other fields remain unchanged",
                },
            )

        if not credential_data:
            raise create_structured_missing_parameter_error(
                parameter_name="credential_data",
                action="update credential",
                examples={
                    "usage": "update(credential_id='cred_123', credential_data={'label': 'Updated API Key'})",
                    "partial_update": "✅ Only provide the fields you want to update",
                    "updatable_fields": [
                        "label",
                        "name",
                        "externalId",
                        "externalSecret",
                        "tags",
                        "subscriptionIds",
                    ],
                    "example_partial": {"label": "New Label"},
                    "example_multiple": {"label": "New Label", "externalId": "new_key_123"},
                    "external_fields": EXTERNAL_FIELDS_ON_UPDATE,
                },
            )

        CREDENTIAL_FIELDS.refuse_unknown(credential_data, container="credential_data")
        logger.info(
            f"Updating credential: {credential_id} with partial data: {list(credential_data.keys())}"
        )

        try:
            # Step 1: Get current credential data (read-modify-write pattern)
            current_credential = await client.get_credential_by_id(credential_id)

            if not current_credential:
                raise create_resource_not_found_error(
                    resource_type="credential",
                    resource_id=credential_id,
                    suggestions=[
                        "Verify the credential ID is correct",
                        "Use list action to see available credentials",
                        "Check if the credential was deleted",
                    ],
                )

            credential_data = without_unchanged_external_fields(credential_data, current_credential)

            # Step 2: Start with current data and apply updates (merge pattern)
            merged_data = stored_fields_to_resend(current_credential)

            # Step 3: Apply field transformations for user-friendly field names
            converted_updates = {}
            for key, value in credential_data.items():
                if key == "label":
                    # Always update both label and name when label is provided
                    converted_updates["label"] = value
                    if "name" not in credential_data:
                        converted_updates["name"] = value
                else:
                    # Pass through other fields as-is
                    converted_updates[key] = value
            _refuse_clearing_stored_tags(credential_id, converted_updates, current_credential)

            # Step 4: Apply the converted updates to the current data
            merged_data.update(converted_updates)

            # Step 5: Ensure required fields have defaults if missing
            if "teamId" not in merged_data or not merged_data["teamId"]:
                merged_data["teamId"] = client.team_id

            # Step 5.5: Extract required IDs from nested objects if not already present
            # The API requires subscriberId and organizationId as direct fields, not nested objects
            if "subscriberId" not in merged_data and "subscriber" in current_credential:
                subscriber_id = current_credential["subscriber"].get("id")
                if subscriber_id:
                    merged_data["subscriberId"] = subscriber_id
                    logger.debug(f"Extracted subscriberId from nested object: {subscriber_id}")

            if "organizationId" not in merged_data and "organization" in current_credential:
                organization_id = current_credential["organization"].get("id")
                if organization_id:
                    merged_data["organizationId"] = organization_id
                    logger.debug(f"Extracted organizationId from nested object: {organization_id}")

            # Ensure critical fields are present for UPDATE operations
            # These fields are required by the API even for partial updates
            required_for_api = ["subscriberId", "organizationId", "externalId"]
            for field in required_for_api:
                if field not in merged_data or merged_data[field] is None:
                    logger.warning(f"Required field '{field}' is missing or null in merged data")
                    # This should not happen if we got the current credential correctly
                    # but let's be defensive

            # Step 6: Preserve subscription associations and other relationship fields
            # The API requires explicit inclusion of subscription data to preserve associations
            if "subscriptions" in current_credential and current_credential["subscriptions"]:
                # Extract the full subscription objects from the current credential
                existing_subscriptions = current_credential["subscriptions"]

                # Only preserve subscriptions if they're not being explicitly updated
                if existing_subscriptions and "subscriptions" not in credential_data:
                    merged_data["subscriptions"] = existing_subscriptions
                    subscription_ids = [
                        sub.get("id", "unknown")
                        for sub in existing_subscriptions
                        if isinstance(sub, dict)
                    ]
                    logger.info(f"Preserving subscription associations: {subscription_ids}")
                else:
                    logger.info(
                        f"Not preserving subscriptions - existing: {len(existing_subscriptions)}, subscriptions in credential_data: {'subscriptions' in credential_data}"
                    )

            # Step 7: Remove fields that shouldn't be sent to the API
            # Include all read-only and relationship fields that the API doesn't accept for updates
            fields_to_remove = [
                "id",
                "createdAt",
                "updatedAt",
                "version",
                "created",
                "updated",
                "team",
                "organization",
                "subscriber",
                "_links",
                "resourceType",
                "identityProvider",
            ]
            final_payload = {k: v for k, v in merged_data.items() if k not in fields_to_remove}

            # Remove any fields with None values that might cause API issues
            # BUT preserve required fields and important relationship fields even if they are None
            required_fields = [
                "label",
                "name",
                "subscriberId",
                "organizationId",
                "externalId",
                "externalSecret",
                "teamId",
            ]
            relationship_fields = ["subscriptions", "tags"]  # Fields that preserve relationships
            preserve_fields = required_fields + relationship_fields
            final_payload = {
                k: v for k, v in final_payload.items() if v is not None or k in preserve_fields
            }

            # Step 8: Call the API with complete merged data
            logger.info(
                f"Updating credential {credential_id} with merged payload keys: {list(final_payload.keys())}"
            )
            logger.debug("Full payload: {}", redact_secret_fields(final_payload))
            updated_credential = await client.update_credential(credential_id, final_payload)
            outcome = _update_outcome(
                credential_id, converted_updates, current_credential, final_payload, updated_credential
            )

            logger.info(f"Successfully updated credential: {credential_id}")

            # SECURITY: Obfuscate sensitive fields in updated credential before returning to user
            # This prevents API keys and secrets from being exposed in tool outputs
            obfuscated_credential = obfuscate_credential_data(updated_credential)

            # Prepare result with business context
            result = {
                "action": "update",
                "resource_type": "subscriber_credentials",
                "credential_id": credential_id,
                "data": obfuscated_credential,
                "updated_fields": outcome.updated_fields,
                "unconfirmed_fields": outcome.unconfirmed_fields,
                "replaced_fields": outcome.replaced_fields,
                _UPDATE_MESSAGE_KEY: outcome.message,
                "business_context": self.business_context.get_billing_impact_explanation(
                    "update", credential_data
                ),
            }

            return result

        except Exception as e:
            logger.error(f"Failed to update credential {credential_id}: {e}")
            logger.error(f"Exception type: {type(e)}")
            logger.error(f"Exception details: {str(e)}")

            # Enhanced error handling with more specific information
            if hasattr(e, "error_code"):
                # Re-raise structured errors as-is
                raise
            elif hasattr(e, "status_code"):
                # Handle API errors with status codes
                raise ToolError(
                    message=f"API error updating credential: HTTP {e.status_code} - {str(e)}",
                    error_code=ErrorCodes.API_ERROR,
                    field="credential_update",
                    value=credential_id,
                    suggestions=[
                        f"API returned HTTP {e.status_code}",
                        "Check that the credential ID exists and is accessible",
                        "Verify the update data format is correct",
                        "Ensure you have permission to update this credential",
                    ],
                )
            else:
                # Handle other errors with more context
                raise ToolError(
                    message=f"Failed to update credential {credential_id}: {str(e)}",
                    error_code=ErrorCodes.PROCESSING_ERROR,
                    field="credential_update",
                    value=credential_id,
                    suggestions=[
                        f"Error type: {type(e).__name__}",
                        "Check that the credential ID exists",
                        "Verify the update data format is correct",
                        "Ensure you have permission to update this credential",
                        "Try the operation again",
                    ],
                )

    async def _delete_credential(self, arguments: Dict[str, Any], *, client: ReveniumClient) -> Dict[str, Any]:
        """Delete subscriber credential."""
        credential_id = arguments.get("credential_id")
        if not credential_id:
            raise create_structured_missing_parameter_error(
                parameter_name="credential_id",
                action="delete credential",
                examples={
                    "usage": "delete(credential_id='cred_123')",
                    "valid_format": "Credential ID should be a string identifier",
                    "example_ids": ["cred_123", "api_key_456", "secret_789"],
                    "warning": "This action permanently removes the credential",
                    "billing_safety": "🔒 BILLING SAFETY: Credential deletion permanently affects authentication for billing and usage tracking",
                },
            )

        await client.delete_credential(credential_id)
        return {
            "action": "delete",
            "resource_type": "subscriber_credentials",
            "credential_id": credential_id,
            "status": "deleted",
            "message": "Credential deleted successfully",
        }

    # Metadata Provider Implementation (fixes FINDING #1: Tool Introspection Metadata Inconsistency)
    async def _get_supported_actions(self) -> List[str]:
        """Get supported actions for tool introspection."""
        return [
            "list",
            "list_by_organization",
            "get",
            "create",
            "update",
            "delete",
            "get_capabilities",
            "get_examples",
            "validate",
            "get_agent_summary",
            "parse_natural_language",
            "get_business_guidance",
            "get_onboarding_checklist",
            "get_troubleshooting_guide",
            "analyze_billing_impact",
            "get_subscription_details",
            "get_product_details",
            "resolve_subscriber_email_to_id",
            "resolve_organization_name_to_id",
        ]

    async def _get_tool_capabilities(self) -> List[ToolCapability]:
        """Get tool capabilities for tool introspection."""
        from ..introspection.metadata import ToolCapability

        return [
            ToolCapability(
                name="CRUD Operations",
                description="Full create, read, update, delete operations for subscriber credentials with partial update support",
                parameters={
                    "list": {
                        "page": "int",
                        "size": "int",
                        "filters": "dict (optional) — valid keys: query, sort, type",
                    },
                    "list_by_organization": {
                        "organizationId": "str (organization_id also accepted)",
                        "page": "int",
                        "size": "int",
                        "filters": "dict (optional) — valid keys: query, sort",
                    },
                    "get": {"credential_id": "str"},
                    "create": {"credential_data": "dict", "dry_run": "bool"},
                    "update": {
                        "credential_id": "str",
                        "credential_data": f"dict. {EXTERNAL_FIELDS_ON_UPDATE}",
                    },
                    "delete": {"credential_id": "str"},
                },
                examples=[
                    "list(page=0, size=20)",
                    "create(credential_data={'label': 'API Key', 'externalId': 'key123'})",
                    "update(credential_id='cred_123', credential_data={'label': 'Updated Key'})",
                    "update(credential_id='cred_123', credential_data={'externalId': 'new_key_456'})",
                    "update(credential_id='cred_123', credential_data={'label': 'New Label', 'externalSecret': 'new_secret'})",
                ],
            ),
            ToolCapability(
                name="Enhanced NLP Support",
                description="Natural language processing for credential operations",
                parameters={
                    "parse_natural_language": {"text": "str"},
                    "get_agent_summary": {},
                },
                examples=[
                    "parse_natural_language(text='Create API key for customer billing')",
                    "get_agent_summary()",
                ],
            ),
            ToolCapability(
                name="Business Context",
                description="Business guidance and billing impact analysis",
                parameters={
                    "get_business_guidance": {"scenario": "str"},
                    "get_onboarding_checklist": {"customer_info": "dict"},
                    "get_troubleshooting_guide": {"issue_description": "str"},
                    "analyze_billing_impact": {"operation": "str", "credential_data": "dict"},
                },
                examples=[
                    "get_business_guidance(scenario='new_customer_onboarding')",
                    "analyze_billing_impact(operation='create', credential_data={...})",
                ],
            ),
            ToolCapability(
                name="Hierarchy Navigation",
                description="Navigate billing hierarchy relationships",
                parameters={
                    "get_subscription_details": {"credential_id": "str"},
                    "get_product_details": {"credential_id": "str"},
                },
                examples=[
                    "get_subscription_details(credential_id='cred_123')",
                    "get_product_details(credential_id='cred_123')",
                ],
            ),
            ToolCapability(
                name="Validation and Testing",
                description="Comprehensive validation and dry-run capabilities",
                parameters={
                    "validate": {"credential_data": "dict"},
                    "get_capabilities": {},
                    "get_examples": {"example_type": "str"},
                },
                examples=[
                    "validate(credential_data={'label': 'Test', 'externalId': 'test123'})",
                    "get_examples(example_type='basic')",
                ],
            ),
        ]
