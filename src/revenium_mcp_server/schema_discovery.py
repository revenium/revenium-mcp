"""Schema Discovery and Capabilities for Agent-Friendly MCP Design.

This module provides comprehensive schema discovery, examples, and validation
capabilities to make the MCP server much more agent-friendly.
"""

from typing import Any, Dict, List, Optional, cast

from loguru import logger

from .models import (
    BillingPeriod,
    Currency,
    TrialPeriod,
)
from .common.customer_fields import (
    CUSTOMER_BUSINESS_RULES,
    CUSTOMER_TYPES,
    ORGANIZATION_TYPES,
    SUBSCRIBER_ROLES,
    USER_ROLES,
    customer_create_schema,
)
from .common.subscription_create_fields import (
    OPTIONAL_SUBSCRIPTION_CREATE_FIELDS,
    REQUIRED_SUBSCRIPTION_CREATE_FIELDS,
    SUBSCRIPTION_CREATE_RULES,
)

#: The subscription template names, in template order; get_examples takes one.
SUBSCRIPTION_EXAMPLE_TYPES = (
    "monthly_billing",
    "trial_period",
    "annual_billing",
    "enterprise_custom",
)


class SchemaDiscoveryEngine:
    """Provides comprehensive schema discovery and capabilities for agents."""

    def __init__(self) -> None:
        self.capabilities: Dict[str, Any] = {}
        self.examples: Dict[str, List[Dict[str, Any]]] = {}
        self.validation_rules: Dict[str, Dict[str, Any]] = {}

    def get_capabilities(self, resource_type: str) -> Dict[str, Any]:
        """Get comprehensive capabilities and schema information.

        Args:
            resource_type: Type of resource (subscriptions, customers)

        Returns:
            Complete capabilities schema
        """
        logger.info(f"Getting capabilities for resource type: {resource_type}")

        if resource_type not in self.capabilities:
            return {
                "error": f"Unknown resource type: {resource_type}",
                "available_types": list(self.capabilities.keys()),
            }

        return cast(Dict[str, Any], self.capabilities[resource_type])

    def get_examples(
        self, resource_type: str, example_type: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get examples and templates for creating resources.

        Args:
            resource_type: Type of resource (subscriptions, customers)
            example_type: Optional filter for specific example types

        Returns:
            Examples and templates
        """
        logger.info(f"Getting examples for {resource_type}, type: {example_type}")

        if resource_type not in self.examples:
            return {
                "error": f"No examples available for resource type: {resource_type}",
                "available_types": list(self.examples.keys()),
            }

        examples = self.examples[resource_type]

        if example_type:
            filtered_examples = [ex for ex in examples if ex.get("type") == example_type]
            return {"examples": filtered_examples}

        return {"examples": examples}


class SubscriptionSchemaDiscovery(SchemaDiscoveryEngine):
    """Subscription-specific schema discovery and validation capabilities."""

    def __init__(self) -> None:
        super().__init__()
        # Add subscription-specific capabilities to the base capabilities
        self.capabilities["subscriptions"] = self._build_subscription_capabilities()
        self.examples["subscriptions"] = self._build_subscription_examples()
        self.validation_rules["subscriptions"] = self._build_subscription_validation_rules()

    def get_subscription_capabilities(self) -> Dict[str, Any]:
        """Get comprehensive subscription schema capabilities."""
        return cast(Dict[str, Any], self.capabilities["subscriptions"])

    def get_subscription_examples(self, example_type: Optional[str] = None) -> Dict[str, Any]:
        """Get subscription creation examples, only the named template when one is given.

        Subscription templates carry their name under ``example_type``, not the
        ``type`` key the shared ``get_examples`` filter reads.
        """
        examples = self.examples["subscriptions"]
        if example_type:
            examples = [ex for ex in examples if ex.get("example_type") == example_type]
        return {"examples": examples}

    def validate_subscription_configuration(
        self, config_data: Dict[str, Any], dry_run: bool = True, client: Any = None
    ) -> Dict[str, Any]:
        """Validate subscription configuration with detailed feedback."""
        logger.info(f"Validating subscription configuration (dry_run: {dry_run})")

        # Basic validation for subscription configuration
        validation_result: Dict[str, Any] = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "suggestions": [],
            "dry_run": dry_run,
        }

        # Check required fields
        required_fields = ["product_id", "name"]
        for field in required_fields:
            if field not in config_data:
                validation_result["valid"] = False
                validation_result["errors"].append(
                    {
                        "field": field,
                        "error": f"Required field '{field}' is missing",
                        "suggestion": f"Add '{field}' field to your configuration",
                    }
                )

        # Enhanced validation: Check if product exists (if client is provided)
        if client and "product_id" in config_data:
            try:
                import asyncio

                # Check if we're in an async context
                try:
                    loop = asyncio.get_running_loop()
                    # We're in an async context, but this is a sync method
                    # Add a warning instead of trying to make async call
                    validation_result["warnings"].append(
                        "Product existence validation skipped - use async validation for complete checking"
                    )
                except RuntimeError:
                    # Not in async context, can't validate product existence
                    validation_result["warnings"].append(
                        "Product existence validation requires async context"
                    )
            except Exception as e:
                logger.debug(f"Could not validate product existence: {e}")
                validation_result["warnings"].append("Product existence validation unavailable")

        # REMOVED: Subscription status validation - status field NOT FOUND in actual Revenium API responses
        # The API does not return or accept a status field for subscription objects

        # Add suggestions for improvement
        if validation_result["valid"]:
            validation_result["suggestions"].append(
                {
                    "type": "success",
                    "message": "Subscription configuration is valid and ready for creation",
                    "next_steps": [
                        "Use 'create' action to create this subscription",
                        "Ensure the product_id exists and is active",
                    ],
                }
            )

        return validation_result

    def _build_subscription_capabilities(self) -> Dict[str, Any]:
        """Build comprehensive subscription capabilities schema."""
        return {
            # REMOVED: "subscription_statuses" - NOT FOUND in actual Revenium API responses
            # The API does not return a status field for subscription objects
            "billing_periods": [period.value for period in BillingPeriod],
            "trial_periods": [trial.value for trial in TrialPeriod],
            "currencies": [currency.value for currency in Currency],
            "schema": {
                "subscription_data": {
                    "required": list(REQUIRED_SUBSCRIPTION_CREATE_FIELDS),
                    "optional": list(OPTIONAL_SUBSCRIPTION_CREATE_FIELDS),
                    # REMOVED: "status" - NOT FOUND in actual API
                    "date_fields": {
                        "expiration": "When the subscription ends (ISO 8601 date-time)",
                    },
                }
            },
            "field_constraints": {
                "name": {"min_length": 1, "max_length": 255},
                "product_id": {"required": True},
                "dates": {"format": "ISO 8601 (YYYY-MM-DDTHH:MM:SSZ)"},
            },
            # REMOVED: lifecycle_states - status field NOT FOUND in actual API
            "business_rules": list(SUBSCRIPTION_CREATE_RULES),
        }

    def _build_subscription_examples(self) -> List[Dict[str, Any]]:
        """Build subscription create templates holding only fields the create stores."""
        return [
            {
                "name": "Basic Monthly Subscription",
                "example_type": "monthly_billing",  # This is example metadata, not an API field
                "description": "Simple monthly subscription for a SaaS product",
                "use_case": "Standard monthly billing for software services",
                "template": {
                    "product_id": "prod_12345678-1234-1234-1234-123456789012",
                    "clientEmailAddress": "user@company.com",
                    "name": "Premium Plan Subscription",
                    "tags": ["premium"],
                },
            },
            {
                "name": "Trial Subscription",
                "example_type": "trial_period",  # This is example metadata, not an API field
                "description": "Subscription on a product that offers a trial",
                "use_case": "Free trial before paid subscription; the platform sets the trial end",
                "template": {
                    "product_id": "prod_12345678-1234-1234-1234-123456789012",
                    "clientEmailAddress": "trial@company.com",
                    "name": "Enterprise Trial",
                    "tags": ["trial"],
                },
            },
            {
                "name": "Annual Subscription",
                "example_type": "annual_billing",  # This is example metadata, not an API field
                "description": "Yearly subscription that ends on a set date",
                "use_case": "Annual billing with a fixed end date",
                "template": {
                    "product_id": "prod_12345678-1234-1234-1234-123456789012",
                    "clientEmailAddress": "billing@company.com",
                    "name": "Annual Premium Plan",
                    "expiration": "2027-12-31T23:59:59Z",
                    "tags": ["annual"],
                },
            },
            {
                "name": "Enterprise Subscription",
                "example_type": "enterprise_custom",  # This is example metadata, not an API field
                "description": "Enterprise subscription with a contract end date",
                "use_case": "Large organization on a multi-year contract",
                "template": {
                    "product_id": "prod_12345678-1234-1234-1234-123456789012",
                    "clientEmailAddress": "enterprise@company.com",
                    "name": "Enterprise Custom Plan",
                    "expiration": "2028-12-31T23:59:59Z",
                    "tags": ["enterprise", "contract"],
                },
            },
        ]

    def _build_subscription_validation_rules(self) -> Dict[str, Any]:
        """Build subscription-specific validation rules."""
        return {
            "required": list(REQUIRED_SUBSCRIPTION_CREATE_FIELDS),
            "optional": list(OPTIONAL_SUBSCRIPTION_CREATE_FIELDS),
            # REMOVED: "status" - NOT FOUND in actual API
            "field_validation": {
                "product_id": {
                    "type": "string",
                    "description": "Must be a valid product ID that exists in the system",
                },
                "clientEmailAddress": {
                    "type": "string",
                    "format": "email",
                    "description": "Email address of the client for billing and subscription management",
                },
                "name": {
                    "type": "string",
                    "min_length": 1,
                    "max_length": 255,
                    "description": "Subscription name must be unique within organization",
                },
                "expiration": {
                    "type": "string",
                    "format": "ISO 8601 date-time",
                    "examples": ["2027-12-31T23:59:59Z"],
                },
            },
            "business_rules": list(SUBSCRIPTION_CREATE_RULES),
        }


class CustomerSchemaDiscovery(SchemaDiscoveryEngine):
    """Customer-specific schema discovery and validation capabilities."""

    def __init__(self) -> None:
        super().__init__()
        # Add customer-specific capabilities to the base capabilities
        self.capabilities["customers"] = self._build_customer_capabilities()
        self.examples["customers"] = self._build_customer_examples()
        self.validation_rules["customers"] = self._build_customer_validation_rules()

    def get_customer_capabilities(self) -> Dict[str, Any]:
        """Get comprehensive customer schema capabilities."""
        return cast(Dict[str, Any], self.capabilities["customers"])

    def get_customer_examples(self, example_type: Optional[str] = None) -> Dict[str, Any]:
        """Get customer creation examples and templates."""
        return self.get_examples("customers", example_type)

    def customer_create_advice(
        self, config_data: Dict[str, Any], resource_type: str
    ) -> Dict[str, List[str]]:
        """The warnings and next steps for customer create data, with no verdict on it.

        Whether the data may be created is ``checked_customer_create``'s answer in the
        customers tool, which this module cannot import, so nothing here calls data valid.
        """
        warnings: List[str] = []
        email = config_data.get("email") if resource_type in ("users", "subscribers") else None
        if isinstance(email, str) and ("@" not in email or "." not in email):
            warnings.append(
                f"Email '{email}' may not be valid - ensure it follows standard email format"
            )

        return {
            "warnings": warnings,
            "next_steps": [
                f"Use 'create' action to create this {resource_type[:-1]}",
                f"Consider adding optional fields for better {resource_type} management",
                f"Review {resource_type} permissions and access controls",
            ],
        }

    def _build_customer_capabilities(self) -> Dict[str, Any]:
        """Build comprehensive customer capabilities schema."""
        return {
            "resource_types": list(CUSTOMER_TYPES),
            "user_roles": list(USER_ROLES),
            "organization_types": list(ORGANIZATION_TYPES),
            "schemas": {
                "users": {
                    **customer_create_schema("users"),
                    "field_types": {
                        "email": "string (email format)",
                        "firstName": "string",
                        "lastName": "string",
                        "roles": f"array of strings ({', '.join(USER_ROLES)})",
                        "phoneNumber": "string",
                        "teamIds": "array of team ids",
                        "homepagePreference": "string (the user's homepage, for example PRODUCTS)",
                        "primaryUser": "boolean (whether this is the primary user of the account)",
                        "subscriberId": "string (the ID of the subscriber)",
                        "canAuthorReports": "boolean (whether a ROLE_READ_ONLY user may author saved reports)",
                    },
                },
                "subscribers": {
                    **customer_create_schema("subscribers"),
                    "field_types": {
                        "email": "string (email format)",
                        "firstName": "string",
                        "lastName": "string",
                        "organizationIds": "array of organization ids",
                        "roles": f"array of strings ({', '.join(SUBSCRIBER_ROLES)})",
                        "phoneNumber": "string",
                        "subscriberId": "string (your own id for the subscriber)",
                    },
                },
                "organizations": {
                    **customer_create_schema("organizations"),
                    "field_types": {
                        "name": "string",
                        "externalId": "string",
                        "billingEmail": "string (email format)",
                        "billingPhoneNumber": "string",
                        "emailAddress": "string (email format)",
                        "phoneNumber": "string",
                        "address1": "string",
                        "address2": "string",
                        "city": "string",
                        "state": "string",
                        "postalCode": "string",
                        "country": "string",
                        "url": "string (URL)",
                        "logo": "string (URL of the logo image)",
                        "currency": "string (e.g. USD)",
                        "remittanceInstructions": "string",
                        "domainAliases": "array of domain names",
                        "parentId": "string (organization id)",
                        "types": f"array of strings ({', '.join(ORGANIZATION_TYPES)})",
                        "metadata": "string of name=value pairs separated by commas",
                        "sourceAutoDiscoveryEnabled": "boolean (discover API sources automatically)",
                        "elementDefinitionAutoDiscoveryEnabled": (
                            "boolean (discover metering element definitions automatically; "
                            "auto_generate sets true when omitted)"
                        ),
                    },
                },
                "teams": {
                    **customer_create_schema("teams"),
                    "field_types": {
                        "name": "string",
                        "billingEmail": "string (email format)",
                        "emailAddress": "string (email format)",
                        "phoneNumber": "string",
                        "url": "string (URL)",
                        "currency": "string (e.g. USD)",
                        "parentId": "string (team id)",
                        "metadata": "string of name=value pairs separated by commas",
                    },
                },
            },
            "field_constraints": {
                "email": {"format": "email"},
                "name": {"min_length": 1, "max_length": 255},
            },
            "business_rules": list(CUSTOMER_BUSINESS_RULES),
        }

    def _build_customer_examples(self) -> List[Dict[str, Any]]:
        """Build customer examples whose templates carry only fields the resource has."""
        return [
            {
                "name": "Basic User Account",
                "type": "user_basic",
                "description": "Simple user account creation",
                "use_case": "Create a basic user account for platform access",
                "resource_type": "users",
                "template": {
                    "email": "john.doe@company.com",
                    "firstName": "John",
                    "lastName": "Doe",
                    "roles": ["ROLE_API_CONSUMER"],
                },
            },
            {
                "name": "Organization Admin User",
                "type": "user_admin",
                "description": "User with administrative privileges",
                "use_case": "Create an admin user for organization management",
                "resource_type": "users",
                "template": {
                    "email": "admin@company.com",
                    "firstName": "Jane",
                    "lastName": "Smith",
                    "roles": ["ROLE_TENANT_ADMIN"],
                },
            },
            {
                "name": "Subscriber",
                "type": "subscriber_basic",
                "description": "Subscriber in one organization",
                "use_case": "Create a subscriber that usage and billing are attributed to",
                "resource_type": "subscribers",
                "template": {
                    "email": "subscriber@company.com",
                    "firstName": "Pat",
                    "lastName": "Lee",
                    "organizationIds": ["<organization id>"],
                    "roles": ["ROLE_API_CONSUMER"],
                },
            },
            {
                "name": "Subscriber With Your Own Id",
                "type": "subscriber_external_id",
                "description": "Subscriber carrying the id your own system knows it by",
                "use_case": "Create a subscriber you can look up by your CRM id",
                "resource_type": "subscribers",
                "template": {
                    "email": "trial@startup.com",
                    "firstName": "Sam",
                    "lastName": "Rivera",
                    "subscriberId": "crm-4821",
                    "organizationIds": ["<organization id>"],
                    "roles": ["ROLE_API_CONSUMER"],
                },
            },
            {
                "name": "Business Organization",
                "type": "organization_business",
                "description": "Standard business organization",
                "use_case": "Create a business organization for customer management",
                "resource_type": "organizations",
                "template": {
                    "name": "Acme Corporation",
                    "externalId": "acme-corp-001",
                    "address1": "456 Corporate Blvd",
                    "city": "Austin",
                    "state": "TX",
                    "postalCode": "73301",
                    "country": "US",
                    "phoneNumber": "+1-555-123-4567",
                    "emailAddress": "contact@acme.com",
                    "url": "https://acme.com",
                    "currency": "USD",
                    "metadata": "founded=2010, industry=technology, employees=150",
                    "types": ["CONSUMER"],
                },
            },
            {
                "name": "Enterprise Organization",
                "type": "organization_enterprise",
                "description": "Large enterprise organization with hierarchy",
                "use_case": "Create an enterprise organization with parent-child structure",
                "resource_type": "organizations",
                "template": {
                    "name": "Global Tech Solutions",
                    "externalId": "global-tech-001",
                    "address1": "1000 Enterprise Way",
                    "city": "Seattle",
                    "state": "WA",
                    "postalCode": "98101",
                    "country": "US",
                    "phoneNumber": "+1-555-987-6543",
                    "emailAddress": "enterprise@globaltech.com",
                    "url": "https://globaltech.com",
                    "currency": "USD",
                    "metadata": "segment=enterprise, industry=technology, region=global",
                    "types": ["CONSUMER"],
                },
            },
            {
                "name": "Development Team",
                "type": "team_development",
                "description": "Software development team",
                "use_case": "Create a development team",
                "resource_type": "teams",
                "template": {
                    "name": "Backend Development",
                    "metadata": "stack=python, sprint_length=2_weeks",
                },
            },
        ]

    def _build_customer_validation_rules(self) -> Dict[str, Any]:
        """Build customer-specific validation rules."""
        return {
            "users": {
                **customer_create_schema("users"),
                "field_validation": {
                    "email": {"format": "email", "unique": True},
                },
            },
            "subscribers": {
                **customer_create_schema("subscribers"),
                "field_validation": {
                    "email": {"format": "email", "unique": True},
                },
            },
            "organizations": {
                **customer_create_schema("organizations"),
                "field_validation": {
                    "name": {"min_length": 1, "max_length": 255},
                },
            },
            "teams": {
                **customer_create_schema("teams"),
                "field_validation": {
                    "name": {"min_length": 1, "max_length": 255},
                },
            },
        }
