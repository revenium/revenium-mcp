"""Natural Language Processing for AI Agent Interactions.

This module provides sophisticated NLP capabilities for parsing natural language
queries from AI agents and translating them into structured API calls, as well as
generating natural language responses from API data.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from loguru import logger


class Intent(str, Enum):
    """Intent classification for natural language queries."""

    CREATE = "create"
    LIST = "list"
    GET = "get"
    UPDATE = "update"
    DELETE = "delete"
    ANALYTICS = "analytics"
    TRENDS = "trends"
    TOP_ALERTS = "top_alerts"
    PERFORMANCE = "performance"
    CLEAR = "clear"
    BULK_UPDATE = "bulk_update"
    UNKNOWN = "unknown"


class ResourceType(str, Enum):
    """Resource type classification."""

    ANOMALIES = "anomalies"
    ALERTS = "alerts"
    UNKNOWN = "unknown"


@dataclass
class ParsedQuery:
    """Structured representation of a parsed natural language query."""

    intent: Intent
    resource_type: ResourceType
    parameters: Dict[str, Any]
    confidence: float
    original_query: str
    entities: Dict[str, Any]

    def to_api_call(self) -> Dict[str, Any]:
        """Convert parsed query to API call parameters."""
        api_params = {"action": self.intent.value, "resource_type": self.resource_type.value}

        # Add extracted parameters
        api_params.update(self.parameters)

        return api_params


class NLPProcessor:
    """Advanced Natural Language Processor for anomaly and alert management."""

    def __init__(self) -> None:
        """Initialize the NLP processor with patterns and mappings."""
        self.intent_patterns = self._build_intent_patterns()
        self.entity_patterns = self._build_entity_patterns()
        self.time_patterns = self._build_time_patterns()
        self.severity_mapping = self._build_severity_mapping()
        self.status_mapping = self._build_status_mapping()

    def parse_query(self, query: str) -> ParsedQuery:
        """Parse a natural language query into structured components.

        Args:
            query: Natural language query string

        Returns:
            ParsedQuery object with extracted intent, entities, and parameters
        """
        logger.info(f"Parsing query: {query}")

        # Normalize query
        normalized_query = self._normalize_query(query)

        # Extract intent
        intent, intent_confidence = self._extract_intent(normalized_query)

        # Extract resource type
        resource_type, resource_confidence = self._extract_resource_type(normalized_query)

        # Extract entities and parameters
        entities = self._extract_entities(normalized_query)
        parameters = self._build_parameters(normalized_query, intent, entities)

        # Calculate overall confidence
        confidence = min(intent_confidence, resource_confidence)

        return ParsedQuery(
            intent=intent,
            resource_type=resource_type,
            parameters=parameters,
            confidence=confidence,
            original_query=query,
            entities=entities,
        )

    def generate_response(self, data: Any, query_context: Optional[ParsedQuery] = None) -> str:
        """Generate natural language response from API data.

        Args:
            data: API response data
            query_context: Original parsed query for context

        Returns:
            Natural language response string
        """
        if query_context:
            logger.info(f"Generating response for intent: {query_context.intent}")

        # Handle different response types based on data structure
        if isinstance(data, dict):
            if "items" in data and "pagination" in data:
                return self._generate_list_response(data, query_context)
            elif "id" in data and "name" in data:
                return self._generate_item_response(data, query_context)
            elif "error" in data:
                return self._generate_error_response(data, query_context)
            else:
                return self._generate_generic_response(data, query_context)
        elif isinstance(data, list):
            return self._generate_list_response({"items": data}, query_context)
        else:
            return self._generate_generic_response(data, query_context)

    def _normalize_query(self, query: str) -> str:
        """Normalize query text for better processing."""
        # Convert to lowercase
        normalized = query.lower().strip()

        # Remove extra whitespace
        normalized = re.sub(r"\s+", " ", normalized)

        # Expand contractions
        contractions = {
            "can't": "cannot",
            "won't": "will not",
            "don't": "do not",
            "didn't": "did not",
            "haven't": "have not",
            "hasn't": "has not",
            "isn't": "is not",
            "aren't": "are not",
            "wasn't": "was not",
            "weren't": "were not",
            "i'm": "i am",
            "you're": "you are",
            "we're": "we are",
            "they're": "they are",
            "i've": "i have",
            "you've": "you have",
            "we've": "we have",
            "they've": "they have",
            "i'll": "i will",
            "you'll": "you will",
            "we'll": "we will",
            "they'll": "they will",
        }

        for contraction, expansion in contractions.items():
            normalized = normalized.replace(contraction, expansion)

        return normalized

    def _extract_intent(self, query: str) -> Tuple[Intent, float]:
        """Extract intent from normalized query."""
        intent_scores = {}

        for intent, patterns in self.intent_patterns.items():
            score = 0
            for pattern in patterns:
                if re.search(pattern, query):
                    score += 1

            if score > 0:
                # Normalize score by number of patterns
                intent_scores[intent] = score / len(patterns)

        if not intent_scores:
            return Intent.UNKNOWN, 0.0

        # Get intent with highest score
        best_intent = max(intent_scores, key=lambda k: intent_scores[k])
        confidence = intent_scores[best_intent]

        return Intent(best_intent), confidence

    def _extract_resource_type(self, query: str) -> Tuple[ResourceType, float]:
        """Extract resource type from normalized query."""
        anomaly_patterns = [
            r"\banomal(y|ies)\b",
            r"\bmonitor(s|ing)?\b",
            r"\bdetection\b",
            r"\brule(s)?\b",
            r"\bthreshold(s)?\b",
        ]

        alert_patterns = [
            r"\balert(s)?\b",
            r"\bnotification(s)?\b",
            r"\btrigger(s|ed)?\b",
            r"\bfired?\b",
            r"\bincident(s)?\b",
        ]

        anomaly_score = sum(1 for pattern in anomaly_patterns if re.search(pattern, query))
        alert_score = sum(1 for pattern in alert_patterns if re.search(pattern, query))

        if anomaly_score > alert_score:
            confidence = anomaly_score / len(anomaly_patterns)
            return ResourceType.ANOMALIES, confidence
        elif alert_score > 0:
            confidence = alert_score / len(alert_patterns)
            return ResourceType.ALERTS, confidence
        else:
            return ResourceType.UNKNOWN, 0.0

    def _extract_entities(self, query: str) -> Dict[str, Any]:
        """Extract named entities from the query."""
        entities = {}

        # Extract time entities
        time_entity = self._extract_time_entity(query)
        if time_entity:
            entities.update(time_entity)

        # Extract severity entities
        severity = self._extract_severity(query)
        if severity:
            entities["severity"] = severity

        # Extract status entities
        status = self._extract_status(query)
        if status:
            entities["status"] = status

        # Extract numeric entities
        numbers = self._extract_numbers(query)
        if numbers:
            entities["numbers"] = numbers

        # Extract team entities
        team = self._extract_team(query)
        if team:
            entities["team_id"] = team

        # Extract anomaly/alert IDs
        ids = self._extract_ids(query)
        if ids:
            entities["ids"] = ids

        return entities

    def _extract_time_entity(self, query: str) -> Optional[Dict[str, Any]]:
        """Extract time-related entities from query."""
        time_info = {}

        # Check for relative time patterns
        for pattern, extractor in self.time_patterns.items():
            match = re.search(pattern, query)
            if match:
                time_info.update(extractor(match))
                break

        # Check for specific dates
        date_patterns = [
            r"(\d{4}-\d{2}-\d{2})",  # YYYY-MM-DD
            r"(\d{1,2}/\d{1,2}/\d{4})",  # MM/DD/YYYY
            r"(\d{1,2}-\d{1,2}-\d{4})",  # MM-DD-YYYY
        ]

        for pattern in date_patterns:
            match = re.search(pattern, query)
            if match:
                try:
                    date_str = match.group(1)
                    if "-" in date_str and len(date_str.split("-")[0]) == 4:
                        # YYYY-MM-DD format
                        date_obj = datetime.strptime(date_str, "%Y-%m-%d")
                    elif "/" in date_str:
                        # MM/DD/YYYY format
                        date_obj = datetime.strptime(date_str, "%m/%d/%Y")
                    else:
                        # MM-DD-YYYY format
                        date_obj = datetime.strptime(date_str, "%m-%d-%Y")

                    time_info["specific_date"] = date_obj.date().isoformat()
                except ValueError:
                    continue
                break

        return time_info if time_info else None

    def _extract_severity(self, query: str) -> Optional[str]:
        """Extract severity level from query."""
        for severity, patterns in self.severity_mapping.items():
            for pattern in patterns:
                if re.search(pattern, query):
                    return severity
        return None

    def _extract_status(self, query: str) -> Optional[str]:
        """Extract status from query."""
        for status, patterns in self.status_mapping.items():
            for pattern in patterns:
                if re.search(pattern, query):
                    return status
        return None

    def _extract_numbers(self, query: str) -> List[int]:
        """Extract numeric values from query."""
        # Find all numbers in the query
        numbers = re.findall(r"\b\d+\b", query)
        return [int(num) for num in numbers]

    def _extract_team(self, query: str) -> Optional[str]:
        """Extract team identifier from query."""
        team_patterns = [
            r"\bteam[:\s]+([a-zA-Z0-9\-_]+)",
            r"\bfor\s+team\s+([a-zA-Z0-9\-_]+)",
            r"\bteam-([a-zA-Z0-9\-_]+)",
        ]

        for pattern in team_patterns:
            match = re.search(pattern, query)
            if match:
                return match.group(1)

        return None

    def _extract_ids(self, query: str) -> List[str]:
        """Extract anomaly or alert IDs from query."""
        id_patterns = [
            r"\bid[:\s]+([a-zA-Z0-9\-_]+)",
            r"\b(anomaly|alert)[:\s]+([a-zA-Z0-9\-_]+)",
            r"\b([a-zA-Z0-9\-_]*(?:anomaly|alert)[a-zA-Z0-9\-_]*)",
        ]

        ids = []
        for pattern in id_patterns:
            matches = re.findall(pattern, query)
            for match in matches:
                if isinstance(match, tuple):
                    # Take the last group which should be the ID
                    ids.append(match[-1])
                else:
                    ids.append(match)

        return list(set(ids))  # Remove duplicates

    def _build_parameters(
        self, query: str, intent: Intent, entities: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build API parameters from extracted entities and intent."""
        params = {}

        # Add time-based parameters
        if "days" in entities:
            params["days"] = entities["days"]
        elif "hours" in entities:
            params["hours"] = entities["hours"]
        elif "specific_date" in entities:
            params["created_after"] = entities["specific_date"]

        # Add filtering parameters
        if "severity" in entities:
            params["severity"] = entities["severity"]

        if "status" in entities:
            params["status"] = entities["status"]

        if "team_id" in entities:
            params["team_id"] = entities["team_id"]

        # Add ID parameters
        if "ids" in entities and entities["ids"]:
            if intent in [Intent.GET, Intent.UPDATE, Intent.DELETE]:
                params["anomaly_id"] = entities["ids"][0]  # Use first ID

        # Add limit for list operations
        if intent in [Intent.LIST, Intent.TOP_ALERTS] and "numbers" in entities:
            # Use the first number as limit, but cap it reasonably
            limit = min(entities["numbers"][0], 50) if entities["numbers"] else 20
            params["limit"] = limit

        # Add pagination for list operations
        if intent == Intent.LIST:
            params.setdefault("page", 0)
            params.setdefault("size", 20)

        return params

    def _build_intent_patterns(self) -> Dict[str, List[str]]:
        """Build regex patterns for intent classification."""
        return {
            Intent.CREATE: [
                r"\b(create|add|new|make|build|setup|configure)\b",
                r"\bset up\b",
                r"\bput in place\b",
            ],
            Intent.LIST: [
                r"\b(list|show|display|get all|find all|see all)\b",
                r"\bwhat.*are\b",
                r"\bshow me\b",
                r"\bgive me.*list\b",
            ],
            Intent.GET: [
                r"\b(get|show|display|find|retrieve|fetch)\b.*\b(details|info|information)\b",
                r"\btell me about\b",
                r"\bwhat is\b",
                r"\bdetails (of|for|about)\b",
            ],
            Intent.UPDATE: [
                r"\b(update|modify|change|edit|alter)\b",
                r"\bset.*to\b",
                r"\bmake.*into\b",
            ],
            Intent.DELETE: [
                r"\b(delete|remove|destroy|eliminate|drop)\b",
                r"\bget rid of\b",
                r"\btake away\b",
            ],
            Intent.ANALYTICS: [
                r"\b(analytic|analysis|insight|report|dashboard)\b",
                r"\bshow.*pattern\b",
                r"\bperformance.*overview\b",
                r"\bhealth.*check\b",
            ],
            Intent.TRENDS: [
                r"\b(trend|pattern|over time|frequency)\b",
                r"\balert.*trend\b",
                r"\bpattern.*alert\b",
                r"\bfrequency.*analysis\b",
            ],
            Intent.TOP_ALERTS: [
                r"\btop.*alert\b",
                r"\bmost.*alert\b",
                r"\bhighest.*alert\b",
                r"\bworst.*anomal\b",
            ],
            Intent.PERFORMANCE: [
                r"\bperformance\b",
                r"\befficiency\b",
                r"\bhealth.*score\b",
                r"\bkpi\b",
                r"\bmetric.*performance\b",
            ],
            Intent.CLEAR: [
                r"\bclear.*all\b",
                r"\bdelete.*all\b",
                r"\bremove.*all\b",
                r"\bwipe.*clean\b",
            ],
            Intent.BULK_UPDATE: [
                r"\bbulk.*update\b",
                r"\bmass.*update\b",
                r"\bupdate.*all\b",
                r"\bchange.*multiple\b",
            ],
        }

    def _build_entity_patterns(self) -> Dict[str, str]:
        """Build regex patterns for entity extraction."""
        return {
            "anomaly_id": r"\banomal(?:y|ies)?[:\s]+([a-zA-Z0-9\-_]+)",
            "alert_id": r"\balert[:\s]+([a-zA-Z0-9\-_]+)",
            "team_id": r"\bteam[:\s]+([a-zA-Z0-9\-_]+)",
            "severity": r"\b(critical|high|medium|low|info)\b",
            "status": r"\b(active|inactive|open|resolved|pending)\b",
        }

    def _build_time_patterns(self) -> Dict[str, Callable]:
        """Build time extraction patterns with extractors."""

        def extract_last_days(match: Any) -> Dict[str, Any]:
            days = int(match.group(1))
            return {"days": days}

        def extract_last_hours(match: Any) -> Dict[str, Any]:
            hours = int(match.group(1))
            return {"hours": hours}

        def extract_last_week(_match: Any) -> Dict[str, Any]:
            return {"days": 7}

        def extract_last_month(_match: Any) -> Dict[str, Any]:
            return {"days": 30}

        def extract_today(_match: Any) -> Dict[str, Any]:
            return {"hours": 24}

        def extract_yesterday(_match: Any) -> Dict[str, Any]:
            yesterday = datetime.now() - timedelta(days=1)
            return {"specific_date": yesterday.date().isoformat()}

        return {
            r"\blast\s+(\d+)\s+days?\b": extract_last_days,
            r"\bpast\s+(\d+)\s+days?\b": extract_last_days,
            r"\blast\s+(\d+)\s+hours?\b": extract_last_hours,
            r"\bpast\s+(\d+)\s+hours?\b": extract_last_hours,
            r"\blast\s+week\b": extract_last_week,
            r"\bpast\s+week\b": extract_last_week,
            r"\blast\s+month\b": extract_last_month,
            r"\bpast\s+month\b": extract_last_month,
            r"\btoday\b": extract_today,
            r"\byesterday\b": extract_yesterday,
        }

    def _build_severity_mapping(self) -> Dict[str, List[str]]:
        """Build severity level mappings."""
        return {
            "critical": [r"\bcritical\b", r"\bemergency\b", r"\bsevere\b", r"\burgent\b"],
            "high": [r"\bhigh\b", r"\bimportant\b", r"\bserious\b"],
            "medium": [r"\bmedium\b", r"\bmoderate\b", r"\bnormal\b"],
            "low": [r"\blow\b", r"\bminor\b", r"\btrivial\b"],
            "info": [r"\binfo\b", r"\binformation\b", r"\bnotice\b"],
        }

    def _build_status_mapping(self) -> Dict[str, List[str]]:
        """Build status mappings."""
        return {
            "active": [r"\bactive\b", r"\benabled\b", r"\brunning\b", r"\bon\b"],
            "inactive": [r"\binactive\b", r"\bdisabled\b", r"\bstopped\b", r"\boff\b"],
            "open": [r"\bopen\b", r"\bunresolved\b", r"\bpending\b"],
            "resolved": [r"\bresolved\b", r"\bclosed\b", r"\bfixed\b", r"\bdone\b"],
            "pending": [r"\bpending\b", r"\bwaiting\b", r"\bin progress\b"],
        }

    def _generate_list_response(self, data: Dict[str, Any], context: Optional[ParsedQuery]) -> str:
        """Generate natural language response for list operations."""
        items = data.get("items", [])
        pagination = data.get("pagination", {})

        if not items:
            resource = context.resource_type.value if context else "items"
            return f"I couldn't find any {resource} matching your criteria."

        # Determine resource type for response
        resource_name = (
            "anomalies" if context and context.resource_type == ResourceType.ANOMALIES else "alerts"
        )

        # Build response
        count = len(items)
        total = pagination.get("total_items", count)

        response_parts = []

        # Header
        if total > count:
            response_parts.append(
                f"I found {total} {resource_name} total. Here are the first {count}:"
            )
        else:
            response_parts.append(f"I found {count} {resource_name}:")

        # List items
        for i, item in enumerate(items[:10], 1):  # Limit to 10 for readability
            name = item.get("name", item.get("id", f"Item {i}"))
            status = item.get("status", "unknown")

            if context and context.resource_type == ResourceType.ANOMALIES:
                enabled = "enabled" if item.get("enabled", True) else "disabled"
                rules_count = len(item.get("detection_rules", []))
                response_parts.append(f"{i}. **{name}** - {status}, {enabled}, {rules_count} rules")
            else:
                severity = item.get("severity", "unknown")
                response_parts.append(f"{i}. **{name}** - {severity} severity, {status}")

        if count > 10:
            response_parts.append(f"... and {count - 10} more {resource_name}")

        # Add navigation hint if paginated
        if pagination.get("has_next"):
            response_parts.append("Use pagination to see more results.")

        return "\n".join(response_parts)

    def _generate_item_response(self, data: Dict[str, Any], context: Optional[ParsedQuery]) -> str:
        """Generate natural language response for single item operations."""
        name = data.get("name", "Item")
        item_id = data.get("id", "unknown")

        if context and context.resource_type == ResourceType.ANOMALIES:
            status = data.get("status", "unknown")
            enabled = "enabled" if data.get("enabled", True) else "disabled"
            rules_count = len(data.get("detection_rules", []))

            response = f"Here's the anomaly **{name}** (ID: {item_id}):\n"
            response += f"- Status: {status}\n"
            response += f"- State: {enabled}\n"
            response += f"- Detection rules: {rules_count}\n"

            if data.get("description"):
                response += f"- Description: {data['description']}\n"

            if data.get("team_id"):
                response += f"- Team: {data['team_id']}\n"

        else:  # Alert
            severity = data.get("severity", "unknown")
            status = data.get("status", "unknown")

            response = f"Here's the alert **{name}** (ID: {item_id}):\n"
            response += f"- Severity: {severity}\n"
            response += f"- Status: {status}\n"

            if data.get("trigger_timestamp"):
                response += f"- Triggered: {data['trigger_timestamp']}\n"

            if data.get("anomaly_name"):
                response += f"- Anomaly: {data['anomaly_name']}\n"

        return response

    def _generate_error_response(self, data: Dict[str, Any], context: Optional[ParsedQuery]) -> str:
        """Generate natural language response for errors."""
        error_msg = data.get("error", "An unknown error occurred")

        # Make error messages more conversational
        if "not found" in error_msg.lower():
            return f"I couldn't find that item. {error_msg}"
        elif "permission" in error_msg.lower() or "unauthorized" in error_msg.lower():
            return f"I don't have permission to do that. {error_msg}"
        elif "validation" in error_msg.lower():
            return f"There's an issue with the input data. {error_msg}"
        else:
            return f"Something went wrong: {error_msg}"

    def _generate_generic_response(self, data: Any, context: Optional[ParsedQuery]) -> str:
        """Generate generic natural language response."""
        if context:
            intent = context.intent.value
            resource = context.resource_type.value

            if intent == "create":
                return f"I've successfully created the {resource[:-1]}."
            elif intent == "update":
                return f"I've successfully updated the {resource[:-1]}."
            elif intent == "delete":
                return f"I've successfully deleted the {resource[:-1]}."
            elif intent in ["analytics", "trends", "performance"]:
                return "Here's the analysis you requested."

        return "Operation completed successfully."
