"""Which Revenium API key the server may put in a request header."""


class RefusedApiKeyError(ValueError):
    """The API key cannot be sent; the text gives the reason and never the key."""


def sendable_api_key(api_key: str) -> str:
    """The key without surrounding white space; raises RefusedApiKeyError for a character outside visible ASCII."""
    key = api_key.strip()
    for position, character in enumerate(key, start=1):
        if not "!" <= character <= "~":
            raise RefusedApiKeyError(
                f"Invalid Revenium API key format: the key contains U+{ord(character):04X} at position {position}; "
                "a key holds only visible ASCII characters."
            )
    return key
