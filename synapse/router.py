from synapse.models import get_model


def choose_model(user_message: str) -> str:
    """
    Select which model provider should handle the request.

    Gemini (Primary):
        Fast, reliable, generous free tier. Used for all requests.
        Falls back to OpenRouter if needed.

    OpenRouter Free (Fallback only):
        Used only if Gemini fails. Helps avoid rate limits.
    """

    # Always use Gemini with built-in fallback chain
    # This ensures fast 2-3 sec responses and handles rate limits
    return "gemini"


def route(user_message: str):
    """
    Return the selected model and its name.
    """

    model_name = choose_model(user_message)

    model = get_model(model_name)

    return model_name, model