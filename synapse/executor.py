from synapse.models import gemini
from synapse.router import route


def execute(user_message: str):

    model_name, model = route(user_message)

    try:

        response = model.invoke(user_message)

        return {
            "model": model_name,
            "response": response.content,
            "fallback": False,
        }

    except Exception as error:

        # If any model fails, log but don't crash
        print(
            f"Model error: {error}"
        )

        raise