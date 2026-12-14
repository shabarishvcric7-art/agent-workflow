"""The app's own code that runs for every question it accepts.

The template calls ``on_question_accepted`` once for each chat question the
app accepts, after the question is on its way to the workflow:

* in the deployed app, from its chat route (POST templates/sse/chat);
* in the App Studio preview, where that route runs on the platform instead
  (the preview sends it there), from the preview layer once the platform has
  accepted the question.

So code here behaves the same in the preview and once deployed, which code
added to the chat route does not. Put here what must happen for every
question: a usage count, an audit row, a notification. Keep it quick and never
raise for the user's sake - a failure here is logged and the chat carries on.

``db`` is a session of the app's own database; commit what you write. The
template closes it afterwards.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session


def on_question_accepted(
    db: Session,
    *,
    user: dict[str, Any],
    event_id: int | None,
    workspace_id: int | None,
    message_id: str | None,
    question: str,
) -> None:
    """One accepted question.

    ``user``: the signed-in person's session claims (``user_id``, ``username``,
    ``email``, ``role``). ``event_id``: the conversation. ``question``: the text
    as sent, including any instruction the screen put in front of it.
    """
    return None
