"""The judge: the model reads a finished episode and says whether it succeeded, and which
calls worked or didn't, why, and what to do instead, in one reply. The diagnosis follows RESD's
reflection prompt (arXiv 2605.12741): the error, its root cause and the correct approach, in hindsight.

It is one chat completion in a fresh context, with no tools. What it reads is built from the
chat the agent had (flatten_episode), as one user message: the agent's instructions, its first
message, then every call numbered from 1 with the agent's reasoning, intent, code, result and
images, how the episode ended, and each camera's view as it ended. A human verdict is never in it.

    judge_episode(chat, messages, final_views, claimed) -> JUDGEMENT

`messages` is the runner's own list (run_episode's rec["messages"]) or a recorded transcript
rebuilt by datasets.agent_transcripts.build_episode, its images JPEG bytes. `chat` is a
runner.ChatClient.

JUDGEMENT = {"verdict": "success" | "failure" | "unsure", "why": str,
             "feedback": [{"call": n, "feedback": str}],   # only the calls worth changing
             "judge": {"model", "weights", "reasoning", "prompt_tokens", "completion_tokens", "gen_s"}}

The harness stores it whole, as JSON, in a `judge` row on the episode's last frame
(finish_episode). It is not part of the agent's chat: the transcript loader leaves it out.
"""

import base64
import json
import time

VERDICTS = ("success", "failure", "unsure")
THINK_OPEN, THINK_CLOSE = "<think>\n", "\n</think>"
# the server's own message at its thinking limit tells the agent to call its tool
BUDGET_MESSAGE = "Thinking budget reached. Now write the JSON."

JUDGE_PROMPT = """\
You review finished episodes of an agent that controls a robot by writing Python. You are given one
whole episode: the instructions the agent worked under, its first message with the directive and any goal
images, then each of its calls, numbered, with its reasoning, its code, the result and the images it got
back, and last the view of each camera as the episode ended.

First decide whether the directive was carried out by the end of the episode. Judge from the images and
the measurements, above all the final views: what the agent says or claims is not evidence. With goal
images, compare the objects with them (which objects, where, how they are arranged); the robot's own pose
and small differences in position or lighting don't matter unless the directive says so.
- "success": the final state shows the directive carried out.
- "failure": it was not, or was only partly.
- "unsure": the images and measurements don't show it either way.

Then diagnose the agent's calls, by call number, using everything the episode shows, what happened
afterwards included. For each call worth learning from, say:
- whether it worked: did it do what it was meant to, going by its result and what came after;
- why: the root cause, not just the surface error. Check the agent's reasoning and code against its
  instructions, and name what it misread, misunderstood or assumed;
- what it should have done instead, specifically, with the numbers or code where the episode gives them.
A call that worked can still be worth it, if it could have been faster or safer. Leave out calls that were
fine as they were.

Mistakes to look for, and to report only where the episode shows them:
- it took an action as done without checking, or went on although the result, a measurement or an image
  showed otherwise;
- it repeated something that had just failed without changing what made it fail;
- it made contact on a rough position without looking again from close up, or with the robot not lined up
  with the object;
- it hit, dragged or knocked over something on the way;
- it kept analysing, or debugging its own code, when moving and looking would have told it more;
- it said it was done when it was not, or carried on after it was.

The agent will be trained on your feedback, so bad advice is worse than none. Check each piece against the
episode before you write it:
- Only state a number the episode shows or that you work out from it. Otherwise say how the agent could
  measure it.
- Recommend only what the robot in the agent's instructions can do, through the functions listed there, used
  as they are described. Don't advise against the instructions.
- Don't contradict what happened: look at whether the agent already did what you suggest, and don't call
  something unsafe or impossible that worked in the episode.
- If the episode shows your alternative working, say where. If it doesn't, call it something to try, and
  say how to check it first.
- Don't blame the agent for what it could not know or control, such as a service that went down, a feature
  it was not told is missing, or the episode being stopped. Say how it should have reacted, if it reacted badly.
- If you can't tell why something failed, say what is unclear and what to look at. Don't guess a cause."""

QUESTION = """\
That is the whole episode. Its calls are numbered 1 to {n_calls}. Reply with JSON only:
{{"why": "what the directive asks for, what the final images show, and so whether it was carried out",
 "verdict": "success" | "failure" | "unsure",
 "feedback": [{{"call": <number>, "feedback": "whether it worked, why, and what to do instead"}}, ...]}}"""


def _schema(n_calls):
    item = {"type": "object", "required": ["call", "feedback"], "additionalProperties": False,
            "properties": {"call": {"type": "integer", "minimum": 1, "maximum": max(1, n_calls)},
                           "feedback": {"type": "string"}}}
    return {"type": "object", "required": ["why", "verdict", "feedback"], "additionalProperties": False,
            "properties": {"why": {"type": "string"}, "verdict": {"type": "string", "enum": list(VERDICTS)},
                           "feedback": {"type": "array", "items": item}}}


def _text(text):
    return {"type": "text", "text": text}


def _image(jpeg):
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


def _parts(content):
    """A message's content as chat parts: text as it is, an image that is JPEG bytes as a data URL."""
    if not content:
        return []
    if isinstance(content, str):
        return [_text(content)]
    return [_image(bytes(p["image"])) if p.get("type") == "image" else p for p in content]


def _split_reasoning(message):
    """(reasoning, text) of an assistant message; a transcript keeps its reasoning in the
    content, as a leading <think> block."""
    reasoning, content = message.get("reasoning_content") or message.get("reasoning"), message.get("content") or ""
    if not reasoning and content.startswith(THINK_OPEN) and THINK_CLOSE in content:
        reasoning, content = content[len(THINK_OPEN):].split(THINK_CLOSE, 1)
    return (reasoning or "").strip(), content.strip()


def _call_text(call):
    arguments = call["function"].get("arguments") or "{}"
    try:
        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
        code, intent = arguments.get("code"), arguments.get("intent")
    except (json.JSONDecodeError, AttributeError):
        code, intent = str(arguments), None
    return (f"Intent:\n{str(intent).strip()}\n\n" if intent else "") + f"Code:\n```python\n{code}\n```"


def flatten_episode(messages, final_views=(), claimed=None):
    """(content parts, number of calls) of an episode's chat as one user message. `final_views`
    is [{label, jpeg}], each camera as the episode ended; `claimed` the agent's done(success),
    None when it never called done()."""
    parts, n = [], 0
    started = False
    for message in messages:
        role = message["role"]
        if role == "system":
            parts.append(_text(f"=== The agent's instructions ===\n{message['content']}"))
        elif role == "user":
            if not started:
                parts.append(_text("=== The agent's first message ==="))
                started = True
            elif isinstance(message["content"], str):
                parts.append(_text("Message to the agent:"))
            parts += _parts(message["content"])
        elif role == "assistant":
            reasoning, text = _split_reasoning(message)
            calls = message.get("tool_calls") or []
            if calls:
                n += 1
            body = [f"=== Call {n} ===" if calls else "=== A reply without a call ==="]
            body += [f"Reasoning:\n{reasoning}"] if reasoning else []
            body += [f"Text:\n{text}"] if text else []
            body += [_call_text(calls[0])] if calls else []
            parts.append(_text("\n\n".join(body)))
        elif role == "tool":
            parts.append(_text(f"Result of call {n}:\n{message.get('content') or '(nothing)'}"))
    how = "was stopped before the agent called done()" if claimed is None else (
        f"ended when the agent called done(), claiming {'success' if claimed else 'failure'}")
    parts.append(_text(f"=== The end ===\nThe episode {how}."))
    if final_views:
        parts.append(_text("The view of each camera as the episode ended:"))
        for view in final_views:
            parts += [_text(f"[{view['label']}]"), _image(bytes(view["jpeg"]))]
    return parts, n


def parse_judgement(text, n_calls):
    """The reply's verdict, why and feedback, checked: raises ValueError on anything else."""
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"the judge wrote no JSON: {text[:300]!r}")
    try:
        out = json.loads(text[start:end + 1])
    except json.JSONDecodeError as err:
        raise ValueError(f"the judge's JSON does not parse ({err}): {text[:300]!r}") from err
    if out.get("verdict") not in VERDICTS:
        raise ValueError(f"the judge's verdict must be one of {VERDICTS}, got {out.get('verdict')!r}")
    feedback = []
    for item in out.get("feedback") or []:
        call = item.get("call") if isinstance(item, dict) else None
        if not isinstance(call, int) or not 1 <= call <= n_calls:
            raise ValueError(f"the judge gave feedback on call {call!r}; the episode has calls 1 to {n_calls}")
        if str(item.get("feedback") or "").strip():
            feedback.append({"call": call, "feedback": str(item["feedback"]).strip()})
    return {"verdict": out["verdict"], "why": str(out.get("why") or "").strip(), "feedback": feedback}


def judge_episode(chat, messages, final_views=(), claimed=None, max_tokens=32768, think_tokens=16384):
    """One judgement of one episode (JUDGEMENT above). Raises when the model can't be reached,
    the episode doesn't fit its context, or its reply isn't a judgement."""
    identity = chat.identity()
    parts, n_calls = flatten_episode(messages, final_views, claimed)
    parts.append(_text(QUESTION.format(n_calls=n_calls)))
    extra = {"response_format": {"type": "json_schema", "json_schema": {
        "name": "judgement", "strict": True, "schema": _schema(n_calls)}}}
    if chat.backend == "llama":
        extra.update(reasoning_budget_tokens=int(think_tokens), reasoning_budget_message=BUDGET_MESSAGE)
    t0 = time.monotonic()
    response = chat([{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": parts}],
                    max_tokens, extra=extra)
    choice, usage = response["choices"][0], response.get("usage") or {}
    if choice.get("finish_reason") == "length":
        raise ValueError(f"the judge's reply was cut off at {usage.get('completion_tokens')} tokens")
    message = choice["message"]
    return {**parse_judgement(message.get("content"), n_calls),
            "judge": {"model": chat.model, "weights": identity["weights"],
                      "reasoning": message.get("reasoning_content") or None,
                      "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                      "gen_s": round(time.monotonic() - t0, 1)}}
