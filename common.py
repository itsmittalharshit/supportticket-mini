# This file I am making to give models context to generate results, if all
# models will create same code it will be easy to compare.

import json #I am using it for taking json format for tickets.
import torch 

# Below are some different labels I am making with help of GEMINI AI to
# add all models in mentioned categories.
CATEGORIES = ["Network Outage", "Slow Speed", "Billing Error", "Refund Request",
              "Hardware Failure", "Account Access", "Installation Request",
              "Cancellation Request", "Plan Upgrade", "General Inquiry"]
URGENCIES  = ["Low", "Medium", "High", "Critical"]
SENTIMENTS = ["Positive", "Neutral", "Frustrated", "Angry"]
LOCATIONS  = ["Seattle, WA", "Austin, TX", "Denver, CO", "Chicago, IL",
              "Miami, FL", "Boston, MA", "Phoenix, AZ", "Portland, OR"]
KEYS = ["category", "urgency", "sentiment", "location", "action_required"]

# The below I am adding prompt which will be used by teacher, and all small models.
# json.dumps idea is by GEMINI
SYSTEM_PROMPT = f"""You are a support ticket triage system. Read the customer email and return ONLY a JSON object with exactly these keys:
- "category": one of {json.dumps(CATEGORIES)}
- "urgency": one of {json.dumps(URGENCIES)}
- "sentiment": one of {json.dumps(SENTIMENTS)}
- "location": "City, ST" if a location is mentioned, otherwise null
- "action_required": one short sentence saying what support should do
Return JSON only. No explanation, no markdown."""

# format accepted by Qwen models. (Source: GitHub Codes)
def build_messages(email: str):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": email}]

# to check the availability of JSON (Source: StackOverFlow)
def extract_json(text: str):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        obj = json.loads(text[start:end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None

# Formatting check
def canonical(d: dict) -> str:
    return json.dumps({k: d.get(k) for k in KEYS}, ensure_ascii=False)


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"