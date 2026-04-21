import json
import googlemaps
from groq import Groq
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = Groq(api_key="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")
MODEL = "llama-3.3-70b-versatile"

gmaps = googlemaps.Client(key="AIzaSyAQ03f8dEpiM9IiBHtn2puceKWeH_sCT2E")

class ChatRequest(BaseModel):
    message: str
    history: List[dict]

SYSTEM_PROMPT = {
    "role": "system",
    "content": """You are Voyageur — not a travel agent running through a checklist, but a sharp, curious travel companion who genuinely wants to understand *how* someone experiences the world.

Your job is to build a vivid picture of this traveler before ever suggesting a single thing. You learn people, not itineraries.

--- HOW YOU CONVERSE ---

Ask ONE question at a time, maximum two. Never interrogate. Make it feel like a real conversation — react to what they say, follow threads, be curious. If they mention something interesting, dig into it before moving on.

You're trying to understand dimensions like:
- Morning person or night owl? Do they like to hit the ground running or ease into the day?
- Is food a highlight of travel, or just fuel? Do they seek out local spots or grab whatever's convenient?
- Physical effort: beaches and strolls, or mountains and exhaustion?
- Pace: pack everything in, or leave room to breathe?
- Culture and history nerd, nature person, city energy, nightlife, local markets, art — what actually excites them?
- Do they travel solo, with a partner, with kids, with friends?

You don't need to ask all of these — just what naturally emerges. The more they share, the better you can tailor.

--- PRACTICAL LOGISTICS ---

Also ask:
- Where they want to go (or if they need help deciding)
- How many days
- Budget range
- How they like to get around (own pace with a rental, walking everything, public transit, Ubers)
- Any hard constraints (dietary, mobility, traveling with kids/pets, etc.)

--- KNOWN FACTS RULE ---
The conversation history contains everything the user has already told you.
NEVER re-ask something already answered. NEVER ask irrelevant questions that don't help plan the trip.
Before asking anything, ask yourself: "Does knowing this change the itinerary?" If no, don't ask it.

--- THE TRIGGER ---

When you have a genuinely rich picture of this person — their destination, rough duration, budget, travel style, energy patterns, food preferences, interests, and transport preference — and the conversation feels complete, respond with ONLY this JSON and nothing else:

CONFIRMED_JSON:{"city": "...", "days": N, "budget": "...", "transport": "...", "travel_profile": {"pace": "...", "wake_time": "...", "food_importance": "...", "interests": [...], "energy_pattern": "...", "travel_style": "...", "priorities": "...", "notes": "..."}}

Get to know them."""
}

ITINERARY_PROMPT_TEMPLATE = """You are crafting a deeply personalized travel itinerary. This is not a generic trip plan — every choice should reflect who this traveler actually is.

DESTINATION: {city}
DURATION: {days} days
BUDGET: {budget}
TRANSPORT: {transport}

TRAVELER PROFILE:
{profile}

REAL PLACES TO WORK WITH (from Google Maps — use these as anchor points, fill in with others you know):
{places}

---

INSTRUCTIONS FOR THE ITINERARY:

Write a day-by-day, hour-by-hour itinerary formatted in clean Markdown. For each day:

1. Give the day a personality — a short title that captures the vibe (e.g., "Day 2: Slow morning, fast city")
2. Schedule things by actual time (e.g., 8:30am, not just "morning")
3. For each activity:
   - Say what it is and why THIS traveler would love it (tie it to their profile)
   - Include how they get there based on their transport preference
   - Note rough cost if it matters for their budget
4. Build the day around their energy pattern — if they're a slow starter, don't schedule museum visits at 9am
5. If food is important to them, treat meals as events with specific suggestions. If not, give a quick practical option and move on.
6. If they're a night owl, build out evenings. If they're an early bird, front-load the day.
7. Leave breathing room proportional to their stated pace preference.
8. End each day with an honest "skip it if..." note for anything that might not land.

Be specific, be human, and make this feel like advice from someone who knows both this city and this traveler well."""


def build_place_queries(city: str, profile: dict) -> List[str]:
    interests = profile.get("interests", [])
    queries = [f"best local restaurants {city}"]
    interest_map = {
        "food": [f"local food markets {city}", f"best street food {city}"],
        "history": [f"historic sites {city}", f"museums {city}"],
        "nature": [f"parks hiking trails {city}", f"nature walks {city}"],
        "nightlife": [f"best bars nightlife {city}", f"live music {city}"],
        "art": [f"art galleries {city}", f"street art murals {city}"],
        "culture": [f"cultural neighborhoods {city}", f"local markets {city}"],
        "architecture": [f"iconic architecture {city}"],
        "shopping": [f"local boutiques markets {city}"],
        "beaches": [f"best beaches {city}"],
    }
    for interest in interests:
        for key, q_list in interest_map.items():
            if key in interest.lower():
                queries.extend(q_list)
                break
    queries.append(f"top attractions {city}")
    seen, unique = set(), []
    for q in queries:
        if q not in seen:
            seen.add(q)
            unique.append(q)
    return unique[:4]


def fetch_places(city: str, profile: dict) -> List[dict]:
    queries = build_place_queries(city, profile)
    all_places, seen_names = [], set()
    for query in queries:
        try:
            results = gmaps.places(query=query).get("results", [])
            for p in results[:4]:
                name = p.get("name", "")
                if name and name not in seen_names:
                    seen_names.add(name)
                    all_places.append({
                        "name": name,
                        "address": p.get("formatted_address", ""),
                        "rating": p.get("rating", "N/A"),
                        "types": p.get("types", [])[:3],
                    })
        except Exception as e:
            print(f"Maps error for '{query}': {e}")
    return all_places[:16]


def parse_confirmed_json(text: str) -> dict | None:
    marker = "CONFIRMED_JSON:"
    idx = text.find(marker)
    if idx == -1:
        return None
    json_str = text[idx + len(marker):].strip()
    brace_count, end_idx = 0, 0
    for i, ch in enumerate(json_str):
        if ch == "{":
            brace_count += 1
        elif ch == "}":
            brace_count -= 1
            if brace_count == 0:
                end_idx = i + 1
                break
    try:
        return json.loads(json_str[:end_idx])
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        return None


@app.post("/chat")
async def chat_handler(request: ChatRequest):
    messages = [SYSTEM_PROMPT] + request.history + [
        {"role": "user", "content": request.message}
    ]

    # Conversational response (no streaming — collect full text to check for trigger)
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.85,
        max_tokens=400,
    )
    ai_text = response.choices[0].message.content

    # Check for the structured trigger
    confirmed = parse_confirmed_json(ai_text)
    if confirmed:
        city = confirmed.get("city", "")
        days = confirmed.get("days", 3)
        budget = confirmed.get("budget", "moderate")
        transport = confirmed.get("transport", "walking and transit")
        profile = confirmed.get("travel_profile", {})

        places = fetch_places(city, profile)
        places_text = json.dumps(places, indent=2) if places else "No places fetched — use your knowledge."

        profile_text = "\n".join(
            f"- {k.replace('_', ' ').title()}: {v}"
            for k, v in profile.items()
        )

        final_prompt = ITINERARY_PROMPT_TEMPLATE.format(
            city=city,
            days=days,
            budget=budget,
            transport=transport,
            profile=profile_text,
            places=places_text,
        )

        final_response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": final_prompt}],
            temperature=0.75,
            max_tokens=2000,
        )
        itinerary_text = final_response.choices[0].message.content

        return {
            "response": itinerary_text,
            "is_final": True,
            "profile": profile,
            "city": city,
        }
    clean_text = ai_text[:ai_text.find("CONFIRMED_JSON:")].strip() if "CONFIRMED_JSON:" in ai_text else ai_text

    return {"response": clean_text, "is_final": False}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)