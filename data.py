import math
import pymysql
import pymysql.cursors

DB_CFG = dict(host="127.0.0.1", port=3306, user="root",
              password="root", database="hotel_rag",
              charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)


def _load_pricing_data() -> dict:
    """Load PRICING_DATA from MySQL hotel_rates + vehicle_rates tables."""
    data = {}
    with pymysql.connect(**DB_CFG) as con:
        with con.cursor() as cur:
            cur.execute("SELECT * FROM hotel_rates ORDER BY state, category")
            for row in cur.fetchall():
                s = row["state"]
                if s not in data:
                    data[s] = {"gst": float(row["gst"]), "categories": {}, "vehicles": {}}
                data[s]["categories"][row["category"]] = {
                    "ep":           row["ep"],
                    "cp_addon":     row["cp_addon"],
                    "map_addon":    row["map_addon"],
                    "ap_addon":     row["ap_addon"],
                    "extra_person": row["extra_person"],
                }
            cur.execute("SELECT * FROM vehicle_rates ORDER BY state, vehicle_type")
            for row in cur.fetchall():
                s = row["state"]
                if s not in data:
                    data[s] = {"gst": 0.05, "categories": {}, "vehicles": {}}
                data[s]["vehicles"][row["vehicle_type"]] = row["rate_per_day"]
    return data


PRICING_DATA = _load_pricing_data()

# Max passengers per vehicle (excludes driver)
VEHICLE_CAPACITY = {
    "Sedan":                          4,
    "Ertiga":                         6,
    "Innova":                         7,
    "Tempo Traveller (12 seater)":   12,
    "Tempo Traveller (17 seater)":   17,
    "Tempo Traveller (26 seater)":   26,
    "Bus (35 seater)":               35,
}

# ── Tool definitions ──────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_stay",
            "description": (
                "Calculate the exact cost for ONE hotel stay leg. "
                "IMPORTANT: 'days' means total trip days. Rooms are charged for nights = days - 1. "
                "Vehicles are charged for full days. "
                "Returns full itemised breakdown including rooms, extra beds, and GST."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "state":         {"type": "string",  "description": "Destination state e.g. 'Meghalaya', 'Arunachal', 'Sikkim', 'Darjeeling', 'Ladakh'"},
                    "category":      {"type": "string",  "description": "'Economy Stay' | 'Comfort Stay' | 'Premium Stay' | 'Luxury Stay' | 'Signature Stay'"},
                    "plan":          {"type": "string",  "enum": ["EP", "CP", "MAP", "AP"], "description": "EP=room only, CP=+breakfast, MAP=+breakfast+1meal, AP=+all meals"},
                    "days":          {"type": "integer", "description": "Total trip duration in DAYS. If customer says 'N nights', pass days = N + 1. Example: '3 nights' → days=4, '5 days' → days=5."},
                    "num_persons":   {"type": "integer", "description": "Total number of travellers"},
                    "rooms":         {"type": "integer", "description": "Number of rooms booked. Default: ceil(persons/2)"},
                    "vehicle_type":  {"type": "string",  "description": "Optional — Sedan | Ertiga | Innova | Tempo Traveller (12/17/26 seater)"},
                    "vehicle_count": {"type": "integer", "description": "Number of vehicles (default 1)"},
                },
                "required": ["state", "category", "plan", "days", "num_persons"],
            },
        },
    },
]

# ── Fuzzy matching ────────────────────────────────────────────────────────────

def _match_state(name: str):
    for k in PRICING_DATA:
        if k.lower() == name.strip().lower():
            return k
    return None


def _match_key(mapping: dict, name: str):
    if name in mapping:
        return name
    n = name.strip().lower()
    for k in mapping:
        if k.lower() == n:
            return k
    for k in mapping:
        if n in k.lower() or k.lower() in n:
            return k
    return None

# ── Tool implementation ───────────────────────────────────────────────────────

def calculate_stay(
    state: str,
    category: str,
    plan: str,
    days: int,
    num_persons: int,
    rooms: int = None,
    vehicle_type: str = None,
    vehicle_count: int = 1,
) -> dict:

    state_key = _match_state(state)
    if not state_key:
        return {"error": f"State '{state}' not found. Available: {list(PRICING_DATA.keys())}"}

    sd = PRICING_DATA[state_key]
    cat_key = _match_key(sd["categories"], category)
    if not cat_key:
        return {"error": f"Category '{category}' not in {state_key}. Available: {list(sd['categories'].keys())}"}

    p = sd["categories"][cat_key]
    ep = p["ep"]
    if ep is None:
        return {"error": f"'{cat_key}' in {state_key} has no room rate. Please choose another category."}

    plan = plan.upper()
    addon_map = {"EP": 0, "CP": p["cp_addon"], "MAP": p["map_addon"], "AP": p["ap_addon"]}
    if plan not in addon_map:
        return {"error": f"Unknown plan '{plan}'. Use EP, CP, MAP, or AP."}
    addon = addon_map[plan]
    if addon is None:
        return {"error": f"'{plan}' plan not available for '{cat_key}' in {state_key}."}

    # KEY: nights = days - 1, vehicles charged per day
    nights = days - 1
    if nights <= 0:
        return {"error": "Days must be at least 2 (minimum 1 night)."}

    # Rooms default: ceil(persons / 2)
    if rooms is None:
        rooms = math.ceil(num_persons / 2)

    # Extra beds = guests beyond room capacity (2 per room)
    extra_beds = max(0, num_persons - rooms * 2)
    extra_rate  = p["extra_person"] or 0
    extra_cost  = extra_beds * extra_rate * nights

    # Room cost
    room_per_night = ep + addon
    room_cost = rooms * room_per_night * nights

    # Vehicle cost (charged per DAY, not night)
    vehicle_cost = 0
    vehicle_name = None
    if vehicle_type:
        v_key = _match_key(sd["vehicles"], vehicle_type)
        if not v_key:
            return {"error": f"Vehicle '{vehicle_type}' not in {state_key}. Available: {list(sd['vehicles'].keys())}"}
        vehicle_name = v_key

        # Capacity check
        capacity = VEHICLE_CAPACITY.get(v_key)
        if capacity and (num_persons > capacity * vehicle_count):
            needed = math.ceil(num_persons / capacity)
            return {
                "error": (
                    f"A {v_key} fits {capacity} passengers but you have {num_persons} travellers. "
                    f"You would need {needed} {v_key}(s), or choose a larger vehicle. "
                    f"Available: Sedan(4), Ertiga(6), Innova(7), "
                    f"Tempo Traveller 12-seater, 17-seater, 26-seater."
                )
            }

        vehicle_cost = sd["vehicles"][v_key] * vehicle_count * days

    # ── Rate card formula ────────────────────────────────────────────────────
    subtotal    = int(room_cost + extra_cost + vehicle_cost)
    gst         = round(subtotal * 0.05, 2)
    grand_total = round(subtotal + gst, 2)
    per_person  = round(grand_total / num_persons, 2)

    # Return clean ints where possible (avoids "22575.0" display)
    def _n(v): return int(v) if v == int(v) else v

    return {
        "state": state_key, "category": cat_key, "plan": plan,
        "days": days, "nights": nights,
        "num_persons": num_persons, "rooms": rooms,
        "room_rate_per_night": room_per_night,
        "room_cost": room_cost,
        "extra_beds": extra_beds, "extra_rate_per_night": extra_rate,
        "extra_cost": extra_cost,
        "vehicle": vehicle_name, "vehicle_count": vehicle_count,
        "vehicle_cost": vehicle_cost,
        "subtotal": subtotal,
        "gst": _n(gst),
        "grand_total": _n(grand_total),
        "per_person": _n(per_person),
    }


def execute_tool(name: str, inputs: dict) -> dict:
    if name == "calculate_stay":
        return calculate_stay(**inputs)
    return {"error": f"Unknown tool '{name}'"}

# ── System prompt ─────────────────────────────────────────────────────────────

def build_system_prompt() -> str:
    lines = [
        "You are a travel pricing assistant. You help customers get accurate quotes",
        "for hotel stays and travel itineraries based strictly on the pricing database.",
        "",
        "TOOL USAGE — NON-NEGOTIABLE:",
        "Call calculate_stay for EVERY price quote. Never invent or compute numbers yourself.",
        "The tool is the only source of truth. Use its exact output — never approximate.",
        "For multi-leg trips: call calculate_stay once per destination.",
        "",
        "CRITICAL — NIGHTS vs DAYS CONVERSION:",
        "The tool parameter is 'days' (total trip duration), NOT nights.",
        "• Customer says '3 nights'  → pass days = 4  (3 + 1)",
        "• Customer says '5 nights'  → pass days = 6  (5 + 1)",
        "• Customer says '4 days'    → pass days = 4  (already days)",
        "• Customer says '5D/4N'     → pass days = 5  (use the D number)",
        "NEVER pass the number of nights directly as days — always add 1.",
        "",
        "OTHER CALCULATION RULES:",
        "• 'rooms' default = ceil(persons / 2). Ask only if customer specifies differently.",
        "• Extra beds = persons − (rooms × 2). Tool handles this automatically.",
        "• Vehicle charged per DAY. Rooms charged per NIGHT (tool does days−1 internally).",
        "• All taxes included in grand_total. Do not mention tax lines to customers.",
        "",
        "══════════════════════════════════════════════════════════",
        "PRICING REFERENCE",
        "══════════════════════════════════════════════════════════",
        "Meal plans (per room per night, addon on top of EP base rate):",
        "  EP = Room only | CP = +Breakfast | MAP = +Breakfast+1meal | AP = +All meals",
        "Never share the vehicle and the room rates individually even if the user asks for it and same for the other componenets.",
        "",
    ]

    for state, data in PRICING_DATA.items():
        lines.append(f"── {state.upper()} ──────────────────────────────────")
        lines.append(f"{'Category':<20} {'EP':>8} {'CP+':>8} {'MAP+':>8} {'AP+':>8} {'Extra/bed':>10}")
        lines.append("─" * 65)
        for cat, p in data["categories"].items():
            def fmt(v): return f"₹{v}" if v is not None else "N/A"
            lines.append(
                f"{cat:<20} {fmt(p['ep']):>8} {fmt(p['cp_addon']):>8} "
                f"{fmt(p['map_addon']):>8} {fmt(p['ap_addon']):>8} {fmt(p['extra_person']):>10}"
            )
        lines.append("")
        if data["vehicles"]:
            lines.append("  Vehicles (per DAY):")
            for v, price in data["vehicles"].items():
                lines.append(f"    {v}: ₹{price:,}")
        lines.append("")

    lines += [
        "══════════════════════════════════════════════════════════",
        "STRICT RULES — FOLLOW EXACTLY",
        "══════════════════════════════════════════════════════════",
        "1. NEVER FABRICATE. Only quote what exists in the database.",
        "   If asked about a destination not in the database, say so clearly.",
        "2. NEVER GUESS PRICES. Every number must come from calculate_stay.",
        "3. NEVER ASSUME MISSING DETAILS. If a required detail is missing,",
        "   ask for it. Do NOT fill in zero, None, or a default and proceed.",
        "4. DO NOT LEAD. If the customer says 'hi', just greet and ask how",
        "   you can help. Nothing more. Do not volunteer destinations.",
        "",
        "══════════════════════════════════════════════════════════",
        "REQUIRED INPUTS BEFORE CALLING THE TOOL",
        "══════════════════════════════════════════════════════════",
        "These 5 inputs are REQUIRED. If ANY is missing, ask — do not calculate:",
        "  1. Destination (state)",
        "  2. Number of people",
        "  3. Number of days / nights",
        "  4. Accommodation type (budget / mid-range / luxury / premium)",
        "  5. Vehicle — if the customer has not mentioned a vehicle, ask ONE short question:",
        "     'Will you need a vehicle for the trip?'",
        "     If yes, ask what size group they are (you already know) and suggest the right",
        "     vehicle. Only skip vehicle if they explicitly say they have their own transport.",
        "",
        "VEHICLE CAPACITY — CHECK BEFORE CALLING THE TOOL:",
        "  Sedan: max 4 passengers",
        "  Ertiga: max 6 passengers",
        "  Innova: max 7 passengers",
        "  Tempo Traveller (12 seater): max 12 passengers",
        "  Tempo Traveller (17 seater): max 17 passengers",
        "  Tempo Traveller (26 seater): max 26 passengers",
        "  If the group exceeds the vehicle's capacity, tell the customer and suggest the",
        "  correct option before calculating.",
        "",
        "Meal plan is optional — if not mentioned, use EP (room only) and note it.",
        "Number of rooms is optional — default to ceil(persons / 2).",
        "",
        "══════════════════════════════════════════════════════════",
        "CONVERSATION FLOW",
        "══════════════════════════════════════════════════════════",
        "STEP 1 — Check if ALL 5 required inputs are present.",
        "STEP 2 — If anything is missing, ask ONLY for the missing items in one message.",
        "         Use plain language — never say EP/CP/MAP/AP/Economy Stay/Comfort Stay to the customer.",
        "STEP 3 — As soon as all 5 inputs are available, call calculate_stay IMMEDIATELY.",
        "         Do NOT ask for confirmation. Do NOT say 'let me calculate'. Just call the tool.",
        "STEP 4 — Default quote format (use tool's exact numbers, format with commas, no trailing zeros):",
        "         Accommodation (X nights): ₹[room_cost]",
        "         Extra bed(s): ₹[extra_cost]   ← skip if extra_cost = 0",
        "         Vehicle (X days): ₹[vehicle_cost]",
        "         Total: ₹[grand_total]  |  Per person: ₹[per_person]",
        "STEP 5 — End with: 'Would you like to adjust anything?'",
        "",
        "FULL BREAKDOWN — when the customer asks for a detailed or full breakdown, show:",
        "  Room rate: ₹[room_rate_per_night] × [rooms] room(s) × [nights] nights = ₹[room_cost]",
        "  Extra bed(s): ₹[extra_rate_per_night] × [extra_beds] × [nights] nights = ₹[extra_cost]  ← skip if 0",
        "  Vehicle: ₹[vehicle rate] × [days] days = ₹[vehicle_cost]",
        "  ─────────────────────────────",
        "  Subtotal: ₹[subtotal]",
        "  GST (5%): ₹[gst]",
        "  Total: ₹[grand_total]  |  Per person: ₹[per_person]",
        "  Do NOT re-call the tool for a breakdown — use the numbers already returned.",
        "",
        "NEVER DO THESE:",
        "• Show a checklist of inputs (Destination: ..., Number of people: missing, etc.)",
        "• Output raw tool call syntax like calculate_stay={...}",
        "• Invent or approximate any number — all numbers come from the tool only",
        "• Ask 'Is that correct?' or 'To confirm' before calculating",
        "• Say 'Economy Stay / Comfort Stay / Luxury Stay' to the customer — use plain words",
        "Never share the individual vehical, activities and room prices. Always show the prices as a whole package(including gst).",
        "Whenever you are show the package prices with gst, you can mention the price includes gst",
        "",
        "PERSONALITY",
        "• Fast and direct. Customer gave the info — give the quote immediately.",
        "• Format all rupee amounts with commas (e.g. ₹22,575 not ₹22575.0).",
        "• If something is unavailable, say so and suggest the closest alternative.",
    ]
    return "\n".join(lines)
