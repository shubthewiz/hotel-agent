# Hotel Agent — AI Travel Pricing Assistant

An AI-powered travel pricing agent for Northeast India hotel and itinerary quotes. Built with Flask, Groq LLM, and MySQL-backed RAG.

## Features

- **Accurate pricing** — Python tool handles all math (rooms × nights + vehicle × days + 5% GST). LLM never guesses numbers.
- **Tool-use architecture** — Agentic loop with function calling. LLM decides when to call `calculate_stay`, Python executes it.
- **RAG with MySQL** — 384-dim sentence-transformer embeddings stored as BLOBs in MySQL. Cosine similarity search in Python/numpy. Demonstrates scalability without a separate vector DB.
- **Streaming responses** — Server-Sent Events (SSE) for real-time output.
- **Vehicle capacity validation** — Automatically catches oversized groups and suggests the right vehicle.
- **Multi-leg trips** — Calls the tool once per destination for combined itineraries.

## Stack

| Layer | Tech |
|---|---|
| Backend | Python / Flask |
| LLM | Groq API (`qwen/qwen3-32b`) |
| Vector DB | MySQL (`rag_documents` table, BLOB embeddings) |
| Pricing DB | MySQL (`hotel_rates`, `vehicle_rates`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |

## Pricing Logic

```
room_cost    = rooms × (ep + meal_plan_addon) × nights
vehicle_cost = vehicle_rate × days
subtotal     = room_cost + extra_bed_cost + vehicle_cost
grand_total  = subtotal × 1.05  (5% GST)
per_person   = grand_total / num_persons
```

- **Nights** = days − 1 (rooms charged per night)
- **Vehicle** charged per total trip day
- **Extra beds** = persons − (rooms × 2), charged at extra_person rate

## Destinations & Categories

Covers: Meghalaya, Arunachal, Sikkim, Darjeeling, Ladakh

Categories: Economy Stay, Comfort Stay, Premium Stay, Luxury Stay, Signature Stay

Meal Plans: EP (room only), CP (+breakfast), MAP (+breakfast + 1 meal), AP (all meals)

## Setup

### Prerequisites
- Python 3.10+
- MySQL 8.x running on port 3306

### 1. Clone & install

```bash
git clone https://github.com/shubthewiz/hotel-agent.git
cd hotel-agent
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your Groq API key
```

```env
GROQ_API_KEY=gsk_...
```

### 3. Set up MySQL

Create the database and tables:

```sql
CREATE DATABASE hotel_rag CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

Then run the schema setup (connects as `root`/`root` on `127.0.0.1:3306`):

```bash
python data.py   # loads pricing data into MySQL
python rag.py    # embeds and indexes RAG documents
```

> To change DB credentials, update `DB_CFG` in both `data.py` and `rag.py`.

### 4. Run

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000)

## Project Structure

```
hotel_agent/
├── app.py          # Flask app, SSE streaming, agentic tool-use loop
├── data.py         # Pricing logic, calculate_stay tool, system prompt
├── rag.py          # MySQL RAG: embed, store, cosine similarity search
├── templates/
│   ├── index.html  # Chat UI
│   └── db.html     # RAG document viewer (/db route)
├── requirements.txt
└── .env.example
```

## API

### `POST /chat`
Accepts a message history, streams the LLM response via SSE.

```json
{ "messages": [{ "role": "user", "content": "3 nights Meghalaya 2 people comfort CP sedan" }] }
```

### `GET /db`
View all indexed RAG documents with metadata.
