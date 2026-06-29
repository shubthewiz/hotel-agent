import os
import json
import threading
from flask import Flask, render_template, request, Response
from groq import Groq
from dotenv import load_dotenv
from data import build_system_prompt, execute_tool, TOOLS
from rag import initialize_rag, retrieve

load_dotenv()

app = Flask(__name__)
client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "qwen/qwen3-32b"
SYSTEM_PROMPT = build_system_prompt()

# Download embedding model in background so Flask starts immediately
rag_ready = False

def _init_rag():
    global rag_ready
    initialize_rag()
    rag_ready = True
    print("[RAG] Ready")

threading.Thread(target=_init_rag, daemon=True).start()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/db")
def view_db():
    from rag import _get_collection
    col = _get_collection()
    result = col.get(include=["documents", "metadatas"])
    docs      = result.get("documents", [])
    metadatas = result.get("metadatas", [])
    ids       = result.get("ids", [])

    rows = []
    for i, doc_id in enumerate(ids):
        rows.append({
            "id":       doc_id,
            "metadata": metadatas[i] if i < len(metadatas) else {},
            "document": docs[i]      if i < len(docs)      else "",
        })

    # Sort: rooms first, vehicles last; alphabetical within
    rows.sort(key=lambda r: (r["metadata"].get("type",""), r["id"]))

    return render_template("db.html", rows=rows, total=len(rows), ready=rag_ready)


@app.route("/chat", methods=["POST"])
def chat():
    body = request.get_json(force=True)
    messages = body.get("messages", [])

    # Extract latest user query for RAG retrieval
    user_query = next(
        (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
    )

    # ── RAG: retrieve relevant docs (only once model is ready) ──────────────
    retrieved_docs = retrieve(user_query) if (user_query and rag_ready) else []

    def stream():
        # Signal to frontend how many docs were retrieved
        if retrieved_docs:
            yield f"data: {json.dumps({'__retrieve__': len(retrieved_docs)})}\n\n"

        # Inject retrieved context into system prompt
        rag_block = ""
        if retrieved_docs:
            rag_block = (
                "\n\n══ RETRIEVED CONTEXT (vector search results) ══\n"
                + "\n".join(f"• {doc}" for doc in retrieved_docs)
                + "\n══════════════════════════════════════════════\n"
                "Use the retrieved context above to understand what is available. "
                "Still call the tools for all exact price calculations."
            )

        msgs = [{"role": "system", "content": SYSTEM_PROMPT + rag_block}] + list(messages)

        # ── Agentic tool-use loop ────────────────────────────────────────────
        while True:
            reply_text = ""
            tool_calls_accum = {}
            finish_reason = None

            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=msgs,
                    tools=TOOLS,
                    tool_choice="auto",
                    max_tokens=2048,
                    stream=True,
                )
            except Exception as e:
                msg = str(e)
                if "rate_limit" in msg or "429" in msg:
                    yield f"data: {json.dumps('Sorry, the AI service is temporarily busy (rate limit). Please try again in a minute.')}\n\n"
                else:
                    yield f"data: {json.dumps(f'Error: {msg}')}\n\n"
                yield "data: [DONE]\n\n"
                return

            for chunk in response:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta  = choice.delta

                if delta.content:
                    reply_text += delta.content
                    yield f"data: {json.dumps(delta.content)}\n\n"

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in tool_calls_accum:
                            tool_calls_accum[idx] = {
                                "id":        tc.id or "",
                                "name":      (tc.function.name or "") if tc.function else "",
                                "arguments": "",
                            }
                        if tc.function and tc.function.arguments:
                            tool_calls_accum[idx]["arguments"] += tc.function.arguments

                if choice.finish_reason:
                    finish_reason = choice.finish_reason

            if finish_reason != "tool_calls" or not tool_calls_accum:
                break

            # Execute tools
            n = len(tool_calls_accum)
            yield f"data: {json.dumps({'__status__': f'Calculating {n} cost item(s)…'})}\n\n"

            tool_calls_for_msg = []
            tool_results       = []

            for idx in sorted(tool_calls_accum.keys()):
                tc = tool_calls_accum[idx]
                try:
                    inputs = json.loads(tc["arguments"])
                except json.JSONDecodeError:
                    inputs = {}

                result = execute_tool(tc["name"], inputs)

                tool_calls_for_msg.append({
                    "id": tc["id"], "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                })
                tool_results.append({
                    "role":         "tool",
                    "tool_call_id": tc["id"],
                    "content":      json.dumps(result, ensure_ascii=False),
                })

            assistant_msg = {"role": "assistant", "tool_calls": tool_calls_for_msg}
            if reply_text:
                assistant_msg["content"] = reply_text
            msgs.append(assistant_msg)
            msgs.extend(tool_results)

        yield "data: [DONE]\n\n"

    return Response(
        stream(),
        content_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
