# Section A — Concept Application (M18-A1)

---

## Scenario S1 — Clear vs. Unclear Prompts in Customer Support

### What Distinguishes a Clear Prompt from an Unclear One
In a customer support refund workflow, an **unclear prompt** relies on open-ended instructions (e.g., *"Help the user with their refund"*), leaving the model to guess eligibility criteria, verification preconditions, tone, and output structure. A **clear prompt** is unambiguous, deterministic, and constrained: it explicitly states the agent's role, required preconditions (verifying order status before making a decision), exact decision boundaries, and a strict output format.

### Two Specific Prompt Changes and Justifications
1. **Add Explicit Decision Rules and Verification Preconditions**
   - *Change:* Instruct the model: *"Before approving or refusing a refund, check the `order_status` field. Only approve refunds when `order_status` is `'Delivered'` with a verified `'missing_item'` or `'damaged'` flag, or `'Cancelled'`. If `order_status` is missing or `'In Transit'`, ask the user for the order ID or escalate rather than deciding."*
   - *Justification:* Without explicit conditional rules, the LLM improvises policy thresholds across runs—causing both false refusals on eligible orders and unauthorized approvals without status checks.
2. **Enforce a Structured Output Format**
   - *Change:* Require a fixed schema such as JSON (`{"order_verified": bool, "decision": "APPROVE" | "REFUSE" | "NEED_INFO", "reason": str, "customer_reply": str}`) and set `temperature=0`.
   - *Justification:* Constraining the response structure forces the model to surface its verification check (`order_verified`) before outputting a decision, eliminates rambling or contradictory phrasing, and lets downstream application logic parse and validate responses reliably.

---

## Scenario S2 — Zero-Shot vs. Few-Shot Complaint Classification

### Comparison
- **Zero-Shot Prompting:** Supplies only the task description and the four class names (`'Late Delivery'`, `'Wrong Item'`, `'Missing Item'`, `'Poor Quality'`). It uses minimal prompt tokens and requires no curated examples, but it struggles on borderline complaints (e.g., cold food due to a 50-minute delay—is that `'Late Delivery'` or `'Poor Quality'`?) and may drift in label formatting.
- **Few-Shot Prompting:** Includes a small, curated set of labelled `Input / Output` examples alongside the category definitions. It anchors the model's decision boundaries, teaches exact label capitalization/spelling, and handles domain-specific phrasing far more consistently.

### Recommended Approach & Justification
I would choose **few-shot prompting using a carefully selected subset of the 200 labelled examples** (not all 200). Passing all 200 examples exceeds the limited context window, wastes tokens, and degrades accuracy through attention dilution. Zero-shot is lightweight, but when 200 labelled examples already exist, discarding them sacrifices easy consistency gains on ambiguous food-delivery complaints. Selecting a compact, balanced few-shot set captures the benefits of labelled data within the context limit.

### Factors Determining the Number of Examples
1. **Context Window & Token Budget:** Total tokens for system instructions + examples + incoming complaint + output must stay safely inside the model's context limit.
2. **Class Coverage & Balance:** At least 1–2 representative examples per category (4–8 total for 4 classes) so the model does not over-predict an over-represented class.
3. **Boundary Ambiguity:** Include tricky edge cases (e.g., distinguishing `'Wrong Item'` vs. `'Missing Item'`, or `'Late Delivery'` vs. `'Poor Quality'`).
4. **Latency, Cost & Diminishing Returns:** Beyond ~8–12 well-chosen examples on a 4-class text classifier, extra examples add cost and latency with minimal accuracy gain.

---

## Scenario S3 — Chain-of-Thought (CoT) Prompting for Route Sequencing

### How CoT Improves Output Quality
Calculating an optimal 5-stop delivery sequence requires combining multiple constraints simultaneously: priority tiers, traffic delays, and travel order. Direct prompting forces the LLM to output the final stop order in one pass, leading to hidden constraint violations and arithmetic mistakes. **Chain-of-Thought (CoT) prompting** instructs the model to reason step by step—evaluating high-priority orders first, comparing travel + traffic delay penalties across candidate legs, and verifying all five stops are scheduled—before emitting the final sequence. This intermediate scratchpad markedly reduces logic errors and gives operations staff an auditable explanation.

### Example Restructured CoT Prompt
```text
You are a delivery routing assistant. Determine the best stop sequence for the 5 orders below.

Orders: [list of 5 addresses, priority levels, and traffic delays]

Follow these steps before giving your final answer:
Step 1: Group the stops by priority level (Urgent > High > Standard).
Step 2: Within each priority tier, estimate cumulative delay (base travel + traffic delay) for candidate stop orders.
Step 3: Check that no Urgent order is delayed past its SLA window.
Step 4: Output the final ordered list of 5 stops and a brief summary of total estimated delay.

Let's think step by step.
```

### One Limitation of CoT
CoT increases output token count and response latency, and—because LLMs generate probabilistic text rather than running an exact graph-search or Travelling Salesman solver—the model can still produce a plausible-looking but suboptimal route when numerical constraints grow complex.

---

## Scenario S4 — RAG vs. Fine-Tuning for a Quarterly Policy Handbook

### Why RAG Is Better for This Use Case
1. **Handling Frequent Quarterly Updates:** A 150-page handbook covering payout rules, SLAs, and disputes changes every quarter. With **RAG**, updating the knowledge base simply means re-chunking and re-embedding the modified sections in the vector store—changes take effect in minutes with zero model retraining. **Fine-tuning** bakes information into model weights, so every quarterly policy change requires curating training pairs, retraining, and re-evaluating, while risking stale rules bleeding through from earlier training runs.
2. **Factual Grounding, Auditability, and Cost:** RAG injects exact handbook excerpts into the prompt at query time, enabling section/page citations and strict refusal (`"Not in the handbook"`) when information is absent. Fine-tuning alone cannot easily guarantee verbatim numeric accuracy (e.g., exact payout percentages or SLA minutes) across 150 pages and incurs much higher compute and maintenance costs.

### When Fine-Tuning Would Be the Better Choice
Fine-tuning is preferable when the goal is teaching the model a **consistent style, tone, domain vocabulary, or specialized structured output behavior** over relatively static rules—for example, training a compact model to rewrite delivery partner messages in a strict brand voice or parse unstructured courier shorthand into a fixed internal schema.

---

## Scenario S5 — Chunk Size & Chunk Overlap on Restaurant Menu PDFs

### Role of `chunk_size` and `chunk_overlap`
- **`chunk_size`:** Controls how many words or tokens each indexed segment holds. Too small a `chunk_size` splits related facts (like a dish title and its price in the next paragraph) into separate chunks; too large a `chunk_size` packs unrelated dishes together, diluting the embedding signal.
- **`chunk_overlap`:** Repeats a trailing window of words/tokens from one chunk at the start of the next so context near chunk boundaries is preserved in at least one chunk.

### How to Adjust Parameters to Fix the Retrieval Issues
1. **Increase `chunk_size` moderately** (e.g., from a tiny window to ~200–350 tokens / ~150–250 words) and split on **sentence or paragraph/item boundaries** rather than cutting mid-sentence, ensuring a dish name and its immediately following price paragraph land in the same chunk.
2. **Increase `chunk_overlap`** (e.g., to ~15–20% of `chunk_size`, such as 30–50 words) so if a split falls near a dish entry, the dish name and price still co-occur inside the overlapping chunk.

### Trade-Off Introduced
Increasing `chunk_size` and `chunk_overlap` **reduces retrieval precision and increases storage/token cost**: larger chunks bring more surrounding menu items into the LLM prompt (higher prompt token usage and potential distraction), and higher overlap stores more redundant chunks in the vector index.

---

## Scenario S6 — FAISS vs. ChromaDB and Stale Complaint Records

### Comparison: FAISS vs. ChromaDB
- **FAISS:** A high-performance C++/Python library for dense vector similarity search (`IndexFlatIP`, `IndexFlatL2`, IVF, HNSW). It excels at raw search speed in memory, but it has no native document/metadata store, no built-in persistence server, and limited support for selective record deletion or metadata filtering.
- **ChromaDB:** A full vector database built on SQLite + HNSW that persists embeddings alongside raw text and structured metadata, supports metadata filtering (`where={...}`), and provides native `upsert`, `update`, and `delete` operations by document ID.

### Scenario Where Each Is Better
- **FAISS is better** when querying a **large, mostly static corpus** (or one rebuilt in batch nightly) where minimal search latency and low overhead are top priorities.
- **ChromaDB is better** when building a **dynamic application** that needs persistent storage, incremental additions/updates/deletions, and metadata-filtered retrieval (e.g., filtering by `status`, `city`, or `date`).

### Does Switching to ChromaDB Alone Solve the Outdated-Record Problem?
**No.** Simply migrating existing embeddings from FAISS to ChromaDB will still return resolved complaints unless the application actively updates or removes those records.

### Additional Step Required Regardless of Vector Store
You must implement a **lifecycle synchronization step** triggered whenever a complaint is marked resolved in the operational database:
- In **ChromaDB**: call `collection.delete(ids=[complaint_id])` (or update its metadata `status="resolved"` and filter every query with `where={"status": "open"}`).
- In **FAISS**: remove the ID via `IndexIDMap.remove_ids(...)` (or rebuild the index on schedule / filter against an active-ID lookup table before returning results).
