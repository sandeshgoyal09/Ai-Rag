# 📄 Unlocking Document Intelligence: A Comprehensive Guide to Multimodal Extraction

> **A Deep Technical Dive into Building Production-Grade RAG Pipelines**  
> *How We Extract Text, Tables, Images, Graphs, and Formulas from Complex Documents*

---

## 📋 Table of Contents

1. [The Unstructured Data Bottleneck](#1-the-unstructured-data-bottleneck)
2. [Architecture Overview](#2-architecture-overview)
3. [The Complete Extraction Pipeline](#3-the-complete-extraction-pipeline)
4. [Deep Dive: The 5 Pillars of Extraction](#4-deep-dive-the-5-pillars-of-extraction)
5. [Expected Output Structure](#5-expected-output-structure)
6. [RAG Integration & Semantic Chunking](#6-rag-integration--semantic-chunking)
7. [Intelligent Retrieval: The Agentic Query Engine](#7-intelligent-retrieval-the-agentic-query-engine)
8. [Conclusion](#8-conclusion)

---

## 1. The Unstructured Data Bottleneck

### 🚨 The Problem

In the rapidly evolving landscape of **Retrieval-Augmented Generation (RAG)**, the quality of your answers is directly tied to the quality of your document ingestion. Traditional extraction pipelines treat documents as simple text files, using tools like:

- **pypdf**: Extracts raw text but loses all structure
- **Tesseract OCR**: Good for scanned documents but can't understand layout
- **Simple text parsers**: Flatten everything into a linear stream

**What gets lost?**

| Document Element | Traditional Extraction | Impact |
|-----------------|----------------------|---------|
| **Tables** | Flattened into nonsense strings | Row/column relationships destroyed |
| **Charts & Graphs** | Completely ignored | Most valuable visual insights lost |
| **Images** | Treated as blank spaces | Zero context to LLM |
| **Formulas** | Garbled character sequences | Mathematical meaning lost |
| **Layout** | Columns mixed together | Reading order destroyed |

### ✅ Our Solution

We built an **"Agentic" Extraction Pipeline** that treats documents not as text files, but as **visual canvases** containing distinct cognitive zones. Each element type gets specialized treatment using the best tool for the job.

---

## 2. Architecture Overview

### 🏗️ The "Eyes, Brain, and Logic" Approach

Our pipeline combines three complementary technologies:

```mermaid
graph TD
    A[PDF Document] --> B[Eyes: YOLO11 Computer Vision]
    A --> C[Logic: PDFPlumber/Camelot Parser]
    
    B --> D{Detected Elements}
    C --> E[Clean Text Stream]
    
    D --> F[Tables]
    D --> G[Images/Graphs]
    D --> H[Formulas]
    
    F --> I[Brain: Gemini 2.5 Flash]
    G --> I
    H --> I
    
    I --> J[Enriched Metadata]
    E --> K[Structured Document]
    J --> K
    
    K --> L[Vector Database RAG]
    
    style B fill:#4CAF50
    style C fill:#2196F3
    style I fill:#FF9800
    style L fill:#9C27B0
```

#### Component Breakdown

| Component | Role | Technology | Purpose |
|-----------|------|------------|---------|
| **👁️ Eyes** | Visual Layout Detection | YOLO11 Document Layout Model | Identifies Tables, Figures, Formulas |
| **⚙️ Logic** | Deterministic Parsing | Camelot + PDFPlumber | High-precision text & structure recovery |
| **🧠 Brain** | Semantic Understanding | Gemini 2.5 Flash (Multimodal LLM) | Reasons about visual content |

---

## 3. The Complete Extraction Pipeline

### 📊 End-to-End Workflow

Here's how a PDF document flows through our system:

```mermaid
flowchart TB
    Start[PDF Input] --> Convert[Convert Pages to Images<br/>300 DPI]
    Convert --> Detect[YOLO Layout Detection<br/>Tables, Figures, Formulas]
    
    Detect --> Map[Map Bounding Boxes<br/>Image coords → PDF coords]
    
    Map --> Split{For Each Page Element}
    
    Split --> Text[Extract Text<br/>with Suppression]
    Split --> Table[Extract Tables<br/>Hybrid Method]
    Split --> Image[Extract Images<br/>Visual Analysis]
    Split --> Formula[Extract Formulas<br/>Semantic Enrichment]
    
    Text --> Suppress{Word in<br/>Element Box?}
    Suppress -->|Yes| Skip[Skip Word]
    Suppress -->|No| Keep[Add to Text Stream]
    
    Table --> Camelot{Try Camelot<br/>Bordered Table?}
    Camelot -->|Success| TableDone[Table HTML]
    Camelot -->|Fail| Gemini1[Gemini Vision<br/>Extract Table]
    Gemini1 --> TableDone
    
    Image --> Context[Get Previous Text<br/>Context]
    Context --> Gemini2[Gemini Vision<br/>Analyze Image]
    Gemini2 --> ImageDone[Graph Data/<br/>Mermaid/Caption]
    
    Formula --> Gemini3[Gemini Vision<br/>Explain Formula]
    Gemini3 --> FormulaDone[LaTeX + Explanation]
    
    Keep --> Assemble[Assemble Shadow Document]
    TableDone --> Assemble
    ImageDone --> Assemble
    FormulaDone --> Assemble
    Skip --> Assemble
    
    Assemble --> Output[Text Stream +<br/>Metadata JSON]
    
    Output --> Chunk[Protected Block<br/>Chunking]
    Chunk --> Vector[Vector Database]
    
    style Start fill:#E3F2FD
    style Convert fill:#FFF3E0
    style Detect fill:#E8F5E9
    style Gemini1 fill:#FCE4EC
    style Gemini2 fill:#FCE4EC
    style Gemini3 fill:#FCE4EC
    style Vector fill:#F3E5F5
```

### 🔄 Step-by-Step Process

1. **Ingest & Convert**  
   - PDF pages → High-resolution images (300+ DPI)
   - Maintains visual fidelity for computer vision

2. **Layout Detection**  
   - YOLO scans each page image
   - Identifies bounding boxes for: Tables, Pictures, Formulas
   - Returns coordinates + confidence scores

3. **Coordinate Mapping**  
   - Convert image coordinates (top-left origin) → PDF coordinates (bottom-left origin)
   - Critical for text suppression accuracy

4. **Extract & Suppress**  
   - **Outside boxes**: Extract clean text
   - **Inside boxes**: Use specialized handlers

5. **Semantic Enrichment**  
   - Pass visual crops to Gemini 2.5 Flash
   - Get semantic descriptions, structured data

6. **Reconstruct**  
   - Assemble "Shadow Document" with placeholders
   - Link text stream to rich metadata objects

---

## 4. Deep Dive: The 5 Pillars of Extraction

### 📝 Pillar 1: Text — The "Clean Stream" Strategy

#### The Challenge
Standard extractors read across columns and through tables, creating nonsensical text like:

```
Revenue Costs Q1 100 50 Q2 150 60 Profits exceeded...
```

#### Our Solution: Bounding Box Suppression

```mermaid
flowchart LR
    A[Page Words] --> B{For Each Word}
    B --> C[Get Word BBox]
    C --> D{Word overlaps<br/>Table/Image/Formula?}
    D -->|Yes| E[SUPPRESS<br/>Don't add to text]
    D -->|No| F[ADD to Clean Stream]
    
    style E fill:#FFCDD2
    style F fill:#C8E6C9
```

**How It Works:**

1. YOLO detects a table at coordinates `[100, 200, 500, 600]`
2. We convert to PDF coordinates
3. PDFPlumber extracts all words with their bounding boxes
4. For each word, we check:
   ```python
   word_center_x = (x0 + x1) / 2
   word_center_y = (y0 + y1) / 2
   
   if (table_x0 <= word_center_x <= table_x1) and 
      (table_y0 <= word_center_y <= table_y1):
       # Word is inside table, SKIP IT
   ```

**Result:** Clean narrative flow, free from table data pollution.

---

### 📊 Pillar 2: Tables — The Hybrid Engine

Tables are the most challenging element. We use a **two-tier failover system**:

```mermaid
flowchart TB
    Start[Table Detected] --> Tier1[Tier 1: Camelot Lattice Mode]
    
    Tier1 --> Check{Accuracy > 80%?}
    Check -->|Yes| Success1[✅ Use Camelot HTML]
    Check -->|No| Tier2[Tier 2: Gemini Vision]
    
    Tier2 --> Crop[Crop Table Region<br/>from Page Image]
    Crop --> Prompt[Send to Gemini with<br/>JSON Schema]
    
    Prompt --> Schema{Enforce Schema}
    Schema --> Fields[table_html<br/>rows, cols<br/>confidence]
    
    Fields --> Success2[✅ Use Gemini HTML]
    
    Success1 --> Final[HTML Table]
    Success2 --> Final
    
    style Tier1 fill:#BBDEFB
    style Tier2 fill:#FFE0B2
    style Final fill:#C8E6C9
```

#### Tier 1: Camelot (Deterministic)

**When to use:** Tables with clear borders/gridlines

**How it works:**
```python
camelot_tables = camelot.read_pdf(
    pdf_path,
    pages=str(page_num),
    flavor="lattice",  # Detects grid lines
    table_areas=[table_area_str]
)

if table.accuracy > 80:
    return table.df.to_html()  # High quality!
```

**Pros:**
- Lightning fast (no API calls)
- Extremely accurate for bordered tables
- Free (no LLM costs)

**Cons:**
- Fails on borderless/whitespace-aligned tables
- Can't handle handwritten or scanned tables

#### Tier 2: Gemini Vision (Semantic)

**When to use:** Complex, borderless, or scanned tables

**How it works:**
```python
schema = {
    "type": "object",
    "properties": {
        "table_html": {"type": "string"},
        "rows": {"type": "integer"},
        "cols": {"type": "integer"},
        "confidence": {"type": "number"}
    }
}

image_part = {
    "mime_type": "image/png",
    "data": base64.b64encode(table_image)
}

response = gemini.generate_content(
    [table_extraction_prompt, image_part],
    generation_config={"response_schema": schema}
)
```

**Pros:**
- Can "see" implied structures (whitespace alignment)
- Handles scanned/handwritten tables
- Works on any table format

**Cons:**
- Slower (API latency)
- Costs per API call
- Occasional hallucination (mitigated by schema)

---

### 🖼️ Pillar 3: Images & Graphs — Visual Reasoning

Extracting an image file is useless if the LLM can't **search its contents**. We transform pixels into concepts.

#### Graph Analysis Pipeline

```mermaid
sequenceDiagram
    participant Y as YOLO
    participant C as Context Extractor
    participant G as Gemini Vision
    participant M as Metadata Store
    
    Y->>C: Picture detected at bbox
    C->>C: Get 3 lines of text<br/>before image
    C->>G: Send image + context
    
    Note over G: Analyze based on context hints
    
    G->>G: Is this a chart?
    G->>G: Extract axes, trends, values
    G->>G: Convert to Markdown table
    
    G->>G: Is this a flowchart?
    G->>G: Generate Mermaid code
    
    G->>M: Store structured data
    M-->>M: image_id: {caption, data, mermaid}
```

#### What We Extract from Images

| Image Type | Extraction Output | Example |
|------------|------------------|---------|
| **Bar/Line Chart** | Axes labels, units, trend description, data table | `{"x_axis": "Years", "y_axis": "$M", "trend": "Linear growth"}` |
| **Flowchart** | Mermaid.js code representation | `graph TD; A-->B; B-->C;` |
| **Diagram** | Detailed caption + component descriptions | Technical architecture breakdown |
| **Photo** | Visual description + context linking | Equipment identification |

#### Example: Chart Extraction

**Input:** Chart image showing revenue over 5 years

**Output:**
```json
{
  "type": "chart",
  "chart_type": "line_chart",
  "axes": {
    "x": {"label": "Fiscal Year", "range": "2020-2024"},
    "y": {"label": "Revenue", "unit": "$M"}
  },
  "trend": "Consistent growth with 15% CAGR, dip in 2022",
  "data_table": "| Year | Revenue |\n|------|--------|\n| 2020 | 100 |...",
  "mermaid": null
}
```

---

### 🧮 Pillar 4: Formulas — Semantic Mathematics

Raw LaTeX is great for rendering, but terrible for semantic search.

#### The Problem
```latex
E = mc^2
```
How do you search for this if you don't know the symbols?

#### Our Solution: Semantic Enrichment

```mermaid
flowchart LR
    A[Formula Detected] --> B[Crop Region]
    B --> C[Send to Gemini]
    C --> D[Extract LaTeX]
    D --> E[Generate Explanation]
    E --> F[Identify Variables]
    F --> G[Describe Use Case]
    
    G --> H[Unified Output]
    
    style H fill:#E1BEE7
```

**What We Extract:**

1. **LaTeX Transcription**
   ```
   E = mc^2
   ```

2. **Plain English**
   ```
   This is Einstein's Mass-Energy Equivalence formula
   ```

3. **Variable Definitions**
   ```
   E = Energy (joules)
   m = Mass (kilograms)
   c = Speed of light (m/s)
   ```

4. **Use Case**
   ```
   Used in nuclear physics to calculate the energy 
   released from mass conversion
   ```

**Result:** Users can search for "energy mass relationship" and find the formula!

---

### 🎯 Pillar 5: Context-Aware Processing

Every extraction uses **surrounding text** as context:

```python
# Get the 3 lines of text BEFORE the element
if len(full_text) > 3:
    context = "\n".join(full_text[-3:])
else:
    context = "\n".join(full_text)

# Pass to Vision LLM
extract_table_with_llm(image, context_text=context)
```

**Why This Matters:**

If the text says: *"Figure 2 shows the revenue decline in Q2..."*

The Vision model now knows to focus on:
- Identifying it as a revenue chart
- Looking for Q2 data specifically
- Confirming a decline trend

---

## 5. Expected Output Structure

We don't produce a text file. We produce a **Structured Knowledge Graph**.

### 📄 Output Architecture

```mermaid
graph TB
    Doc[Document] --> Stream[Text Stream with Placeholders]
    Doc --> Meta[Metadata Store]
    
    Stream --> ID1["&lt;image_id&gt;tab-uuid-123&lt;/image_id&gt;"]
    Stream --> ID2["&lt;image_id&gt;img-uuid-456&lt;/image_id&gt;"]
    Stream --> ID3["&lt;image_id&gt;form-uuid-789&lt;/image_id&gt;"]
    
    Meta --> Obj1[Table Object JSON]
    Meta --> Obj2[Image Object JSON]
    Meta --> Obj3[Formula Object JSON]
    
    ID1 -.Links to.- Obj1
    ID2 -.Links to.- Obj2
    ID3 -.Links to.- Obj3
    
    style Stream fill:#E3F2FD
    style Meta fill:#FFF3E0
```

### Example: Complete Document Output

#### Text Stream
```markdown
The quarterly financial results demonstrate strong performance 
across all regions. Revenue increased by 15% year-over-year, 
driven primarily by the APAC expansion.

<image_id>chart-7f8a9d-2024</image_id>

The detailed breakdown by region is shown below:

<image_id>tab-3b2c1a-2024</image_id>

This growth aligns with our optimization strategy, based on 
the formula:

<image_id>form-9x8y7z</image_id>

We expect this trend to continue through Q4.
```

#### Metadata Store — Table Object
```json
{
  "element_id": "tab-3b2c1a-2024",
  "element_type": "table",
  "placeholder": "tab-3b2c1a-2024",
  "source_file": "Q3_Financial_Report.pdf",
  "page_number": 12,
  "bbox": [100.5, 300.2, 500.0, 750.0],
  "confidence": 0.94,
  "extraction_method": "hybrid_gemini_fallback",
  "content": {
    "html": "<table><tr><th>Region</th><th>Revenue</th><th>Growth</th></tr><tr><td>APAC</td><td>$250M</td><td>+28%</td></tr><tr><td>EMEA</td><td>$180M</td><td>+3%</td></tr><tr><td>Americas</td><td>$320M</td><td>+12%</td></tr></table>",
    "rows": 4,
    "cols": 3,
    "summary": "Regional revenue breakdown showing APAC leading with 28% growth, EMEA flat at 3%, Americas moderate at 12%"
  },
  "image_base64": "iVBORw0KGgoAAAANS...",
  "mime_type": "image/png"
}
```

#### Metadata Store — Chart Object
```json
{
  "element_id": "chart-7f8a9d-2024",
  "element_type": "picture",
  "placeholder": "chart-7f8a9d-2024",
  "page_number": 11,
  "content": {
    "caption": "Quarterly Revenue Growth Chart (FY 2024)",
    "chart_type": "bar_chart",
    "axes": {
      "x_axis": "Quarter (Q1-Q4)",
      "y_axis": "Revenue ($M)"
    },
    "trend_analysis": "Consistent quarter-over-quarter growth with Q3 showing the strongest performance at $750M, representing 15% increase from Q2",
    "data_table": "| Quarter | Revenue |\n|---------|--------|\n| Q1 | $620M |\n| Q2 | $650M |\n| Q3 | $750M |",
    "mermaid_diagram": null
  },
  "image_base64": "R0lGODlhAQABAI...",
  "mime_type": "image/png"
}
```

#### Metadata Store — Formula Object
```json
{
  "element_id": "form-9x8y7z",
  "element_type": "formula",
  "placeholder": "form-9x8y7z",
  "page_number": 13,
  "content": {
    "latex": "R_{opt} = \\alpha \\cdot \\frac{\\partial E}{\\partial t} + \\beta",
    "plain_english": "Optimized Revenue function based on energy derivative",
    "variables": {
      "r_opt": "Optimized Revenue",
      "alpha": "Scaling coefficient",
      "e": "Efficiency metric",
      "t": "Time period",
      "beta": "Baseline constant"
    },
    "use_case": "Used to calculate optimal revenue projections based on efficiency improvements over time"
  },
  "image_base64": "SGVsbG8gV29y...",
  "mime_type": "image/png"
}
```

---

## 6. RAG Integration & Semantic Chunking

### 🚨 The Chunking Problem

Standard RAG systems use **fixed-size chunking** (500 characters, 100 tokens, etc.)

**This is catastrophic for structured content:**

```
❌ BAD CHUNK BOUNDARY:
"...refer to the table below for details:
<table_id>tab-123</ta"

[CHUNK BREAK - LOSES TABLE]

"ble_id> which shows..."
```

### ✅ Our Solution: Protected Block Chunking

```mermaid
flowchart TB
    Start[Full Text Stream] --> Scan[Scan for Protected Blocks]
    
    Scan --> Find["Find all:<br/>&lt;image_id&gt;...&lt;/image_id&gt;<br/>&lt;table_id&gt;...&lt;/table_id&gt;"]
    
    Find --> Mark[Mark Block Positions]
    
    Mark --> Split{Create Chunks}
    
    Split --> Check{Chunk would split<br/>protected block?}
    
    Check -->|Yes| Extend[Extend chunk to include<br/>entire block]
    Check -->|No| Create[Create chunk normally]
    
    Extend --> Chunk1[Chunk with Complete Block]
    Create --> Chunk2[Regular Chunk]
    
    Chunk1 --> Embed[Generate Embeddings]
    Chunk2 --> Embed
    
    Embed --> Store[Vector Database]
    
    style Check fill:#FFF9C4
    style Extend fill:#C8E6C9
    style Store fill:#E1BEE7
```

#### Algorithm

```python
def get_chunks_with_relationships(text, chunk_size=800):
    # Find all protected block positions
    protected_blocks = []
    for pattern in [r"<image_id>.*?</image_id>"]:
        for match in re.finditer(pattern, text):
            protected_blocks.append((match.start(), match.end()))
    
    # Chunk by words
    chunk_start = 0
    chunk_end = chunk_start + chunk_size
    
    # Check if chunk_end falls inside a protected block
    for block_start, block_end in protected_blocks:
        if block_start < chunk_end < block_end:
            # EXTEND chunk to include entire block
            chunk_end = block_end
            break
    
    return chunks
```

#### Parent-Child Retrieval

```mermaid
sequenceDiagram
    participant U as User Query
    participant V as Vector DB
    participant P as Parent Chunk
    participant C as Child Metadata
    
    U->>V: Show me revenue by region
    V->>V: Semantic search
    V->>P: Return Parent Chunk
    
    Note over P: Contains placeholder tab-123
    
    P->>P: Extract placeholder ID
    P->>C: Fetch metadata for tab-123
    
    C-->>U: Return Summary, Table, Image
```

**Benefits:**
1. **Fast retrieval**: Vector search on summaries
2. **Complete context**: Full objects fetched on-demand
3. **Atomic units**: Never split tables/formulas mid-structure

---

## 7. Intelligent Retrieval: The Agentic Query Engine

Having extracted and chunked our documents, we now need an **intelligent retrieval system** that doesn't just match keywords, but understands user intent, optimizes queries, and verifies facts.

### 🤖 The LangGraph Agentic Architecture

We use **LangGraph** to create a stateful, multi-step retrieval agent that makes intelligent decisions at each stage.

```mermaid
graph TB
    Start([User Query]) --> Analyze[1. Query Analysis<br/>Optimize & Route]
    
    Analyze --> Decision1{Needs<br/>Retrieval?}
    
    Decision1 -->|Yes| Retrieve[2. Vector Search<br/>Top-K Chunks]
    Decision1 -->|No| SkipRetrieval[Use Conversation<br/>History Only]
    
    Retrieve --> Generate[3. Generate Initial Answer<br/>RAG Prompt]
    SkipRetrieval --> Generate
    
    Generate --> AnalyzeFacts[4. Analyze for Facts<br/>Identify Verification Needs]
    
    AnalyzeFacts --> Decision2{Needs Fact<br/>Check?}
    
    Decision2 -->|Yes| WebSearch[5. Web Search<br/>Tavily API]
    Decision2 -->|No| SkipFacts[Keep Initial Answer]
    
    WebSearch --> Finalize[6. Generate Final Answer<br/>Merge Facts]
    SkipFacts --> Finalize
    
    Finalize --> Replace[7. Replace Placeholders<br/>with Base64]
    
    Replace --> End([Final Answer<br/>with Images])
    
    style Analyze fill:#E3F2FD
    style Retrieve fill:#C8E6C9
    style Generate fill:#FFF9C4
    style WebSearch fill:#FFCCBC
    style Replace fill:#F3E5F5
    style End fill:#81C784
```

### 📋 Agent State Management

The agent maintains comprehensive state throughout the retrieval process:

```python
class AgentState:
    user_query: str              # Current question
    old_context: str             # Previous conversation context
    history: list                # Last 3 Q&A pairs
    current_context: str         # Retrieved chunks
    needs_retrieval: bool        # Query analysis decision
    retrieval_query: str         # Optimized search query
    initial_answer: str          # First RAG response
    fact_check_queries: list     # Web search queries
    fact_check_results: str      # Web search results
    final_answer: str            # Verified answer
```

---

### 🔍 Step 1: Intelligent Query Analysis

Not every query needs database retrieval. Sometimes the answer is in the conversation history.

```mermaid
flowchart LR
    Query[User Query] --> LLM[Query Analyzer LLM]
    
    LLM --> Parse{Parse Response}
    
    Parse -->|Simple/Follow-up| NoRetrieval[NEEDS_RETRIEVAL: no<br/>Use history only]
    Parse -->|New Information| YesRetrieval[NEEDS_RETRIEVAL: yes<br/>Optimize query]
    
    YesRetrieval --> Optimize[Generate Optimized Query<br/>Better semantic match]
    
    style NoRetrieval fill:#FFCDD2
    style YesRetrieval fill:#C8E6C9
    style Optimize fill:#BBDEFB
```

**Example:**

**User Query:** "What's the capital of that country?"  
**Analyzer Decision:**
```
NEEDS_RETRIEVAL: no
OPTIMIZED_QUERY: (use conversation history)
```

**User Query:** "Tell me about GAN architecture"  
**Analyzer Decision:**
```
NEEDS_RETRIEVAL: yes
OPTIMIZED_QUERY: "Generative Adversarial Network architecture explanation diagrams"
```

**Code:**
```python
def analyze_query(state: AgentState):
    analysis_prompt = f"""
    Based on the user query and conversation history, determine:
    1. Does this need new information retrieval? (yes/no)
    2. If yes, create an optimized search query.
    
    Previous Context: {state["old_context"]}
    History: {state["history"]}
    User Query: {state["user_query"]}
    """
    
    response = model.generate_content([analysis_prompt])
    
    # Parse response
    needs_retrieval = "yes" in response.text
    optimized_query = extract_optimized_query(response.text)
    
    return {
        "needs_retrieval": needs_retrieval,
        "retrieval_query": optimized_query
    }
```

---

### 🎯 Step 2: Vector Similarity Search

When retrieval is needed, we perform semantic search using embeddings.

```mermaid
sequenceDiagram
    participant A as Agent
    participant E as Embedding Model
    participant V as Vector DB<br/>(MongoDB)
    participant M as Metadata Store
    
    A->>E: Optimized Query
    E->>E: Generate Query Embedding
    E->>V: Cosine Similarity Search
    
    Note over V: Find Top-K chunks<br/>with highest similarity
    
    V->>V: Rank by distance
    V->>A: Return Top 3 Chunks
    
    Note over A: Chunks contain:<br/>- Text + placeholders<br/>- Chunk IDs<br/>- File names
    
    A->>A: Combine into context
```

**Implementation:**
```python
def retrieve_context(state: AgentState):
    query = state["retrieval_query"]
    
    # Get embedding for optimized query
    query_embedding = get_single_embedding(query)
    
    # MongoDB vector search
    results = mongo_db.similarity_search(
        query_embedding, 
        top_k=3  # Retrieve top 3 most relevant chunks
    )
    
    # Combine results
    current_context = "\n\n=== CHUNK ===\n\n".join([
        r['text'] for r in results
    ])
    
    return {"current_context": current_context}
```

**What Gets Retrieved:**

Each chunk contains:
- **Text content** with `<image_id>` placeholders
- **Previous/Next chunk IDs** for context expansion
- **File name** for source attribution
- **Embeddings** (already indexed)

---

### 💬 Step 3: Generate Initial Answer (RAG)

Now we combine retrieved context with the query to generate an answer.

```mermaid
flowchart TB
    Input1[User Query] --> Combine
    Input2[Conversation History] --> Combine
    Input3[Old Context] --> Combine
    Input4[Retrieved Chunks] --> Combine
    
    Combine[Assemble RAG Prompt] --> LLM[Gemini 2.5 Flash]
    
    LLM --> Parse[Parse LLM Response]
    
    Parse --> Extract[Extract Image IDs<br/>from answer]
    
    Extract --> Answer[Initial Answer<br/>with placeholders]
    
    style Combine fill:#FFF9C4
    style LLM fill:#BBDEFB
    style Answer fill:#C8E6C9
```

**RAG Prompt Structure:**
```python
rag_prompt = f"""
You are a smart assistant. Based on the context provided,
answer the user query accurately.

**CRITICAL**: When referencing images, tables, or formulas:
- Always use: <image_id>UUID</image_id>
- Never invent IDs, only use those in the context

Previous Context: {old_context}
Conversation History: {history}
Retrieved Context: {current_context}

User Query: {user_query}

Answer:
"""
```

**Initial Answer Example:**
```markdown
The GAN architecture consists of two networks: Generator and Discriminator.

<image_id>abc-123-def</image_id>

The experimental results show 92% accuracy:

<image_id>tab-456-ghi</image_id>

[source: gan_paper.pdf]
```

---

### ✅ Step 4: Fact-Checking Analysis

For queries about current events, statistics, or people, we need to verify facts via web search.

```mermaid
flowchart LR
    Answer[Initial Answer] --> Analyzer[Fact-Check<br/>Analyzer LLM]
    
    Analyzer --> Parse{Contains<br/>Time-Sensitive<br/>Facts?}
    
    Parse -->|No| Skip[NEEDS_FACT_CHECK: no<br/>Skip web search]
    Parse -->|Yes| Generate[Generate Verification<br/>Queries]
    
    Generate --> Queries["Query 1: 'Current president...'\nQuery 2: 'Latest GDP...'"]
    
    style Skip fill:#C8E6C9
    style Queries fill:#FFCCBC
```

**Fact-Check Analyzer Prompt:**
```python
fact_check_prompt = f"""
Review this answer and identify any facts that might need 
current verification (e.g., positions, recent events, statistics).

User Query: {user_query}
Answer: {initial_answer}

Respond:
NEEDS_FACT_CHECK: yes/no
QUERIES:
- <verification query 1>
- <verification query 2>
"""
```

**Example Output:**
```
NEEDS_FACT_CHECK: yes
QUERIES:
- Current president of India 2026
- India GDP growth rate latest
```

---

### 🌐 Step 5: Web Search (Tavily)

When fact-checking is needed, we use **Tavily API** for current information.

```mermaid
sequenceDiagram
    participant A as Agent
    participant T as Tavily API
    participant W as Web
    
    loop For Each Fact-Check Query
        A->>T: Search Query
        T->>W: Crawl Top Results
        W->>T: Page Content
        T->>T: Extract Relevant Info
        T->>A: Structured Results
    end
    
    A->>A: Aggregate All Results
```

**Implementation:**
```python
def perform_fact_check(state: AgentState):
    queries = state["fact_check_queries"]
    all_results = []
    
    for query in queries:
        search_results = tavily_client.search(
            query, 
            max_results=3
        )
        
        formatted = f"\nQuery: {query}\n"
        for result in search_results['results']:
            formatted += f"- {result['title']}\n"
            formatted += f"  {result['content']}\n"
            formatted += f"  Source: {result['url']}\n"
        
        all_results.append(formatted)
    
    return {"fact_check_results": "\n".join(all_results)}
```

---

### 🔄 Step 6: Generate Final Answer (with Facts)

If web search was performed, we merge the verified facts with the initial answer.

```mermaid
flowchart TB
    Initial[Initial Answer] --> Merge
    Facts[Fact-Check Results] --> Merge
    
    Merge[Final Answer Prompt] --> LLM[Gemini 2.5]
    
    LLM --> Preserve{Preserve<br/>Image IDs?}
    
    Preserve -->|Yes| Final[Final Answer<br/>Updated Facts<br/>Same Image IDs]
    
    style Initial fill:#E3F2FD
    style Facts fill:#FFCCBC
    style Final fill:#81C784
```

**Critical Constraint: Preserve Image IDs**

```python
final_prompt = f"""
Update the answer with verified facts, but:
1. Keep ALL <image_id> tags EXACTLY as they are
2. Do NOT change image sequence
3. Only update factual content

Initial Answer: {initial_answer}
Verified Facts: {fact_check_results}

Updated Answer:
"""
```

---

### 🖼️ Step 7: Placeholder-to-Base64 Replacement

Finally, we replace all `<image_id>` placeholders with actual base64-encoded images for display.

```mermaid
flowchart LR
    Answer[Final Answer Text] --> Scan[Scan for Image IDs]
    
    Scan --> Extract[Extract All UUIDs]
    
    Extract --> Fetch[Fetch from Metadata DB]
    
    Fetch --> DB[(MongoDB<br/>Images Collection)]
    
    DB --> Replace[Replace Placeholders<br/>with Base64]
    
    Replace --> Final[Answer with<br/>Embedded Images]
    
    style Final fill:#81C784
```

**Implementation:**
```python
def replace_element_placeholders_with_base64(text, mongo_db):
    # Find all <image_id>UUID</image_id> patterns
    pattern = r"<(image|table|formula)_id>([a-f0-9\-]{36})<\/\1_id>"
    matches = re.finditer(pattern, text)
    
    # Extract unique IDs
    element_ids = list(set(m.group(2) for m in matches))
    
    # Fetch base64 from MongoDB
    image_mapping = mongo_db.get_images_by_ids(
        collection="images",
        ids=element_ids
    )
    
    # Replace each placeholder
    def replacer(match):
        elem_id = match.group(2)
        if elem_id in image_mapping:
            return f"<base64>{image_mapping[elem_id]}</base64>"
        return match.group(0)  # Keep original if not found
    
    return re.sub(pattern, replacer, text)
```

**Before:**
```markdown
The architecture diagram shows:
<image_id>abc-123-def</image_id>
```

**After:**
```markdown
The architecture diagram shows:
<base64>iVBORw0KGgoAAAANSUhEUgAA...</base64>
```

---

### 📊 Complete Retrieval Flow Example

**User Query:** *"Tell me about GAN architecture and show experimental results"*

| Stage | Output | Notes |
|-------|--------|-------|
| **1. Analysis** | `NEEDS_RETRIEVAL: yes`<br/>`OPTIMIZED_QUERY: "generative adversarial network architecture diagram experimental results"` | Detected need for new info |
| **2. Retrieval** | Retrieved 3 chunks containing GAN explanation + image placeholders | Vector search on optimized query |
| **3. Initial Answer** | "GAN has Generator and Discriminator<br/>`<image_id>abc-123</image_id>`<br/>Results: 92% accuracy<br/>`<image_id>tab-456</image_id>`" | RAG prompt combines chunks |
| **4. Fact Analysis** | `NEEDS_FACT_CHECK: no` | GAN architecture is static knowledge |
| **5. Web Search** | Skipped | No current facts to verify |
| **6. Final Answer** | Same as initial (no updates needed) | No fact corrections |
| **7. Base64 Replace** | `<base64>iVBOR...` (actual image data) | Ready for display |

---

### 🎯 Key Retrieval Features

| Feature | Traditional RAG | Our Agentic RAG |
|---------|----------------|-----------------|
| **Query Processing** | Direct keyword match | LLM-optimized semantic query |
| **Retrieval Decision** | Always retrieve | Intelligent yes/no routing |
| **Context** | Single retrieval | Multi-turn conversation history |
| **Fact Verification** | None | Automated web search validation |
| **Visual Elements** | Text-only | Placeholder → Base64 resolution |
| **State Management** | Stateless | LangGraph stateful workflow |

---

### 🎯 Key Achievements

This pipeline represents a fundamental shift from **Document Reading** to **Document Understanding**:

| Traditional RAG | Our Multimodal RAG |
|----------------|-------------------|
| Text-only extraction | Text + Tables + Images + Formulas |
| Fixed chunking | Semantic protected-block chunking |
| No visual understanding | Vision LLM analysis |
| Flat text output | Structured knowledge graph |
| Generic embeddings | Context-enriched embeddings |

### 🚀 Production Benefits

1. **Higher Accuracy**: Tables and formulas are retrievable and understandable
2. **Visual Grounding**: LLM responses can reference specific charts/diagrams
3. **Cost Efficient**: Hybrid approach (free Camelot + smart Gemini fallback)
4. **Scalable**: Each component can be scaled independently
5. **Maintainable**: Clear separation of concerns (vision, logic, language)

### 📊 Pipeline Summary

```mermaid
mindmap
  root((Multimodal<br/>Extraction))
    Input
      PDF Documents
      Images 300+ DPI
    Detection
      YOLO11 Layout
      Tables
      Pictures
      Formulas
    Extraction
      Text Suppression
      Hybrid Tables
        Camelot
        Gemini Vision
      Image Analysis
        Chart Data
        Mermaid Diagrams
      Formula Enrichment
    Output
      Text Stream
      Metadata JSON
      Vector Embeddings
    RAG
      Protected Chunking
      Parent-Child Retrieval
      Semantic Search
```

**By targeting specific components** (Text, Tables, Images, Graphs, Formulas) and applying the right tool for each, we transform static PDFs into dynamic, queryable **knowledge databases** ready for production RAG systems.
