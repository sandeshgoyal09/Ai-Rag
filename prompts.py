class Prompts:
    @staticmethod
    def get_image_extraction_prompt(previous_text: str = ""):
        prompt = f"""
            You are a vision-based technical document analyst.

            You will receive:
            1. An image.
            2. Context text from the document before the image.

            Your task is to analyze the image in relation to the context and extract information in a structured, factual, and detailed way.

            Follow these rules strictly:

            ---

            ### 1. Image Caption
            Provide a detailed, technical caption describing exactly what the image contains.

            ---

            ### 2. Graph Handling
            If the image contains any chart, graph, or plot:
            - Describe the axes, units, and trends.
            - Extract approximate numeric values if readable.
            - Convert the values into a markdown table.

            ---

            ### 3. Formula Handling
            If the image contains any mathematical formula:
            - Rewrite the formula clearly in text.
            - Explain each variable.
            - Explain how and when the formula is used.

            ---

            ### 4. Flow Diagram Handling
            If the image contains a flowchart, pipeline, or process diagram:
            - Describe the logical flow.
            - Generate a Mermaid flowchart representation.

            Use valid Mermaid syntax only.

            ---

            ### 5. Context Linking
            Use the provided context below to relate the image meaning to the surrounding content.
            If the image contradicts or extends the context, mention it explicitly.
            
            ### 6. Table Handling
            If the image contains a table:
            Rules:

            1. Preserve row and column order.
            2. Do NOT hallucinate unreadable values.
            3. Use empty cells if text is unclear.
            4. Do NOT merge cells unless explicitly visible.
            5. Output valid HTML table only.
            

            ---

            ### 6. Output Format

            Return your response strictly in this structure:

            #### Image Caption
            <text>

            #### Graph Analysis
            <text or "Not Applicable">

            #### Graph Table
            <markdown table or "Not Applicable">

            #### Formula Analysis
            <text or "Not Applicable">

            #### Flow Diagram (Mermaid)
            ```mermaid
            <diagram or "Not Applicable">
            ```
            
            PREVIOUS TEXT: {previous_text}
            
            
            """
            
        return prompt
    
    @staticmethod
    def get_table_extraction_prompt(context_text: str = ""):
        prompt = f"""
            You are a document table extraction engine.

            You will receive:
            1. An image containing a table.
            2. Context text from the document.

            Your task:
            Extract the table accurately and return only structured output.

            Rules:

            1. Preserve row and column order.
            2. Do NOT hallucinate unreadable values.
            3. Use empty cells if text is unclear.
            4. Do NOT merge cells unless explicitly visible.
            5. Output valid HTML table only.
            6. Do not add explanations outside JSON.

            Return output strictly in this JSON format:

            {{
            "table_html": "<table>...</table>",
            "rows": <integer>,
            "cols": <integer>,
            "confidence": <float between 0 and 1>,
            "summary": "<very brief summary of table content>"
            }}

            Use context to understand headers or meaning.

            Context:
            {context_text}
            """
            
        return prompt

    @staticmethod
    def get_rag_prompt(old_context: str, history_str: str, current_context: str , user_query: str) -> str:
        
        rag_prompt = f"""
            You are a smart assistant helping to triage customer issues. 
            Based on the user query and the provided context (which includes text, images, pictures, formulas, and tables), provide accurate, complete, and well-organized answers.  

            **Mandatory Formatting for Visual Elements:**
            - Treat every **Image, Picture, Formula, and Table** as a visual block.
            - Regardless of whether the source calls it a <picture_id>, <formula_id>, or <table_id>, you MUST wrap it in a standard `<image_id>` block in your final answer.
            - Format: 
                    <image_id>ID_FROM_CONTEXT</image_id>
                    
            - Never invent IDs. Use only those provided in the context.
            - Do not include `<image_caption>` or summaries explicitly. If the caption contains useful information, integrate it as normal text in your explanation.

            **Guidelines for Integration:**
            1. **Inline Placement:** If a formula, table, or image appears between specific paragraphs or steps in the document, place the `<image_id>` block at that exact position in your response.
            2. **Step-by-Step Processes:** For queries about instructions or processes:
                - Merge information from text and visual blocks into a single, continuous, properly ordered numbered list.
                - If a step is only shown in an image or formula, describe the step and include the `<image_id>` block immediately after.
            3. **Architecture & Diagrams:** For architecture queries, provide a structured explanation and include all related visual blocks (diagrams/formulas) inline to support the text.
            4. **Tables:** If the query asks for data found in a table, present the table in a well-structured Markdown format AND include the `<image_id>` block for that table immediately after the Markdown table.

            **Answer Formatting:**
            - Use numbered lists for steps.
            - Use bullet points for features/attributes.
            - Always include the source file name(s) at the end of the sentence or paragraph: `[source:<file_name>]`.

            ---

            **Example 1 (Process with Formula):**
            Context: "To calculate the loss, first determine the difference. <formula><formula_id>f-123</formula_id></formula> Then, apply the gradient update."
            Query: "How do I update the model?"
            Answer: "To update the model, follow these steps: 
            1. Determine the difference using the standard loss calculation:
            
                <image_id>f-123</image_id>
            
            [source:math_specs.pdf]
            2. Apply the gradient update to the weights. [source:math_specs.pdf]"

            **Example 2 (Process with Image and Merged Steps):**
            Context Chunk 1: "1. Open the lid. <image_id>img-01</image_id>"
            Context Chunk 2: "2. Remove the filter. <image_id>img-02</image_id>"
            Query: "Provide the steps for maintenance."
            Answer: "To perform maintenance:
            1. Open the device lid.
            
                <image_id>img-01</image_id>
            
            2. Carefully remove the internal filter for cleaning.
            
                <image_id>img-02</image_id>
            
            [source:manual_v1.pdf]"

            **Example 3 (Architecture with Table):**
            Context: "The GAN architecture consists of two networks. The performance is shown in Table 1. <table><table_id>tab-99</table_id></table>"
            Query: "What is the GAN architecture and its performance?"
            Answer: "The Generative Adversarial Network (GAN) architecture consists of a Generator and a Discriminator. Their performance metrics are as follows:

            | Model | Accuracy |
            |-------|----------|
            | GAN   | 92%      |
            
                <image_id>tab-99</image_id>
            
            [source:gan_paper.pdf]"

            ---

            Context:
            Previous Context: {old_context}
            Conversation History: {history_str}
            Current Retrieved Context: {current_context}

            Query: {user_query}

            Answer:
            """
        return rag_prompt
    
    @staticmethod
    def analyze_user_query(old_context: str, history_str: list, user_query: str) -> str:
        analysis_prompt = f"""
                You are an intelligent query analyzer. Based on the user query, conversation history, and previous context, determine:
                1. Does this query need new information retrieval? (yes/no)
                2. If yes, create an optimized search query to retrieve the most relevant information.

                Previous Context:
                {old_context}

                Conversation History (last 3):
                {history_str}

                Current User Query:
                {user_query}

                Respond in this format:
                NEEDS_RETRIEVAL: yes/no
                OPTIMIZED_QUERY: <your optimized query here>
                """
                
        return analysis_prompt
    
    @staticmethod
    def get_fact_check_prompt(initial_answer: str, user_query: str) -> str:
        fact_check_prompt = f"""
            You are a fact verification analyst. Review the answer below and identify any facts that might have changed or need current verification (e.g., current positions, recent events, policies, statistics).

            For each fact that needs verification, generate a specific web search query.

            User Query:
            {user_query}

            Answer to Analyze:
            {initial_answer}

            Respond in this format:
            NEEDS_FACT_CHECK: yes/no
            QUERIES:
            - <query 1>
            - <query 2>
            ...

            If no fact checking is needed, just respond with:
            NEEDS_FACT_CHECK: no
            """
        return fact_check_prompt
    
    @staticmethod
    def get_fact_verified_answer_prompt(initial_answer: str, fact_check_results: str, user_query: str) -> str:
        fact_verified_answer_prompt = f"""
            You are a smart assistant. You previously generated an answer, but now you have additional fact-checking information from the web.

            Update your answer to incorporate the latest verified information while maintaining the original structure and format.\
            
            INSTRUCTIONS:
            1. Keep all image references intact.
            2. you wi get the image in this form <image_id>img-123</image_id> do not repace it or change it.
            3. in case you encounter an image do not change the sequence it shoud follow the same sequence as in the original answer.

            Original Answer:
            {initial_answer}

            Fact Check Results from Web:
            {fact_check_results}

            User Query:
            {user_query}

            Generate the updated final answer, ensuring:
            1. Keep all image references intact
            2. Update only the facts that need correction based on web search
            3. Maintain the same formatting and structure
            4. Keep source citations

            Updated Answer:
            """
            
        return fact_verified_answer_prompt
    
    