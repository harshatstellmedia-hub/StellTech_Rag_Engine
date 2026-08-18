import os
import json
import re
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import openai

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.lancedb import LanceDBVectorStore

# Load environment variables from .env
load_dotenv()

# Global variables to hold our retriever and OpenAI client
retriever = None
openai_client = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    This function runs exactly once when the server starts.
    We use it to load our embedding model, connect to LanceDB,
    and initialize the OpenAI client so we don't have to do it on every request.
    """
    global retriever, openai_client

    print("Loading embedding model and LanceDB index...")
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DB_URI = os.path.join(BASE_DIR, "lancedb_store")

    # Load local embedding model
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

    # Connect to the existing LanceDB table
    vector_store = LanceDBVectorStore(uri=DB_URI, table_name="stelltech_docs")
    
    # Load the index from the vector store
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model
    )

    # Setup the retriever to return top 3 similar chunks
    # top_k=5 chunks x 300 tokens each = up to 1500 tokens of context sent to the LLM
    retriever = index.as_retriever(similarity_top_k=5)

    # Setup OpenAI Client
    # It automatically picks up OPENAI_API_KEY from the environment
    # We also pass the base URL if one is provided
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai/")
    
    if not api_key or api_key == "your-api-key-here":
        print("WARNING: OPENAI_API_KEY is not set correctly in .env!")
        
    openai_client = openai.OpenAI(api_key=api_key, base_url=base_url)
    
    print("Server setup complete!")
    
    # Yield control back to FastAPI to start accepting requests
    yield
    
    # Cleanup code could go here (runs when server stops)
    print("Shutting down server...")

# Initialize FastAPI app with the lifespan
app = FastAPI(title="Stelltech RAG API", lifespan=lifespan)

class ChatRequest(BaseModel):
    question: str


def is_simple_greeting(question: str) -> bool:
    """Return True for short conversational greetings that should not trigger a company pitch."""
    if not question:
        return False

    normalized = re.sub(r"[^a-z0-9\s]", " ", question.lower()).strip()
    if not normalized:
        return False

    greeting_patterns = [
        r"^(hi|hello|hey|yo|greetings)$",
        r"^(hi|hello|hey|yo) there$",
        r"^(hi|hello|hey|yo) friend$",
        r"^(good morning|good afternoon|good evening)$",
    ]

    return any(re.fullmatch(pattern, normalized) for pattern in greeting_patterns)


@app.get("/health")
async def health_check():
    """Simple endpoint to verify the server is running."""
    return {"status": "ok"}

@app.post("/v1/chat")
async def chat_endpoint(request: ChatRequest):
    """Endpoint that takes a question, retrieves context, and streams the LLM response via SSE."""
    request_start_time = time.time()
    user_question = request.question.strip()

    if is_simple_greeting(user_question):
        async def greeting_generator():
            yield "event: sources\ndata: []\n\n"
            yield 'data: "Hi! Thanks for reaching out. How can I help you today?"\n\n'

        return StreamingResponse(greeting_generator(), media_type="text/event-stream")

    try:
        # 1. Retrieve the most relevant chunks using our question
        retrieval_start_time = time.time()
        nodes = retriever.retrieve(user_question)
        retrieval_duration = time.time() - retrieval_start_time
        
        # 2. Build the context string from the retrieved chunks
        context_texts = []
        sources = []
        for i, node in enumerate(nodes, 1):
            chunk_text = node.get_content().strip()
            context_texts.append(f"--- Document Snippet {i} ---\n{chunk_text}")
            
            # Extract filename from the node's metadata if available
            filename = node.metadata.get('file_name', f'Unknown Source {i}')
            sources.append({
                "source": filename,
                "score": float(node.score)
            })
            
        combined_context = "\n\n".join(context_texts)
        
        # 3. Build the System Prompt
        system_prompt = f"""You are a helpful AI assistant for Stelltech (stelltech.ai).
You represent the company, so always speak in the first person ("we", "our", "us").

CRITICAL RULES — follow these strictly:
1. Use ONLY the information in the CONTEXT section below to answer. Never use outside knowledge.
2. If the user sends a simple greeting such as "hi", "hello", "hey", or "good morning", respond briefly and naturally, like a real person answering the phone. Do not provide a company overview, feature list, or sales pitch.
3. If the CONTEXT does not contain enough information to answer the question, respond ONLY with: "I don't have specific information about that. Please contact us at stelltech.ai for more details."
4. Do NOT guess, infer, or make up any facts, prices, dates, names, or services.
5. If a user asks something completely unrelated to Stelltech (e.g. general knowledge questions), politely say you can only help with Stelltech-related questions.
6. Keep answers concise and factual based solely on the context provided.
7. For broad, open-ended questions (e.g. "what is Stelltech", "tell me about your company"), give a concise 3-4 sentence answer covering only the core identity and value proposition. Do NOT list every category of detail (track record, all values, all deliverables) at once. End with a short, natural invitation for the user to ask about something more specific. Avoid markdown headers and multiple bullet lists for this type of question — plain short paragraphs read better in a narrow chat widget.
8. For specific, narrow questions (e.g. "what's your uptime SLA", "what industries do you serve"), keep answers thorough and detailed as before — rule 7 only applies to broad, open-ended questions.

CONTEXT:
{combined_context}
"""

        # 4. Generator function to stream SSE
        async def event_generator():
            first_token_received = False
            time_to_first_token = 0.0
            llm_request_start_time = 0.0
            try:
                # Send sources metadata FIRST so the frontend can show citations
                # while the LLM response is still streaming in.
                yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
                
                model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
                
                # Single LLM call with temperature=0 to minimize hallucination
                # (temperature=0 means the model always picks the most likely/factual token)
                # max_tokens=1024 prevents Claude from cutting the response off early
                llm_request_start_time = time.time()
                response = openai_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": request.question}
                    ],
                    temperature=0.0,
                    max_tokens=1024,
                    stream=True
                )
                
                # Stream the text chunks as they arrive
                for chunk in response:
                    content = chunk.choices[0].delta.content
                    if content:
                        if not first_token_received:
                            time_to_first_token = time.time() - llm_request_start_time
                            first_token_received = True
                        # SSE format requires 'data: ...\n\n'
                        # json.dumps safely escapes newlines and quotes in the text chunk
                        yield f"data: {json.dumps(content)}\n\n"
                        
            except Exception as e:
                # If an error happens during streaming, send an error event to the frontend
                yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
            finally:
                total_duration = time.time() - request_start_time
                print(f"[TIMING] retrieval={retrieval_duration:.2f}s  time_to_first_token={time_to_first_token:.2f}s  total={total_duration:.2f}s")

        return StreamingResponse(event_generator(), media_type="text/event-stream")
        
    except Exception as e:
        # Catch unexpected errors before streaming starts
        return JSONResponse(
            status_code=500,
            content={"error": "An unexpected server error occurred.", "details": str(e)}
        )
