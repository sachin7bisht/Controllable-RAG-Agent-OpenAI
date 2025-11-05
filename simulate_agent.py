import os
from dotenv import load_dotenv
from functions_for_pipeline import load_vectorstore, get_retriever
from helper_functions import create_rag_chain, generate_response

load_dotenv()

def stimulate_agent(question,mode='factual',top_k=4):
    '''run a full controllable rag pipeline:
    1. load vectorstore
    2. get retriever
    3. Run OpenAI-based controllable LLM chain'''
    print(f"\n--- Simulating Controllable RAG Agent ({mode.upper()} mode) ---")
    vectorstore = load_vectorstore()
    retriever = get_retriever(vectorstore, k=top_k)
    # Use vectorstore similarity search directly to avoid retriever API differences across versions
    docs = vectorstore.similarity_search(question, k=top_k)
    context = "\n\n".join([d.page_content for d in docs])
    chain = create_rag_chain(mode=mode)

    response = generate_response(chain, context, question)

    print("\n🧠 Question:", question)
    print("\n📚 Retrieved Context (top chunks):")
    print(context[:500] + "..." if len(context) > 500 else context)
    print("\n💬 Agent Response:")
    print(response)

    return response

if __name__ == "__main__":
    # Example simulation
    q = "Who are harry potter friends?"
    stimulate_agent(question=q, mode="creative")

