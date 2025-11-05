import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

CONTROL_MODES = {
    "creative": "Respond imaginatively and elaborately. Be expressive and free.",
    "factual": "Stick strictly to facts from the retrieved context. Avoid imagination.",
    "concise": "Keep answers short, precise, and to the point.",
    "detailed": "Provide an in-depth explanation with structured reasoning.",
    "summarize": "Summarize the key insights in a clear and coherent way."
}

def create_prompt(mode='factual'):
    """return a prompt template based on the control mode"""
    control_instruction= CONTROL_MODES.get(mode,CONTROL_MODES['factual'])
    template=f'''
you are controllable RAg agent. You must follow this behaviour mode:{control_instruction}
Use the following context to answer the question.
if the context does not contain the answer say so explicitly.
Context: {{context}}
Question: {{question}}
Ypur answer:
'''
    return ChatPromptTemplate.from_template(template)

def create_rag_chain(mode='factual',temperature=0.5):
    '''create a controllable RAG chain wtht the specified reasoning mode'''
    llm=ChatOpenAI(
        temperature=temperature
    )
    prompt=create_prompt(mode=mode)
    chain=prompt|llm|StrOutputParser()
    return chain

def generate_response(chain,content,question):
    '''generate response from the chain'''
    inputs={
        "context":content,
        "question":question
    }
    response=chain.invoke(inputs)
    # chain.invoke may return a raw string when using StrOutputParser
    if isinstance(response, str):
        return response
    # otherwise attempt to call .content() if present
    try:
        return response.content()
    except Exception:
        return str(response)